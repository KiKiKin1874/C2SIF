#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import platform
import statistics
from pathlib import Path

import faiss
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from benchmark_m3_dual_mips_depth_preflight import (
    load_triple,
    overlap_at_k,
)

from benchmark_m3_system_latency import (
    summarize_samples,
    timed_operation,
    fixed_query_ids,
    exact_embeddings,
    exact_query_from_teachers,
    build_c2sif_with_transform,
)

from validate_c2sif_scalar_quantization import (
    train_scalar_quantizer_and_decode,
)


EXPECTED_FINAL_SHA256 = (
    "aab6d08c8dc1e90669a62e2e026216de"
    "5f73fba2ef66dd371ef34d464786ea98"
)

DATASETS = ("sports", "baby", "clothing")
SEEDS = (42, 999, 2024)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def make_flat_index(items):
    items = np.ascontiguousarray(
        items,
        dtype=np.float32,
    )

    index = faiss.IndexFlatIP(
        int(items.shape[1])
    )

    index.add(items)

    return index


def verify_final_artifact(
    path: Path,
):
    if not path.exists():
        raise FileNotFoundError(path)

    actual_sha = sha256_file(path)

    if actual_sha != EXPECTED_FINAL_SHA256:
        raise RuntimeError(
            "M3 SQ8 final-test SHA mismatch:\n"
            f"actual   = {actual_sha}\n"
            f"expected = {EXPECTED_FINAL_SHA256}"
        )

    data = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if data.get("status") != "FINAL_TEST_EXECUTED":
        raise RuntimeError(
            "SQ8 final test is not finalized"
        )

    if data.get("protocol_version") != (
        "m3-c2sif-sq8-final-test-v1"
    ):
        raise RuntimeError(
            "Unexpected final protocol"
        )

    freeze = data.get(
        "frozen_manifest",
        {}
    )

    freeze_path = Path(
        freeze["path"]
    )

    if sha256_file(freeze_path) != freeze["sha256"]:
        raise RuntimeError(
            "Frozen scalar manifest changed"
        )

    return data


def benchmark_seed(
    root,
    dataset,
    seed,
    scalar_config,
    system_config,
    protocol,
    factor_device,
):

    (
        u0, i0,
        u3, i3,
        u4, i4,
        _,
    ) = load_triple(
        root,
        dataset,
        seed,
    )

    weights = {
        k: float(v)
        for k, v
        in scalar_config[
            "fusion_weights"
        ].items()
    }

    exact_dim = int(
        scalar_config[
            "exact_dimension"
        ]
    )

    c2_dim = int(
        scalar_config[
            "c2sif_dimension"
        ]
    )

    if (
        scalar_config["exact"]["quantizer"]
        != "8bit"
        or scalar_config["c2sif"]["quantizer"]
        != "8bit"
    ):
        raise RuntimeError(
            "Formal M3 latency requires "
            "frozen SQ8 selection"
        )

    exact_users, exact_items = (
        exact_embeddings(
            u0, i0,
            u3, i3,
            u4, i4,
            weights,
        )
    )

    if exact_users.shape[1] != exact_dim:
        raise RuntimeError(
            "Exact dimension mismatch"
        )

    (
        c2_users,
        c2_items,
        transform,
        transform_audit,
    ) = build_c2sif_with_transform(
        exact_users,
        exact_items,
        c2_dim,
        factor_device,
    )

    # FP32 controls.
    exact_fp32 = make_flat_index(
        exact_items
    )

    c2_fp32 = make_flat_index(
        c2_items
    )

    # Frozen SQ8 indexes.
    exact_sq8_result = (
        train_scalar_quantizer_and_decode(
            exact_items,
            quantizer="8bit",
        )
    )

    c2_sq8_result = (
        train_scalar_quantizer_and_decode(
            c2_items,
            quantizer="8bit",
        )
    )

    exact_sq8 = exact_sq8_result[
        "index"
    ]

    c2_sq8 = c2_sq8_result[
        "index"
    ]

    batch_sizes = [
        int(x)
        for x
        in protocol["batch_sizes"]
    ]

    topk = int(
        protocol["topk"]
    )

    warmup = int(
        protocol["warmup"]
    )

    repeats = int(
        protocol["repeats"]
    )

    query_ids = fixed_query_ids(
        int(exact_users.shape[0]),
        max(batch_sizes),
        820000 + int(seed),
    )

    batches = {}

    for batch_size in batch_sizes:

        ids = query_ids[
            :batch_size
        ]

        q0 = np.ascontiguousarray(
            u0[ids],
            dtype=np.float32,
        )

        q3 = np.ascontiguousarray(
            u3[ids],
            dtype=np.float32,
        )

        q4 = np.ascontiguousarray(
            u4[ids],
            dtype=np.float32,
        )

        exact_q = np.ascontiguousarray(
            exact_users[ids],
            dtype=np.float32,
        )

        c2_q = np.ascontiguousarray(
            c2_users[ids],
            dtype=np.float32,
        )

        def exact_fp32_search():
            return exact_fp32.search(
                exact_q,
                topk,
            )

        def c2_fp32_search():
            return c2_fp32.search(
                c2_q,
                topk,
            )

        def exact_sq8_search():
            return exact_sq8.search(
                exact_q,
                topk,
            )

        def exact_sq8_concat_search():
            q = exact_query_from_teachers(
                q0,
                q3,
                q4,
                weights,
            )

            return exact_sq8.search(
                q,
                topk,
            )

        def c2_sq8_search():
            return c2_sq8.search(
                c2_q,
                topk,
            )

        def c2_sq8_projection_search():
            projected = np.ascontiguousarray(
                exact_q @ transform,
                dtype=np.float32,
            )

            return c2_sq8.search(
                projected,
                topk,
            )

        def c2_sq8_concat_projection_search():
            q = exact_query_from_teachers(
                q0,
                q3,
                q4,
                weights,
            )

            projected = np.ascontiguousarray(
                q @ transform,
                dtype=np.float32,
            )

            return c2_sq8.search(
                projected,
                topk,
            )

        operations = {
            "exact_fp32_search_only":
                exact_fp32_search,

            "c2sif_fp32_search_only":
                c2_fp32_search,

            "exact_sq8_search_only":
                exact_sq8_search,

            "exact_sq8_concat_search":
                exact_sq8_concat_search,

            "c2sif_sq8_search_only":
                c2_sq8_search,

            "c2sif_sq8_projection_search":
                c2_sq8_projection_search,

            "c2sif_sq8_concat_projection_search":
                c2_sq8_concat_projection_search,
        }

        timings = {}
        outputs = {}

        for name, operation in operations.items():

            samples, result = timed_operation(
                operation,
                warmup,
                repeats,
            )

            timings[name] = (
                summarize_samples(
                    samples,
                    batch_size,
                )
            )

            outputs[name] = result

        exact_fp32_idx = outputs[
            "exact_fp32_search_only"
        ][1]

        c2_fp32_idx = outputs[
            "c2sif_fp32_search_only"
        ][1]

        exact_sq8_idx = outputs[
            "exact_sq8_search_only"
        ][1]

        exact_sq8_concat_idx = outputs[
            "exact_sq8_concat_search"
        ][1]

        c2_sq8_idx = outputs[
            "c2sif_sq8_search_only"
        ][1]

        c2_sq8_project_idx = outputs[
            "c2sif_sq8_projection_search"
        ][1]

        c2_sq8_full_online_idx = outputs[
            "c2sif_sq8_concat_projection_search"
        ][1]

        behavior = {
            "exact_sq8_concat_vs_precomputed":
                overlap_at_k(
                    exact_sq8_idx,
                    exact_sq8_concat_idx,
                    topk,
                ),

            "c2sif_sq8_projection_vs_precomputed":
                overlap_at_k(
                    c2_sq8_idx,
                    c2_sq8_project_idx,
                    topk,
                ),

            "c2sif_sq8_full_online_vs_precomputed":
                overlap_at_k(
                    c2_sq8_idx,
                    c2_sq8_full_online_idx,
                    topk,
                ),

            "exact_sq8_vs_exact_fp32":
                overlap_at_k(
                    exact_fp32_idx,
                    exact_sq8_idx,
                    topk,
                ),

            "c2sif_sq8_vs_c2sif_fp32":
                overlap_at_k(
                    c2_fp32_idx,
                    c2_sq8_idx,
                    topk,
                ),
        }

        def ms(name):
            return float(
                timings[name][
                    "mean_ms"
                ]
            )

        speedups = {
            # >1 means C2-SQ8 is faster.
            "c2sif_sq8_precomputed_vs_exact_sq8":
                float(
                    ms(
                        "exact_sq8_search_only"
                    )
                    /
                    ms(
                        "c2sif_sq8_search_only"
                    )
                ),

            "c2sif_sq8_online_vs_exact_sq8":
                float(
                    ms(
                        "exact_sq8_concat_search"
                    )
                    /
                    ms(
                        "c2sif_sq8_concat_projection_search"
                    )
                ),

            # Quantization effect within representation.
            "exact_sq8_vs_exact_fp32":
                float(
                    ms(
                        "exact_fp32_search_only"
                    )
                    /
                    ms(
                        "exact_sq8_search_only"
                    )
                ),

            "c2sif_sq8_vs_c2sif_fp32":
                float(
                    ms(
                        "c2sif_fp32_search_only"
                    )
                    /
                    ms(
                        "c2sif_sq8_search_only"
                    )
                ),
        }

        batches[
            str(batch_size)
        ] = {
            "timings":
                timings,

            "behavior":
                behavior,

            "speedups":
                speedups,
        }

        print(
            "{} seed={} batch={} "
            "ExactSQ8={:.4f}ms "
            "C2SQ8pre={:.4f}ms "
            "C2SQ8online={:.4f}ms "
            "preSpeed={:.3f}x "
            "onlineSpeed={:.3f}x "
            "projOverlap={:.6f} "
            "fullOverlap={:.6f}".format(
                dataset,
                seed,
                batch_size,
                ms(
                    "exact_sq8_search_only"
                ),
                ms(
                    "c2sif_sq8_search_only"
                ),
                ms(
                    "c2sif_sq8_concat_projection_search"
                ),
                speedups[
                    "c2sif_sq8_precomputed_vs_exact_sq8"
                ],
                speedups[
                    "c2sif_sq8_online_vs_exact_sq8"
                ],
                behavior[
                    "c2sif_sq8_projection_vs_precomputed"
                ],
                behavior[
                    "c2sif_sq8_full_online_vs_precomputed"
                ],
            ),
            flush=True,
        )

    result = {
        "seed":
            int(seed),

        "dimensions": {
            "exact":
                exact_dim,

            "c2sif":
                c2_dim,
        },

        "transform_audit":
            transform_audit,

        "storage": {
            "exact_sq8":
                exact_sq8_result[
                    "metadata"
                ],

            "c2sif_sq8":
                c2_sq8_result[
                    "metadata"
                ],

            "exact_fp32_raw_item_bytes":
                int(
                    exact_items.size
                    * exact_items.itemsize
                ),

            "c2sif_fp32_raw_item_bytes":
                int(
                    c2_items.size
                    * c2_items.itemsize
                ),
        },

        "batches":
            batches,
    }

    del (
        u0, i0,
        u3, i3,
        u4, i4,
        exact_users,
        exact_items,
        c2_users,
        c2_items,
        transform,
        exact_fp32,
        c2_fp32,
        exact_sq8,
        c2_sq8,
        exact_sq8_result,
        c2_sq8_result,
    )

    gc.collect()

    return result


def aggregate_dataset(
    per_seed,
    batch_sizes,
):

    output = {}

    scopes = (
        "exact_sq8_search_only",
        "exact_sq8_concat_search",
        "c2sif_sq8_search_only",
        "c2sif_sq8_concat_projection_search",
    )

    for batch in batch_sizes:

        key = str(batch)

        latency = {}

        for scope in scopes:

            values = [
                float(
                    row[
                        "batches"
                    ][key][
                        "timings"
                    ][scope][
                        "mean_ms"
                    ]
                )
                for row
                in per_seed
            ]

            latency[
                scope
            ] = {
                "mean_ms_across_seeds":
                    float(
                        statistics.mean(
                            values
                        )
                    ),

                "std_ms_across_seeds":
                    float(
                        statistics.pstdev(
                            values
                        )
                    ),

                "values":
                    values,
            }

        exact_pre = latency[
            "exact_sq8_search_only"
        ][
            "mean_ms_across_seeds"
        ]

        exact_online = latency[
            "exact_sq8_concat_search"
        ][
            "mean_ms_across_seeds"
        ]

        c2_pre = latency[
            "c2sif_sq8_search_only"
        ][
            "mean_ms_across_seeds"
        ]

        c2_online = latency[
            "c2sif_sq8_concat_projection_search"
        ][
            "mean_ms_across_seeds"
        ]

        output[
            key
        ] = {
            "latency":
                latency,

            "speedups": {
                "c2sif_sq8_precomputed_vs_exact_sq8":
                    float(
                        exact_pre
                        / c2_pre
                    ),

                "c2sif_sq8_online_vs_exact_sq8":
                    float(
                        exact_online
                        / c2_online
                    ),
            },
        }

    return output


def run_selftest():

    from validate_c2sif_scalar_quantization import (
        run_selftest as scalar_selftest,
    )

    scalar_selftest()

    print(
        "M3_SQ8_SYSTEM_LATENCY_SELFTEST = PASS"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=(
            "selftest",
            "benchmark",
        ),
        default="benchmark",
    )

    parser.add_argument(
        "--project_root",
        default="/root/MITRec_v12_score_fusion",
    )

    parser.add_argument(
        "--final_result",
        default=(
            "formal_m3_c2sif_sq8_results/"
            "m3_scalar_quantization_final_test.json"
        ),
    )

    parser.add_argument(
        "--system_freeze",
        default=(
            "formal_m3_c2sif_latency_results/"
            "frozen_m3_system_latency_protocol.json"
        ),
    )

    parser.add_argument(
        "--factorization_device",
        choices=("cpu", "cuda"),
        default="cuda",
    )

    parser.add_argument(
        "--output",
        default=(
            "formal_m3_c2sif_sq8_results/"
            "m3_sq8_system_latency.json"
        ),
    )

    parser.add_argument(
        "--csv_output",
        default=(
            "formal_m3_c2sif_sq8_results/"
            "m3_sq8_system_latency_summary.csv"
        ),
    )

    args = parser.parse_args()

    if args.mode == "selftest":
        run_selftest()
        return

    root = Path(
        args.project_root
    ).resolve()

    final_path = (
        root
        / args.final_result
    ).resolve()

    final = verify_final_artifact(
        final_path
    )

    scalar_freeze_path = Path(
        final[
            "frozen_manifest"
        ][
            "path"
        ]
    )

    scalar_freeze = json.loads(
        scalar_freeze_path.read_text(
            encoding="utf-8"
        )
    )

    system_freeze_path = (
        root
        / args.system_freeze
    ).resolve()

    system_freeze = json.loads(
        system_freeze_path.read_text(
            encoding="utf-8"
        )
    )

    protocol = system_freeze[
        "protocol"
    ]

    if protocol["batch_sizes"] != [
        1, 64, 256, 1024
    ]:
        raise RuntimeError(
            "Unexpected batch protocol"
        )

    if int(protocol["threads"]) != 16:
        raise RuntimeError(
            "Formal benchmark requires "
            "16 threads"
        )

    if int(protocol["warmup"]) != 10:
        raise RuntimeError(
            "Formal benchmark requires "
            "warmup=10"
        )

    if int(protocol["repeats"]) != 30:
        raise RuntimeError(
            "Formal benchmark requires "
            "repeats=30"
        )

    faiss.omp_set_num_threads(16)
    torch.set_num_threads(16)

    if (
        args.factorization_device
        == "cuda"
        and torch.cuda.is_available()
    ):
        factor_device = torch.device(
            "cuda"
        )
    else:
        factor_device = torch.device(
            "cpu"
        )

    print(
        "=" * 124
    )

    print(
        "M=3 C2SIF SQ8 SYSTEM LATENCY"
    )

    print(
        "=" * 124
    )

    print(
        "FINAL_TEST_SHA256 =",
        sha256_file(final_path),
    )

    print(
        "batch_sizes =",
        protocol["batch_sizes"],
    )

    print(
        "Faiss threads = 16"
    )

    print(
        "BLAS threads = 16"
    )

    print(
        "warmup = 10"
    )

    print(
        "repeats = 30"
    )

    print(
        "labels_used = False"
    )

    print(
        "recommendation_targets_used = False",
        flush=True,
    )

    results = {}

    # Main/formal protocol:
    # shared BLAS16 + Faiss16.
    with threadpool_limits(
        limits=16
    ):

        for dataset in DATASETS:

            scalar_config = (
                scalar_freeze[
                    "datasets"
                ][dataset]
            )

            system_config = (
                system_freeze[
                    "datasets"
                ][dataset]
            )

            # Ensure two independently frozen
            # manifests agree.
            if (
                int(
                    scalar_config[
                        "exact_dimension"
                    ]
                )
                != int(
                    system_config[
                        "exact_dimension"
                    ]
                )
            ):
                raise RuntimeError(
                    "Exact dimension freeze mismatch"
                )

            if (
                int(
                    scalar_config[
                        "c2sif_dimension"
                    ]
                )
                != int(
                    system_config[
                        "c2sif_dimension"
                    ]
                )
            ):
                raise RuntimeError(
                    "C2 dimension freeze mismatch"
                )

            print(
                "\n{} exact={} C2={} "
                "quantizer=8bit".format(
                    dataset.upper(),
                    scalar_config[
                        "exact_dimension"
                    ],
                    scalar_config[
                        "c2sif_dimension"
                    ],
                ),
                flush=True,
            )

            per_seed = []

            for seed in SEEDS:

                per_seed.append(
                    benchmark_seed(
                        root,
                        dataset,
                        seed,
                        scalar_config,
                        system_config,
                        protocol,
                        factor_device,
                    )
                )

            aggregate = aggregate_dataset(
                per_seed,
                protocol[
                    "batch_sizes"
                ],
            )

            results[
                dataset
            ] = {
                "config":
                    scalar_config,

                "per_seed":
                    per_seed,

                "aggregate":
                    aggregate,
            }

            print(
                "\n{} AGGREGATE".format(
                    dataset.upper()
                )
            )

            for batch in protocol[
                "batch_sizes"
            ]:

                row = aggregate[
                    str(batch)
                ]

                speed = row[
                    "speedups"
                ]

                print(
                    "batch={} "
                    "SQ8pre={:.4f}x "
                    "SQ8online={:.4f}x".format(
                        batch,
                        speed[
                            "c2sif_sq8_precomputed_vs_exact_sq8"
                        ],
                        speed[
                            "c2sif_sq8_online_vs_exact_sq8"
                        ],
                    )
                )

    report = {
        "artifact_type":
            "m3_c2sif_sq8_system_latency",

        "status":
            "BENCHMARK_EXECUTED",

        "protocol_version":
            "m3-c2sif-sq8-latency-v1",

        "teacher_count":
            3,

        "final_test_artifact": {
            "path":
                str(final_path),

            "sha256":
                sha256_file(
                    final_path
                ),
        },

        "protocol": {
            **protocol,

            "quantizer":
                "Faiss ScalarQuantizer QT_8bit",

            "metric":
                "inner_product",

            "blas_threads":
                16,

            "faiss_threads":
                16,

            "labels_used":
                False,

            "recommendation_targets_used":
                False,

            "index_build_timed":
                False,

            "quantizer_training_timed":
                False,

            "offline_factorization_timed":
                False,
        },

        "environment": {
            "python":
                platform.python_version(),

            "numpy":
                np.__version__,

            "torch":
                torch.__version__,

            "faiss":
                faiss.__version__,

            "factorization_device":
                str(
                    factor_device
                ),
        },

        "results":
            results,
    }

    output = (
        root / args.output
    ).resolve()

    if output.exists():
        raise FileExistsError(
            f"{output} already exists"
        )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    csv_path = (
        root
        / args.csv_output
    ).resolve()

    if csv_path.exists():
        raise FileExistsError(
            f"{csv_path} already exists"
        )

    fields = [
        "dataset",
        "batch_size",
        "exact_sq8_ms",
        "c2sif_sq8_precomputed_ms",
        "c2sif_sq8_online_ms",
        "c2sif_sq8_precomputed_vs_exact_sq8",
        "c2sif_sq8_online_vs_exact_sq8",
    ]

    with csv_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        writer.writeheader()

        for dataset in DATASETS:

            aggregate = results[
                dataset
            ][
                "aggregate"
            ]

            for batch in protocol[
                "batch_sizes"
            ]:

                row = aggregate[
                    str(batch)
                ]

                lat = row[
                    "latency"
                ]

                sp = row[
                    "speedups"
                ]

                writer.writerow({
                    "dataset":
                        dataset,

                    "batch_size":
                        batch,

                    "exact_sq8_ms":
                        lat[
                            "exact_sq8_search_only"
                        ][
                            "mean_ms_across_seeds"
                        ],

                    "c2sif_sq8_precomputed_ms":
                        lat[
                            "c2sif_sq8_search_only"
                        ][
                            "mean_ms_across_seeds"
                        ],

                    "c2sif_sq8_online_ms":
                        lat[
                            "c2sif_sq8_concat_projection_search"
                        ][
                            "mean_ms_across_seeds"
                        ],

                    "c2sif_sq8_precomputed_vs_exact_sq8":
                        sp[
                            "c2sif_sq8_precomputed_vs_exact_sq8"
                        ],

                    "c2sif_sq8_online_vs_exact_sq8":
                        sp[
                            "c2sif_sq8_online_vs_exact_sq8"
                        ],
                })

    print(
        "\nSAVED:",
        output,
    )

    print(
        "CSV:",
        csv_path,
    )


if __name__ == "__main__":
    main()
