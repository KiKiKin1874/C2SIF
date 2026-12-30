#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from MITRec.load_data import load_data
from formal_dynamic_gate_fusion_v4_complementary import load_embeddings

from validate_c2sif_scalar_quantization import (
    train_scalar_quantizer_and_decode,
)

from validate_c2sif_m3_scalar_quantization import (
    embedding_paths,
    construct_exact_single,
    build_c2sif,
    evaluate_np,
)


DATASETS = ("sports", "baby", "clothing")
SEEDS = (42, 999, 2024)

METHODS = (
    "exact_fp32",
    "exact_sq8",
    "c2sif_fp32",
    "c2sif_sq8",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def summarize(values):
    values = [float(x) for x in values]

    return {
        "mean": float(statistics.mean(values)),
        "std_population": float(statistics.pstdev(values)),
        "min": float(min(values)),
        "max": float(max(values)),
        "values": values,
    }


def check_frozen_manifest(frozen):

    if frozen.get("artifact_type") != (
        "m3_c2sif_scalar_quantization_frozen_manifest"
    ):
        raise RuntimeError(
            "Unexpected frozen artifact type"
        )

    if frozen.get("status") != (
        "FROZEN_BEFORE_QUANTIZED_FINAL_TEST"
    ):
        raise RuntimeError(
            "Scalar configuration was not frozen "
            "before final test"
        )

    if frozen.get("test_targets_used") is not False:
        raise RuntimeError(
            "Frozen selection used test targets"
        )

    if frozen.get("protocol_version") != (
        "m3-c2sif-scalar-final-v1"
    ):
        raise RuntimeError(
            "Unexpected scalar protocol version"
        )

    for dataset in DATASETS:

        config = frozen["datasets"][dataset]

        for rep in ("exact", "c2sif"):

            if (
                config[rep]["quantizer"]
                != "8bit"
            ):
                raise RuntimeError(
                    "{} {} did not freeze SQ8".format(
                        dataset,
                        rep,
                    )
                )

            if not bool(
                config[rep]["both_floors_met"]
            ):
                raise RuntimeError(
                    "{} {} did not meet validation floors".format(
                        dataset,
                        rep,
                    )
                )


def run_selftest():

    from validate_c2sif_scalar_quantization import (
        run_selftest as scalar_selftest,
    )

    scalar_selftest()

    print(
        "M3_SQ8_FINAL_TEST_SELFTEST = PASS"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=("selftest", "final"),
        default="final",
    )

    parser.add_argument(
        "--project_root",
        default="/root/MITRec_v12_score_fusion",
    )

    parser.add_argument(
        "--freeze",
        default=(
            "formal_m3_c2sif_sq8_results/"
            "frozen_m3_scalar_quantization_before_final_test.json"
        ),
    )

    parser.add_argument(
        "--eval_device",
        choices=("cpu", "cuda"),
        default="cuda",
    )

    parser.add_argument(
        "--gpu",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--output",
        default=(
            "formal_m3_c2sif_sq8_results/"
            "m3_scalar_quantization_final_test.json"
        ),
    )

    parser.add_argument(
        "--csv_output",
        default=(
            "formal_m3_c2sif_sq8_results/"
            "m3_scalar_quantization_final_test.csv"
        ),
    )

    args = parser.parse_args()

    if args.mode == "selftest":
        run_selftest()
        return

    root = Path(
        args.project_root
    ).resolve()

    freeze_path = (
        root / args.freeze
    ).resolve()

    if not freeze_path.exists():
        raise FileNotFoundError(
            freeze_path
        )

    freeze_raw = freeze_path.read_bytes()

    frozen = json.loads(
        freeze_raw
    )

    check_frozen_manifest(
        frozen
    )

    # Verify the validation artifact used to create
    # the frozen selection has not changed.
    validation_path = Path(
        frozen["source_validation"]
    )

    if not validation_path.exists():
        raise FileNotFoundError(
            validation_path
        )

    actual_validation_sha = (
        sha256_file(validation_path)
    )

    if (
        actual_validation_sha
        != frozen[
            "source_validation_sha256"
        ]
    ):
        raise RuntimeError(
            "Validation artifact changed after freeze"
        )

    if (
        args.eval_device == "cuda"
        and torch.cuda.is_available()
    ):
        torch.cuda.set_device(
            args.gpu
        )
        device = torch.device(
            f"cuda:{args.gpu}"
        )
    elif args.eval_device == "cuda":
        raise RuntimeError(
            "CUDA requested but unavailable"
        )
    else:
        device = torch.device("cpu")

    print("=" * 128)
    print(
        "M=3 C2SIF SQ8 FINAL TEST"
    )
    print("=" * 128)

    print(
        "freeze_sha256 =",
        hashlib.sha256(
            freeze_raw
        ).hexdigest(),
    )

    print(
        "device =",
        device,
    )

    print(
        "TEST_TARGETS_USED = True"
    )

    print(
        "NO PARAMETER / DIMENSION / QUANTIZER "
        "SELECTION IS PERFORMED ON TEST.",
        flush=True,
    )

    results = {}
    csv_rows = []

    for dataset in DATASETS:

        config = frozen[
            "datasets"
        ][dataset]

        exact_dim = int(
            config[
                "exact_dimension"
            ]
        )

        c2_dim = int(
            config[
                "c2sif_dimension"
            ]
        )

        weights = {
            key: float(value)
            for key, value
            in config[
                "fusion_weights"
            ].items()
        }

        exact_quantizer = (
            config[
                "exact"
            ][
                "quantizer"
            ]
        )

        c2_quantizer = (
            config[
                "c2sif"
            ][
                "quantizer"
            ]
        )

        loaded = load_data(
            dataset
        )

        test_targets = loaded[7]
        test_masks = loaded[8]

        num_users = int(
            loaded[9]
        )

        num_items = int(
            loaded[10]
        )

        print(
            "\n" + "=" * 128
        )

        print(
            "{} exact={} C2={} "
            "ExactQuantizer={} C2Quantizer={}".format(
                dataset.upper(),
                exact_dim,
                c2_dim,
                exact_quantizer,
                c2_quantizer,
            )
        )

        print(
            "=" * 128
        )

        per_seed = []

        method_rows = {
            method: []
            for method in METHODS
        }

        retention_rows = {
            "c2sif_fp32_vs_exact_fp32": [],
            "exact_sq8_vs_exact_fp32": [],
            "c2sif_sq8_vs_c2sif_fp32": [],
            "c2sif_sq8_vs_exact_fp32": [],
        }

        for seed in SEEDS:

            print(
                "\nSEED {}".format(
                    seed
                ),
                flush=True,
            )

            paths = embedding_paths(
                root,
                dataset,
                seed,
            )

            u0, i0 = load_embeddings(
                str(paths["a0"])
            )

            u3, i3 = load_embeddings(
                str(paths["a3"])
            )

            u4, i4 = load_embeddings(
                str(paths["a4"])
            )

            arrays = [
                np.ascontiguousarray(
                    x,
                    dtype=np.float32,
                )
                for x in (
                    u0, i0,
                    u3, i3,
                    u4, i4,
                )
            ]

            (
                u0, i0,
                u3, i3,
                u4, i4,
            ) = arrays

            if not (
                u0.shape
                == u3.shape
                == u4.shape
            ):
                raise RuntimeError(
                    "User shapes differ"
                )

            if not (
                i0.shape
                == i3.shape
                == i4.shape
            ):
                raise RuntimeError(
                    "Item shapes differ"
                )

            if (
                u0.shape[0] != num_users
                or i0.shape[0] != num_items
            ):
                raise RuntimeError(
                    "Embedding/data count mismatch"
                )

            (
                exact_users,
                exact_items,
            ) = construct_exact_single(
                u0, i0,
                u3, i3,
                u4, i4,
                weights,
            )

            if (
                exact_users.shape[1]
                != exact_dim
            ):
                raise RuntimeError(
                    "Exact dimension mismatch"
                )

            (
                c2_users,
                c2_items,
            ) = build_c2sif(
                exact_users,
                exact_items,
                c2_dim,
                device,
            )

            exact_sq8 = (
                train_scalar_quantizer_and_decode(
                    exact_items,
                    quantizer=exact_quantizer,
                )
            )

            c2_sq8 = (
                train_scalar_quantizer_and_decode(
                    c2_items,
                    quantizer=c2_quantizer,
                )
            )

            representations = {
                "exact_fp32": (
                    exact_users,
                    exact_items,
                ),

                "exact_sq8": (
                    exact_users,
                    np.ascontiguousarray(
                        exact_sq8[
                            "reconstructed_items"
                        ],
                        dtype=np.float32,
                    ),
                ),

                "c2sif_fp32": (
                    c2_users,
                    c2_items,
                ),

                "c2sif_sq8": (
                    c2_users,
                    np.ascontiguousarray(
                        c2_sq8[
                            "reconstructed_items"
                        ],
                        dtype=np.float32,
                    ),
                ),
            }

            metrics = {}

            for method in METHODS:

                users_np, items_np = (
                    representations[
                        method
                    ]
                )

                metrics[
                    method
                ] = evaluate_np(
                    users_np,
                    items_np,
                    test_targets,
                    test_masks,
                    device,
                    args.eval_batch_size,
                )

                method_rows[
                    method
                ].append(
                    metrics[
                        method
                    ]
                )

                m = metrics[
                    method
                ]

                print(
                    "  {:12s} "
                    "Balanced={:.10f} "
                    "R10={:.8f} "
                    "R20={:.8f} "
                    "N10={:.8f} "
                    "N20={:.8f}".format(
                        method,
                        m["balanced_score"],
                        m["recall@10"],
                        m["recall@20"],
                        m["ndcg@10"],
                        m["ndcg@20"],
                    ),
                    flush=True,
                )

            exact_b = float(
                metrics[
                    "exact_fp32"
                ][
                    "balanced_score"
                ]
            )

            exact_sq8_b = float(
                metrics[
                    "exact_sq8"
                ][
                    "balanced_score"
                ]
            )

            c2_b = float(
                metrics[
                    "c2sif_fp32"
                ][
                    "balanced_score"
                ]
            )

            c2_sq8_b = float(
                metrics[
                    "c2sif_sq8"
                ][
                    "balanced_score"
                ]
            )

            retention = {
                "c2sif_fp32_vs_exact_fp32":
                    float(
                        c2_b / exact_b
                    ),

                "exact_sq8_vs_exact_fp32":
                    float(
                        exact_sq8_b
                        / exact_b
                    ),

                "c2sif_sq8_vs_c2sif_fp32":
                    float(
                        c2_sq8_b
                        / c2_b
                    ),

                "c2sif_sq8_vs_exact_fp32":
                    float(
                        c2_sq8_b
                        / exact_b
                    ),
            }

            for key, value in (
                retention.items()
            ):
                retention_rows[
                    key
                ].append(
                    value
                )

            print(
                "  retention: "
                "C2FP32/Exact={:.6f} "
                "ExactSQ8/Exact={:.6f} "
                "C2SQ8/C2FP32={:.6f} "
                "C2SQ8/Exact={:.6f}".format(
                    retention[
                        "c2sif_fp32_vs_exact_fp32"
                    ],
                    retention[
                        "exact_sq8_vs_exact_fp32"
                    ],
                    retention[
                        "c2sif_sq8_vs_c2sif_fp32"
                    ],
                    retention[
                        "c2sif_sq8_vs_exact_fp32"
                    ],
                ),
                flush=True,
            )

            seed_result = {
                "seed":
                    int(seed),

                "paths": {
                    key: str(value)
                    for key, value
                    in paths.items()
                },

                "metrics":
                    metrics,

                "retention":
                    retention,

                "storage": {
                    "exact_sq8":
                        exact_sq8[
                            "metadata"
                        ],

                    "c2sif_sq8":
                        c2_sq8[
                            "metadata"
                        ],

                    "exact_fp32_item_bytes":
                        int(
                            exact_items.size
                            * exact_items.itemsize
                        ),

                    "c2sif_fp32_item_bytes":
                        int(
                            c2_items.size
                            * c2_items.itemsize
                        ),
                },
            }

            per_seed.append(
                seed_result
            )

            for method in METHODS:

                row = {
                    "dataset":
                        dataset,

                    "seed":
                        int(seed),

                    "method":
                        method,
                }

                for key in (
                    "recall@10",
                    "recall@20",
                    "ndcg@10",
                    "ndcg@20",
                    "balanced_score",
                ):
                    row[key] = float(
                        metrics[
                            method
                        ][key]
                    )

                csv_rows.append(
                    row
                )

            del (
                u0, i0,
                u3, i3,
                u4, i4,
                exact_users,
                exact_items,
                c2_users,
                c2_items,
                exact_sq8,
                c2_sq8,
                representations,
            )

            gc.collect()

            if device.type == "cuda":
                torch.cuda.empty_cache()

        aggregate_metrics = {}

        for method in METHODS:

            aggregate_metrics[
                method
            ] = {}

            for metric in (
                "recall@10",
                "recall@20",
                "ndcg@10",
                "ndcg@20",
                "balanced_score",
            ):

                values = [
                    float(
                        row[metric]
                    )
                    for row
                    in method_rows[
                        method
                    ]
                ]

                aggregate_metrics[
                    method
                ][metric] = (
                    summarize(
                        values
                    )
                )

        retention_summary = {
            key: summarize(values)
            for key, values
            in retention_rows.items()
        }

        # Also report ratio-of-means because the
        # dimension-selection experiments use that convention.
        exact_mean = (
            aggregate_metrics[
                "exact_fp32"
            ][
                "balanced_score"
            ][
                "mean"
            ]
        )

        c2_mean = (
            aggregate_metrics[
                "c2sif_fp32"
            ][
                "balanced_score"
            ][
                "mean"
            ]
        )

        exact_sq8_mean = (
            aggregate_metrics[
                "exact_sq8"
            ][
                "balanced_score"
            ][
                "mean"
            ]
        )

        c2_sq8_mean = (
            aggregate_metrics[
                "c2sif_sq8"
            ][
                "balanced_score"
            ][
                "mean"
            ]
        )

        ratio_of_means = {
            "c2sif_fp32_vs_exact_fp32":
                float(
                    c2_mean
                    / exact_mean
                ),

            "exact_sq8_vs_exact_fp32":
                float(
                    exact_sq8_mean
                    / exact_mean
                ),

            "c2sif_sq8_vs_c2sif_fp32":
                float(
                    c2_sq8_mean
                    / c2_mean
                ),

            "c2sif_sq8_vs_exact_fp32":
                float(
                    c2_sq8_mean
                    / exact_mean
                ),
        }

        results[
            dataset
        ] = {
            "dimensions": {
                "exact_dimension":
                    exact_dim,

                "c2sif_dimension":
                    c2_dim,
            },

            "fusion_weights":
                weights,

            "frozen_quantizers": {
                "exact":
                    exact_quantizer,

                "c2sif":
                    c2_quantizer,
            },

            "per_seed":
                per_seed,

            "aggregate_metrics":
                aggregate_metrics,

            "retention_mean_of_seed_ratios":
                retention_summary,

            "retention_ratio_of_means":
                ratio_of_means,
        }

        print(
            "\n{} FINAL SUMMARY".format(
                dataset.upper()
            )
        )

        print(
            "Exact FP32 = {:.10f}".format(
                exact_mean
            )
        )

        print(
            "Exact SQ8  = {:.10f} "
            "ret={:.6f}".format(
                exact_sq8_mean,
                ratio_of_means[
                    "exact_sq8_vs_exact_fp32"
                ],
            )
        )

        print(
            "C2 FP32    = {:.10f} "
            "ret={:.6f}".format(
                c2_mean,
                ratio_of_means[
                    "c2sif_fp32_vs_exact_fp32"
                ],
            )
        )

        print(
            "C2 SQ8     = {:.10f} "
            "vsC2={:.6f} "
            "vsExact={:.6f}".format(
                c2_sq8_mean,
                ratio_of_means[
                    "c2sif_sq8_vs_c2sif_fp32"
                ],
                ratio_of_means[
                    "c2sif_sq8_vs_exact_fp32"
                ],
            )
        )

    report = {
        "artifact_type":
            "m3_c2sif_scalar_quantization_final_test",

        "status":
            "FINAL_TEST_EXECUTED",

        "protocol_version":
            "m3-c2sif-sq8-final-test-v1",

        "teacher_count":
            3,

        "seeds":
            list(SEEDS),

        "methods":
            list(METHODS),

        "protocol": {
            "split":
                "test",

            "test_targets_used":
                True,

            "post_test_selection":
                False,

            "quantizer_selection":
                "frozen_validation_only",

            "eval_batch_size":
                int(
                    args.eval_batch_size
                ),

            "evaluation_device":
                str(device),
        },

        "frozen_manifest": {
            "path":
                str(
                    freeze_path
                ),

            "sha256":
                hashlib.sha256(
                    freeze_raw
                ).hexdigest(),
        },

        "results":
            results,
    }

    output_path = (
        root / args.output
    ).resolve()

    if output_path.exists():
        raise FileExistsError(
            "{} already exists; final test "
            "must not be silently rerun.".format(
                output_path
            )
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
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
            "{} already exists".format(
                csv_path
            )
        )

    fields = [
        "dataset",
        "seed",
        "method",
        "recall@10",
        "recall@20",
        "ndcg@10",
        "ndcg@20",
        "balanced_score",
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
        writer.writerows(
            csv_rows
        )

    print(
        "\n" + "=" * 128
    )

    print(
        "M=3 SQ8 FINAL TEST COMPLETE"
    )

    print(
        "=" * 128
    )

    print(
        "SAVED:",
        output_path,
    )

    print(
        "SHA256:",
        sha256_file(
            output_path
        ),
    )

    print(
        "CSV:",
        csv_path,
    )


if __name__ == "__main__":
    main()
