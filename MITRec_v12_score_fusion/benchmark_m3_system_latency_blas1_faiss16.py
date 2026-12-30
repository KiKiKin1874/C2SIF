#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import platform
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import faiss
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from benchmark_m3_dual_mips_depth_preflight import (
    build_flat_ip,
    load_triple,
    fuse_candidates,
    overlap_at_k,
    exact_match_rate,
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize_samples(
    values_seconds: Sequence[float],
    batch_size: int,
) -> Dict[str, Any]:

    values = [
        float(v)
        for v in values_seconds
    ]

    mean_s = statistics.mean(values)

    return {
        "count": len(values),
        "mean_ms": float(mean_s * 1000.0),
        "median_ms": float(
            statistics.median(values) * 1000.0
        ),
        "p95_ms": float(
            np.percentile(values, 95) * 1000.0
        ),
        "std_ms": float(
            statistics.pstdev(values) * 1000.0
        ),
        "queries_per_second": float(
            batch_size / mean_s
        ),
    }


def timed_operation(
    operation,
    warmup: int,
    repeats: int,
):
    result = None

    for _ in range(warmup):
        result = operation()

    samples = []

    for _ in range(repeats):
        start = time.perf_counter()
        result = operation()
        samples.append(
            time.perf_counter() - start
        )

    return samples, result


def fixed_query_ids(
    num_users: int,
    max_batch: int,
    seed: int,
):
    rng = np.random.default_rng(seed)

    return rng.choice(
        num_users,
        size=min(max_batch, num_users),
        replace=False,
    ).astype(np.int64)


def exact_embeddings(
    u0, i0,
    u3, i3,
    u4, i4,
    weights,
):
    user_parts = []
    item_parts = []

    for name, u, i in (
        ("a0", u0, i0),
        ("a3", u3, i3),
        ("a4", u4, i4),
    ):
        s = np.float32(
            math.sqrt(
                float(weights[name])
            )
        )

        user_parts.append(s * u)
        item_parts.append(s * i)

    users = np.ascontiguousarray(
        np.concatenate(
            user_parts,
            axis=1,
        ),
        dtype=np.float32,
    )

    items = np.ascontiguousarray(
        np.concatenate(
            item_parts,
            axis=1,
        ),
        dtype=np.float32,
    )

    return users, items


def exact_query_from_teachers(
    u0,
    u3,
    u4,
    weights,
):
    return np.ascontiguousarray(
        np.concatenate(
            (
                np.float32(
                    math.sqrt(
                        float(weights["a0"])
                    )
                ) * u0,
                np.float32(
                    math.sqrt(
                        float(weights["a3"])
                    )
                ) * u3,
                np.float32(
                    math.sqrt(
                        float(weights["a4"])
                    )
                ) * u4,
            ),
            axis=1,
        ),
        dtype=np.float32,
    )


@torch.no_grad()
def build_c2sif_with_transform(
    exact_users_np,
    exact_items_np,
    target_dim,
    device,
):
    users = torch.from_numpy(
        exact_users_np
    ).to(device)

    items = torch.from_numpy(
        exact_items_np
    ).to(device)

    q_u, r_u = torch.linalg.qr(
        users,
        mode="reduced",
    )

    q_i, r_i = torch.linalg.qr(
        items,
        mode="reduced",
    )

    core = r_u @ r_i.T

    left, singular, right_h = (
        torch.linalg.svd(
            core,
            full_matrices=False,
        )
    )

    right = right_h.T

    # Same deterministic sign convention as Pareto implementation.
    left = left.clone()
    right = right.clone()

    for column in range(
        int(left.shape[1])
    ):
        pivot = int(
            torch.argmax(
                torch.abs(
                    left[:, column]
                )
            ).item()
        )

        if float(
            left[pivot, column]
        ) < 0.0:
            left[:, column].mul_(-1.0)
            right[:, column].mul_(-1.0)

    root = torch.sqrt(
        torch.clamp(
            singular[:target_dim],
            min=1e-12,
        )
    )

    user_core = (
        left[:, :target_dim]
        * root
    )

    item_core = (
        right[:, :target_dim]
        * root
    )

    c2_users = (
        q_u @ user_core
    ).contiguous()

    c2_items = (
        q_i @ item_core
    ).contiguous()

    transform = (
        torch.linalg.solve_triangular(
            r_u,
            user_core,
            upper=True,
        )
    ).contiguous()

    reproduced = users @ transform

    rel_error = float(
        (
            torch.linalg.norm(
                reproduced - c2_users
            )
            /
            torch.clamp(
                torch.linalg.norm(c2_users),
                min=1e-12,
            )
        ).cpu()
    )

    result = (
        np.ascontiguousarray(
            c2_users.cpu().numpy(),
            dtype=np.float32,
        ),
        np.ascontiguousarray(
            c2_items.cpu().numpy(),
            dtype=np.float32,
        ),
        np.ascontiguousarray(
            transform.cpu().numpy(),
            dtype=np.float32,
        ),
        {
            "relative_user_reproduction_error":
                rel_error,
            "transform_bytes":
                int(
                    transform.numel()
                    * transform.element_size()
                ),
        },
    )

    del (
        users,
        items,
        q_u,
        r_u,
        q_i,
        r_i,
        core,
        left,
        singular,
        right_h,
        right,
        user_core,
        item_core,
        c2_users,
        c2_items,
        transform,
        reproduced,
    )

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result


def serialize_bytes(index):
    return int(
        faiss.serialize_index(index).nbytes
    )


def benchmark_seed(
    root: Path,
    dataset: str,
    seed: int,
    config: Mapping[str, Any],
    protocol: Mapping[str, Any],
    factor_device: torch.device,
):

    (
        u0, i0,
        u3, i3,
        u4, i4,
        paths,
    ) = load_triple(
        root,
        dataset,
        seed,
    )

    weights = {
        k: float(v)
        for k, v
        in config[
            "fusion_weights"
        ].items()
    }

    candidate_depth = int(
        config[
            "candidate_depth"
        ]
    )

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

    exact_users, exact_items = (
        exact_embeddings(
            u0, i0,
            u3, i3,
            u4, i4,
            weights,
        )
    )

    if int(
        exact_users.shape[1]
    ) != exact_dim:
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

    idx0 = build_flat_ip(i0)
    idx3 = build_flat_ip(i3)
    idx4 = build_flat_ip(i4)

    exact_idx = build_flat_ip(
        exact_items
    )

    c2_idx = build_flat_ip(
        c2_items
    )

    index_bytes = {
        "three_index_total_bytes":
            serialize_bytes(idx0)
            + serialize_bytes(idx3)
            + serialize_bytes(idx4),

        "exact_single_bytes":
            serialize_bytes(
                exact_idx
            ),

        "c2sif_bytes":
            serialize_bytes(
                c2_idx
            ),
    }

    batch_sizes = [
        int(v)
        for v in protocol[
            "batch_sizes"
        ]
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
        int(u0.shape[0]),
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

        # Candidate IDs precomputed only for fusion-only scope.
        _, fixed0 = idx0.search(
            q0,
            candidate_depth,
        )

        _, fixed3 = idx3.search(
            q3,
            candidate_depth,
        )

        _, fixed4 = idx4.search(
            q4,
            candidate_depth,
        )

        def exact_search_only():
            return exact_idx.search(
                exact_q,
                topk,
            )

        def exact_concat_search():
            q = exact_query_from_teachers(
                q0,
                q3,
                q4,
                weights,
            )

            return exact_idx.search(
                q,
                topk,
            )

        def c2_search_only():
            return c2_idx.search(
                c2_q,
                topk,
            )

        def c2_projection_search():
            projected = np.ascontiguousarray(
                exact_q @ transform,
                dtype=np.float32,
            )

            return c2_idx.search(
                projected,
                topk,
            )

        def c2_concat_projection_search():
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

            return c2_idx.search(
                projected,
                topk,
            )

        def three_search_only():
            return (
                idx0.search(
                    q0,
                    candidate_depth,
                ),
                idx3.search(
                    q3,
                    candidate_depth,
                ),
                idx4.search(
                    q4,
                    candidate_depth,
                ),
            )

        def three_fusion_only():
            pred, _ = fuse_candidates(
                q0,
                q3,
                q4,
                i0,
                i3,
                i4,
                fixed0,
                fixed3,
                fixed4,
                weights,
                topk,
            )

            return pred

        def three_end_to_end():
            _, ids0 = idx0.search(
                q0,
                candidate_depth,
            )

            _, ids3 = idx3.search(
                q3,
                candidate_depth,
            )

            _, ids4 = idx4.search(
                q4,
                candidate_depth,
            )

            pred, _ = fuse_candidates(
                q0,
                q3,
                q4,
                i0,
                i3,
                i4,
                ids0,
                ids3,
                ids4,
                weights,
                topk,
            )

            return pred

        operations = {
            "exact_single_search_only":
                exact_search_only,

            "exact_single_concat_search":
                exact_concat_search,

            "c2sif_search_only":
                c2_search_only,

            "c2sif_projection_search":
                c2_projection_search,

            "c2sif_concat_projection_search":
                c2_concat_projection_search,

            "three_index_search_only":
                three_search_only,

            "three_index_fusion_only":
                three_fusion_only,

            "three_index_end_to_end":
                three_end_to_end,
        }

        timings = {}
        outputs = {}

        for name, operation in (
            operations.items()
        ):

            values, result = (
                timed_operation(
                    operation,
                    warmup,
                    repeats,
                )
            )

            timings[name] = (
                summarize_samples(
                    values,
                    batch_size,
                )
            )

            outputs[name] = result

        reference = (
            exact_search_only()[1]
        )

        exact_concat_indices = (
            outputs[
                "exact_single_concat_search"
            ][1]
        )

        c2_precomputed_indices = (
            outputs[
                "c2sif_search_only"
            ][1]
        )

        c2_online_indices = (
            outputs[
                "c2sif_projection_search"
            ][1]
        )

        c2_full_online_indices = (
            outputs[
                "c2sif_concat_projection_search"
            ][1]
        )

        three_indices = outputs[
            "three_index_end_to_end"
        ]

        behavior = {
            "exact_concat_vs_precomputed_top20_overlap":
                overlap_at_k(
                    reference,
                    exact_concat_indices,
                    topk,
                ),

            "three_index_top20_overlap_vs_exact":
                overlap_at_k(
                    reference,
                    three_indices,
                    topk,
                ),

            "three_index_exact_ranking_match_rate":
                exact_match_rate(
                    reference,
                    three_indices,
                ),

            "c2sif_precomputed_top20_overlap_vs_exact":
                overlap_at_k(
                    reference,
                    c2_precomputed_indices,
                    topk,
                ),

            "c2sif_projection_vs_precomputed_top20_overlap":
                overlap_at_k(
                    c2_precomputed_indices,
                    c2_online_indices,
                    topk,
                ),

            "c2sif_full_online_vs_precomputed_top20_overlap":
                overlap_at_k(
                    c2_precomputed_indices,
                    c2_full_online_indices,
                    topk,
                ),
        }

        def ms(name):
            return float(
                timings[
                    name
                ][
                    "mean_ms"
                ]
            )

        speedups = {
            # >1 means Exact-Single is faster.
            "exact_single_vs_three_index":
                float(
                    ms(
                        "three_index_end_to_end"
                    )
                    /
                    ms(
                        "exact_single_concat_search"
                    )
                ),

            # >1 means C2SIF is faster.
            "c2sif_precomputed_vs_exact":
                float(
                    ms(
                        "exact_single_search_only"
                    )
                    /
                    ms(
                        "c2sif_search_only"
                    )
                ),

            "c2sif_online_vs_exact":
                float(
                    ms(
                        "exact_single_concat_search"
                    )
                    /
                    ms(
                        "c2sif_concat_projection_search"
                    )
                ),

            "c2sif_precomputed_vs_three_index":
                float(
                    ms(
                        "three_index_end_to_end"
                    )
                    /
                    ms(
                        "c2sif_search_only"
                    )
                ),

            "c2sif_online_vs_three_index":
                float(
                    ms(
                        "three_index_end_to_end"
                    )
                    /
                    ms(
                        "c2sif_concat_projection_search"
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
            "{} seed={} batch={} L={} "
            "three={:.4f}ms "
            "exact={:.4f}ms "
            "c2pre={:.4f}ms "
            "c2online={:.4f}ms "
            "C2/Exact={:.3f}x "
            "C2/3idx={:.3f}x "
            "3idxOverlap={:.6f}".format(
                dataset,
                seed,
                batch_size,
                candidate_depth,
                ms(
                    "three_index_end_to_end"
                ),
                ms(
                    "exact_single_concat_search"
                ),
                ms(
                    "c2sif_search_only"
                ),
                ms(
                    "c2sif_concat_projection_search"
                ),
                speedups[
                    "c2sif_online_vs_exact"
                ],
                speedups[
                    "c2sif_online_vs_three_index"
                ],
                behavior[
                    "three_index_top20_overlap_vs_exact"
                ],
            ),
            flush=True,
        )

    result = {
        "seed":
            int(seed),

        "paths": {
            k: str(v)
            for k, v
            in paths.items()
        },

        "dimensions": {
            "teacher_dimension":
                int(
                    u0.shape[1]
                ),
            "exact_dimension":
                exact_dim,
            "c2sif_dimension":
                c2_dim,
        },

        "candidate_depth":
            candidate_depth,

        "transform_audit":
            transform_audit,

        "index_bytes":
            index_bytes,

        "batches":
            batches,
    }

    del (
        idx0,
        idx3,
        idx4,
        exact_idx,
        c2_idx,
        u0, i0,
        u3, i3,
        u4, i4,
        exact_users,
        exact_items,
        c2_users,
        c2_items,
        transform,
    )

    gc.collect()

    return result


def aggregate_dataset(
    per_seed,
    batch_sizes,
):
    aggregate = {}

    scopes = [
        "three_index_end_to_end",
        "exact_single_concat_search",
        "c2sif_search_only",
        "c2sif_concat_projection_search",
    ]

    for batch in batch_sizes:
        key = str(batch)

        aggregate[
            key
        ] = {
            "latency":
                {},
            "speedups":
                {},
        }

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

            aggregate[
                key
            ][
                "latency"
            ][scope] = {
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

        def avg_ms(scope):
            return aggregate[
                key
            ][
                "latency"
            ][scope][
                "mean_ms_across_seeds"
            ]

        three = avg_ms(
            "three_index_end_to_end"
        )

        exact = avg_ms(
            "exact_single_concat_search"
        )

        c2_pre = avg_ms(
            "c2sif_search_only"
        )

        c2_online = avg_ms(
            "c2sif_concat_projection_search"
        )

        aggregate[
            key
        ][
            "speedups"
        ] = {
            "exact_single_vs_three_index":
                float(
                    three / exact
                ),

            "c2sif_precomputed_vs_exact":
                float(
                    exact / c2_pre
                ),

            "c2sif_online_vs_exact":
                float(
                    exact / c2_online
                ),

            "c2sif_precomputed_vs_three_index":
                float(
                    three / c2_pre
                ),

            "c2sif_online_vs_three_index":
                float(
                    three / c2_online
                ),
        }

    return aggregate


def run_selftest():
    rng = np.random.default_rng(7)

    users = rng.normal(
        size=(40, 12)
    ).astype(np.float32)

    items = rng.normal(
        size=(35, 12)
    ).astype(np.float32)

    (
        c2_users,
        c2_items,
        transform,
        audit,
    ) = build_c2sif_with_transform(
        users,
        items,
        7,
        torch.device("cpu"),
    )

    reproduced = (
        users @ transform
    )

    rel = (
        np.linalg.norm(
            reproduced
            - c2_users
        )
        /
        max(
            np.linalg.norm(
                c2_users
            ),
            1e-12,
        )
    )

    if rel > 1e-4:
        raise RuntimeError(
            "Query transform selftest failed"
        )

    if (
        audit[
            "relative_user_reproduction_error"
        ]
        > 1e-4
    ):
        raise RuntimeError(
            "Transform audit failed"
        )

    print(
        "M3_SYSTEM_LATENCY_SELFTEST = PASS"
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
        default=(
            "/root/"
            "MITRec_v12_score_fusion"
        ),
    )

    parser.add_argument(
        "--freeze",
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
            "formal_m3_c2sif_latency_results/"
            "m3_fp32_system_latency_blas1_faiss16.json"
        ),
    )

    parser.add_argument(
        "--csv_output",
        default=(
            "formal_m3_c2sif_latency_results/"
            "m3_fp32_system_latency_blas1_faiss16_summary.csv"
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

    freeze = json.loads(
        freeze_path.read_text(
            encoding="utf-8"
        )
    )

    # Ensure the frozen source artifacts did not change.
    preflight_path = Path(
        freeze[
            "sources"
        ][
            "depth_preflight"
        ]
    )

    dimension_path = Path(
        freeze[
            "sources"
        ][
            "dimension_freeze"
        ]
    )

    if (
        sha256_file(
            preflight_path
        )
        != freeze[
            "sources"
        ][
            "depth_preflight_sha256"
        ]
    ):
        raise RuntimeError(
            "Depth preflight changed "
            "after freeze"
        )

    if (
        sha256_file(
            dimension_path
        )
        != freeze[
            "sources"
        ][
            "dimension_freeze_sha256"
        ]
    ):
        raise RuntimeError(
            "Dimension freeze changed "
            "after latency freeze"
        )

    protocol = freeze[
        "protocol"
    ]

    threads = int(
        protocol[
            "threads"
        ]
    )

    faiss.omp_set_num_threads(
        threads
    )

    torch.set_num_threads(
        threads
    )

    if (
        args.factorization_device
        == "cuda"
        and torch.cuda.is_available()
    ):
        factor_device = (
            torch.device("cuda")
        )
    else:
        factor_device = (
            torch.device("cpu")
        )

    print(
        "=" * 130
    )

    print(
        "M=3 C2SIF FP32 SYSTEM LATENCY"
    )

    print(
        "=" * 130
    )

    print(
        "batch_sizes =",
        protocol[
            "batch_sizes"
        ],
    )

    print(
        "threads =",
        threads,
    )

    print(
        "warmup =",
        protocol[
            "warmup"
        ],
    )

    print(
        "repeats =",
        protocol[
            "repeats"
        ],
    )

    print(
        "factorization_device =",
        factor_device,
    )

    results = {}

    with threadpool_limits(
        limits=1,
        user_api="blas",
    ):

        for dataset in (
            "sports",
            "baby",
            "clothing",
        ):

            config = freeze[
                "datasets"
            ][dataset]

            print(
                "\n" + "=" * 130
            )

            print(
                "{}: L={} exact={} C2={}".format(
                    dataset.upper(),
                    config[
                        "candidate_depth"
                    ],
                    config[
                        "exact_dimension"
                    ],
                    config[
                        "c2sif_dimension"
                    ],
                )
            )

            print(
                "=" * 130
            )

            per_seed = []

            for seed in (
                42,
                999,
                2024,
            ):

                row = benchmark_seed(
                    root,
                    dataset,
                    seed,
                    config,
                    protocol,
                    factor_device,
                )

                per_seed.append(
                    row
                )

            aggregate = (
                aggregate_dataset(
                    per_seed,
                    protocol[
                        "batch_sizes"
                    ],
                )
            )

            results[
                dataset
            ] = {
                "config":
                    config,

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

                s = row[
                    "speedups"
                ]

                print(
                    "batch={} "
                    "Exact/3idx={:.3f}x "
                    "C2pre/Exact={:.3f}x "
                    "C2online/Exact={:.3f}x "
                    "C2pre/3idx={:.3f}x "
                    "C2online/3idx={:.3f}x".format(
                        batch,
                        s[
                            "exact_single_vs_three_index"
                        ],
                        s[
                            "c2sif_precomputed_vs_exact"
                        ],
                        s[
                            "c2sif_online_vs_exact"
                        ],
                        s[
                            "c2sif_precomputed_vs_three_index"
                        ],
                        s[
                            "c2sif_online_vs_three_index"
                        ],
                    )
                )

    report = {
        "artifact_type":
            "m3_c2sif_fp32_system_latency_blas1_faiss16",

        "status":
            "BENCHMARK_EXECUTED",

        "teacher_count":
            3,

        "freeze_manifest":
            str(
                freeze_path
            ),

        "freeze_manifest_sha256":
            sha256_file(
                freeze_path
            ),

        "protocol":
            protocol,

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

            "blas_threads":
                1,

            "faiss_threads":
                threads,

            "thread_policy":
                "BLAS1_Faiss16",
        },

        "results":
            results,
    }

    output_path = (
        root / args.output
    ).resolve()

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

    csv_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fields = [
        "dataset",
        "batch_size",
        "three_index_ms",
        "exact_single_ms",
        "c2sif_precomputed_ms",
        "c2sif_online_ms",
        "exact_single_vs_three_index",
        "c2sif_precomputed_vs_exact",
        "c2sif_online_vs_exact",
        "c2sif_precomputed_vs_three_index",
        "c2sif_online_vs_three_index",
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

        for dataset, block in (
            results.items()
        ):

            for batch, row in (
                block[
                    "aggregate"
                ].items()
            ):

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
                        int(batch),

                    "three_index_ms":
                        lat[
                            "three_index_end_to_end"
                        ][
                            "mean_ms_across_seeds"
                        ],

                    "exact_single_ms":
                        lat[
                            "exact_single_concat_search"
                        ][
                            "mean_ms_across_seeds"
                        ],

                    "c2sif_precomputed_ms":
                        lat[
                            "c2sif_search_only"
                        ][
                            "mean_ms_across_seeds"
                        ],

                    "c2sif_online_ms":
                        lat[
                            "c2sif_concat_projection_search"
                        ][
                            "mean_ms_across_seeds"
                        ],

                    **sp,
                })

    print(
        "\nSAVED:"
    )

    print(
        output_path
    )

    print(
        csv_path
    )


if __name__ == "__main__":
    main()
