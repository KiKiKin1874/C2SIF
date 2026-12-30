#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Query-transform-aware latency benchmark for C²SIF.

This benchmark separates four deployment scopes:
1. pre-materialized C²SIF query + Faiss search;
2. online Exact-D -> C²SIF-k linear projection only;
3. online projection + Faiss search;
4. teacher-query concatenation + projection + Faiss search.

Exact Single is measured both with a pre-materialized Exact query and with
teacher-query concatenation. A dense FP32 reference additionally compares
Fixed Dual, Exact Single, pre-materialized C²SIF, and online-projected C²SIF
under the same NumPy score+Top-K implementation.

Faiss scopes are reported for FP32 IndexFlatIP and SQ8
IndexScalarQuantizer. Index build, data loading, model forward passes,
mask construction, host-device transfer, and recommendation evaluation are
excluded. Query projection is included only in scopes whose names explicitly
contain "projection".

No labels or recommendation targets are used.

Python 3.8 compatible.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
from threadpoolctl import threadpool_info, threadpool_limits

from validate_c2sif_pq_baseline import (
    build_exact_embeddings,
    load_embedding_pair,
    load_seed_rows,
    parse_int_list,
    parse_str_list,
    resolve_path,
    sha256_file,
)
from validate_c2sif_scalar_quantization import (
    train_scalar_quantizer_and_decode,
)

EXPECTED_DATASETS = ["sports", "baby", "clothing"]
EXPECTED_SEEDS = [42, 999, 2024]
EXPECTED_CONFIGS: Dict[str, Dict[str, int]] = {
    "sports": {
        "teacher_dimension": 192,
        "exact_dimension": 384,
        "c2sif_dimension": 288,
    },
    "baby": {
        "teacher_dimension": 256,
        "exact_dimension": 512,
        "c2sif_dimension": 320,
    },
    "clothing": {
        "teacher_dimension": 256,
        "exact_dimension": 512,
        "c2sif_dimension": 384,
    },
}
EXPECTED_SCALAR_FINAL_SHA256 = (
    "f80e42cb9db87673af23b0c8f7f6eb47ef4b7c6cf92315856f8b182e9161561c"
)
PROTOCOL_VERSION = "c2sif-query-transform-latency-v1"


def summarize_samples(
    samples_seconds: Sequence[float],
    batch_size: int,
) -> Dict[str, Any]:
    values = [float(value) for value in samples_seconds]
    if not values:
        raise ValueError("samples_seconds must not be empty")
    mean_seconds = float(statistics.mean(values))
    median_seconds = float(statistics.median(values))
    std_seconds = float(statistics.pstdev(values))
    return {
        "count": int(len(values)),
        "mean_seconds": mean_seconds,
        "median_seconds": median_seconds,
        "std_seconds": std_seconds,
        "p95_seconds": float(
            np.percentile(
                np.asarray(values, dtype=np.float64),
                95.0,
            )
        ),
        "min_seconds": float(min(values)),
        "max_seconds": float(max(values)),
        "mean_ms": float(mean_seconds * 1000.0),
        "median_ms": float(median_seconds * 1000.0),
        "std_ms": float(std_seconds * 1000.0),
        "queries_per_second_from_mean": float(
            int(batch_size) / mean_seconds
        ),
        "queries_per_second_from_median": float(
            int(batch_size) / median_seconds
        ),
        "values_seconds": values,
    }


def fixed_query_ids(
    num_users: int,
    max_batch_size: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    if int(num_users) >= int(max_batch_size):
        ids = rng.choice(
            int(num_users),
            size=int(max_batch_size),
            replace=False,
        )
    else:
        ids = rng.integers(
            0,
            int(num_users),
            size=int(max_batch_size),
            dtype=np.int64,
        )
    return np.asarray(ids, dtype=np.int64)


def time_operation(
    operation: Callable[[], Any],
    warmup: int,
    repeats: int,
) -> Tuple[Dict[str, Any], Any]:
    result = None
    for _ in range(int(warmup)):
        result = operation()
    samples: List[float] = []
    for _ in range(int(repeats)):
        start = time.perf_counter()
        result = operation()
        samples.append(float(time.perf_counter() - start))
    if result is None:
        raise RuntimeError("Timed operation returned no result")
    return {"raw_seconds": samples}, result


def merge_timing(
    raw: Mapping[str, Any],
    batch_size: int,
    warmup: int,
    repeats: int,
) -> Dict[str, Any]:
    return {
        "batch_size": int(batch_size),
        "warmup": int(warmup),
        "repeats": int(repeats),
        "summary": summarize_samples(
            raw["raw_seconds"],
            batch_size=int(batch_size),
        ),
    }


@torch.no_grad()
def build_score_optimal_with_query_transform(
    exact_users: torch.Tensor,
    exact_items: torch.Tensor,
    target_dim: int,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Dict[str, float],
]:
    if exact_users.ndim != 2 or exact_items.ndim != 2:
        raise ValueError("Embeddings must be 2D")
    if exact_users.shape[1] != exact_items.shape[1]:
        raise ValueError("User/item dimensions differ")
    target_dim = int(target_dim)
    exact_dim = int(exact_users.shape[1])
    if not 0 < target_dim <= exact_dim:
        raise ValueError("Invalid target_dim")

    q_user, r_user = torch.linalg.qr(
        exact_users,
        mode="reduced",
    )
    q_item, r_item = torch.linalg.qr(
        exact_items,
        mode="reduced",
    )
    core = r_user @ r_item.T
    left, singular, right_h = torch.linalg.svd(
        core,
        full_matrices=False,
    )
    root = torch.sqrt(
        torch.clamp(singular[:target_dim], min=0.0)
    )
    user_core = left[:, :target_dim] * root
    item_core = right_h.T[:, :target_dim] * root
    compressed_users = q_user @ user_core
    compressed_items = q_item @ item_core
    transform = torch.linalg.solve_triangular(
        r_user,
        user_core,
        upper=True,
    )
    reproduced = exact_users @ transform
    denominator = torch.clamp(
        torch.linalg.norm(compressed_users),
        min=1e-12,
    )
    relative_error = float(
        (
            torch.linalg.norm(reproduced - compressed_users)
            / denominator
        )
        .detach()
        .cpu()
    )
    return (
        compressed_users.contiguous(),
        compressed_items.contiguous(),
        transform.contiguous(),
        {
            "relative_user_reproduction_error":
                relative_error,
            "exact_dimension": exact_dim,
            "target_dimension": target_dim,
            "transform_bytes": int(
                transform.numel() * transform.element_size()
            ),
        },
    )


def verify_scalar_final_result(
    path: Path,
    expected_sha256: str,
) -> Dict[str, Any]:
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    expected = str(expected_sha256).strip().lower()
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(
            "Scalar final result SHA256 mismatch: got {}, expected {}".format(
                actual, expected
            )
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("artifact_type") != (
        "c2sif_scalar_quantization_final_test"
    ):
        raise ValueError("Unexpected scalar final artifact")
    if data.get("status") != "FINAL_TEST_EXECUTED":
        raise ValueError("Scalar final test is not executed")
    if data.get("protocol_version") != "c2sif-sq8-final-test-v1":
        raise ValueError("Scalar protocol version mismatch")
    return data


def make_flat_index(items: np.ndarray) -> Any:
    import faiss

    array = np.ascontiguousarray(
        np.asarray(items, dtype=np.float32)
    )
    index = faiss.IndexFlatIP(int(array.shape[1]))
    index.add(array)
    if int(index.ntotal) != int(array.shape[0]):
        raise RuntimeError("IndexFlatIP count mismatch")
    return index


def faiss_search_operation(
    index: Any,
    queries: np.ndarray,
    topk: int,
) -> Callable[[], Tuple[np.ndarray, np.ndarray]]:
    queries = np.ascontiguousarray(
        np.asarray(queries, dtype=np.float32)
    )

    def operation() -> Tuple[np.ndarray, np.ndarray]:
        return index.search(queries, int(topk))

    return operation


def projection_operation(
    exact_queries: np.ndarray,
    transform: np.ndarray,
) -> Callable[[], np.ndarray]:
    exact_queries = np.ascontiguousarray(
        np.asarray(exact_queries, dtype=np.float32)
    )
    transform = np.ascontiguousarray(
        np.asarray(transform, dtype=np.float32)
    )

    def operation() -> np.ndarray:
        return np.ascontiguousarray(
            exact_queries @ transform,
            dtype=np.float32,
        )

    return operation


def projection_search_operation(
    index: Any,
    exact_queries: np.ndarray,
    transform: np.ndarray,
    topk: int,
) -> Callable[[], Tuple[np.ndarray, np.ndarray]]:
    project = projection_operation(
        exact_queries, transform
    )

    def operation() -> Tuple[np.ndarray, np.ndarray]:
        projected = project()
        return index.search(projected, int(topk))

    return operation


def concat_operation(
    user_a0_batch: np.ndarray,
    user_a3_batch: np.ndarray,
) -> Callable[[], np.ndarray]:
    u0 = np.ascontiguousarray(
        np.asarray(user_a0_batch, dtype=np.float32)
    )
    u3 = np.ascontiguousarray(
        np.asarray(user_a3_batch, dtype=np.float32)
    )

    def operation() -> np.ndarray:
        return np.ascontiguousarray(
            np.concatenate(
                (0.5 * u0, 0.5 * u3),
                axis=1,
            ),
            dtype=np.float32,
        )

    return operation


def concat_search_operation(
    index: Any,
    user_a0_batch: np.ndarray,
    user_a3_batch: np.ndarray,
    topk: int,
) -> Callable[[], Tuple[np.ndarray, np.ndarray]]:
    concatenate = concat_operation(
        user_a0_batch, user_a3_batch
    )

    def operation() -> Tuple[np.ndarray, np.ndarray]:
        exact_queries = concatenate()
        return index.search(exact_queries, int(topk))

    return operation


def concat_projection_search_operation(
    index: Any,
    user_a0_batch: np.ndarray,
    user_a3_batch: np.ndarray,
    transform: np.ndarray,
    topk: int,
) -> Callable[[], Tuple[np.ndarray, np.ndarray]]:
    concatenate = concat_operation(
        user_a0_batch, user_a3_batch
    )
    transform = np.ascontiguousarray(
        np.asarray(transform, dtype=np.float32)
    )

    def operation() -> Tuple[np.ndarray, np.ndarray]:
        exact_queries = concatenate()
        projected = np.ascontiguousarray(
            exact_queries @ transform,
            dtype=np.float32,
        )
        return index.search(projected, int(topk))

    return operation


def dense_topk(scores: np.ndarray, topk: int) -> np.ndarray:
    k = min(int(topk), int(scores.shape[1]))
    return np.argpartition(
        -scores,
        kth=k - 1,
        axis=1,
    )[:, :k]


def dense_fixed_dual_operation(
    user_a0_batch: np.ndarray,
    item_a0: np.ndarray,
    user_a3_batch: np.ndarray,
    item_a3: np.ndarray,
    topk: int,
) -> Callable[[], np.ndarray]:
    u0 = np.ascontiguousarray(user_a0_batch, dtype=np.float32)
    i0 = np.ascontiguousarray(item_a0, dtype=np.float32)
    u3 = np.ascontiguousarray(user_a3_batch, dtype=np.float32)
    i3 = np.ascontiguousarray(item_a3, dtype=np.float32)

    def operation() -> np.ndarray:
        scores = 0.5 * (u0 @ i0.T) + 0.5 * (u3 @ i3.T)
        return dense_topk(scores, topk)

    return operation


def dense_single_operation(
    queries: np.ndarray,
    items: np.ndarray,
    topk: int,
) -> Callable[[], np.ndarray]:
    queries = np.ascontiguousarray(queries, dtype=np.float32)
    items = np.ascontiguousarray(items, dtype=np.float32)

    def operation() -> np.ndarray:
        return dense_topk(queries @ items.T, topk)

    return operation


def dense_projection_operation(
    exact_queries: np.ndarray,
    transform: np.ndarray,
    compressed_items: np.ndarray,
    topk: int,
) -> Callable[[], np.ndarray]:
    exact_queries = np.ascontiguousarray(
        exact_queries, dtype=np.float32
    )
    transform = np.ascontiguousarray(
        transform, dtype=np.float32
    )
    items = np.ascontiguousarray(
        compressed_items, dtype=np.float32
    )

    def operation() -> np.ndarray:
        projected = exact_queries @ transform
        return dense_topk(projected @ items.T, topk)

    return operation


def topk_overlap(
    left: np.ndarray,
    right: np.ndarray,
) -> float:
    if left.shape != right.shape:
        raise ValueError("Top-K arrays differ in shape")
    values = []
    for row in range(left.shape[0]):
        values.append(
            len(
                set(left[row].tolist()).intersection(
                    right[row].tolist()
                )
            )
            / float(left.shape[1])
        )
    return float(statistics.mean(values))


def benchmark_scope(
    operation: Callable[[], Any],
    batch_size: int,
    warmup: int,
    repeats: int,
) -> Tuple[Dict[str, Any], Any]:
    raw, result = time_operation(
        operation,
        warmup=warmup,
        repeats=repeats,
    )
    return (
        merge_timing(
            raw,
            batch_size=batch_size,
            warmup=warmup,
            repeats=repeats,
        ),
        result,
    )


def aggregate_latency(
    per_seed: Sequence[Mapping[str, Any]],
    key: str,
) -> Dict[str, Any]:
    batch_sizes = list(per_seed[0][key].keys())
    output: Dict[str, Any] = {}
    scopes = list(
        per_seed[0][key][batch_sizes[0]].keys()
    )
    for batch in batch_sizes:
        output[batch] = {}
        for scope in scopes:
            output[batch][scope] = {
                "seed_median_ms": summarize_samples(
                    [
                        row[key][batch][scope][
                            "summary"
                        ]["median_seconds"]
                        for row in per_seed
                    ],
                    batch_size=int(batch),
                ),
            }
    return output


def run_selftest() -> None:
    torch.manual_seed(7)
    users = torch.randn(40, 12, dtype=torch.float64)
    items = torch.randn(35, 12, dtype=torch.float64)
    compressed_users, _, transform, audit = (
        build_score_optimal_with_query_transform(
            users,
            items,
            target_dim=7,
        )
    )
    torch.testing.assert_close(
        users @ transform,
        compressed_users,
        rtol=1e-9,
        atol=1e-9,
    )
    assert audit["relative_user_reproduction_error"] < 1e-10
    summary = summarize_samples(
        [0.001, 0.002, 0.003],
        batch_size=4,
    )
    assert abs(summary["mean_seconds"] - 0.002) < 1e-12
    print("C2SIF_QUERY_TRANSFORM_LATENCY_SELFTEST = PASS")


def run_benchmark(args: argparse.Namespace) -> None:
    import faiss

    project_root = Path(args.project_root).resolve()
    datasets = parse_str_list(args.datasets)
    seeds = parse_int_list(args.seeds)
    batch_sizes = parse_int_list(args.batch_sizes)
    # Diagnostic copy: permit a non-empty subset of the frozen datasets.
    invalid_datasets = [
        dataset for dataset in datasets
        if dataset not in EXPECTED_DATASETS
    ]
    if not datasets or invalid_datasets:
        raise ValueError(
            "Diagnostic protocol requires a non-empty subset of {}. "
            "Invalid datasets: {}".format(
                EXPECTED_DATASETS,
                invalid_datasets,
            )
        )
    if seeds != EXPECTED_SEEDS:
        raise ValueError(
            "Diagnostic protocol still requires seeds {}".format(
                EXPECTED_SEEDS
            )
        )

    # Diagnostic copy: permit a non-empty subset of frozen batch sizes.
    allowed_batch_sizes = [1, 64, 256, 1024]
    invalid_batch_sizes = [
        batch_size for batch_size in batch_sizes
        if batch_size not in allowed_batch_sizes
    ]
    if not batch_sizes or invalid_batch_sizes:
        raise ValueError(
            "Diagnostic protocol requires a non-empty subset of {}. "
            "Invalid batch sizes: {}".format(
                allowed_batch_sizes,
                invalid_batch_sizes,
            )
        )
    if int(args.topk) != 20:
        raise ValueError("Formal protocol requires topk=20")
    if args.expected_scalar_final_sha256 != (
        EXPECTED_SCALAR_FINAL_SHA256
    ):
        raise ValueError(
            "Expected scalar final SHA256 must match frozen value"
        )

    scalar_path = resolve_path(
        args.scalar_final_result,
        project_root,
        True,
    )
    verify_scalar_final_result(
        scalar_path,
        args.expected_scalar_final_sha256,
    )
    output_path = resolve_path(
        args.output,
        project_root,
        must_exist=False,
    )
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            "Latency result already exists; "
            "do not silently overwrite"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    faiss.omp_set_num_threads(int(args.threads))
    torch.set_num_threads(int(args.threads))
    factor_device = (
        torch.device("cuda")
        if args.factorization_device == "cuda"
        and torch.cuda.is_available()
        else torch.device("cpu")
    )

    print("=" * 148)
    print("C²SIF QUERY-TRANSFORM-AWARE LATENCY BENCHMARK")
    print("=" * 148)
    print("datasets =", datasets)
    print("seeds =", seeds)
    print("batch_sizes =", batch_sizes)
    print("threads =", args.threads)
    print("topk =", args.topk)
    print("factorization_device =", factor_device)
    print("labels_used =", False)
    print("recommendation_targets_used =", False)
    print(
        "Faiss scopes exclude index build, data loading, model forward, "
        "masking, and transfer. Projection is included only in named scopes.",
        flush=True,
    )

    results: Dict[str, Any] = {}

    with threadpool_limits(limits=1, user_api="blas"):
        for dataset in datasets:
            config = EXPECTED_CONFIGS[dataset]
            manifest_path, seed_rows = load_seed_rows(
                project_root, dataset
            )
            per_seed: List[Dict[str, Any]] = []

            for seed_row in seed_rows:
                seed = int(seed_row["seed"])
                print(
                    "\nDATASET={} SEED={}".format(dataset, seed),
                    flush=True,
                )
                a0_path = resolve_path(
                    seed_row["a0_path"], project_root, True
                )
                a3_path = resolve_path(
                    seed_row["a3_path"], project_root, True
                )
                user_a0, item_a0, user_a3, item_a3 = (
                    load_embedding_pair(a0_path, a3_path)
                )
                exact_users, exact_items = build_exact_embeddings(
                    user_a0, item_a0, user_a3, item_a3
                )
                exact_users_t = torch.from_numpy(
                    exact_users
                ).to(factor_device)
                exact_items_t = torch.from_numpy(
                    exact_items
                ).to(factor_device)
                (
                    c2_users_t,
                    c2_items_t,
                    transform_t,
                    transform_audit,
                ) = build_score_optimal_with_query_transform(
                    exact_users_t,
                    exact_items_t,
                    int(config["c2sif_dimension"]),
                )
                c2_users = np.ascontiguousarray(
                    c2_users_t.detach().cpu().numpy(),
                    dtype=np.float32,
                )
                c2_items = np.ascontiguousarray(
                    c2_items_t.detach().cpu().numpy(),
                    dtype=np.float32,
                )
                transform = np.ascontiguousarray(
                    transform_t.detach().cpu().numpy(),
                    dtype=np.float32,
                )
                del (
                    exact_users_t,
                    exact_items_t,
                    c2_users_t,
                    c2_items_t,
                    transform_t,
                )
                if factor_device.type == "cuda":
                    torch.cuda.empty_cache()

                exact_flat = make_flat_index(exact_items)
                c2_flat = make_flat_index(c2_items)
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
                exact_sq8 = exact_sq8_result["index"]
                c2_sq8 = c2_sq8_result["index"]

                query_ids = fixed_query_ids(
                    num_users=int(exact_users.shape[0]),
                    max_batch_size=max(batch_sizes),
                    seed=820000 + seed,
                )
                faiss_rows: Dict[str, Any] = {}
                dense_rows: Dict[str, Any] = {}
                checksum_rows: Dict[str, Any] = {}

                for batch_size in batch_sizes:
                    key = str(batch_size)
                    ids = query_ids[:batch_size]
                    u0_batch = np.ascontiguousarray(
                        user_a0[ids], dtype=np.float32
                    )
                    u3_batch = np.ascontiguousarray(
                        user_a3[ids], dtype=np.float32
                    )
                    exact_batch = np.ascontiguousarray(
                        exact_users[ids], dtype=np.float32
                    )
                    c2_batch = np.ascontiguousarray(
                        c2_users[ids], dtype=np.float32
                    )

                    faiss_operations = {
                        "exact_fp32_search_only":
                            faiss_search_operation(
                                exact_flat, exact_batch, args.topk
                            ),
                        "exact_fp32_concat_search":
                            concat_search_operation(
                                exact_flat,
                                u0_batch,
                                u3_batch,
                                args.topk,
                            ),
                        "c2sif_fp32_search_only":
                            faiss_search_operation(
                                c2_flat, c2_batch, args.topk
                            ),
                        "c2sif_projection_only":
                            projection_operation(
                                exact_batch, transform
                            ),
                        "c2sif_fp32_projection_search":
                            projection_search_operation(
                                c2_flat,
                                exact_batch,
                                transform,
                                args.topk,
                            ),
                        "c2sif_fp32_concat_projection_search":
                            concat_projection_search_operation(
                                c2_flat,
                                u0_batch,
                                u3_batch,
                                transform,
                                args.topk,
                            ),
                        "exact_sq8_search_only":
                            faiss_search_operation(
                                exact_sq8,
                                exact_batch,
                                args.topk,
                            ),
                        "exact_sq8_concat_search":
                            concat_search_operation(
                                exact_sq8,
                                u0_batch,
                                u3_batch,
                                args.topk,
                            ),
                        "c2sif_sq8_search_only":
                            faiss_search_operation(
                                c2_sq8, c2_batch, args.topk
                            ),
                        "c2sif_sq8_projection_search":
                            projection_search_operation(
                                c2_sq8,
                                exact_batch,
                                transform,
                                args.topk,
                            ),
                        "c2sif_sq8_concat_projection_search":
                            concat_projection_search_operation(
                                c2_sq8,
                                u0_batch,
                                u3_batch,
                                transform,
                                args.topk,
                            ),
                    }
                    faiss_rows[key] = {}
                    faiss_outputs: Dict[str, Any] = {}
                    for scope, operation in faiss_operations.items():
                        timing, result = benchmark_scope(
                            operation,
                            batch_size=batch_size,
                            warmup=int(args.faiss_warmup),
                            repeats=int(args.faiss_repeats),
                        )
                        faiss_rows[key][scope] = timing
                        faiss_outputs[scope] = result

                    exact_indices = faiss_outputs[
                        "exact_fp32_search_only"
                    ][1]
                    c2_project_indices = faiss_outputs[
                        "c2sif_fp32_projection_search"
                    ][1]
                    c2_precomputed_indices = faiss_outputs[
                        "c2sif_fp32_search_only"
                    ][1]
                    checksum_rows[key] = {
                        "exact_concat_vs_precomputed_top20_overlap":
                            topk_overlap(
                                exact_indices,
                                faiss_outputs[
                                    "exact_fp32_concat_search"
                                ][1],
                            ),
                        "c2sif_projection_vs_precomputed_top20_overlap":
                            topk_overlap(
                                c2_project_indices,
                                c2_precomputed_indices,
                            ),
                        "c2sif_concat_projection_vs_precomputed_top20_overlap":
                            topk_overlap(
                                faiss_outputs[
                                    "c2sif_fp32_concat_projection_search"
                                ][1],
                                c2_precomputed_indices,
                            ),
                    }

                    dense_operations = {
                        "fixed_dual_dense_score_top20":
                            dense_fixed_dual_operation(
                                u0_batch,
                                item_a0,
                                u3_batch,
                                item_a3,
                                args.topk,
                            ),
                        "exact_single_dense_score_top20":
                            dense_single_operation(
                                exact_batch,
                                exact_items,
                                args.topk,
                            ),
                        "c2sif_precomputed_dense_score_top20":
                            dense_single_operation(
                                c2_batch,
                                c2_items,
                                args.topk,
                            ),
                        "c2sif_projection_dense_score_top20":
                            dense_projection_operation(
                                exact_batch,
                                transform,
                                c2_items,
                                args.topk,
                            ),
                    }
                    dense_rows[key] = {}
                    dense_outputs: Dict[str, np.ndarray] = {}
                    for scope, operation in dense_operations.items():
                        timing, result = benchmark_scope(
                            operation,
                            batch_size=batch_size,
                            warmup=int(args.dense_warmup),
                            repeats=int(args.dense_repeats),
                        )
                        dense_rows[key][scope] = timing
                        dense_outputs[scope] = result
                    checksum_rows[key][
                        "fixed_dual_vs_exact_dense_top20_overlap"
                    ] = topk_overlap(
                        dense_outputs[
                            "fixed_dual_dense_score_top20"
                        ],
                        dense_outputs[
                            "exact_single_dense_score_top20"
                        ],
                    )
                    checksum_rows[key][
                        "c2sif_projection_vs_precomputed_dense_top20_overlap"
                    ] = topk_overlap(
                        dense_outputs[
                            "c2sif_projection_dense_score_top20"
                        ],
                        dense_outputs[
                            "c2sif_precomputed_dense_score_top20"
                        ],
                    )

                    print(
                        "{} seed={} batch={} exact_sq8={:.4f}ms "
                        "c2_sq8_pre={:.4f}ms c2_sq8_proj={:.4f}ms "
                        "projection={:.4f}ms".format(
                            dataset,
                            seed,
                            batch_size,
                            faiss_rows[key][
                                "exact_sq8_search_only"
                            ]["summary"]["median_ms"],
                            faiss_rows[key][
                                "c2sif_sq8_search_only"
                            ]["summary"]["median_ms"],
                            faiss_rows[key][
                                "c2sif_sq8_projection_search"
                            ]["summary"]["median_ms"],
                            faiss_rows[key][
                                "c2sif_projection_only"
                            ]["summary"]["median_ms"],
                        ),
                        flush=True,
                    )

                per_seed.append({
                    "seed": seed,
                    "paths": {
                        "a0_path": str(a0_path),
                        "a3_path": str(a3_path),
                    },
                    "hashes": {
                        "a0_sha256": sha256_file(a0_path),
                        "a3_sha256": sha256_file(a3_path),
                    },
                    "dimensions": {
                        "num_users":
                            int(exact_users.shape[0]),
                        "num_items":
                            int(exact_items.shape[0]),
                        "teacher_dimension":
                            int(user_a0.shape[1]),
                        "exact_dimension":
                            int(exact_users.shape[1]),
                        "c2sif_dimension":
                            int(c2_users.shape[1]),
                    },
                    "query_transform": transform_audit,
                    "index_build": {
                        "exact_sq8":
                            exact_sq8_result["metadata"],
                        "c2sif_sq8":
                            c2_sq8_result["metadata"],
                    },
                    "faiss_latency": faiss_rows,
                    "dense_reference_latency": dense_rows,
                    "correctness": checksum_rows,
                })
                del (
                    user_a0,
                    item_a0,
                    user_a3,
                    item_a3,
                    exact_users,
                    exact_items,
                    c2_users,
                    c2_items,
                    transform,
                    exact_flat,
                    c2_flat,
                    exact_sq8,
                    c2_sq8,
                    exact_sq8_result,
                    c2_sq8_result,
                )
                gc.collect()

            # Aggregate seed medians and derived speedups.
            aggregate: Dict[str, Any] = {
                "faiss_latency": {},
                "dense_reference_latency": {},
                "speedups": {},
                "projection_fraction": {},
            }
            for source_key in (
                "faiss_latency",
                "dense_reference_latency",
            ):
                batch_keys = list(per_seed[0][source_key].keys())
                for batch in batch_keys:
                    aggregate[source_key][batch] = {}
                    scopes = list(
                        per_seed[0][source_key][batch].keys()
                    )
                    for scope in scopes:
                        values = [
                            row[source_key][batch][scope][
                                "summary"
                            ]["median_ms"]
                            for row in per_seed
                        ]
                        aggregate[source_key][batch][scope] = {
                            "seed_median_ms": {
                                "mean": float(statistics.mean(values)),
                                "std": float(statistics.pstdev(values)),
                                "values": [float(v) for v in values],
                            }
                        }

            for batch in [str(value) for value in batch_sizes]:
                faiss_agg = aggregate["faiss_latency"][batch]
                def mean_ms(scope: str) -> float:
                    return float(
                        faiss_agg[scope][
                            "seed_median_ms"
                        ]["mean"]
                    )
                aggregate["speedups"][batch] = {
                    "c2sif_fp32_precomputed_vs_exact_fp32":
                        float(
                            mean_ms("exact_fp32_search_only")
                            / mean_ms(
                                "c2sif_fp32_search_only"
                            )
                        ),
                    "c2sif_fp32_online_projection_vs_exact_fp32":
                        float(
                            mean_ms("exact_fp32_search_only")
                            / mean_ms(
                                "c2sif_fp32_projection_search"
                            )
                        ),
                    "c2sif_sq8_precomputed_vs_exact_sq8":
                        float(
                            mean_ms("exact_sq8_search_only")
                            / mean_ms(
                                "c2sif_sq8_search_only"
                            )
                        ),
                    "c2sif_sq8_online_projection_vs_exact_sq8":
                        float(
                            mean_ms("exact_sq8_search_only")
                            / mean_ms(
                                "c2sif_sq8_projection_search"
                            )
                        ),
                    "c2sif_sq8_concat_projection_vs_exact_sq8_concat":
                        float(
                            mean_ms("exact_sq8_concat_search")
                            / mean_ms(
                                "c2sif_sq8_concat_projection_search"
                            )
                        ),
                }
                aggregate["projection_fraction"][batch] = {
                    "projection_only_over_fp32_projection_search":
                        float(
                            mean_ms("c2sif_projection_only")
                            / mean_ms(
                                "c2sif_fp32_projection_search"
                            )
                        ),
                    "projection_only_over_sq8_projection_search":
                        float(
                            mean_ms("c2sif_projection_only")
                            / mean_ms(
                                "c2sif_sq8_projection_search"
                            )
                        ),
                }

            results[dataset] = {
                "config": config,
                "embedding_manifest": {
                    "path": str(manifest_path),
                    "sha256": sha256_file(manifest_path),
                },
                "per_seed": per_seed,
                "aggregate": aggregate,
            }

    report = {
        "artifact_type":
            "c2sif_query_transform_latency_benchmark",
        "status": "BENCHMARK_EXECUTED",
        "protocol_version": PROTOCOL_VERSION,
        "scalar_final_result": {
            "path": str(scalar_path.resolve()),
            "sha256": args.expected_scalar_final_sha256,
        },
        "datasets": datasets,
        "seeds": seeds,
        "protocol": {
            "threads": int(args.threads),
            "batch_sizes": batch_sizes,
            "topk": int(args.topk),
            "faiss_warmup": int(args.faiss_warmup),
            "faiss_repeats": int(args.faiss_repeats),
            "dense_warmup": int(args.dense_warmup),
            "dense_repeats": int(args.dense_repeats),
            "labels_used": False,
            "recommendation_targets_used": False,
            "faiss_excludes": [
                "index build",
                "data loading",
                "recommendation masks",
                "model forward passes",
                "host-device transfer",
            ],
            "query_projection_scope":
                "included only in operation names containing projection",
            "dense_reference_scope":
                "NumPy FP32 score matrix plus argpartition Top-20; "
                "reported separately from Faiss.",
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "faiss": faiss.__version__,
            "cpu_threads": int(torch.get_num_threads()),
            "threadpool_info": threadpool_info(),
            "cpu_count": os.cpu_count(),
        },
        "results": results,
    }
    output_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 148)
    print("QUERY-TRANSFORM LATENCY SUMMARY")
    print("=" * 148)
    for dataset in datasets:
        agg = results[dataset]["aggregate"]
        for batch in sorted(agg["speedups"], key=lambda x: int(x)):
            speed = agg["speedups"][batch]
            print(
                "{} batch={} SQ8 precomputed={:.4f}x "
                "SQ8 online-projection={:.4f}x "
                "projection_fraction={:.2f}%".format(
                    dataset,
                    batch,
                    speed[
                        "c2sif_sq8_precomputed_vs_exact_sq8"
                    ],
                    speed[
                        "c2sif_sq8_online_projection_vs_exact_sq8"
                    ],
                    100.0
                    * agg["projection_fraction"][batch][
                        "projection_only_over_sq8_projection_search"
                    ],
                )
            )
    print("RESULT =", output_path)
    print("RESULT_SHA256 =", sha256_file(output_path))
    print("C2SIF_QUERY_TRANSFORM_LATENCY_BENCHMARK = PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("selftest", "benchmark"),
        default="selftest",
    )
    parser.add_argument("--project_root", default=".")
    parser.add_argument(
        "--datasets",
        default="sports,baby,clothing",
    )
    parser.add_argument("--seeds", default="42,999,2024")
    parser.add_argument(
        "--batch_sizes",
        default="1,64,256,1024",
    )
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument(
        "--factorization_device",
        choices=("cpu", "cuda"),
        default="cuda",
    )
    parser.add_argument(
        "--faiss_warmup",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--faiss_repeats",
        type=int,
        default=30,
    )
    parser.add_argument(
        "--dense_warmup",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--dense_repeats",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--scalar_final_result",
        default=(
            "formal_c2sif_pq_results/"
            "c2sif_scalar_quantization_final_test.json"
        ),
    )
    parser.add_argument(
        "--expected_scalar_final_sha256",
        default=EXPECTED_SCALAR_FINAL_SHA256,
    )
    parser.add_argument(
        "--output",
        default=(
            "formal_c2sif_latency_results/"
            "query_transform_end_to_end_latency.json"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )
    args = parser.parse_args()

    if args.mode == "selftest":
        run_selftest()
    else:
        run_benchmark(args)


if __name__ == "__main__":
    main()
