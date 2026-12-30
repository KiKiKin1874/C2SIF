#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
C²SIF CPU stability benchmark.

Frozen comparison:
1. Fixed Dual 2x192D:
   two 192D score computations + 0.5/0.5 score addition + Top-K.
2. Exact Single 384D:
   one mathematically equivalent 384D score computation + Top-K.
3. Score-Optimal Single 288D:
   one score-optimal compressed score computation + Top-K.

The benchmark:
- uses Sports seeds 42, 999, and 2024 by default;
- uses no recommendation labels or test targets;
- performs no training or hyperparameter search;
- stores every raw timing sample;
- rotates method execution order across independent timing rounds;
- reports mean, median, P95, QPS, speedups, and variability checks.

Python 3.8 compatible.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

METHODS = (
    "fixed_dual_192d",
    "exact_single_384d",
    "score_optimal_single_288d",
)

METHOD_ORDERS = (
    (
        "fixed_dual_192d",
        "exact_single_384d",
        "score_optimal_single_288d",
    ),
    (
        "score_optimal_single_288d",
        "fixed_dual_192d",
        "exact_single_384d",
    ),
    (
        "exact_single_384d",
        "score_optimal_single_288d",
        "fixed_dual_192d",
    ),
)


def parse_int_list(raw: str) -> List[int]:
    values: List[int] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        value = int(token)
        if value not in values:
            values.append(value)
    if not values:
        raise ValueError("No integer values supplied")
    return values


def resolve_existing_path(raw: str, project_root: Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = project_root / path
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        raise ValueError("values must not be empty")
    return float(
        np.percentile(
            np.asarray(values, dtype=np.float64),
            float(q),
        )
    )


def coefficient_of_variation(
    mean_value: float,
    std_value: float,
) -> float:
    if mean_value == 0.0:
        return float("inf")
    return float(std_value / mean_value)


def summarize_samples(
    samples_ms: Sequence[float],
    batch_size: int,
) -> Dict[str, float]:
    values = [float(value) for value in samples_ms]
    if not values:
        raise ValueError("samples_ms must not be empty")

    mean_ms = float(mean(values))
    std_ms = float(pstdev(values))
    median_ms = float(median(values))

    return {
        "mean_ms": mean_ms,
        "median_ms": median_ms,
        "std_ms": std_ms,
        "p95_ms": percentile(values, 95.0),
        "min_ms": float(min(values)),
        "max_ms": float(max(values)),
        "queries_per_second_from_mean": (
            float(batch_size) / (mean_ms / 1000.0)
            if mean_ms > 0.0
            else float("inf")
        ),
        "queries_per_second_from_median": (
            float(batch_size) / (median_ms / 1000.0)
            if median_ms > 0.0
            else float("inf")
        ),
        "coefficient_of_variation": coefficient_of_variation(
            mean_ms,
            std_ms,
        ),
        "repeats": int(len(values)),
    }


def compute_speedup(
    baseline_ms: float,
    method_ms: float,
) -> float:
    if method_ms <= 0.0:
        return float("inf")
    return float(baseline_ms / method_ms)


def make_query_ids(
    num_users: int,
    batch_size: int,
    seed: int,
) -> torch.Tensor:
    if num_users <= 0:
        raise ValueError("num_users must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    rng = np.random.default_rng(int(seed))
    ids = rng.integers(
        low=0,
        high=int(num_users),
        size=int(batch_size),
        dtype=np.int64,
    )
    return torch.as_tensor(ids, dtype=torch.long)


@torch.inference_mode()
def score_fixed_dual(
    query_ids: torch.Tensor,
    user_a0: torch.Tensor,
    item_a0: torch.Tensor,
    user_a3: torch.Tensor,
    item_a3: torch.Tensor,
) -> torch.Tensor:
    return (
        0.5 * (user_a0[query_ids] @ item_a0.T)
        + 0.5 * (user_a3[query_ids] @ item_a3.T)
    )


@torch.inference_mode()
def score_single(
    query_ids: torch.Tensor,
    users: torch.Tensor,
    items: torch.Tensor,
) -> torch.Tensor:
    return users[query_ids] @ items.T


@torch.inference_mode()
def time_operation(
    operation: Callable[[], Any],
    warmup: int,
    repeats: int,
) -> Tuple[List[float], Any]:
    if warmup < 0:
        raise ValueError("warmup must be nonnegative")
    if repeats <= 0:
        raise ValueError("repeats must be positive")

    result = None
    for _ in range(int(warmup)):
        result = operation()

    samples: List[float] = []
    for _ in range(int(repeats)):
        start_ns = time.perf_counter_ns()
        result = operation()
        end_ns = time.perf_counter_ns()
        samples.append((end_ns - start_ns) / 1_000_000.0)

    if result is None:
        raise RuntimeError("Timed operation produced no result")

    return samples, result


def run_method_round(
    score_fn: Callable[[], torch.Tensor],
    batch_size: int,
    topk: int,
    warmup: int,
    repeats: int,
) -> Dict[str, Any]:
    if topk <= 0:
        raise ValueError("topk must be positive")

    score_samples, final_scores = time_operation(
        score_fn,
        warmup=warmup,
        repeats=repeats,
    )

    def score_plus_topk() -> torch.Tensor:
        scores = score_fn()
        return torch.topk(
            scores,
            k=min(int(topk), int(scores.shape[1])),
            dim=1,
            largest=True,
            sorted=True,
        ).indices

    total_samples, final_topk = time_operation(
        score_plus_topk,
        warmup=warmup,
        repeats=repeats,
    )

    return {
        "score_only": {
            "raw_ms": score_samples,
            "summary": summarize_samples(
                score_samples,
                batch_size,
            ),
        },
        "score_plus_topk": {
            "raw_ms": total_samples,
            "summary": summarize_samples(
                total_samples,
                batch_size,
            ),
        },
        "score_checksum": float(
            final_scores[
                : min(2, int(final_scores.shape[0])),
                : min(8, int(final_scores.shape[1])),
            ].sum().item()
        ),
        "topk_checksum": int(final_topk.sum().item()),
    }


def aggregate_rounds(
    rounds: Sequence[Mapping[str, Any]],
    batch_size: int,
    timing_scope: str = "score_plus_topk",
) -> Dict[str, Any]:
    if not rounds:
        raise ValueError("rounds must not be empty")
    if timing_scope not in ("score_only", "score_plus_topk"):
        raise ValueError("Unsupported timing_scope")

    median_values = [
        float(row[timing_scope]["summary"]["median_ms"])
        for row in rounds
    ]
    mean_values = [
        float(row[timing_scope]["summary"]["mean_ms"])
        for row in rounds
    ]
    p95_values = [
        float(row[timing_scope]["summary"]["p95_ms"])
        for row in rounds
    ]

    median_of_medians = float(median(median_values))
    mean_of_means = float(mean(mean_values))
    std_of_means = float(pstdev(mean_values))

    return {
        "timing_scope": timing_scope,
        "round_median_ms_values": median_values,
        "round_median_ms_median": median_of_medians,
        "round_mean_ms_values": mean_values,
        "round_mean_ms_mean": mean_of_means,
        "round_mean_ms_std": std_of_means,
        "round_mean_ms_cv": coefficient_of_variation(
            mean_of_means,
            std_of_means,
        ),
        "round_p95_ms_values": p95_values,
        "round_p95_ms_mean": float(mean(p95_values)),
        "queries_per_second_from_median": (
            float(batch_size) / (median_of_medians / 1000.0)
            if median_of_medians > 0.0
            else float("inf")
        ),
        "rounds": int(len(rounds)),
    }


def get_cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        try:
            for line in cpuinfo.read_text(
                encoding="utf-8",
                errors="ignore",
            ).splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def as_contiguous_float32(array: Any) -> np.ndarray:
    return np.ascontiguousarray(
        np.asarray(array, dtype=np.float32)
    )


def build_storage_summary(
    item_a0: np.ndarray,
    item_a3: np.ndarray,
    exact_item: np.ndarray,
    score_item: np.ndarray,
) -> Dict[str, Any]:
    fixed_bytes = int(item_a0.nbytes + item_a3.nbytes)
    exact_bytes = int(exact_item.nbytes)
    score_bytes = int(score_item.nbytes)

    return {
        "fixed_dual_item_bytes": fixed_bytes,
        "exact_single_item_bytes": exact_bytes,
        "score_optimal_item_bytes": score_bytes,
        "fixed_dual_index_count": 2,
        "exact_single_index_count": 1,
        "score_optimal_index_count": 1,
        "score_optimal_item_storage_reduction_vs_fixed_dual": (
            float(1.0 - score_bytes / fixed_bytes)
            if fixed_bytes > 0
            else float("nan")
        ),
    }


def aggregate_across_seeds(
    per_seed: Sequence[Mapping[str, Any]],
    batch_sizes: Sequence[int],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    aggregate: Dict[str, Any] = {}
    checks: Dict[str, bool] = {}
    high_variability_flags: List[Dict[str, Any]] = []

    for batch_size in batch_sizes:
        batch_key = str(batch_size)
        batch_aggregate: Dict[str, Any] = {
            "methods": {},
            "speedups": {},
        }

        for method in METHODS:
            method_seed_summaries: List[Mapping[str, Any]] = []
            for seed_row in per_seed:
                method_seed_summaries.append(
                    seed_row["batches"][batch_key][method][
                        "cross_round"
                    ]
                )

            for scope in ("score_only", "score_plus_topk"):
                seed_medians = [
                    float(
                        row[scope]["round_median_ms_median"]
                    )
                    for row in method_seed_summaries
                ]
                seed_mean_of_means = [
                    float(
                        row[scope]["round_mean_ms_mean"]
                    )
                    for row in method_seed_summaries
                ]
                seed_p95_means = [
                    float(
                        row[scope]["round_p95_ms_mean"]
                    )
                    for row in method_seed_summaries
                ]

                batch_aggregate["methods"].setdefault(
                    method,
                    {},
                )[scope] = {
                    "seed_median_latency_ms_values":
                        seed_medians,
                    "median_latency_ms_across_seeds":
                        float(median(seed_medians)),
                    "mean_latency_ms_across_seeds":
                        float(mean(seed_mean_of_means)),
                    "std_of_seed_mean_latency_ms":
                        float(pstdev(seed_mean_of_means)),
                    "mean_p95_latency_ms_across_seeds":
                        float(mean(seed_p95_means)),
                    "queries_per_second_from_cross_seed_median": (
                        float(batch_size)
                        / (
                            float(median(seed_medians))
                            / 1000.0
                        )
                        if float(median(seed_medians)) > 0.0
                        else float("inf")
                    ),
                }

            for seed_row in per_seed:
                seed = int(seed_row["seed"])
                cv = float(
                    seed_row["batches"][batch_key][method][
                        "cross_round"
                    ]["score_plus_topk"]["round_mean_ms_cv"]
                )
                if cv > 0.20:
                    high_variability_flags.append(
                        {
                            "seed": seed,
                            "batch_size": int(batch_size),
                            "method": method,
                            "score_plus_topk_cross_round_cv": cv,
                        }
                    )

        dual_speedups: List[float] = []
        exact_speedups: List[float] = []
        dual_speedups_score_only: List[float] = []
        exact_speedups_score_only: List[float] = []

        dual_accelerated = 0
        exact_accelerated = 0

        for seed_row in per_seed:
            seed_batch = seed_row["batches"][batch_key]
            round_count = len(
                seed_batch["fixed_dual_192d"]["rounds"]
            )

            for round_index in range(round_count):
                dual_total = float(
                    seed_batch["fixed_dual_192d"]["rounds"][
                        round_index
                    ]["score_plus_topk"]["summary"]["median_ms"]
                )
                exact_total = float(
                    seed_batch["exact_single_384d"]["rounds"][
                        round_index
                    ]["score_plus_topk"]["summary"]["median_ms"]
                )
                score_total = float(
                    seed_batch[
                        "score_optimal_single_288d"
                    ]["rounds"][round_index][
                        "score_plus_topk"
                    ]["summary"]["median_ms"]
                )

                dual_score = float(
                    seed_batch["fixed_dual_192d"]["rounds"][
                        round_index
                    ]["score_only"]["summary"]["median_ms"]
                )
                exact_score = float(
                    seed_batch["exact_single_384d"]["rounds"][
                        round_index
                    ]["score_only"]["summary"]["median_ms"]
                )
                compressed_score = float(
                    seed_batch[
                        "score_optimal_single_288d"
                    ]["rounds"][round_index][
                        "score_only"
                    ]["summary"]["median_ms"]
                )

                speedup_dual = compute_speedup(
                    dual_total,
                    score_total,
                )
                speedup_exact = compute_speedup(
                    exact_total,
                    score_total,
                )
                dual_speedups.append(speedup_dual)
                exact_speedups.append(speedup_exact)
                dual_speedups_score_only.append(
                    compute_speedup(
                        dual_score,
                        compressed_score,
                    )
                )
                exact_speedups_score_only.append(
                    compute_speedup(
                        exact_score,
                        compressed_score,
                    )
                )
                if speedup_dual > 1.0:
                    dual_accelerated += 1
                if speedup_exact > 1.0:
                    exact_accelerated += 1

        batch_aggregate["speedups"] = {
            "score_plus_topk": {
                "score_optimal_vs_fixed_dual_values":
                    dual_speedups,
                "score_optimal_vs_fixed_dual_median":
                    float(median(dual_speedups)),
                "score_optimal_vs_fixed_dual_mean":
                    float(mean(dual_speedups)),
                "score_optimal_vs_fixed_dual_std":
                    float(pstdev(dual_speedups)),
                "score_optimal_vs_fixed_dual_accelerated_count":
                    int(dual_accelerated),
                "score_optimal_vs_exact_single_values":
                    exact_speedups,
                "score_optimal_vs_exact_single_median":
                    float(median(exact_speedups)),
                "score_optimal_vs_exact_single_mean":
                    float(mean(exact_speedups)),
                "score_optimal_vs_exact_single_std":
                    float(pstdev(exact_speedups)),
                "score_optimal_vs_exact_single_accelerated_count":
                    int(exact_accelerated),
                "total_seed_round_combinations":
                    int(len(dual_speedups)),
            },
            "score_only": {
                "score_optimal_vs_fixed_dual_values":
                    dual_speedups_score_only,
                "score_optimal_vs_fixed_dual_median":
                    float(median(dual_speedups_score_only)),
                "score_optimal_vs_fixed_dual_mean":
                    float(mean(dual_speedups_score_only)),
                "score_optimal_vs_exact_single_values":
                    exact_speedups_score_only,
                "score_optimal_vs_exact_single_median":
                    float(median(exact_speedups_score_only)),
                "score_optimal_vs_exact_single_mean":
                    float(mean(exact_speedups_score_only)),
            },
        }

        total_combinations = len(dual_speedups)
        checks[
            "batch{}_c2sif_vs_dual_median_speedup_gt_1".format(
                batch_size
            )
        ] = float(median(dual_speedups)) > 1.0
        checks[
            "batch{}_c2sif_vs_dual_accelerates_at_least_8_of_9".format(
                batch_size
            )
        ] = (
            dual_accelerated >= min(8, total_combinations)
        )

        if int(batch_size) in (256, 1024):
            checks[
                "batch{}_c2sif_vs_exact_median_speedup_gt_1".format(
                    batch_size
                )
            ] = float(median(exact_speedups)) > 1.0

        aggregate[batch_key] = batch_aggregate

    decision = {
        "checks": checks,
        "high_variability_threshold": 0.20,
        "high_variability_flags": high_variability_flags,
        "passed_all_required_checks": bool(
            all(checks.values())
        ),
    }
    return aggregate, decision


def run_selftest() -> None:
    stats = summarize_samples(
        [1.0, 2.0, 3.0, 4.0],
        batch_size=8,
    )
    assert math.isclose(
        stats["mean_ms"],
        2.5,
        abs_tol=1e-12,
    )
    assert math.isclose(
        stats["median_ms"],
        2.5,
        abs_tol=1e-12,
    )
    assert math.isclose(
        stats["p95_ms"],
        3.85,
        abs_tol=1e-12,
    )
    assert math.isclose(
        stats["queries_per_second_from_mean"],
        3200.0,
        abs_tol=1e-12,
    )
    assert coefficient_of_variation(0.0, 1.0) == float(
        "inf"
    )
    assert math.isclose(
        coefficient_of_variation(4.0, 1.0),
        0.25,
        abs_tol=1e-12,
    )

    left = make_query_ids(100, 16, 42)
    right = make_query_ids(100, 16, 42)
    torch.testing.assert_close(left, right)

    torch.manual_seed(9)
    user_a0 = torch.randn(11, 5)
    item_a0 = torch.randn(17, 5)
    user_a3 = torch.randn(11, 5)
    item_a3 = torch.randn(17, 5)
    query_ids = torch.tensor(
        [0, 3, 7],
        dtype=torch.long,
    )
    dual = score_fixed_dual(
        query_ids,
        user_a0,
        item_a0,
        user_a3,
        item_a3,
    )
    exact_users = torch.cat(
        (0.5 * user_a0, 0.5 * user_a3),
        dim=1,
    )
    exact_items = torch.cat(
        (item_a0, item_a3),
        dim=1,
    )
    single = score_single(
        query_ids,
        exact_users,
        exact_items,
    )
    torch.testing.assert_close(
        dual,
        single,
        rtol=1e-5,
        atol=1e-5,
    )

    synthetic_scores = torch.randn(4, 32)

    def score_fn() -> torch.Tensor:
        return synthetic_scores + 0.0

    round_result = run_method_round(
        score_fn=score_fn,
        batch_size=4,
        topk=5,
        warmup=1,
        repeats=3,
    )
    assert len(
        round_result["score_only"]["raw_ms"]
    ) == 3
    assert len(
        round_result["score_plus_topk"]["raw_ms"]
    ) == 3

    fake_rounds = [
        {
            "score_plus_topk": {
                "summary": {
                    "mean_ms": 4.0,
                    "median_ms": 3.0,
                    "p95_ms": 5.0,
                }
            },
            "score_only": {
                "summary": {
                    "mean_ms": 2.0,
                    "median_ms": 1.5,
                    "p95_ms": 2.5,
                }
            },
        },
        {
            "score_plus_topk": {
                "summary": {
                    "mean_ms": 6.0,
                    "median_ms": 5.0,
                    "p95_ms": 7.0,
                }
            },
            "score_only": {
                "summary": {
                    "mean_ms": 3.0,
                    "median_ms": 2.5,
                    "p95_ms": 3.5,
                }
            },
        },
        {
            "score_plus_topk": {
                "summary": {
                    "mean_ms": 8.0,
                    "median_ms": 7.0,
                    "p95_ms": 9.0,
                }
            },
            "score_only": {
                "summary": {
                    "mean_ms": 4.0,
                    "median_ms": 3.5,
                    "p95_ms": 4.5,
                }
            },
        },
    ]
    aggregated = aggregate_rounds(
        fake_rounds,
        batch_size=16,
    )
    assert aggregated["round_median_ms_median"] == 5.0
    assert aggregated["round_mean_ms_mean"] == 6.0
    assert aggregated["round_p95_ms_mean"] == 7.0
    assert math.isclose(
        aggregated["queries_per_second_from_median"],
        3200.0,
        abs_tol=1e-12,
    )
    assert compute_speedup(4.0, 2.0) == 2.0

    print("C2SIF_CPU_STABILITY_SELFTEST = PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("selftest", "benchmark"),
        default="benchmark",
    )
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--dataset", default="sports")
    parser.add_argument("--seeds", default="42,999,2024")
    parser.add_argument("--target_dim", type=int, default=288)
    parser.add_argument(
        "--batch_sizes",
        default="1,256,1024",
    )
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--cpu_threads", type=int, default=16)
    parser.add_argument(
        "--stage2_template",
        default=(
            "formal_c2drec_stage2b_results/kd02/"
            "{dataset}/seed{seed}/c2drec_stage2_smoke.json"
        ),
    )
    parser.add_argument(
        "--output",
        default=(
            "formal_c2sif_efficiency_results/sports/"
            "c2sif_cpu_stability.json"
        ),
    )
    args = parser.parse_args()

    if args.mode == "selftest":
        run_selftest()
        return

    if args.dataset != "sports":
        raise ValueError(
            "This frozen benchmark is currently restricted to sports."
        )
    if args.target_dim <= 0:
        raise ValueError("target_dim must be positive")
    if args.topk <= 0:
        raise ValueError("topk must be positive")
    if args.warmup < 0:
        raise ValueError("warmup must be nonnegative")
    if args.repeats <= 0:
        raise ValueError("repeats must be positive")
    if args.rounds <= 0:
        raise ValueError("rounds must be positive")
    if args.cpu_threads <= 0:
        raise ValueError("cpu_threads must be positive")

    torch.set_num_threads(int(args.cpu_threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # PyTorch allows setting this only before inter-op work starts.
        # The value is still recorded below.
        pass

    project_root = Path(args.project_root).resolve()
    seeds = parse_int_list(args.seeds)
    batch_sizes = parse_int_list(args.batch_sizes)

    if tuple(batch_sizes) != (1, 256, 1024):
        print(
            "WARNING: formal protocol uses batch sizes 1,256,1024; "
            "current values are {}.".format(batch_sizes),
            flush=True,
        )

    import analyze_c2sif_user_adapter as s5c
    from formal_dynamic_gate_fusion_v4_complementary import (
        load_embeddings,
    )

    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "cpu_model": get_cpu_model(),
        "torch": torch.__version__,
        "cpu_threads": int(torch.get_num_threads()),
        "torch_interop_threads": int(
            torch.get_num_interop_threads()
        ),
        "omp_num_threads": os.environ.get(
            "OMP_NUM_THREADS"
        ),
        "mkl_num_threads": os.environ.get(
            "MKL_NUM_THREADS"
        ),
        "openblas_num_threads": os.environ.get(
            "OPENBLAS_NUM_THREADS"
        ),
        "numexpr_num_threads": os.environ.get(
            "NUMEXPR_NUM_THREADS"
        ),
        "mkldnn_enabled": bool(
            torch.backends.mkldnn.enabled
        ),
    }

    print("=" * 110)
    print("C²SIF CPU STABILITY BENCHMARK")
    print("=" * 110)
    print(
        json.dumps(
            environment,
            indent=2,
            ensure_ascii=False,
        )
    )
    print("dataset =", args.dataset)
    print("seeds =", seeds)
    print("target_dim =", args.target_dim)
    print("batch_sizes =", batch_sizes)
    print("topk =", args.topk)
    print("warmup =", args.warmup)
    print("repeats =", args.repeats)
    print("rounds =", args.rounds)
    print(
        "NO LABELS, TEST TARGETS, TRAINING, OR HYPERPARAMETER "
        "SEARCH ARE USED.",
        flush=True,
    )

    per_seed: List[Dict[str, Any]] = []
    reference_storage: Dict[str, Any] = {}

    for seed in seeds:
        print()
        print("#" * 110)
        print("SEED {}".format(seed))
        print("#" * 110, flush=True)

        stage2_path = resolve_existing_path(
            args.stage2_template.format(
                dataset=args.dataset,
                seed=seed,
            ),
            project_root,
        )
        with stage2_path.open(
            "r",
            encoding="utf-8",
        ) as handle:
            stage2 = json.load(handle)

        if int(stage2["seed"]) != int(seed):
            raise ValueError(
                "Stage-2 seed mismatch for seed {}".format(seed)
            )
        if str(stage2["dataset"]) != args.dataset:
            raise ValueError(
                "Stage-2 dataset mismatch for seed {}".format(
                    seed
                )
            )

        a0_path = resolve_existing_path(
            str(stage2["a0_path"]),
            project_root,
        )
        a3_path = resolve_existing_path(
            str(stage2["a3_path"]),
            project_root,
        )

        user_a0_raw, item_a0_raw = load_embeddings(
            str(a0_path)
        )
        user_a3_raw, item_a3_raw = load_embeddings(
            str(a3_path)
        )

        user_a0_np = as_contiguous_float32(user_a0_raw)
        item_a0_np = as_contiguous_float32(item_a0_raw)
        user_a3_np = as_contiguous_float32(user_a3_raw)
        item_a3_np = as_contiguous_float32(item_a3_raw)

        if user_a0_np.shape != user_a3_np.shape:
            raise ValueError("A0/A3 user shapes differ")
        if item_a0_np.shape != item_a3_np.shape:
            raise ValueError("A0/A3 item shapes differ")

        exact_user_np = np.ascontiguousarray(
            np.concatenate(
                (
                    0.5 * user_a0_np,
                    0.5 * user_a3_np,
                ),
                axis=1,
            ),
            dtype=np.float32,
        )
        exact_item_np = np.ascontiguousarray(
            np.concatenate(
                (
                    item_a0_np,
                    item_a3_np,
                ),
                axis=1,
            ),
            dtype=np.float32,
        )

        factors = s5c.score_optimal_with_query_projection(
            exact_user_np,
            exact_item_np,
            int(args.target_dim),
            torch.device("cpu"),
        )
        score_user_np = as_contiguous_float32(
            factors["user_embeddings"]
            .detach()
            .cpu()
            .numpy()
        )
        score_item_np = as_contiguous_float32(
            factors["item_embeddings"]
            .detach()
            .cpu()
            .numpy()
        )

        storage_summary = build_storage_summary(
            item_a0_np,
            item_a3_np,
            exact_item_np,
            score_item_np,
        )
        if not reference_storage:
            reference_storage = storage_summary

        user_a0 = torch.from_numpy(user_a0_np)
        item_a0 = torch.from_numpy(item_a0_np)
        user_a3 = torch.from_numpy(user_a3_np)
        item_a3 = torch.from_numpy(item_a3_np)
        exact_user = torch.from_numpy(exact_user_np)
        exact_item = torch.from_numpy(exact_item_np)
        score_user = torch.from_numpy(score_user_np)
        score_item = torch.from_numpy(score_item_np)

        seed_result: Dict[str, Any] = {
            "seed": int(seed),
            "paths": {
                "stage2_result": str(stage2_path),
                "a0_path": str(a0_path),
                "a3_path": str(a3_path),
            },
            "shape": {
                "num_users": int(user_a0.shape[0]),
                "num_items": int(item_a0.shape[0]),
                "teacher_dim": int(user_a0.shape[1]),
                "exact_dim": int(exact_user.shape[1]),
                "score_optimal_dim": int(score_user.shape[1]),
            },
            "storage": storage_summary,
            "batches": {},
        }

        for batch_size in batch_sizes:
            batch_key = str(batch_size)
            print()
            print(
                "SEED={} BATCH={}".format(
                    seed,
                    batch_size,
                ),
                flush=True,
            )

            batch_methods: Dict[str, Any] = {
                method: {
                    "rounds": [],
                }
                for method in METHODS
            }

            for round_index in range(int(args.rounds)):
                gc.collect()
                query_seed = (
                    int(seed) * 1_000_000
                    + int(batch_size) * 100
                    + int(round_index)
                )
                query_ids = make_query_ids(
                    num_users=int(user_a0.shape[0]),
                    batch_size=int(batch_size),
                    seed=query_seed,
                )

                method_functions: Dict[
                    str,
                    Callable[[], torch.Tensor],
                ] = {
                    "fixed_dual_192d": (
                        lambda q=query_ids: score_fixed_dual(
                            q,
                            user_a0,
                            item_a0,
                            user_a3,
                            item_a3,
                        )
                    ),
                    "exact_single_384d": (
                        lambda q=query_ids: score_single(
                            q,
                            exact_user,
                            exact_item,
                        )
                    ),
                    "score_optimal_single_288d": (
                        lambda q=query_ids: score_single(
                            q,
                            score_user,
                            score_item,
                        )
                    ),
                }

                method_order = METHOD_ORDERS[
                    round_index % len(METHOD_ORDERS)
                ]
                print(
                    "  round={} order={}".format(
                        round_index + 1,
                        list(method_order),
                    ),
                    flush=True,
                )

                round_outputs: Dict[str, Dict[str, Any]] = {}
                for method in method_order:
                    gc.collect()
                    result = run_method_round(
                        score_fn=method_functions[method],
                        batch_size=int(batch_size),
                        topk=int(args.topk),
                        warmup=int(args.warmup),
                        repeats=int(args.repeats),
                    )
                    result["round_index"] = int(
                        round_index
                    )
                    result["query_seed"] = int(query_seed)
                    result["execution_order"] = list(
                        method_order
                    )
                    round_outputs[method] = result

                    total = result["score_plus_topk"][
                        "summary"
                    ]
                    score = result["score_only"]["summary"]
                    print(
                        "    method={} score_median_ms={:.6f} "
                        "total_median_ms={:.6f} "
                        "total_p95_ms={:.6f} qps={:.2f}".format(
                            method,
                            float(score["median_ms"]),
                            float(total["median_ms"]),
                            float(total["p95_ms"]),
                            float(
                                total[
                                    "queries_per_second_from_median"
                                ]
                            ),
                        ),
                        flush=True,
                    )

                for method in METHODS:
                    batch_methods[method]["rounds"].append(
                        round_outputs[method]
                    )

            for method in METHODS:
                rounds = batch_methods[method]["rounds"]
                batch_methods[method]["cross_round"] = {
                    "score_only": aggregate_rounds(
                        rounds,
                        int(batch_size),
                        timing_scope="score_only",
                    ),
                    "score_plus_topk": aggregate_rounds(
                        rounds,
                        int(batch_size),
                        timing_scope="score_plus_topk",
                    ),
                }

            seed_result["batches"][batch_key] = batch_methods

        per_seed.append(seed_result)

        del (
            user_a0,
            item_a0,
            user_a3,
            item_a3,
            exact_user,
            exact_item,
            score_user,
            score_item,
        )
        gc.collect()

    aggregate, decision = aggregate_across_seeds(
        per_seed,
        batch_sizes,
    )

    report = {
        "dataset": args.dataset,
        "seeds": seeds,
        "protocol": {
            "target_dim": int(args.target_dim),
            "batch_sizes": batch_sizes,
            "topk": int(args.topk),
            "warmup": int(args.warmup),
            "repeats": int(args.repeats),
            "rounds": int(args.rounds),
            "cpu_threads": int(args.cpu_threads),
            "dtype": "float32",
            "labels_or_test_targets_used": False,
            "training_used": False,
            "hyperparameter_search_used": False,
            "timed_scopes": [
                "embedding lookup + score computation",
                (
                    "embedding lookup + score computation "
                    "+ torch.topk"
                ),
            ],
            "method_order_rotation": [
                list(order)
                for order in METHOD_ORDERS
            ],
        },
        "environment": environment,
        "per_seed": per_seed,
        "aggregate": aggregate,
        "storage_summary": reference_storage,
        "decision": decision,
    }

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = project_root / output_path
    output_path = output_path.resolve()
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

    print()
    print("=" * 110)
    print("C²SIF CPU STABILITY SUMMARY")
    print("=" * 110)
    print(
        "C2SIF_CPU_STABILITY_STORAGE = {}".format(
            json.dumps(
                report["storage_summary"],
                ensure_ascii=False,
            )
        ),
        flush=True,
    )
    print(
        "C2SIF_CPU_STABILITY_AGGREGATE = {}".format(
            json.dumps(
                report["aggregate"],
                ensure_ascii=False,
            )
        ),
        flush=True,
    )
    print(
        "C2SIF_CPU_STABILITY_DECISION = {}".format(
            json.dumps(
                report["decision"],
                ensure_ascii=False,
            )
        ),
        flush=True,
    )
    print(
        "RESULT_SAVED = {}".format(output_path),
        flush=True,
    )


if __name__ == "__main__":
    main()
