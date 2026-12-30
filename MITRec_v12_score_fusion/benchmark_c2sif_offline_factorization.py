#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Benchmark the one-time C²SIF Score-Optimal factorization cost on Sports.

The timed region contains only:
1. thin QR of the exact user matrix;
2. thin QR of the exact item matrix;
3. construction of the D x D core matrix;
4. SVD of the core matrix;
5. construction of the frozen target-dimensional factors.

Embedding file I/O, NumPy concatenation, CPU-to-device transfer, labels,
recommendation evaluation, and test targets are excluded.

Python 3.8 compatible.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch


EXPECTED_SEEDS = [42, 999, 2024]
EXPECTED_TARGET_DIM = 288
EXPECTED_EXACT_DIM = 384
EXPECTED_TEACHER_DIM = 192


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def parse_int_list(raw: str) -> List[int]:
    values: List[int] = []
    for token in raw.split(","):
        token = token.strip()
        if token:
            value = int(token)
            if value not in values:
                values.append(value)
    if not values:
        raise ValueError("No integer values supplied")
    return values


def resolve_path(
    raw_path: str,
    project_root: Path,
    must_exist: bool = True,
) -> Path:
    path = Path(raw_path)
    if not path.is_absolute():
        path = project_root / path
    path = path.resolve()
    if must_exist and not path.exists():
        raise FileNotFoundError(path)
    return path


def summarize(values: Sequence[float]) -> Dict[str, float]:
    values = [float(value) for value in values]
    if not values:
        raise ValueError("values must not be empty")
    return {
        "count": int(len(values)),
        "mean": float(statistics.mean(values)),
        "std": float(statistics.pstdev(values)),
        "median": float(statistics.median(values)),
        "min": float(min(values)),
        "max": float(max(values)),
        "values": values,
    }


@torch.no_grad()
def factorize_score_optimal(
    exact_users: torch.Tensor,
    exact_items: torch.Tensor,
    target_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if exact_users.ndim != 2 or exact_items.ndim != 2:
        raise ValueError("Embeddings must be two-dimensional")
    if exact_users.shape[1] != exact_items.shape[1]:
        raise ValueError("User and item dimensions differ")

    exact_dim = int(exact_users.shape[1])
    target_dim = int(target_dim)
    if not 0 < target_dim <= exact_dim:
        raise ValueError("target_dim must be in [1, exact_dim]")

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
    compressed_users = q_user @ (
        left[:, :target_dim] * root
    )
    compressed_items = q_item @ (
        right_h.T[:, :target_dim] * root
    )
    return (
        compressed_users.contiguous(),
        compressed_items.contiguous(),
    )


def validate_frozen_sports_manifest(
    manifest_path: Path,
) -> List[Dict[str, Any]]:
    with manifest_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if data.get("dataset") != "sports":
        raise ValueError("Manifest dataset must be sports")

    seeds = [int(seed) for seed in data.get("seeds", [])]
    if seeds != EXPECTED_SEEDS:
        raise ValueError(
            "Frozen Sports seeds must be {}".format(
                EXPECTED_SEEDS
            )
        )

    per_seed = data.get("per_seed", [])
    if len(per_seed) != len(EXPECTED_SEEDS):
        raise ValueError("Expected three frozen seed rows")

    rows: List[Dict[str, Any]] = []
    for seed_row in per_seed:
        seed = int(seed_row["seed"])
        frozen = seed_row["frozen_config"]
        efficiency = seed_row["efficiency"]
        target_dim = int(frozen["target_dim"])
        exact_dim = int(
            efficiency[
                "exact_fixed_fusion_compute_dimension"
            ]
        )
        teacher_dim = int(
            efficiency["teacher_dimension"]
        )

        if target_dim != EXPECTED_TARGET_DIM:
            raise ValueError(
                "Unexpected frozen target dimension"
            )
        if exact_dim != EXPECTED_EXACT_DIM:
            raise ValueError(
                "Unexpected exact dimension"
            )
        if teacher_dim != EXPECTED_TEACHER_DIM:
            raise ValueError(
                "Unexpected teacher dimension"
            )

        rows.append({
            "seed": seed,
            "a0_path": str(
                seed_row["paths"]["a0_path"]
            ),
            "a3_path": str(
                seed_row["paths"]["a3_path"]
            ),
            "teacher_dim": teacher_dim,
            "exact_dim": exact_dim,
            "target_dim": target_dim,
        })

    if [row["seed"] for row in rows] != EXPECTED_SEEDS:
        raise ValueError("Per-seed order mismatch")
    return rows


def load_embedding_pair(
    a0_path: Path,
    a3_path: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    try:
        from formal_dynamic_gate_fusion_v4_complementary import (
            load_embeddings,
        )
    except ImportError as error:
        raise ImportError(
            "Could not import load_embeddings from "
            "formal_dynamic_gate_fusion_v4_complementary.py. "
            "Run this script from the MITRec project root."
        ) from error

    user_a0, item_a0 = load_embeddings(str(a0_path))
    user_a3, item_a3 = load_embeddings(str(a3_path))

    arrays = [
        np.ascontiguousarray(
            np.asarray(array, dtype=np.float32)
        )
        for array in (
            user_a0,
            item_a0,
            user_a3,
            item_a3,
        )
    ]
    user_a0, item_a0, user_a3, item_a3 = arrays

    if user_a0.shape != user_a3.shape:
        raise ValueError("A0/A3 user shapes differ")
    if item_a0.shape != item_a3.shape:
        raise ValueError("A0/A3 item shapes differ")
    if user_a0.shape[1] != EXPECTED_TEACHER_DIM:
        raise ValueError("Unexpected user teacher dimension")
    if item_a0.shape[1] != EXPECTED_TEACHER_DIM:
        raise ValueError("Unexpected item teacher dimension")

    return user_a0, item_a0, user_a3, item_a3


def build_exact_tensors(
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    user_a3: np.ndarray,
    item_a3: np.ndarray,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    exact_users_np = np.ascontiguousarray(
        np.concatenate(
            (0.5 * user_a0, 0.5 * user_a3),
            axis=1,
        ),
        dtype=np.float32,
    )
    exact_items_np = np.ascontiguousarray(
        np.concatenate(
            (item_a0, item_a3),
            axis=1,
        ),
        dtype=np.float32,
    )
    if exact_users_np.shape[1] != EXPECTED_EXACT_DIM:
        raise ValueError("Exact user dimension mismatch")
    if exact_items_np.shape[1] != EXPECTED_EXACT_DIM:
        raise ValueError("Exact item dimension mismatch")

    return (
        torch.from_numpy(exact_users_np).to(
            device=device,
            dtype=torch.float32,
        ).contiguous(),
        torch.from_numpy(exact_items_np).to(
            device=device,
            dtype=torch.float32,
        ).contiguous(),
    )


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_seed(
    exact_users: torch.Tensor,
    exact_items: torch.Tensor,
    target_dim: int,
    warmup: int,
    repeats: int,
    device: torch.device,
) -> Dict[str, Any]:
    for _ in range(int(warmup)):
        compressed_users, compressed_items = (
            factorize_score_optimal(
                exact_users,
                exact_items,
                target_dim,
            )
        )
        synchronize(device)
        del compressed_users, compressed_items

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        synchronize(device)

    elapsed_seconds: List[float] = []
    additional_peak_bytes: List[int] = []

    for _ in range(int(repeats)):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            baseline_bytes = int(
                torch.cuda.memory_allocated(device)
            )
        else:
            baseline_bytes = 0

        synchronize(device)
        start = time.perf_counter()
        compressed_users, compressed_items = (
            factorize_score_optimal(
                exact_users,
                exact_items,
                target_dim,
            )
        )
        synchronize(device)
        elapsed_seconds.append(
            float(time.perf_counter() - start)
        )

        if device.type == "cuda":
            peak_bytes = int(
                torch.cuda.max_memory_allocated(device)
            )
            additional_peak_bytes.append(
                max(0, peak_bytes - baseline_bytes)
            )

        del compressed_users, compressed_items

    result: Dict[str, Any] = {
        "seconds": summarize(elapsed_seconds),
        "timed_region": [
            "thin_qr_users",
            "thin_qr_items",
            "core_matrix",
            "core_svd",
            "target_factor_generation",
        ],
        "excluded_from_timing": [
            "embedding_file_io",
            "numpy_concatenation",
            "cpu_to_device_transfer",
            "labels",
            "recommendation_evaluation",
            "test_targets",
        ],
    }

    if additional_peak_bytes:
        result["additional_peak_memory_bytes"] = (
            summarize(additional_peak_bytes)
        )
    else:
        result["additional_peak_memory_bytes"] = None
    return result


def run_selftest() -> None:
    rng = np.random.default_rng(7)
    users = torch.from_numpy(
        rng.normal(size=(19, 8)).astype(np.float32)
    )
    items = torch.from_numpy(
        rng.normal(size=(27, 8)).astype(np.float32)
    )

    compressed_users, compressed_items = (
        factorize_score_optimal(
            users,
            items,
            target_dim=8,
        )
    )
    torch.testing.assert_close(
        users @ items.T,
        compressed_users @ compressed_items.T,
        rtol=3e-4,
        atol=3e-4,
    )
    summary = summarize([1.0, 2.0, 3.0])
    assert summary["mean"] == 2.0
    print(
        "C2SIF_OFFLINE_FACTORIZATION_SELFTEST = PASS"
    )


def run_benchmark(args: argparse.Namespace) -> None:
    project_root = Path(args.project_root).resolve()
    manifest_path = resolve_path(
        args.frozen_sports_result,
        project_root,
        must_exist=True,
    )
    frozen_rows = validate_frozen_sports_manifest(
        manifest_path
    )
    requested_seeds = parse_int_list(args.seeds)
    if requested_seeds != EXPECTED_SEEDS:
        raise ValueError(
            "Formal benchmark requires seeds 42,999,2024"
        )

    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is unavailable"
            )
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        torch.set_num_threads(int(args.cpu_threads))

    output_path = resolve_path(
        args.output,
        project_root,
        must_exist=False,
    )
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            "{} already exists; use no silent overwrite".format(
                output_path
            )
        )

    print("=" * 116)
    print("C²SIF SPORTS OFFLINE FACTORIZATION BENCHMARK")
    print("=" * 116)
    print("device =", device)
    print("warmup =", args.warmup)
    print("repeats =", args.repeats)
    print("manifest_sha256 =", sha256_file(manifest_path))
    print(
        "LABELS_OR_TEST_TARGETS_USED = False",
        flush=True,
    )

    per_seed: List[Dict[str, Any]] = []

    for row in frozen_rows:
        seed = int(row["seed"])
        print(
            "\nSEED={} loading frozen embeddings".format(seed),
            flush=True,
        )

        a0_path = resolve_path(
            row["a0_path"],
            project_root,
            must_exist=True,
        )
        a3_path = resolve_path(
            row["a3_path"],
            project_root,
            must_exist=True,
        )
        user_a0, item_a0, user_a3, item_a3 = (
            load_embedding_pair(a0_path, a3_path)
        )
        exact_users, exact_items = build_exact_tensors(
            user_a0,
            item_a0,
            user_a3,
            item_a3,
            device,
        )
        del user_a0, item_a0, user_a3, item_a3
        gc.collect()

        benchmark = benchmark_seed(
            exact_users=exact_users,
            exact_items=exact_items,
            target_dim=int(row["target_dim"]),
            warmup=int(args.warmup),
            repeats=int(args.repeats),
            device=device,
        )

        input_bytes = int(
            exact_users.numel()
            * exact_users.element_size()
            + exact_items.numel()
            * exact_items.element_size()
        )
        output_bytes = int(
            (
                exact_users.shape[0]
                + exact_items.shape[0]
            )
            * int(row["target_dim"])
            * 4
        )
        core_bytes = int(
            int(row["exact_dim"])
            * int(row["exact_dim"])
            * 4
        )

        seed_result = {
            "seed": seed,
            "paths": {
                "a0_path": str(a0_path),
                "a3_path": str(a3_path),
            },
            "dimensions": {
                "teacher_dimension":
                    int(row["teacher_dim"]),
                "exact_dimension":
                    int(row["exact_dim"]),
                "target_dimension":
                    int(row["target_dim"]),
                "num_users":
                    int(exact_users.shape[0]),
                "num_items":
                    int(exact_items.shape[0]),
            },
            "memory_accounting": {
                "exact_input_embedding_bytes":
                    input_bytes,
                "compressed_output_embedding_bytes":
                    output_bytes,
                "core_matrix_fp32_bytes":
                    core_bytes,
                "core_matrix_fp32_mib":
                    float(core_bytes / (1024 ** 2)),
            },
            "benchmark": benchmark,
        }
        per_seed.append(seed_result)

        print(
            "SEED={} mean={:.6f}s median={:.6f}s "
            "std={:.6f}s".format(
                seed,
                benchmark["seconds"]["mean"],
                benchmark["seconds"]["median"],
                benchmark["seconds"]["std"],
            ),
            flush=True,
        )

        del exact_users, exact_items
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            synchronize(device)

    seed_means = [
        row["benchmark"]["seconds"]["mean"]
        for row in per_seed
    ]
    all_times: List[float] = []
    for row in per_seed:
        all_times.extend(
            row["benchmark"]["seconds"]["values"]
        )

    aggregate: Dict[str, Any] = {
        "seed_mean_seconds": summarize(seed_means),
        "all_repeat_seconds": summarize(all_times),
        "core_matrix_fp32_bytes": int(
            EXPECTED_EXACT_DIM
            * EXPECTED_EXACT_DIM
            * 4
        ),
        "core_matrix_fp32_mib": float(
            EXPECTED_EXACT_DIM
            * EXPECTED_EXACT_DIM
            * 4
            / (1024 ** 2)
        ),
    }

    report = {
        "artifact_type":
            "c2sif_offline_factorization_cost",
        "dataset": "sports",
        "seeds": EXPECTED_SEEDS,
        "protocol": {
            "frozen_target_dimension":
                EXPECTED_TARGET_DIM,
            "exact_dimension":
                EXPECTED_EXACT_DIM,
            "warmup": int(args.warmup),
            "repeats_per_seed":
                int(args.repeats),
            "device": str(device),
            "cpu_threads": (
                int(args.cpu_threads)
                if device.type == "cpu"
                else None
            ),
            "labels_or_test_targets_used": False,
            "embedding_io_timed": False,
            "tensor_transfer_timed": False,
            "recommendation_evaluation_timed": False,
            "timed_operations": [
                "thin_qr_users",
                "thin_qr_items",
                "core_matrix",
                "core_svd",
                "target_factor_generation",
            ],
            "post_test_tuning": False,
        },
        "environment": {
            "python": sys.version,
            "torch": torch.__version__,
            "cuda_available":
                bool(torch.cuda.is_available()),
            "gpu_name": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None
            ),
        },
        "source_manifest": {
            "path": str(manifest_path),
            "sha256": sha256_file(manifest_path),
        },
        "per_seed": per_seed,
        "aggregate": aggregate,
    }

    output_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 116)
    print("SPORTS OFFLINE FACTORIZATION SUMMARY")
    print("=" * 116)
    print(
        "seed_mean = {:.6f} ± {:.6f} s".format(
            aggregate[
                "seed_mean_seconds"
            ]["mean"],
            aggregate[
                "seed_mean_seconds"
            ]["std"],
        )
    )
    print(
        "all_repeat_median = {:.6f} s".format(
            aggregate[
                "all_repeat_seconds"
            ]["median"]
        )
    )
    print(
        "core_matrix_fp32_mib = {:.4f}".format(
            aggregate["core_matrix_fp32_mib"]
        )
    )
    print("RESULT_SAVED =", output_path)
    print(
        "C2SIF_OFFLINE_FACTORIZATION_BENCHMARK = PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("selftest", "benchmark"),
        default="selftest",
    )
    parser.add_argument(
        "--project_root",
        default=".",
    )
    parser.add_argument(
        "--frozen_sports_result",
        default=(
            "formal_c2sif_final_results/sports/"
            "c2sif_three_seed_final_test.json"
        ),
    )
    parser.add_argument(
        "--seeds",
        default="42,999,2024",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=30,
    )
    parser.add_argument(
        "--cpu_threads",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--output",
        default=(
            "formal_c2sif_offline_results/sports/"
            "c2sif_factorization_cost.json"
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
