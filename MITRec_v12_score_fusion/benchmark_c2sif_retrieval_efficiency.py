#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Benchmark retrieval efficiency for the frozen Sports fusion representations.

Compared methods
----------------
1. fixed_dual_192d:
   two 192D score computations + weighted score addition + Top-K
2. exact_single_384d:
   one mathematically equivalent 384D score computation + Top-K
3. score_optimal_single_288d:
   one score-optimal 288D score computation + Top-K

The benchmark measures:
- score-only latency
- score + Top-K latency
- throughput
- item-index bytes
- query-representation bytes
- index count

No recommendation labels or test targets are used.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import sys
import time
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))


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


def parse_str_list(raw: str) -> List[str]:
    values: List[str] = []
    for token in raw.split(","):
        token = token.strip().lower()
        if token and token not in values:
            values.append(token)
    if not values:
        raise ValueError("No device values supplied")
    return values


def resolve_existing_path(raw: str, root: Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        raise ValueError("No values supplied")
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def summarize_times(
    times_ms: Sequence[float],
    batch_size: int,
) -> Dict[str, float]:
    values = [float(x) for x in times_ms]
    mean_ms = float(mean(values))
    return {
        "mean_ms": mean_ms,
        "median_ms": float(median(values)),
        "std_ms": float(pstdev(values)),
        "p95_ms": percentile(values, 95.0),
        "min_ms": float(min(values)),
        "max_ms": float(max(values)),
        "queries_per_second": (
            float(batch_size) / (mean_ms / 1000.0)
            if mean_ms > 0.0 else float("inf")
        ),
        "repeats": int(len(values)),
    }


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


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
def timed_operation(
    operation,
    device: torch.device,
    warmup: int,
    repeats: int,
) -> Tuple[List[float], torch.Tensor]:
    result = None
    for _ in range(int(warmup)):
        result = operation()
    synchronize(device)

    timings: List[float] = []
    for _ in range(int(repeats)):
        synchronize(device)
        start = time.perf_counter()
        result = operation()
        synchronize(device)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        timings.append(float(elapsed_ms))

    assert result is not None
    return timings, result


def make_query_ids(
    num_users: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    rng = np.random.default_rng(int(seed))
    ids = rng.integers(
        low=0,
        high=num_users,
        size=int(batch_size),
        dtype=np.int64,
    )
    return torch.as_tensor(ids, dtype=torch.long, device=device)


def tensor_bytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def run_selftest() -> None:
    torch.manual_seed(7)
    num_users = 13
    num_items = 17
    dim = 5

    u0 = torch.randn(num_users, dim)
    i0 = torch.randn(num_items, dim)
    u3 = torch.randn(num_users, dim)
    i3 = torch.randn(num_items, dim)
    query_ids = torch.tensor([0, 2, 4, 8], dtype=torch.long)

    dual = score_fixed_dual(
        query_ids, u0, i0, u3, i3
    )
    exact_u = torch.cat((0.5 * u0, 0.5 * u3), dim=1)
    exact_i = torch.cat((i0, i3), dim=1)
    single = score_single(query_ids, exact_u, exact_i)

    torch.testing.assert_close(
        dual,
        single,
        rtol=1e-5,
        atol=1e-5,
    )

    summary = summarize_times([1.0, 2.0, 3.0], batch_size=4)
    assert math.isclose(summary["mean_ms"], 2.0)
    assert math.isclose(summary["queries_per_second"], 2000.0)

    print("C2SIF_EFFICIENCY_BENCHMARK_SELFTEST = PASS")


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
        "--stage2_template",
        default=(
            "formal_c2drec_stage2b_results/kd02/"
            "{dataset}/seed{seed}/c2drec_stage2_smoke.json"
        ),
    )
    parser.add_argument(
        "--devices",
        default="cpu,cuda",
        help="Comma-separated: cpu,cuda",
    )
    parser.add_argument(
        "--batch_sizes",
        default="1,64,256,1024",
    )
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats_cpu", type=int, default=10)
    parser.add_argument("--repeats_cuda", type=int, default=30)
    parser.add_argument(
        "--cpu_threads",
        type=int,
        default=0,
        help="0 keeps PyTorch default.",
    )
    parser.add_argument(
        "--output",
        default=(
            "formal_c2sif_efficiency_results/sports/"
            "c2sif_retrieval_efficiency.json"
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
    if args.cpu_threads > 0:
        torch.set_num_threads(int(args.cpu_threads))

    project_root = Path(args.project_root).resolve()
    seeds = parse_int_list(args.seeds)
    batch_sizes = parse_int_list(args.batch_sizes)
    requested_devices = parse_str_list(args.devices)

    devices: List[torch.device] = []
    for name in requested_devices:
        if name == "cpu":
            devices.append(torch.device("cpu"))
        elif name == "cuda":
            if torch.cuda.is_available():
                devices.append(torch.device("cuda"))
            else:
                print(
                    "WARNING: CUDA requested but unavailable; skipping CUDA.",
                    flush=True,
                )
        else:
            raise ValueError("Unsupported device: {}".format(name))
    if not devices:
        raise RuntimeError("No usable benchmark devices")

    import analyze_c2sif_user_adapter as s5c
    from formal_dynamic_gate_fusion_v4_complementary import load_embeddings

    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "cudnn_version": (
            torch.backends.cudnn.version()
            if torch.cuda.is_available() else None
        ),
        "gpu_name": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available() else None
        ),
        "cpu_threads": int(torch.get_num_threads()),
        "torch_interop_threads": int(torch.get_num_interop_threads()),
    }

    print("=" * 110)
    print("C²SIF RETRIEVAL EFFICIENCY BENCHMARK")
    print("=" * 110)
    print(json.dumps(environment, indent=2, ensure_ascii=False))
    print("seeds =", seeds)
    print("batch_sizes =", batch_sizes)
    print("target_dim =", args.target_dim)
    print("topk =", args.topk)
    print("devices =", [str(x) for x in devices])
    print(
        "LATENCY INCLUDES ONLY EMBEDDING LOOKUP, SCORE COMPUTATION, "
        "AND OPTIONAL TOP-K; NO DATA LOADING OR MODEL TRAINING.",
        flush=True,
    )

    per_seed: List[Dict[str, Any]] = []

    for seed in seeds:
        print()
        print("#" * 110)
        print("SEED {}".format(seed))
        print("#" * 110, flush=True)

        stage2_raw = args.stage2_template.format(
            dataset=args.dataset,
            seed=seed,
        )
        stage2_path = resolve_existing_path(
            stage2_raw, project_root
        )
        with stage2_path.open("r", encoding="utf-8") as handle:
            stage2 = json.load(handle)

        a0_path = resolve_existing_path(
            str(stage2["a0_path"]), project_root
        )
        a3_path = resolve_existing_path(
            str(stage2["a3_path"]), project_root
        )

        user_a0_np, item_a0_np = load_embeddings(str(a0_path))
        user_a3_np, item_a3_np = load_embeddings(str(a3_path))
        user_a0_np = np.asarray(user_a0_np, dtype=np.float32)
        item_a0_np = np.asarray(item_a0_np, dtype=np.float32)
        user_a3_np = np.asarray(user_a3_np, dtype=np.float32)
        item_a3_np = np.asarray(item_a3_np, dtype=np.float32)

        exact_user_np = np.concatenate(
            (0.5 * user_a0_np, 0.5 * user_a3_np),
            axis=1,
        ).astype(np.float32)
        exact_item_np = np.concatenate(
            (item_a0_np, item_a3_np),
            axis=1,
        ).astype(np.float32)

        factor_device = (
            torch.device("cuda")
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        factors = s5c.score_optimal_with_query_projection(
            exact_user_np,
            exact_item_np,
            int(args.target_dim),
            factor_device,
        )
        score_user_np = (
            factors["user_embeddings"]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32, copy=False)
        )
        score_item_np = (
            factors["item_embeddings"]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32, copy=False)
        )

        num_users = int(user_a0_np.shape[0])
        num_items = int(item_a0_np.shape[0])
        teacher_dim = int(user_a0_np.shape[1])
        exact_dim = int(exact_user_np.shape[1])

        storage = {
            "fixed_dual_192d": {
                "item_index_count": 2,
                "item_bytes": int(
                    item_a0_np.nbytes + item_a3_np.nbytes
                ),
                "query_bytes_per_user": int(
                    user_a0_np.shape[1] * 4
                    + user_a3_np.shape[1] * 4
                ),
                "score_dimension": int(2 * teacher_dim),
            },
            "exact_single_384d": {
                "item_index_count": 1,
                "item_bytes": int(exact_item_np.nbytes),
                "query_bytes_per_user": int(exact_dim * 4),
                "score_dimension": exact_dim,
            },
            "score_optimal_single_288d": {
                "item_index_count": 1,
                "item_bytes": int(score_item_np.nbytes),
                "query_bytes_per_user": int(args.target_dim * 4),
                "score_dimension": int(args.target_dim),
            },
        }

        seed_result: Dict[str, Any] = {
            "seed": int(seed),
            "paths": {
                "stage2_result": str(stage2_path),
                "a0_path": str(a0_path),
                "a3_path": str(a3_path),
            },
            "shape": {
                "num_users": num_users,
                "num_items": num_items,
                "teacher_dim": teacher_dim,
                "exact_dim": exact_dim,
                "score_optimal_dim": int(args.target_dim),
            },
            "storage": storage,
            "devices": {},
        }

        for device in devices:
            print()
            print("DEVICE =", str(device), flush=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)

            user_a0 = torch.from_numpy(user_a0_np).to(device)
            item_a0 = torch.from_numpy(item_a0_np).to(device)
            user_a3 = torch.from_numpy(user_a3_np).to(device)
            item_a3 = torch.from_numpy(item_a3_np).to(device)
            exact_user = torch.from_numpy(exact_user_np).to(device)
            exact_item = torch.from_numpy(exact_item_np).to(device)
            score_user = torch.from_numpy(score_user_np).to(device)
            score_item = torch.from_numpy(score_item_np).to(device)
            synchronize(device)

            methods = {
                "fixed_dual_192d": (
                    lambda q: score_fixed_dual(
                        q, user_a0, item_a0, user_a3, item_a3
                    )
                ),
                "exact_single_384d": (
                    lambda q: score_single(
                        q, exact_user, exact_item
                    )
                ),
                "score_optimal_single_288d": (
                    lambda q: score_single(
                        q, score_user, score_item
                    )
                ),
            }

            device_result: Dict[str, Any] = {}
            repeats = (
                int(args.repeats_cuda)
                if device.type == "cuda"
                else int(args.repeats_cpu)
            )

            for batch_size in batch_sizes:
                query_ids = make_query_ids(
                    num_users=num_users,
                    batch_size=batch_size,
                    seed=seed * 100000 + batch_size,
                    device=device,
                )
                batch_result: Dict[str, Any] = {}

                for method_name, score_fn_factory in methods.items():
                    score_fn = lambda fn=score_fn_factory: fn(query_ids)

                    score_times, last_scores = timed_operation(
                        operation=score_fn,
                        device=device,
                        warmup=args.warmup,
                        repeats=repeats,
                    )

                    def score_topk_operation(
                        fn=score_fn_factory,
                        q=query_ids,
                    ):
                        scores = fn(q)
                        return torch.topk(
                            scores,
                            k=min(args.topk, num_items),
                            dim=1,
                            largest=True,
                            sorted=True,
                        ).indices

                    total_times, last_topk = timed_operation(
                        operation=score_topk_operation,
                        device=device,
                        warmup=args.warmup,
                        repeats=repeats,
                    )

                    entry = {
                        "score_only": summarize_times(
                            score_times, batch_size
                        ),
                        "score_plus_topk": summarize_times(
                            total_times, batch_size
                        ),
                        "topk_checksum": int(
                            last_topk.detach().to("cpu").sum().item()
                        ),
                        "score_checksum": float(
                            last_scores[
                                : min(2, last_scores.shape[0]),
                                : min(8, last_scores.shape[1]),
                            ]
                            .detach()
                            .to("cpu")
                            .sum()
                            .item()
                        ),
                    }
                    batch_result[method_name] = entry
                    print(
                        "seed={} device={} batch={} method={} "
                        "score_ms={:.4f} total_ms={:.4f} qps={:.2f}".format(
                            seed,
                            device,
                            batch_size,
                            method_name,
                            entry["score_only"]["mean_ms"],
                            entry["score_plus_topk"]["mean_ms"],
                            entry["score_plus_topk"][
                                "queries_per_second"
                            ],
                        ),
                        flush=True,
                    )

                fixed_total = batch_result[
                    "fixed_dual_192d"
                ]["score_plus_topk"]["mean_ms"]
                exact_total = batch_result[
                    "exact_single_384d"
                ]["score_plus_topk"]["mean_ms"]
                score_total = batch_result[
                    "score_optimal_single_288d"
                ]["score_plus_topk"]["mean_ms"]

                batch_result["speedup"] = {
                    "exact_single_vs_fixed_dual":
                        float(fixed_total / exact_total),
                    "score_optimal_vs_fixed_dual":
                        float(fixed_total / score_total),
                    "score_optimal_vs_exact_single":
                        float(exact_total / score_total),
                }
                device_result[str(batch_size)] = batch_result

            if device.type == "cuda":
                device_result["cuda_peak_allocated_bytes"] = int(
                    torch.cuda.max_memory_allocated(device)
                )
                device_result["cuda_peak_reserved_bytes"] = int(
                    torch.cuda.max_memory_reserved(device)
                )

            seed_result["devices"][str(device)] = device_result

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
            if device.type == "cuda":
                torch.cuda.empty_cache()

        per_seed.append(seed_result)

    # Aggregate mean latency and speedups across seeds.
    aggregate: Dict[str, Any] = {}
    for device in devices:
        device_name = str(device)
        aggregate[device_name] = {}
        for batch_size in batch_sizes:
            batch_key = str(batch_size)
            aggregate[device_name][batch_key] = {}
            for method_name in (
                "fixed_dual_192d",
                "exact_single_384d",
                "score_optimal_single_288d",
            ):
                aggregate[device_name][batch_key][method_name] = {}
                for mode in ("score_only", "score_plus_topk"):
                    values = [
                        float(
                            row["devices"][device_name][batch_key][
                                method_name
                            ][mode]["mean_ms"]
                        )
                        for row in per_seed
                    ]
                    mean_ms = float(mean(values))
                    aggregate[device_name][batch_key][method_name][mode] = {
                        "mean_ms": mean_ms,
                        "std_ms": float(pstdev(values)),
                        "queries_per_second": (
                            float(batch_size) / (mean_ms / 1000.0)
                            if mean_ms > 0.0
                            else float("inf")
                        ),
                        "seed_values_ms": values,
                    }

            fixed_total = aggregate[device_name][batch_key][
                "fixed_dual_192d"
            ]["score_plus_topk"]["mean_ms"]
            exact_total = aggregate[device_name][batch_key][
                "exact_single_384d"
            ]["score_plus_topk"]["mean_ms"]
            score_total = aggregate[device_name][batch_key][
                "score_optimal_single_288d"
            ]["score_plus_topk"]["mean_ms"]
            aggregate[device_name][batch_key]["speedup"] = {
                "exact_single_vs_fixed_dual":
                    float(fixed_total / exact_total),
                "score_optimal_vs_fixed_dual":
                    float(fixed_total / score_total),
                "score_optimal_vs_exact_single":
                    float(exact_total / score_total),
            }

    reference_storage = per_seed[0]["storage"]
    storage_reduction = (
        1.0
        - reference_storage[
            "score_optimal_single_288d"
        ]["item_bytes"]
        / reference_storage["fixed_dual_192d"]["item_bytes"]
    )

    report = {
        "dataset": args.dataset,
        "seeds": seeds,
        "protocol": {
            "devices": [str(x) for x in devices],
            "batch_sizes": batch_sizes,
            "topk": int(args.topk),
            "warmup": int(args.warmup),
            "repeats_cpu": int(args.repeats_cpu),
            "repeats_cuda": int(args.repeats_cuda),
            "labels_or_test_targets_used": False,
            "timed_scope": (
                "embedding lookup + score computation; and separately "
                "embedding lookup + score computation + torch.topk"
            ),
        },
        "environment": environment,
        "per_seed": per_seed,
        "aggregate": aggregate,
        "storage_summary": {
            "fixed_dual_item_bytes": int(
                reference_storage["fixed_dual_192d"]["item_bytes"]
            ),
            "exact_single_item_bytes": int(
                reference_storage["exact_single_384d"]["item_bytes"]
            ),
            "score_optimal_item_bytes": int(
                reference_storage[
                    "score_optimal_single_288d"
                ]["item_bytes"]
            ),
            "score_optimal_item_storage_reduction_vs_fixed_dual":
                float(storage_reduction),
            "fixed_dual_index_count": 2,
            "exact_single_index_count": 1,
            "score_optimal_index_count": 1,
        },
    }

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = project_root / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print()
    print("=" * 110)
    print("C²SIF EFFICIENCY SUMMARY")
    print("=" * 110)
    print(
        "C2SIF_EFFICIENCY_STORAGE = {}".format(
            json.dumps(
                report["storage_summary"],
                ensure_ascii=False,
            )
        ),
        flush=True,
    )
    print(
        "C2SIF_EFFICIENCY_AGGREGATE = {}".format(
            json.dumps(
                report["aggregate"],
                ensure_ascii=False,
            )
        ),
        flush=True,
    )
    print("RESULT_SAVED =", str(output_path), flush=True)


if __name__ == "__main__":
    main()
