#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CPU/GPU latency Pareto benchmark for C²SIF-Core dimensions.

No recommendation labels or test targets are used. Factorization and tensor
transfer are performed outside the timed region. The benchmark reports raw
score latency and score+TopK latency for fixed dual fusion, exact 384D single
index, and score-optimal compressed single-index representations.

Python 3.8 compatible.
"""
from __future__ import annotations

import argparse
import gc
import json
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
        raise ValueError("No string values supplied")
    return values


def resolve_existing_path(raw: str, project_root: Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = project_root / path
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def rotate_order(values: Sequence[str], offset: int) -> List[str]:
    items = list(values)
    if not items:
        return []
    shift = int(offset) % len(items)
    return items[shift:] + items[:shift]


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        raise ValueError("values must not be empty")
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def summarize_samples(
    samples_ms: Sequence[float], batch_size: int
) -> Dict[str, float]:
    values = [float(value) for value in samples_ms]
    if not values:
        raise ValueError("samples_ms must not be empty")
    mean_ms = float(mean(values))
    median_ms = float(median(values))
    return {
        "mean_ms": mean_ms,
        "median_ms": median_ms,
        "std_ms": float(pstdev(values)),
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


def make_query_ids(
    num_users: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    rng = np.random.default_rng(int(seed))
    ids = rng.integers(
        0,
        int(num_users),
        size=int(batch_size),
        dtype=np.int64,
    )
    return torch.as_tensor(ids, dtype=torch.long, device=device)


@torch.inference_mode()
def time_operation(
    operation: Callable[[], Any],
    device: torch.device,
    warmup: int,
    repeats: int,
) -> Tuple[List[float], Any]:
    result = None
    for _ in range(int(warmup)):
        result = operation()
    synchronize(device)

    samples: List[float] = []
    for _ in range(int(repeats)):
        synchronize(device)
        start_ns = time.perf_counter_ns()
        result = operation()
        synchronize(device)
        end_ns = time.perf_counter_ns()
        samples.append((end_ns - start_ns) / 1_000_000.0)
    return samples, result


def benchmark_method(
    score_fn: Callable[[], torch.Tensor],
    device: torch.device,
    batch_size: int,
    topk: int,
    warmup: int,
    repeats: int,
) -> Dict[str, Any]:
    score_samples, final_scores = time_operation(
        score_fn, device, warmup, repeats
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
        score_plus_topk, device, warmup, repeats
    )
    return {
        "score_only": {
            "raw_ms": score_samples,
            "summary": summarize_samples(score_samples, batch_size),
        },
        "score_plus_topk": {
            "raw_ms": total_samples,
            "summary": summarize_samples(total_samples, batch_size),
        },
        "score_checksum": float(
            final_scores[
                : min(2, int(final_scores.shape[0])),
                : min(8, int(final_scores.shape[1])),
            ].detach().cpu().sum().item()
        ),
        "topk_checksum": int(final_topk.detach().cpu().sum().item()),
    }


def aggregate_runs(rows: Sequence[Mapping[str, Any]], batch_size: int) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for scope in ("score_only", "score_plus_topk"):
        medians = [float(row[scope]["summary"]["median_ms"]) for row in rows]
        means = [float(row[scope]["summary"]["mean_ms"]) for row in rows]
        p95s = [float(row[scope]["summary"]["p95_ms"]) for row in rows]
        robust_median = float(median(medians))
        result[scope] = {
            "run_median_ms_values": medians,
            "median_ms": robust_median,
            "mean_of_run_means_ms": float(mean(means)),
            "std_of_run_means_ms": float(pstdev(means)),
            "mean_p95_ms": float(mean(p95s)),
            "queries_per_second_from_median": (
                float(batch_size) / (robust_median / 1000.0)
                if robust_median > 0.0
                else float("inf")
            ),
            "runs": int(len(rows)),
        }
    return result


def run_selftest() -> None:
    torch.manual_seed(1)
    u0 = torch.randn(9, 4)
    i0 = torch.randn(13, 4)
    u3 = torch.randn(9, 4)
    i3 = torch.randn(13, 4)
    q = torch.tensor([0, 2, 5], dtype=torch.long)
    dual = score_fixed_dual(q, u0, i0, u3, i3)
    exact_u = torch.cat((0.5 * u0, 0.5 * u3), dim=1)
    exact_i = torch.cat((i0, i3), dim=1)
    single = score_single(q, exact_u, exact_i)
    torch.testing.assert_close(dual, single, rtol=1e-5, atol=1e-5)

    summary = summarize_samples([1.0, 2.0, 3.0], 6)
    assert abs(summary["queries_per_second_from_median"] - 3000.0) < 1e-12
    assert rotate_order(["a", "b", "c"], 1) == ["b", "c", "a"]
    print("C2SIF_DIMENSION_LATENCY_SELFTEST = PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("selftest", "benchmark"), default="benchmark"
    )
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--dataset", default="sports")
    parser.add_argument("--seeds", default="42,999,2024")
    parser.add_argument("--dimensions", default="192,224,256,288,320,384")
    parser.add_argument("--devices", default="cpu,cuda")
    parser.add_argument("--cpu_batch_sizes", default="1,1024")
    parser.add_argument("--cuda_batch_sizes", default="64,1024")
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--repeats_cpu", type=int, default=30)
    parser.add_argument("--repeats_cuda", type=int, default=50)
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
            "formal_c2sif_pareto_results/sports/"
            "c2sif_dimension_latency_pareto.json"
        ),
    )
    args = parser.parse_args()

    if args.mode == "selftest":
        run_selftest()
        return

    if args.dataset != "sports":
        raise ValueError("This frozen benchmark is currently restricted to sports")

    torch.set_num_threads(int(args.cpu_threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    project_root = Path(args.project_root).resolve()
    seeds = parse_int_list(args.seeds)
    dimensions = sorted(parse_int_list(args.dimensions))
    if dimensions[-1] != 384:
        raise ValueError("Dimensions must include exact 384D")
    cpu_batches = parse_int_list(args.cpu_batch_sizes)
    cuda_batches = parse_int_list(args.cuda_batch_sizes)
    requested_devices = parse_str_list(args.devices)

    devices: List[torch.device] = []
    for name in requested_devices:
        if name == "cpu":
            devices.append(torch.device("cpu"))
        elif name == "cuda":
            if torch.cuda.is_available():
                devices.append(torch.device("cuda"))
            else:
                print("WARNING: CUDA unavailable; skipping.", flush=True)
        else:
            raise ValueError("Unsupported device: {}".format(name))
    if not devices:
        raise RuntimeError("No usable devices")

    import analyze_c2sif_user_adapter as c2sif_utils
    from formal_dynamic_gate_fusion_v4_complementary import load_embeddings

    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "gpu_name": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
        "cpu_threads": int(torch.get_num_threads()),
        "torch_interop_threads": int(torch.get_num_interop_threads()),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
    }

    print("=" * 110)
    print("C²SIF DIMENSION LATENCY PARETO")
    print("=" * 110)
    print(json.dumps(environment, indent=2, ensure_ascii=False))
    print("seeds =", seeds)
    print("dimensions =", dimensions)
    print("devices =", [str(device) for device in devices])
    print("NO LABELS OR TEST TARGETS ARE USED.", flush=True)

    per_seed: List[Dict[str, Any]] = []

    for seed in seeds:
        print("\n" + "#" * 110)
        print("SEED {}".format(seed))
        print("#" * 110, flush=True)

        stage2_path = resolve_existing_path(
            args.stage2_template.format(dataset=args.dataset, seed=seed),
            project_root,
        )
        with stage2_path.open("r", encoding="utf-8") as handle:
            stage2 = json.load(handle)
        a0_path = resolve_existing_path(str(stage2["a0_path"]), project_root)
        a3_path = resolve_existing_path(str(stage2["a3_path"]), project_root)
        user_a0, item_a0 = load_embeddings(str(a0_path))
        user_a3, item_a3 = load_embeddings(str(a3_path))
        user_a0 = np.ascontiguousarray(np.asarray(user_a0, dtype=np.float32))
        item_a0 = np.ascontiguousarray(np.asarray(item_a0, dtype=np.float32))
        user_a3 = np.ascontiguousarray(np.asarray(user_a3, dtype=np.float32))
        item_a3 = np.ascontiguousarray(np.asarray(item_a3, dtype=np.float32))

        exact_user_np = np.ascontiguousarray(
            np.concatenate((0.5 * user_a0, 0.5 * user_a3), axis=1),
            dtype=np.float32,
        )
        exact_item_np = np.ascontiguousarray(
            np.concatenate((item_a0, item_a3), axis=1),
            dtype=np.float32,
        )

        factor_device = (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        dimension_embeddings: Dict[int, Tuple[np.ndarray, np.ndarray]] = {
            384: (exact_user_np, exact_item_np)
        }
        for dim in dimensions:
            if dim == 384:
                continue
            factors = c2sif_utils.score_optimal_with_query_projection(
                exact_user_np,
                exact_item_np,
                int(dim),
                factor_device,
            )
            dimension_embeddings[dim] = (
                np.ascontiguousarray(
                    factors["user_embeddings"].detach().cpu().numpy(),
                    dtype=np.float32,
                ),
                np.ascontiguousarray(
                    factors["item_embeddings"].detach().cpu().numpy(),
                    dtype=np.float32,
                ),
            )

        storage = {
            "fixed_dual": {
                "dimension": 384,
                "index_count": 2,
                "item_bytes": int(item_a0.nbytes + item_a3.nbytes),
            }
        }
        for dim in dimensions:
            storage[str(dim)] = {
                "dimension": int(dim),
                "index_count": 1,
                "item_bytes": int(dimension_embeddings[dim][1].nbytes),
                "storage_ratio_vs_fixed_dual": float(dim / 384.0),
                "storage_reduction_vs_fixed_dual": float(1.0 - dim / 384.0),
            }

        seed_result: Dict[str, Any] = {
            "seed": int(seed),
            "paths": {
                "stage2_result": str(stage2_path),
                "a0_path": str(a0_path),
                "a3_path": str(a3_path),
            },
            "storage": storage,
            "devices": {},
        }

        for device in devices:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            batches = cpu_batches if device.type == "cpu" else cuda_batches
            repeats = args.repeats_cpu if device.type == "cpu" else args.repeats_cuda

            user_a0_t = torch.from_numpy(user_a0).to(device)
            item_a0_t = torch.from_numpy(item_a0).to(device)
            user_a3_t = torch.from_numpy(user_a3).to(device)
            item_a3_t = torch.from_numpy(item_a3).to(device)
            dimension_tensors: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            for dim in dimensions:
                users_np, items_np = dimension_embeddings[dim]
                dimension_tensors[dim] = (
                    torch.from_numpy(users_np).to(device),
                    torch.from_numpy(items_np).to(device),
                )
            synchronize(device)

            methods = ["fixed_dual"] + ["dim_{}".format(dim) for dim in dimensions]
            device_result: Dict[str, Any] = {}

            for batch_size in batches:
                batch_result: Dict[str, Any] = {
                    method: {"rounds": []} for method in methods
                }
                for round_index in range(int(args.rounds)):
                    query_ids = make_query_ids(
                        num_users=int(user_a0.shape[0]),
                        batch_size=int(batch_size),
                        seed=int(seed) * 1_000_000
                        + int(batch_size) * 100
                        + round_index,
                        device=device,
                    )
                    method_functions: Dict[str, Callable[[], torch.Tensor]] = {
                        "fixed_dual": (
                            lambda q=query_ids: score_fixed_dual(
                                q,
                                user_a0_t,
                                item_a0_t,
                                user_a3_t,
                                item_a3_t,
                            )
                        )
                    }
                    for dim in dimensions:
                        users_t, items_t = dimension_tensors[dim]
                        method_functions["dim_{}".format(dim)] = (
                            lambda q=query_ids, u=users_t, i=items_t: score_single(q, u, i)
                        )

                    order = rotate_order(methods, round_index)
                    print(
                        "seed={} device={} batch={} round={} order={}".format(
                            seed, device, batch_size, round_index + 1, order
                        ),
                        flush=True,
                    )
                    for method in order:
                        result = benchmark_method(
                            method_functions[method],
                            device,
                            int(batch_size),
                            int(args.topk),
                            int(args.warmup),
                            int(repeats),
                        )
                        result["round_index"] = int(round_index)
                        result["execution_order"] = order
                        batch_result[method]["rounds"].append(result)
                        print(
                            "  {} total_median_ms={:.6f} qps={:.2f}".format(
                                method,
                                float(
                                    result["score_plus_topk"]["summary"]["median_ms"]
                                ),
                                float(
                                    result["score_plus_topk"]["summary"][
                                        "queries_per_second_from_median"
                                    ]
                                ),
                            ),
                            flush=True,
                        )

                for method in methods:
                    batch_result[method]["aggregate"] = aggregate_runs(
                        batch_result[method]["rounds"], int(batch_size)
                    )
                device_result[str(batch_size)] = batch_result

            seed_result["devices"][str(device)] = device_result

            del user_a0_t, item_a0_t, user_a3_t, item_a3_t, dimension_tensors
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        per_seed.append(seed_result)

    aggregate: Dict[str, Any] = {}
    for device in devices:
        device_name = str(device)
        batches = cpu_batches if device.type == "cpu" else cuda_batches
        aggregate[device_name] = {}
        for batch_size in batches:
            batch_key = str(batch_size)
            method_names = ["fixed_dual"] + [
                "dim_{}".format(dim) for dim in dimensions
            ]
            aggregate[device_name][batch_key] = {}
            for method in method_names:
                rows: List[Mapping[str, Any]] = []
                for seed_row in per_seed:
                    rows.extend(
                        seed_row["devices"][device_name][batch_key][method]["rounds"]
                    )
                aggregate[device_name][batch_key][method] = aggregate_runs(
                    rows, int(batch_size)
                )

    report = {
        "dataset": args.dataset,
        "seeds": seeds,
        "protocol": {
            "dimensions": dimensions,
            "devices": [str(device) for device in devices],
            "cpu_batch_sizes": cpu_batches,
            "cuda_batch_sizes": cuda_batches,
            "topk": int(args.topk),
            "warmup": int(args.warmup),
            "rounds": int(args.rounds),
            "repeats_cpu": int(args.repeats_cpu),
            "repeats_cuda": int(args.repeats_cuda),
            "labels_or_test_targets_used": False,
            "factorization_timed": False,
            "tensor_transfer_timed": False,
        },
        "environment": environment,
        "per_seed": per_seed,
        "aggregate": aggregate,
    }

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = project_root / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("\nRESULT_SAVED =", output_path, flush=True)


if __name__ == "__main__":
    main()
