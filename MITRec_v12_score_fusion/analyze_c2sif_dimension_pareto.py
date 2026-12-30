#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validation-set quality, fidelity, and storage Pareto analysis for C²SIF-Core.

The complete dimension sweep is performed on the validation split only.
No test targets are read. The selected dimension is the smallest candidate
whose three-seed mean Balanced Score retention reaches the configured floor.

Python 3.8 compatible.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

METRICS = ("recall@10", "recall@20", "ndcg@10", "ndcg@20", "balanced_score")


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


def summarize_metric_rows(rows: Sequence[Mapping[str, float]]) -> Dict[str, Dict[str, Any]]:
    if not rows:
        raise ValueError("rows must not be empty")
    result: Dict[str, Dict[str, Any]] = {}
    for metric in METRICS:
        values = [float(row[metric]) for row in rows]
        result[metric] = {
            "mean": float(mean(values)),
            "std": float(pstdev(values)),
            "values": values,
        }
    return result


def select_smallest_passing_dimension(
    retentions: Mapping[int, float],
    quality_floor: float,
) -> int:
    passing = sorted(
        int(dim)
        for dim, retention in retentions.items()
        if float(retention) >= float(quality_floor) - 1e-12
    )
    if not passing:
        raise RuntimeError("No dimension satisfies the quality floor")
    return passing[0]


@torch.no_grad()
def fidelity_diagnostics(
    exact_user: torch.Tensor,
    exact_item: torch.Tensor,
    approximate_user: torch.Tensor,
    approximate_item: torch.Tensor,
    sample_users: np.ndarray,
    sample_items: np.ndarray,
    topk: int,
) -> Dict[str, float]:
    device = exact_user.device
    uid = torch.as_tensor(sample_users, dtype=torch.long, device=device)
    iid = torch.as_tensor(sample_items, dtype=torch.long, device=device)

    exact_scores = exact_user[uid] @ exact_item[iid].T
    approximate_scores = approximate_user[uid] @ approximate_item[iid].T

    exact_centered = exact_scores - exact_scores.mean(dim=1, keepdim=True)
    approximate_centered = approximate_scores - approximate_scores.mean(
        dim=1, keepdim=True
    )

    denominator = torch.clamp(torch.linalg.norm(exact_centered), min=1e-12)
    relative_error = float(
        (
            torch.linalg.norm(approximate_centered - exact_centered)
            / denominator
        ).cpu()
    )

    k = min(int(topk), int(exact_scores.shape[1]))
    exact_top = torch.topk(exact_scores, k=k, dim=1).indices.cpu().numpy()
    approximate_top = torch.topk(
        approximate_scores, k=k, dim=1
    ).indices.cpu().numpy()

    overlaps: List[float] = []
    for row_index in range(exact_top.shape[0]):
        left = set(int(value) for value in exact_top[row_index].tolist())
        right = set(int(value) for value in approximate_top[row_index].tolist())
        overlaps.append(len(left.intersection(right)) / float(k))

    return {
        "row_centered_relative_frobenius_error": relative_error,
        "top{}_overlap".format(k): float(mean(overlaps)),
        "sample_user_count": int(len(sample_users)),
        "sample_item_count": int(len(sample_items)),
    }


def average_diagnostics(rows: Sequence[Mapping[str, float]], topk: int) -> Dict[str, Any]:
    error_key = "row_centered_relative_frobenius_error"
    overlap_key = "top{}_overlap".format(int(topk))
    errors = [float(row[error_key]) for row in rows]
    overlaps = [float(row[overlap_key]) for row in rows]
    return {
        error_key: {
            "mean": float(mean(errors)),
            "std": float(pstdev(errors)),
            "values": errors,
        },
        overlap_key: {
            "mean": float(mean(overlaps)),
            "std": float(pstdev(overlaps)),
            "values": overlaps,
        },
    }


def write_csv(report: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dimension",
        "storage_ratio",
        "storage_reduction",
        "recall@10_mean",
        "recall@10_std",
        "recall@20_mean",
        "recall@20_std",
        "ndcg@10_mean",
        "ndcg@10_std",
        "ndcg@20_mean",
        "ndcg@20_std",
        "balanced_score_mean",
        "balanced_score_std",
        "balanced_retention",
        "score_error_mean",
        "score_error_std",
        "topk_overlap_mean",
        "topk_overlap_std",
        "passes_quality_floor",
        "selected_dimension",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        selected = int(report["selection"]["selected_dimension"])
        topk = int(report["protocol"]["fidelity_topk"])
        error_key = "row_centered_relative_frobenius_error"
        overlap_key = "top{}_overlap".format(topk)
        for dim_text, row in report["aggregate"]["dimensions"].items():
            dim = int(dim_text)
            metrics = row["metrics"]
            fidelity = row["fidelity"]
            writer.writerow(
                {
                    "dimension": dim,
                    "storage_ratio": row["storage_ratio"],
                    "storage_reduction": row["storage_reduction"],
                    "recall@10_mean": metrics["recall@10"]["mean"],
                    "recall@10_std": metrics["recall@10"]["std"],
                    "recall@20_mean": metrics["recall@20"]["mean"],
                    "recall@20_std": metrics["recall@20"]["std"],
                    "ndcg@10_mean": metrics["ndcg@10"]["mean"],
                    "ndcg@10_std": metrics["ndcg@10"]["std"],
                    "ndcg@20_mean": metrics["ndcg@20"]["mean"],
                    "ndcg@20_std": metrics["ndcg@20"]["std"],
                    "balanced_score_mean": metrics["balanced_score"]["mean"],
                    "balanced_score_std": metrics["balanced_score"]["std"],
                    "balanced_retention": row["balanced_retention_vs_384d"],
                    "score_error_mean": fidelity[error_key]["mean"],
                    "score_error_std": fidelity[error_key]["std"],
                    "topk_overlap_mean": fidelity[overlap_key]["mean"],
                    "topk_overlap_std": fidelity[overlap_key]["std"],
                    "passes_quality_floor": row["passes_quality_floor"],
                    "selected_dimension": dim == selected,
                }
            )


def run_selftest() -> None:
    assert parse_int_list("192,224,192,288") == [192, 224, 288]
    selected = select_smallest_passing_dimension(
        {192: 0.98, 256: 0.994, 288: 0.997, 384: 1.0},
        0.995,
    )
    assert selected == 288

    torch.manual_seed(0)
    users = torch.randn(8, 6)
    items = torch.randn(11, 6)
    diagnostics = fidelity_diagnostics(
        users,
        items,
        users,
        items,
        np.arange(8),
        np.arange(11),
        5,
    )
    assert diagnostics["row_centered_relative_frobenius_error"] < 1e-7
    assert math.isclose(diagnostics["top5_overlap"], 1.0)
    print("C2SIF_DIMENSION_PARETO_SELFTEST = PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("selftest", "analyze"), default="analyze"
    )
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--dataset", default="sports")
    parser.add_argument("--seeds", default="42,999,2024")
    parser.add_argument("--dimensions", default="192,224,256,288,320,384")
    parser.add_argument("--quality_floor", type=float, default=0.995)
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument("--fidelity_users", type=int, default=512)
    parser.add_argument("--fidelity_items", type=int, default=4096)
    parser.add_argument("--fidelity_topk", type=int, default=20)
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
            "c2sif_dimension_quality_pareto_validation.json"
        ),
    )
    parser.add_argument(
        "--csv_output",
        default=(
            "formal_c2sif_pareto_results/sports/"
            "c2sif_dimension_quality_pareto_validation.csv"
        ),
    )
    args = parser.parse_args()

    if args.mode == "selftest":
        run_selftest()
        return

    if args.dataset != "sports":
        raise ValueError("This frozen sweep is currently restricted to sports")
    if not 0.0 < args.quality_floor <= 1.0:
        raise ValueError("quality_floor must be in (0, 1]")

    project_root = Path(args.project_root).resolve()
    seeds = parse_int_list(args.seeds)
    dimensions = sorted(parse_int_list(args.dimensions))
    if dimensions[-1] != 384:
        raise ValueError("Dimension list must include exact 384D baseline")
    if dimensions[0] <= 0 or dimensions[-1] > 384:
        raise ValueError("Dimensions must be in [1, 384]")

    import train_c2drec_stage2 as stage2_utils
    import analyze_c2sif_user_adapter as c2sif_utils
    from MITRec.load_data import load_data
    from formal_dynamic_gate_fusion_v4_complementary import load_embeddings

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = load_data(args.dataset)
    valid_user_items_dict = loaded[5]
    valid_mask_user_items_dict = loaded[6]
    num_users = int(loaded[9])
    num_items = int(loaded[10])

    print("=" * 110)
    print("C²SIF VALIDATION DIMENSION PARETO")
    print("=" * 110)
    print("dataset =", args.dataset)
    print("seeds =", seeds)
    print("dimensions =", dimensions)
    print("quality_floor =", args.quality_floor)
    print("device =", device)
    print("FULL DIMENSION SWEEP USES VALIDATION TARGETS ONLY.", flush=True)

    per_seed: List[Dict[str, Any]] = []
    metric_rows: Dict[int, List[Mapping[str, float]]] = {
        dim: [] for dim in dimensions
    }
    fidelity_rows: Dict[int, List[Mapping[str, float]]] = {
        dim: [] for dim in dimensions
    }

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

        if user_a0.shape != user_a3.shape or item_a0.shape != item_a3.shape:
            raise ValueError("A0/A3 embedding shape mismatch")
        if user_a0.shape[0] != num_users or item_a0.shape[0] != num_items:
            raise ValueError("Embedding count mismatch")

        exact_user_np = np.ascontiguousarray(
            np.concatenate((0.5 * user_a0, 0.5 * user_a3), axis=1),
            dtype=np.float32,
        )
        exact_item_np = np.ascontiguousarray(
            np.concatenate((item_a0, item_a3), axis=1),
            dtype=np.float32,
        )
        exact_user = torch.from_numpy(exact_user_np).to(device)
        exact_item = torch.from_numpy(exact_item_np).to(device)

        rng = np.random.default_rng(910000 + int(seed))
        sample_users = np.sort(
            rng.choice(
                num_users,
                size=min(args.fidelity_users, num_users),
                replace=False,
            )
        ).astype(np.int64)
        sample_items = np.sort(
            rng.choice(
                num_items,
                size=min(args.fidelity_items, num_items),
                replace=False,
            )
        ).astype(np.int64)

        seed_dimensions: Dict[str, Any] = {}
        for dim in dimensions:
            if dim == 384:
                compressed_user = exact_user
                compressed_item = exact_item
            else:
                factors = c2sif_utils.score_optimal_with_query_projection(
                    exact_user_np,
                    exact_item_np,
                    int(dim),
                    device,
                )
                compressed_user = factors["user_embeddings"]
                compressed_item = factors["item_embeddings"]

            metrics = stage2_utils.evaluate_embeddings(
                compressed_user,
                compressed_item,
                valid_user_items_dict,
                valid_mask_user_items_dict,
                device,
                args.eval_batch_size,
            )
            diagnostics = fidelity_diagnostics(
                exact_user,
                exact_item,
                compressed_user,
                compressed_item,
                sample_users,
                sample_items,
                args.fidelity_topk,
            )
            storage_ratio = float(dim / 384.0)
            seed_dimensions[str(dim)] = {
                "metrics": metrics,
                "fidelity": diagnostics,
                "storage_ratio": storage_ratio,
                "storage_reduction": float(1.0 - storage_ratio),
            }
            metric_rows[dim].append(metrics)
            fidelity_rows[dim].append(diagnostics)
            print(
                "seed={} dim={} balanced={:.10f} error={:.8f} overlap={:.4f}".format(
                    seed,
                    dim,
                    float(metrics["balanced_score"]),
                    float(diagnostics["row_centered_relative_frobenius_error"]),
                    float(diagnostics["top{}_overlap".format(args.fidelity_topk)]),
                ),
                flush=True,
            )

        per_seed.append(
            {
                "seed": int(seed),
                "paths": {
                    "stage2_result": str(stage2_path),
                    "a0_path": str(a0_path),
                    "a3_path": str(a3_path),
                },
                "dimensions": seed_dimensions,
            }
        )

    exact_balanced_mean = summarize_metric_rows(metric_rows[384])[
        "balanced_score"
    ]["mean"]
    aggregate_dimensions: Dict[str, Any] = {}
    retentions: Dict[int, float] = {}

    for dim in dimensions:
        metric_summary = summarize_metric_rows(metric_rows[dim])
        fidelity_summary = average_diagnostics(
            fidelity_rows[dim], args.fidelity_topk
        )
        balanced_mean = float(metric_summary["balanced_score"]["mean"])
        retention = float(balanced_mean / exact_balanced_mean)
        retentions[dim] = retention
        aggregate_dimensions[str(dim)] = {
            "metrics": metric_summary,
            "fidelity": fidelity_summary,
            "balanced_retention_vs_384d": retention,
            "storage_ratio": float(dim / 384.0),
            "storage_reduction": float(1.0 - dim / 384.0),
            "passes_quality_floor": bool(
                retention >= args.quality_floor - 1e-12
            ),
        }

    selected_dimension = select_smallest_passing_dimension(
        retentions, args.quality_floor
    )

    report = {
        "dataset": args.dataset,
        "seeds": seeds,
        "protocol": {
            "split": "validation",
            "dimensions": dimensions,
            "quality_floor": float(args.quality_floor),
            "selection_rule": (
                "Choose the smallest dimension whose three-seed mean "
                "Balanced Score retention versus exact 384D is at least "
                "the quality floor."
            ),
            "eval_batch_size": int(args.eval_batch_size),
            "fidelity_users": int(args.fidelity_users),
            "fidelity_items": int(args.fidelity_items),
            "fidelity_topk": int(args.fidelity_topk),
            "test_targets_used": False,
        },
        "per_seed": per_seed,
        "aggregate": {"dimensions": aggregate_dimensions},
        "selection": {
            "selected_dimension": int(selected_dimension),
            "selected_retention": float(retentions[selected_dimension]),
            "quality_floor": float(args.quality_floor),
            "passed": True,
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

    csv_path = Path(args.csv_output)
    if not csv_path.is_absolute():
        csv_path = project_root / csv_path
    write_csv(report, csv_path)

    print("\n" + "=" * 110)
    print("C²SIF DIMENSION PARETO SUMMARY")
    print("=" * 110)
    print(
        "C2SIF_DIMENSION_PARETO_SELECTION = {}".format(
            json.dumps(report["selection"], ensure_ascii=False)
        ),
        flush=True,
    )
    print("RESULT_SAVED =", output_path, flush=True)
    print("CSV_SAVED =", csv_path, flush=True)


if __name__ == "__main__":
    main()
