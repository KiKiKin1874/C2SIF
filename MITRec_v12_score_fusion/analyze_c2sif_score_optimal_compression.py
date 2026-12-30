#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
C²SIF Stage-5B: score-optimal bilinear compression sweep.

The exact Fixed-0.5 single-index representation has dimension 2d. Instead of
compressing both sides with one item-PCA projection, this script computes the
best rank-k approximation of the complete teacher score matrix U I^T without
materializing that matrix. It uses thin QR decompositions and an SVD of a
small (2d x 2d) core matrix:

    U = Q_u R_u, I = Q_i R_i
    R_u R_i^T = A S B^T
    U_k = Q_u A_k S_k^(1/2)
    I_k = Q_i B_k S_k^(1/2)

Then U_k I_k^T is the Frobenius-optimal rank-k approximation to U I^T.

This script uses train/validation data only. It performs no training and never
reads test targets or test masks.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

METRICS = ("recall@10", "recall@20", "ndcg@10", "ndcg@20")


def _canonicalize_svd_pair(left: torch.Tensor, right: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve paired SVD sign ambiguity deterministically."""
    left = left.clone()
    right = right.clone()
    for column in range(left.shape[1]):
        pivot = int(torch.argmax(torch.abs(left[:, column])).item())
        if float(left[pivot, column]) < 0.0:
            left[:, column].mul_(-1.0)
            right[:, column].mul_(-1.0)
    return left, right


@torch.no_grad()
def score_optimal_decomposition(
    user_full: np.ndarray,
    item_full: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Compute reusable QR/SVD factors for score-optimal low-rank embeddings."""
    user_full = np.asarray(user_full, dtype=np.float32)
    item_full = np.asarray(item_full, dtype=np.float32)
    if user_full.ndim != 2 or item_full.ndim != 2:
        raise ValueError("user_full and item_full must be rank-2 arrays")
    if user_full.shape[1] != item_full.shape[1]:
        raise ValueError("user/item full dimensions differ")

    users = torch.from_numpy(user_full).to(device)
    items = torch.from_numpy(item_full).to(device)
    q_user, r_user = torch.linalg.qr(users, mode="reduced")
    q_item, r_item = torch.linalg.qr(items, mode="reduced")
    core = r_user @ r_item.T
    left, singular, right_h = torch.linalg.svd(core, full_matrices=False)
    right = right_h.T
    left, right = _canonicalize_svd_pair(left, right)
    return {
        "q_user": q_user,
        "q_item": q_item,
        "left": left,
        "singular": singular,
        "right": right,
    }


@torch.no_grad()
def materialize_score_optimal_embeddings(
    decomposition: Mapping[str, torch.Tensor],
    target_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    singular = decomposition["singular"]
    target_dim = int(target_dim)
    if target_dim <= 0 or target_dim > int(singular.numel()):
        raise ValueError("target_dim is outside the available score rank")
    root = torch.sqrt(torch.clamp(singular[:target_dim], min=0.0))
    user = decomposition["q_user"] @ (decomposition["left"][:, :target_dim] * root)
    item = decomposition["q_item"] @ (decomposition["right"][:, :target_dim] * root)
    return user.contiguous(), item.contiguous()


@torch.no_grad()
def score_optimal_factorization(
    user_full: np.ndarray,
    item_full: np.ndarray,
    target_dim: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Convenience wrapper used by self-tests and small standalone callers."""
    factors = score_optimal_decomposition(user_full, item_full, device)
    user, item = materialize_score_optimal_embeddings(factors, target_dim)
    return (
        user.cpu().numpy().astype(np.float32),
        item.cpu().numpy().astype(np.float32),
        factors["singular"].cpu().numpy().astype(np.float64).tolist(),
    )


def metric_ratio(method: Mapping[str, float], baseline: Mapping[str, float]) -> dict[str, float]:
    result: dict[str, float] = {}
    for key in (*METRICS, "balanced_score"):
        denominator = max(abs(float(baseline[key])), 1e-15)
        result[key] = float(method[key]) / denominator
    return result


def metric_delta(method: Mapping[str, float], baseline: Mapping[str, float]) -> dict[str, float]:
    return {
        key: float(method[key]) - float(baseline[key])
        for key in (*METRICS, "balanced_score")
    }


def select_smallest_passing_dimension(rows: Sequence[Mapping[str, Any]]) -> Optional[Mapping[str, Any]]:
    passing = [row for row in rows if bool(row.get("passes_quality_floor", False))]
    if not passing:
        return None
    return min(passing, key=lambda row: int(row["target_dim"]))


def parse_dimensions(raw: str, maximum: int) -> list[int]:
    values: list[int] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        value = int(token)
        if value <= 0 or value > maximum:
            raise ValueError("Every target dimension must be in [1, {}]".format(maximum))
        if value not in values:
            values.append(value)
    if not values:
        raise ValueError("No target dimensions were supplied")
    return sorted(values)


def efficiency_row(
    target_dim: int,
    exact_dim: int,
    num_users: int,
    num_items: int,
    dtype_bytes: int = 4,
) -> dict[str, Any]:
    ratio = float(target_dim / exact_dim)
    return {
        "target_dim": int(target_dim),
        "exact_dim": int(exact_dim),
        "item_index_count": 1,
        "item_storage_ratio_vs_exact_2d": ratio,
        "item_storage_reduction_vs_exact_2d": float(1.0 - ratio),
        "dot_product_dimension_ratio_vs_exact_2d": ratio,
        "estimated_dot_product_reduction_vs_exact_2d": float(1.0 - ratio),
        "compressed_item_index_bytes": int(num_items * target_dim * dtype_bytes),
        "exact_item_index_bytes": int(num_items * exact_dim * dtype_bytes),
        "compressed_total_embedding_bytes": int((num_users + num_items) * target_dim * dtype_bytes),
        "exact_total_embedding_bytes": int((num_users + num_items) * exact_dim * dtype_bytes),
    }


def run_selftest() -> None:
    rng = np.random.default_rng(123)
    users = rng.normal(size=(9, 5)).astype(np.float32)
    items = rng.normal(size=(7, 5)).astype(np.float32)
    full_user, full_item, spectrum = score_optimal_factorization(
        users, items, target_dim=5, device=torch.device("cpu")
    )
    np.testing.assert_allclose(full_user @ full_item.T, users @ items.T, rtol=2e-4, atol=2e-4)
    assert len(spectrum) == 5

    rank3_user, rank3_item, _ = score_optimal_factorization(
        users, items, target_dim=3, device=torch.device("cpu")
    )
    scores = users @ items.T
    left, singular, right_t = np.linalg.svd(scores, full_matrices=False)
    expected = (left[:, :3] * singular[:3]) @ right_t[:3]
    np.testing.assert_allclose(rank3_user @ rank3_item.T, expected, rtol=3e-4, atol=3e-4)

    baseline = {
        "recall@10": 0.10,
        "recall@20": 0.20,
        "ndcg@10": 0.05,
        "ndcg@20": 0.08,
        "balanced_score": 0.10,
    }
    method = dict(baseline)
    method["balanced_score"] = 0.0997
    assert math.isclose(metric_ratio(method, baseline)["balanced_score"], 0.997)
    selected = select_smallest_passing_dimension([
        {"target_dim": 192, "passes_quality_floor": False},
        {"target_dim": 224, "passes_quality_floor": True},
    ])
    assert selected is not None and int(selected["target_dim"]) == 224
    print("C2SIF_SCORE_OPTIMAL_SELFTEST = PASS")


def resolve_path(raw: Optional[str], project_root: Path, fallback: Optional[Path] = None) -> Path:
    if raw is None:
        if fallback is None:
            raise ValueError("A required path was not supplied")
        path = fallback
    else:
        path = Path(raw)
        if not path.is_absolute():
            path = project_root / path
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("selftest", "analyze"), default="analyze")
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--dataset", choices=("sports", "clothing", "baby"), default="sports")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage2_result", default=None)
    parser.add_argument("--target_dims", default="192,224,256,288,320")
    parser.add_argument("--quality_tolerance", type=float, default=0.005)
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument(
        "--output",
        default=(
            "formal_c2sif_stage5b_results/score_optimal/"
            "sports/seed42/c2sif_score_optimal_validation.json"
        ),
    )
    args = parser.parse_args()

    if args.mode == "selftest":
        run_selftest()
        return

    if not 0.0 < float(args.quality_tolerance) < 0.1:
        raise ValueError("quality_tolerance must be in (0, 0.1)")

    project_root = Path(args.project_root).resolve()
    default_stage2 = (
        project_root
        / "formal_c2drec_stage2b_results"
        / "kd02"
        / args.dataset
        / "seed{}".format(args.seed)
        / "c2drec_stage2_smoke.json"
    )
    stage2_path = resolve_path(args.stage2_result, project_root, default_stage2)
    with stage2_path.open("r", encoding="utf-8") as handle:
        stage2 = json.load(handle)
    if str(stage2.get("dataset")) != args.dataset or int(stage2.get("seed")) != args.seed:
        raise ValueError("Stage-2 dataset/seed does not match requested analysis")

    # Deferred imports preserve a lightweight selftest.
    import train_c2drec_stage2 as s2
    from MITRec.load_data import load_data
    from formal_dynamic_gate_fusion_v4_complementary import load_embeddings

    a0_path = resolve_path(str(stage2["a0_path"]), project_root)
    a3_path = resolve_path(str(stage2["a3_path"]), project_root)
    user_a0, item_a0 = load_embeddings(str(a0_path))
    user_a3, item_a3 = load_embeddings(str(a3_path))
    user_a0 = np.asarray(user_a0, dtype=np.float32)
    item_a0 = np.asarray(item_a0, dtype=np.float32)
    user_a3 = np.asarray(user_a3, dtype=np.float32)
    item_a3 = np.asarray(item_a3, dtype=np.float32)
    if user_a0.shape != user_a3.shape or item_a0.shape != item_a3.shape:
        raise ValueError("A0/A3 embedding shapes differ")
    if user_a0.shape[1] != item_a0.shape[1]:
        raise ValueError("User/item teacher dimensions differ")

    loaded = load_data(args.dataset)
    valid_user_items_dict = loaded[5]
    valid_mask_user_items_dict = loaded[6]
    num_users = int(loaded[9])
    num_items = int(loaded[10])
    if user_a0.shape[0] != num_users or item_a0.shape[0] != num_items:
        raise ValueError("Embedding counts do not match the dataset")

    exact_user = np.concatenate((0.5 * user_a0, 0.5 * user_a3), axis=1).astype(np.float32)
    exact_item = np.concatenate((item_a0, item_a3), axis=1).astype(np.float32)
    exact_dim = int(exact_user.shape[1])
    dimensions = parse_dimensions(args.target_dims, exact_dim)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 100)
    print("C²SIF Stage-5B: Score-Optimal Bilinear Compression Sweep")
    print("=" * 100)
    print("dataset =", args.dataset)
    print("seed =", args.seed)
    print("stage2_result =", stage2_path)
    print("a0_path =", a0_path)
    print("a3_path =", a3_path)
    print("exact_dimension =", exact_dim)
    print("target_dimensions =", dimensions)
    print("quality_floor =", 1.0 - args.quality_tolerance)
    print("device =", device)
    print("VALIDATION ONLY; TEST TARGETS AND TEST MASKS ARE NOT USED.", flush=True)

    fixed_metrics = s2.evaluate_embeddings(
        torch.from_numpy(exact_user),
        torch.from_numpy(exact_item),
        valid_user_items_dict,
        valid_mask_user_items_dict,
        device,
        args.eval_batch_size,
    )
    print("FIXED_0.5_EXACT_VALIDATION = {}".format(json.dumps(fixed_metrics, ensure_ascii=False)), flush=True)

    factors = score_optimal_decomposition(exact_user, exact_item, device)
    singular = factors["singular"]
    total_energy = float(torch.sum(singular.pow(2)).cpu())
    rows: list[dict[str, Any]] = []
    quality_floor = 1.0 - float(args.quality_tolerance)

    for target_dim in dimensions:
        compressed_user, compressed_item = materialize_score_optimal_embeddings(factors, target_dim)
        metrics = s2.evaluate_embeddings(
            compressed_user,
            compressed_item,
            valid_user_items_dict,
            valid_mask_user_items_dict,
            device,
            args.eval_batch_size,
        )
        ratios = metric_ratio(metrics, fixed_metrics)
        deltas = metric_delta(metrics, fixed_metrics)
        floor_wins = sum(ratios[key] >= quality_floor - 1e-12 for key in METRICS)
        captured_energy = float(torch.sum(singular[:target_dim].pow(2)).cpu())
        efficiency = efficiency_row(target_dim, exact_dim, num_users, num_items)
        row = {
            "target_dim": int(target_dim),
            "metrics": metrics,
            "delta_vs_fixed_0.5": deltas,
            "ratio_vs_fixed_0.5": ratios,
            "quality_floor": quality_floor,
            "metric_floor_wins": int(floor_wins),
            "balanced_within_floor": bool(ratios["balanced_score"] >= quality_floor - 1e-12),
            "at_least_three_metrics_within_floor": bool(floor_wins >= 3),
            "passes_quality_floor": bool(
                ratios["balanced_score"] >= quality_floor - 1e-12 and floor_wins >= 3
            ),
            "score_frobenius_energy_retained": (
                float(captured_energy / total_energy) if total_energy > 0.0 else 1.0
            ),
            "efficiency": efficiency,
        }
        rows.append(row)
        print("C2SIF_SCORE_OPTIMAL_DIM = {}".format(json.dumps(row, ensure_ascii=False)), flush=True)

    selected = select_smallest_passing_dimension(rows)
    if selected is None:
        recommendation = {
            "status": "NO_DIMENSION_PASSED",
            "selected_target_dim": None,
            "next_step": (
                "Do not evaluate test. Add supervised residual adaptation on top of the best validation Pareto point."
            ),
        }
    else:
        selected_efficiency = selected["efficiency"]
        recommendation = {
            "status": "QUALITY_EFFICIENCY_PARETO_FOUND",
            "selected_target_dim": int(selected["target_dim"]),
            "validation_quality_ratio": float(selected["ratio_vs_fixed_0.5"]["balanced_score"]),
            "item_storage_reduction": float(selected_efficiency["item_storage_reduction_vs_exact_2d"]),
            "dot_product_reduction": float(selected_efficiency["estimated_dot_product_reduction_vs_exact_2d"]),
            "next_step": (
                "Freeze this dimension, add the user-level complementarity adapter on validation, then replicate seeds 999 and 2024 before one final test evaluation."
            ),
        }

    report = {
        "dataset": args.dataset,
        "seed": int(args.seed),
        "protocol": {
            "split": "validation",
            "test_used": False,
            "quality_tolerance": float(args.quality_tolerance),
            "quality_floor": quality_floor,
            "compression": "Frobenius-optimal rank-k approximation of the exact Fixed-0.5 score matrix via QR/SVD core factorization",
        },
        "paths": {
            "stage2_result": str(stage2_path),
            "a0_path": str(a0_path),
            "a3_path": str(a3_path),
        },
        "fixed_0.5_exact_validation": fixed_metrics,
        "target_dimensions": dimensions,
        "results": rows,
        "recommendation": recommendation,
    }

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = project_root / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("C2SIF_SCORE_OPTIMAL_RECOMMENDATION = {}".format(json.dumps(recommendation, ensure_ascii=False)), flush=True)
    print("RESULT_SAVED =", output_path, flush=True)


if __name__ == "__main__":
    main()
