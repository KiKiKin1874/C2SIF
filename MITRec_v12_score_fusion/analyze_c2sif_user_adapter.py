#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
C²SIF Stage-5C: reliability-shrunk user-level complementarity adapter.

This script freezes the Stage-5B score-optimal target dimension and evaluates a
small validation-only family of user-adaptive fusion weights. The adapter uses
only training hard-union evidence:

    alpha_u = 0.5 + epsilon * r_u

where r_u is a confidence-weighted A0-vs-A3 dominance direction with empirical-
Bayes count shrinkage. The adaptive query is projected into the already frozen
score-optimal single-index space, so deployment remains one item index and one
inner product.

No test targets or test masks are read.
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
STATE_NAMES = ("consensus", "a0_dominant", "a3_dominant", "uncertain")


def _canonicalize_svd_pair(
    left: torch.Tensor,
    right: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    left = left.clone()
    right = right.clone()
    for column in range(left.shape[1]):
        pivot = int(torch.argmax(torch.abs(left[:, column])).item())
        if float(left[pivot, column]) < 0.0:
            left[:, column].mul_(-1.0)
            right[:, column].mul_(-1.0)
    return left, right


@torch.no_grad()
def score_optimal_with_query_projection(
    user_full: np.ndarray,
    item_full: np.ndarray,
    target_dim: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Factorize fixed scores and return a projection valid for any query."""
    user_full = np.asarray(user_full, dtype=np.float32)
    item_full = np.asarray(item_full, dtype=np.float32)
    if user_full.ndim != 2 or item_full.ndim != 2:
        raise ValueError("user_full and item_full must be rank-2")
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

    target_dim = int(target_dim)
    if target_dim <= 0 or target_dim > int(singular.numel()):
        raise ValueError("target_dim outside available score rank")

    singular_k = torch.clamp(singular[:target_dim], min=1e-12)
    root = torch.sqrt(singular_k)
    inverse_root = torch.rsqrt(singular_k)
    user_embeddings = q_user @ (left[:, :target_dim] * root)
    item_embeddings = q_item @ (right[:, :target_dim] * root)
    query_projection = r_item.T @ (right[:, :target_dim] * inverse_root)

    return {
        "user_embeddings": user_embeddings.contiguous(),
        "item_embeddings": item_embeddings.contiguous(),
        "query_projection": query_projection.contiguous(),
        "singular": singular,
    }


def aggregate_user_preference(
    users: np.ndarray,
    z0: np.ndarray,
    z3: np.ndarray,
    states: np.ndarray,
    num_users: int,
    delta: float,
    tau: float,
    evidence_cap: float = 4.0,
) -> np.ndarray:
    """Build a reliability-shrunk signed teacher preference for each user.

    Positive values prefer A0 and negative values prefer A3. Evidence comes
    only from dominant states and is weighted by the normalized margin gap.
    """
    users = np.asarray(users, dtype=np.int64)
    z0 = np.asarray(z0, dtype=np.float32)
    z3 = np.asarray(z3, dtype=np.float32)
    states = np.asarray(states, dtype=np.int64)
    if not (users.shape == z0.shape == z3.shape == states.shape):
        raise ValueError("users/z0/z3/states must have identical shapes")
    if delta <= 0.0 or tau < 0.0 or evidence_cap <= 0.0:
        raise ValueError("delta/evidence_cap must be positive and tau nonnegative")

    gap = z0 - z3
    dominant = (states == 1) | (states == 2)
    strength = np.minimum(np.abs(gap) / float(delta), float(evidence_cap))
    signed = np.where(states == 1, strength, np.where(states == 2, -strength, 0.0))
    signed = np.where(dominant, signed, 0.0).astype(np.float64)
    absolute = np.where(dominant, strength, 0.0).astype(np.float64)

    numerator = np.bincount(users, weights=signed, minlength=num_users).astype(np.float64)
    denominator = np.bincount(users, weights=absolute, minlength=num_users).astype(np.float64)
    counts = np.bincount(users, weights=dominant.astype(np.float64), minlength=num_users)

    direction = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 0.0,
    )
    shrinkage = counts / (counts + float(tau))
    preference = np.clip(direction * shrinkage, -1.0, 1.0)
    return preference.astype(np.float32)


def build_adaptive_alpha(preference: np.ndarray, alpha_range: float) -> np.ndarray:
    if alpha_range < 0.0 or alpha_range >= 0.5:
        raise ValueError("alpha_range must be in [0, 0.5)")
    preference = np.asarray(preference, dtype=np.float32)
    return np.clip(0.5 + float(alpha_range) * preference, 0.0, 1.0).astype(np.float32)


def parse_float_list(raw: str, allow_zero: bool = True) -> list[float]:
    result = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        value = float(token)
        if value < 0.0 or (not allow_zero and value <= 0.0):
            raise ValueError("Invalid list value: {}".format(value))
        if value not in result:
            result.append(value)
    if not result:
        raise ValueError("No values supplied")
    return sorted(result)


def metric_ratio(method: Mapping[str, float], baseline: Mapping[str, float]) -> dict[str, float]:
    result = {}
    for key in list(METRICS) + ["balanced_score"]:
        result[key] = float(method[key]) / max(abs(float(baseline[key])), 1e-15)
    return result


def metric_delta(method: Mapping[str, float], baseline: Mapping[str, float]) -> dict[str, float]:
    return {
        key: float(method[key]) - float(baseline[key])
        for key in list(METRICS) + ["balanced_score"]
    }


def select_adapter_candidate(rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    if not rows:
        raise ValueError("No adapter candidates")
    return max(
        rows,
        key=lambda row: (
            float(row["metrics"]["balanced_score"]),
            -float(row["alpha_range"]),
            -float(row["tau"]),
        ),
    )


def resolve_path(raw: Optional[str], project_root: Path, fallback: Optional[Path] = None) -> Path:
    path = fallback if raw is None else Path(raw)
    if path is None:
        raise ValueError("Required path missing")
    if not path.is_absolute():
        path = project_root / path
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def alpha_summary(alpha: np.ndarray, preference: np.ndarray) -> dict[str, Any]:
    alpha = np.asarray(alpha, dtype=np.float32)
    preference = np.asarray(preference, dtype=np.float32)
    positive = preference > 1e-8
    negative = preference < -1e-8
    neutral = ~(positive | negative)

    def group(mask: np.ndarray) -> dict[str, Any]:
        count = int(mask.sum())
        if count == 0:
            return {"count": 0, "mean_alpha": None, "std_alpha": None}
        return {
            "count": count,
            "mean_alpha": float(alpha[mask].mean()),
            "std_alpha": float(alpha[mask].std()),
        }

    return {
        "all_users": {
            "count": int(alpha.size),
            "mean": float(alpha.mean()),
            "std": float(alpha.std()),
            "min": float(alpha.min()),
            "max": float(alpha.max()),
        },
        "a0_preferred_users": group(positive),
        "a3_preferred_users": group(negative),
        "neutral_users": group(neutral),
        "directional_separation": (
            float(alpha[positive].mean() - alpha[negative].mean())
            if bool(positive.any()) and bool(negative.any())
            else 0.0
        ),
        "preference_nonzero_rate": float(np.mean(np.abs(preference) > 1e-8)),
    }


def run_selftest() -> None:
    rng = np.random.default_rng(7)
    users = rng.normal(size=(13, 6)).astype(np.float32)
    items = rng.normal(size=(10, 6)).astype(np.float32)
    factors = score_optimal_with_query_projection(users, items, 4, torch.device("cpu"))
    projected = torch.from_numpy(users) @ factors["query_projection"]
    torch.testing.assert_close(projected, factors["user_embeddings"], rtol=3e-4, atol=3e-4)

    sample_users = np.array([0, 0, 0, 1, 1, 2], dtype=np.int64)
    z0 = np.array([1.2, 1.1, 0.9, 1.0, 0.1, 0.2], dtype=np.float32)
    z3 = np.array([0.1, 0.2, 0.3, 0.1, 1.0, 0.1], dtype=np.float32)
    states = np.array([1, 1, 1, 1, 2, 3], dtype=np.int64)
    preference = aggregate_user_preference(
        sample_users, z0, z3, states, 4, delta=0.25, tau=2.0
    )
    assert preference[0] > 0.4
    assert abs(float(preference[1])) < abs(float(preference[0]))
    assert preference[2] == 0.0 and preference[3] == 0.0
    alpha = build_adaptive_alpha(np.array([1.0, -1.0, 0.0], dtype=np.float32), 0.12)
    np.testing.assert_allclose(alpha, [0.62, 0.38, 0.5], atol=1e-7)
    print("C2SIF_STAGE5C_SELFTEST = PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("selftest", "analyze"), default="analyze")
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--dataset", choices=("sports", "clothing", "baby"), default="sports")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage2_result", default=None)
    parser.add_argument("--target_dim", type=int, default=288)
    parser.add_argument("--max_samples", type=int, default=15000)
    parser.add_argument("--alpha_ranges", default="0,0.025,0.05,0.075,0.10,0.15")
    parser.add_argument("--taus", default="2,5,10,20")
    parser.add_argument("--evidence_cap", type=float, default=4.0)
    parser.add_argument("--quality_tolerance", type=float, default=0.005)
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument(
        "--output",
        default=(
            "formal_c2sif_stage5c_results/user_adapter/"
            "sports/seed42/c2sif_user_adapter_validation.json"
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
        raise ValueError("Stage-2 dataset/seed mismatch")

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

    loaded = load_data(args.dataset)
    train_edges = np.asarray(loaded[0], dtype=np.int64)
    train_user_items_dict = loaded[3]
    valid_user_items_dict = loaded[5]
    valid_mask_user_items_dict = loaded[6]
    num_users = int(loaded[9])
    num_items = int(loaded[10])
    if user_a0.shape[0] != num_users or item_a0.shape[0] != num_items:
        raise ValueError("Embedding counts do not match dataset")

    delta = float(stage2["config"]["delta"])
    pool_size = int(stage2["config"]["pool_size"])
    max_samples = min(int(args.max_samples), int(train_edges.shape[0]))
    alpha_ranges = parse_float_list(args.alpha_ranges, allow_zero=True)
    taus = parse_float_list(args.taus, allow_zero=True)

    exact_user = np.concatenate((0.5 * user_a0, 0.5 * user_a3), axis=1).astype(np.float32)
    exact_item = np.concatenate((item_a0, item_a3), axis=1).astype(np.float32)
    adaptive_query_source = np.concatenate((user_a0, user_a3), axis=1).astype(np.float32)
    exact_dim = int(exact_user.shape[1])
    if args.target_dim <= 0 or args.target_dim > exact_dim:
        raise ValueError("target_dim must be in [1, exact_dim]")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 100)
    print("C²SIF Stage-5C: Reliability-Shrunk User Complementarity Adapter")
    print("=" * 100)
    print("dataset =", args.dataset)
    print("seed =", args.seed)
    print("target_dim =", args.target_dim)
    print("alpha_ranges =", alpha_ranges)
    print("taus =", taus)
    print("TRAIN/VALIDATION ONLY; TEST TARGETS AND TEST MASKS ARE NOT USED.", flush=True)

    samples = s2.build_hard_union_samples(
        train_edges,
        train_user_items_dict,
        num_users,
        num_items,
        user_a0,
        item_a0,
        user_a3,
        item_a3,
        max_samples=max_samples,
        pool_size=pool_size,
        chunk_size=512,
        seed=args.seed,
        delta=delta,
    )

    factors = score_optimal_with_query_projection(
        exact_user, exact_item, args.target_dim, device
    )
    fixed_compressed_user = factors["user_embeddings"]
    compressed_item = factors["item_embeddings"]
    query_projection = factors["query_projection"]

    fixed_exact_metrics = s2.evaluate_embeddings(
        torch.from_numpy(exact_user),
        torch.from_numpy(exact_item),
        valid_user_items_dict,
        valid_mask_user_items_dict,
        device,
        args.eval_batch_size,
    )
    fixed_compressed_metrics = s2.evaluate_embeddings(
        fixed_compressed_user,
        compressed_item,
        valid_user_items_dict,
        valid_mask_user_items_dict,
        device,
        args.eval_batch_size,
    )

    rows = []
    preference_cache = {}
    for tau in taus:
        preference = aggregate_user_preference(
            samples.users,
            samples.z0,
            samples.z3,
            samples.states,
            num_users=num_users,
            delta=delta,
            tau=tau,
            evidence_cap=args.evidence_cap,
        )
        preference_cache[tau] = preference
        for alpha_range in alpha_ranges:
            alpha = build_adaptive_alpha(preference, alpha_range)
            full_query = np.concatenate(
                (
                    alpha[:, None] * user_a0,
                    (1.0 - alpha[:, None]) * user_a3,
                ),
                axis=1,
            ).astype(np.float32)
            adaptive_user = torch.from_numpy(full_query).to(device) @ query_projection
            metrics = s2.evaluate_embeddings(
                adaptive_user,
                compressed_item,
                valid_user_items_dict,
                valid_mask_user_items_dict,
                device,
                args.eval_batch_size,
            )
            row = {
                "alpha_range": float(alpha_range),
                "tau": float(tau),
                "metrics": metrics,
                "delta_vs_fixed_compressed": metric_delta(metrics, fixed_compressed_metrics),
                "ratio_vs_fixed_exact": metric_ratio(metrics, fixed_exact_metrics),
                "alpha_summary": alpha_summary(alpha, preference),
            }
            rows.append(row)
            print("C2SIF_STAGE5C_CANDIDATE = {}".format(json.dumps(row, ensure_ascii=False)), flush=True)

    selected = dict(select_adapter_candidate(rows))
    selected_preference = preference_cache[float(selected["tau"])]
    selected_alpha = build_adaptive_alpha(selected_preference, float(selected["alpha_range"]))
    selected_summary = alpha_summary(selected_alpha, selected_preference)
    quality_floor = 1.0 - float(args.quality_tolerance)
    ratios = selected["ratio_vs_fixed_exact"]
    metric_floor_wins = sum(ratios[key] >= quality_floor - 1e-12 for key in METRICS)
    improvement = float(selected["metrics"]["balanced_score"]) - float(
        fixed_compressed_metrics["balanced_score"]
    )
    exact_dim_ratio = float(args.target_dim / exact_dim)
    checks = {
        "single_item_index": True,
        "item_storage_reduction_at_least_20_percent": exact_dim_ratio <= 0.8 + 1e-12,
        "dot_product_reduction_at_least_20_percent": exact_dim_ratio <= 0.8 + 1e-12,
        "balanced_within_99_5_percent_of_fixed_exact": ratios["balanced_score"] >= quality_floor - 1e-12,
        "at_least_three_metrics_within_99_5_percent": metric_floor_wins >= 3,
        "adapter_improves_fixed_compressed_validation": improvement > 1e-12,
        "adapter_is_nonconstant": float(selected_summary["all_users"]["std"]) >= 1e-4,
        "adapter_direction_is_consistent": float(selected_summary["directional_separation"]) > 0.0,
    }
    passed_adapter = bool(all(checks.values()))
    recommendation = {
        "selected_target_dim": int(args.target_dim),
        "selected_alpha_range": float(selected["alpha_range"]),
        "selected_tau": float(selected["tau"]),
        "quality_ratio_vs_fixed_exact": float(ratios["balanced_score"]),
        "balanced_delta_vs_fixed_compressed": improvement,
        "storage_reduction_vs_exact_2d": float(1.0 - exact_dim_ratio),
        "dot_product_reduction_vs_exact_2d": float(1.0 - exact_dim_ratio),
        "adapter_passed": passed_adapter,
        "next_step": (
            "Freeze the adapter and replicate validation on seeds 999 and 2024."
            if passed_adapter
            else "Keep the score-optimal 288D consolidation as the main method; do not force the user adapter. Replicate the frozen compression on seeds 999 and 2024."
        ),
    }

    report = {
        "dataset": args.dataset,
        "seed": int(args.seed),
        "protocol": {
            "split": "validation",
            "test_used": False,
            "target_dim_frozen_from_stage5b": int(args.target_dim),
            "adapter": "training-only confidence-weighted signed dominance with count shrinkage",
        },
        "paths": {
            "stage2_result": str(stage2_path),
            "a0_path": str(a0_path),
            "a3_path": str(a3_path),
        },
        "config": {
            "delta": delta,
            "pool_size": pool_size,
            "max_samples": max_samples,
            "target_dim": int(args.target_dim),
            "alpha_ranges": alpha_ranges,
            "taus": taus,
            "evidence_cap": float(args.evidence_cap),
            "quality_tolerance": float(args.quality_tolerance),
        },
        "fixed_0.5_exact_validation": fixed_exact_metrics,
        "fixed_0.5_score_optimal_compressed_validation": fixed_compressed_metrics,
        "candidates": rows,
        "selected": selected,
        "selected_alpha_summary": selected_summary,
        "decision": {
            "quality_floor": quality_floor,
            "metric_floor_wins": int(metric_floor_wins),
            "checks": checks,
            "passed_all": passed_adapter,
        },
        "recommendation": recommendation,
    }

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = project_root / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("C2SIF_STAGE5C_FIXED_EXACT = {}".format(json.dumps(fixed_exact_metrics, ensure_ascii=False)), flush=True)
    print("C2SIF_STAGE5C_FIXED_COMPRESSED = {}".format(json.dumps(fixed_compressed_metrics, ensure_ascii=False)), flush=True)
    print("C2SIF_STAGE5C_SELECTED = {}".format(json.dumps(selected, ensure_ascii=False)), flush=True)
    print("C2SIF_STAGE5C_DECISION = {}".format(json.dumps(report["decision"], ensure_ascii=False)), flush=True)
    print("C2SIF_STAGE5C_RECOMMENDATION = {}".format(json.dumps(recommendation, ensure_ascii=False)), flush=True)
    print("RESULT_SAVED =", output_path, flush=True)


if __name__ == "__main__":
    main()
