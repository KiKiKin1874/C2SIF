#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
C²DRec Stage-1B: relative-confidence teacher-state analysis.

Why this script exists
----------------------
The first strict analysis defined an expert-specific sample only when one
teacher had a positive pairwise margin and the other teacher had a non-positive
margin. For the current A0/A3 pair this condition is too strict: both teachers
usually rank the positive above a sampled hard negative, even though one may be
substantially more confident than the other.

This script therefore measures *relative teacher dominance* on training
triples only:

  Consensus   : both teachers are reliable and their normalized margins are close.
  A0-dominant : A0 is reliable and exceeds A3 by at least delta.
  A3-dominant : A3 is reliable and exceeds A0 by at least delta.
  Uncertain   : all remaining samples.

No validation/test target is used to construct or select these states.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from analyze_c2drec_teacher_states import (
    GROUP_NAMES,
    batched_teacher_margins,
    build_forbidden_sets,
    discover_embedding_path,
    robust_zero_scale,
    sample_unseen_pool,
    summarize_vector,
)

STATE_NAMES = ("consensus", "a0_dominant", "a3_dominant", "uncertain")
DEFAULT_GAPS = (0.10, 0.25, 0.50, 0.75, 1.00)


def parse_gaps(raw: str) -> tuple[float, ...]:
    values: list[float] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        value = float(token)
        if value <= 0:
            raise ValueError("all gap thresholds must be positive")
        values.append(value)
    if not values:
        raise ValueError("at least one gap threshold is required")
    return tuple(sorted(set(values)))


def classify_relative_states(z0: np.ndarray, z3: np.ndarray, delta: float) -> np.ndarray:
    """Return 0=consensus, 1=A0-dominant, 2=A3-dominant, 3=uncertain."""
    z0 = np.asarray(z0, dtype=np.float64)
    z3 = np.asarray(z3, dtype=np.float64)
    if z0.shape != z3.shape:
        raise ValueError("z0 and z3 must have identical shapes")
    if delta <= 0:
        raise ValueError("delta must be positive")

    reliable0 = z0 > 0.0
    reliable3 = z3 > 0.0
    gap = z0 - z3

    states = np.full(z0.shape, 3, dtype=np.int8)
    consensus = reliable0 & reliable3 & (np.abs(gap) < delta)
    a0_dominant = reliable0 & (gap >= delta)
    a3_dominant = reliable3 & (gap <= -delta)

    states[consensus] = 0
    states[a0_dominant] = 1
    states[a3_dominant] = 2
    return states


def summarize_states(
    states: np.ndarray,
    positive_groups: np.ndarray,
    user_groups: np.ndarray,
) -> dict[str, Any]:
    states = np.asarray(states, dtype=np.int8)
    total = int(states.size)

    def summarize_mask(base_mask: np.ndarray) -> dict[str, Any]:
        count_total = int(base_mask.sum())
        row: dict[str, Any] = {"count": count_total}
        for state_id, state_name in enumerate(STATE_NAMES):
            count = int(np.sum(base_mask & (states == state_id)))
            row[state_name] = {
                "count": count,
                "rate": float(count / max(count_total, 1)),
            }
        return row

    overall_mask = np.ones(total, dtype=bool)
    by_item_group = {
        group_name: summarize_mask(positive_groups == group_id)
        for group_id, group_name in enumerate(GROUP_NAMES)
    }
    by_user_group = {
        group_name: summarize_mask(user_groups == group_id)
        for group_id, group_name in enumerate(("low", "mid", "high"))
    }
    return {
        "overall": summarize_mask(overall_mask),
        "by_positive_item_group": by_item_group,
        "by_user_activity_group": by_user_group,
    }


def choose_recommended_row(
    rows: list[dict[str, Any]],
    min_dominant_count: int,
    min_consensus_rate: float,
    min_total_dominant_rate: float,
) -> dict[str, Any]:
    eligible: list[dict[str, Any]] = []
    for row in rows:
        overall = row["states"]["overall"]
        total_dominant_rate = (
            float(overall["a0_dominant"]["rate"])
            + float(overall["a3_dominant"]["rate"])
        )
        if (
            int(overall["a0_dominant"]["count"]) >= min_dominant_count
            and int(overall["a3_dominant"]["count"]) >= min_dominant_count
            and float(overall["consensus"]["rate"]) >= min_consensus_rate
            and total_dominant_rate >= min_total_dominant_rate
        ):
            eligible.append(row)

    if eligible:
        # Prefer the largest reliable gap: stronger teacher separation with
        # enough samples retained for both directions.
        return max(eligible, key=lambda row: float(row["delta"]))

    # Diagnostic fallback: maximize the smaller directional state count.
    return max(
        rows,
        key=lambda row: (
            min(
                int(row["states"]["overall"]["a0_dominant"]["count"]),
                int(row["states"]["overall"]["a3_dominant"]["count"]),
            ),
            int(row["states"]["overall"]["a0_dominant"]["count"])
            + int(row["states"]["overall"]["a3_dominant"]["count"]),
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="sports", choices=("sports", "clothing", "baby"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--a0_path", default=None)
    parser.add_argument("--a3_path", default=None)
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--max_samples", type=int, default=30000)
    parser.add_argument("--pool_size", type=int, default=64)
    parser.add_argument("--chunk_size", type=int, default=512)
    parser.add_argument(
        "--gaps",
        default=",".join(str(x) for x in DEFAULT_GAPS),
        help="comma-separated normalized teacher-margin gap thresholds",
    )
    parser.add_argument("--min_dominant_count", type=int, default=500)
    parser.add_argument("--min_consensus_rate", type=float, default=0.10)
    parser.add_argument("--min_total_dominant_rate", type=float, default=0.05)
    parser.add_argument("--output_dir", default="formal_c2drec_relative_state_results")
    args = parser.parse_args()

    if args.max_samples <= 0:
        raise ValueError("--max_samples must be positive")
    if args.pool_size < 2:
        raise ValueError("--pool_size must be at least 2")
    if args.chunk_size <= 0:
        raise ValueError("--chunk_size must be positive")
    if args.min_dominant_count <= 0:
        raise ValueError("--min_dominant_count must be positive")

    gaps = parse_gaps(args.gaps)
    project_root = Path(args.project_root).resolve()
    a0_path = args.a0_path or discover_embedding_path(project_root, args.dataset, args.seed, "a0_path")
    a3_path = args.a3_path or discover_embedding_path(project_root, args.dataset, args.seed, "a3_path")

    from MITRec.load_data import load_data
    from formal_dynamic_gate_fusion_v4_complementary import build_group_info, load_embeddings

    print("=" * 100)
    print("C²DRec Stage-1B Relative-Confidence Teacher-State Analysis")
    print("=" * 100)
    print("dataset =", args.dataset)
    print("seed =", args.seed)
    print("a0_path =", a0_path)
    print("a3_path =", a3_path)
    print("TRAIN INTERACTIONS ONLY: validation/test targets are not used.", flush=True)

    user_a0, item_a0 = load_embeddings(a0_path)
    user_a3, item_a3 = load_embeddings(a3_path)
    user_a0 = np.asarray(user_a0, dtype=np.float32)
    item_a0 = np.asarray(item_a0, dtype=np.float32)
    user_a3 = np.asarray(user_a3, dtype=np.float32)
    item_a3 = np.asarray(item_a3, dtype=np.float32)

    (
        train_edges,
        _valid_edges,
        _test_edges,
        train_user_items_dict,
        _train_mask_user_items_dict,
        _valid_user_items_dict,
        _valid_mask_user_items_dict,
        _test_user_items_dict,
        _test_mask_user_items_dict,
        num_users,
        num_items,
        _v_feat,
        _t_feat,
    ) = load_data(args.dataset)

    if user_a0.shape != user_a3.shape or item_a0.shape != item_a3.shape:
        raise ValueError("A0/A3 embedding shapes differ")
    if user_a0.shape[0] != num_users or item_a0.shape[0] != num_items:
        raise ValueError("embedding and dataset user/item counts do not match")

    train_edges = np.asarray(train_edges, dtype=np.int64)
    rng = np.random.default_rng(args.seed)
    sample_count = min(int(args.max_samples), int(train_edges.shape[0]))
    selected = rng.choice(train_edges.shape[0], size=sample_count, replace=False)
    sampled_edges = train_edges[selected]
    users = sampled_edges[:, 0]
    positives = sampled_edges[:, 1]

    forbidden = build_forbidden_sets(train_user_items_dict, num_users)
    candidate_pool = sample_unseen_pool(
        users=users,
        num_items=num_items,
        forbidden=forbidden,
        pool_size=args.pool_size,
        rng=rng,
    )

    group_info = build_group_info(train_edges, num_users, num_items)
    positive_groups = np.asarray(group_info["item_group"], dtype=np.int64)[positives]

    user_degree = np.bincount(train_edges[:, 0], minlength=num_users)
    q50 = float(np.quantile(user_degree, 0.50))
    q90 = float(np.quantile(user_degree, 0.90))
    sampled_user_degree = user_degree[users]
    user_groups = np.where(
        sampled_user_degree <= q50,
        0,
        np.where(sampled_user_degree <= q90, 1, 2),
    ).astype(np.int64)

    margins = batched_teacher_margins(
        users=users,
        positives=positives,
        candidate_pool=candidate_pool,
        user_a0=user_a0,
        item_a0=item_a0,
        user_a3=user_a3,
        item_a3=item_a3,
        chunk_size=args.chunk_size,
    )

    all_results: dict[str, Any] = {}
    recommended_by_mode: dict[str, Any] = {}

    for mode, (margin0, margin3) in margins.items():
        scale0 = robust_zero_scale(margin0)
        scale3 = robust_zero_scale(margin3)
        z0 = margin0 / scale0
        z3 = margin3 / scale3
        gap = z0 - z3

        rows: list[dict[str, Any]] = []
        for delta in gaps:
            states = classify_relative_states(z0, z3, delta)
            row = {
                "delta": float(delta),
                "states": summarize_states(states, positive_groups, user_groups),
            }
            rows.append(row)
            print(
                f"C2DREC_RELATIVE_STATE_ROW mode={mode} delta={delta:.2f} = "
                + json.dumps(row, ensure_ascii=False),
                flush=True,
            )

        recommended = choose_recommended_row(
            rows,
            min_dominant_count=args.min_dominant_count,
            min_consensus_rate=args.min_consensus_rate,
            min_total_dominant_rate=args.min_total_dominant_rate,
        )
        overall = recommended["states"]["overall"]
        total_dominant_rate = (
            float(overall["a0_dominant"]["rate"])
            + float(overall["a3_dominant"]["rate"])
        )
        summary = {
            "delta": float(recommended["delta"]),
            "consensus_rate": float(overall["consensus"]["rate"]),
            "a0_dominant_rate": float(overall["a0_dominant"]["rate"]),
            "a3_dominant_rate": float(overall["a3_dominant"]["rate"]),
            "uncertain_rate": float(overall["uncertain"]["rate"]),
            "a0_dominant_count": int(overall["a0_dominant"]["count"]),
            "a3_dominant_count": int(overall["a3_dominant"]["count"]),
            "total_dominant_rate": float(total_dominant_rate),
            "direction_imbalance_ratio": float(
                max(
                    int(overall["a0_dominant"]["count"]),
                    int(overall["a3_dominant"]["count"]),
                )
                / max(
                    min(
                        int(overall["a0_dominant"]["count"]),
                        int(overall["a3_dominant"]["count"]),
                    ),
                    1,
                )
            ),
        }
        recommended_by_mode[mode] = summary
        all_results[mode] = {
            "margin_a0": summarize_vector(margin0),
            "margin_a3": summarize_vector(margin3),
            "normalized_gap": summarize_vector(gap),
            "margin_correlation": float(np.corrcoef(margin0, margin3)[0, 1]),
            "rows": rows,
            "recommended": recommended,
        }
        print(
            f"C2DREC_RELATIVE_RECOMMENDED_{mode.upper()} = "
            + json.dumps(summary, ensure_ascii=False),
            flush=True,
        )

    primary = recommended_by_mode["hard_union"]
    enough_a0 = primary["a0_dominant_count"] >= args.min_dominant_count
    enough_a3 = primary["a3_dominant_count"] >= args.min_dominant_count
    enough_consensus = primary["consensus_rate"] >= args.min_consensus_rate
    enough_total = primary["total_dominant_rate"] >= args.min_total_dominant_rate

    decision = {
        "primary_mode": "hard_union",
        "checks": {
            "enough_a0_dominant": bool(enough_a0),
            "enough_a3_dominant": bool(enough_a3),
            "enough_consensus": bool(enough_consensus),
            "dominant_states_nontrivial": bool(enough_total),
        },
        "passed_all": bool(enough_a0 and enough_a3 and enough_consensus and enough_total),
        "interpretation": (
            "Pass means the A0/A3 pair provides enough relative-confidence states "
            "for conditional distillation. It does not yet prove recommendation gains."
        ),
        "next_step_if_pass": (
            "Train Average-KD and relative-confidence C²DRec on the same student backbone."
        ),
        "next_step_if_fail": (
            "The current teacher pair is too similar even under relative confidence; "
            "choose a more diverse teacher or use modality-specific teachers."
        ),
    }

    result = {
        "dataset": args.dataset,
        "seed": int(args.seed),
        "a0_path": a0_path,
        "a3_path": a3_path,
        "protocol": {
            "sampled_train_edges": int(sample_count),
            "negative_pool_size": int(args.pool_size),
            "gaps": list(gaps),
            "validation_test_targets_used": False,
            "state_definition": "relative normalized teacher-margin dominance",
        },
        "results": all_results,
        "recommended_by_mode": recommended_by_mode,
        "decision": decision,
    }

    output_dir = Path(args.output_dir) / args.dataset / f"seed{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "c2drec_relative_teacher_states.json"
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print("C2DREC_RELATIVE_STATE_SUMMARY = " + json.dumps(recommended_by_mode, ensure_ascii=False))
    print("C2DREC_RELATIVE_STAGE1_DECISION = " + json.dumps(decision, ensure_ascii=False))
    print("RESULT_SAVED =", output_path)


if __name__ == "__main__":
    main()
