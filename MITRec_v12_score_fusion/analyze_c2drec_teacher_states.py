#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
C²DRec Stage-1: teacher complementarity-state analysis.

This script does NOT train a student and does NOT evaluate test recommendation
metrics. It uses fixed A0/A3 teacher embeddings and training interactions only
to answer whether conditional distillation has enough learnable states:

  Consensus    : both teachers rank the positive above the same negative.
  A0-specific  : A0 is confidently correct while A3 is non-positive.
  A3-specific  : A3 is confidently correct while A0 is non-positive.
  Uncertain    : all remaining cases.

To avoid the trivial situation where both teachers beat easy random negatives,
the script reports four negative-sampling views:

  random       : one random unseen training negative;
  hard_a0      : hardest candidate under A0 from a random candidate pool;
  hard_a3      : hardest candidate under A3 from the same pool;
  hard_union   : hardest candidate under max(z_A0, z_A3), exposing either
                 teacher's challenging negatives.

No validation/test target is used to define or select the states. Item
Tail/Mid/Head labels are computed from training interaction degrees via the
existing V4B helper, keeping the historical grouping protocol consistent.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np


STATE_NAMES = ("consensus", "a0_specific", "a3_specific", "uncertain")
GROUP_NAMES = ("tail", "mid", "head")
DEFAULT_THRESHOLDS = (0.0, 0.25, 0.5, 0.75, 1.0)


def discover_embedding_path(project_root: Path, dataset: str, seed: int, key: str) -> str:
    """Recover a0_path/a3_path from existing experiment logs."""
    patterns = (
        f"**/{dataset}/**/*seed{seed}*.log",
        f"**/{dataset}/seed{seed}/*.log",
        f"**/*{dataset}*seed{seed}*.log",
    )
    regex = re.compile(rf"^\s*{re.escape(key)}\s*=\s*(.+?)\s*$")
    seen: set[Path] = set()
    for pattern in patterns:
        for path in project_root.glob(pattern):
            if path in seen or not path.is_file():
                continue
            seen.add(path)
            try:
                lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
            except OSError:
                continue
            for line in lines:
                match = regex.match(line)
                if not match:
                    continue
                candidate = match.group(1).strip().strip("'\"")
                resolved = Path(candidate)
                if not resolved.is_absolute():
                    resolved = project_root / resolved
                if resolved.exists():
                    return str(resolved.resolve())
    raise FileNotFoundError(
        f"Could not auto-discover {key}. Pass --{key} explicitly."
    )


def robust_zero_scale(values: np.ndarray) -> float:
    """Robust positive scale around zero while preserving margin signs."""
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 1.0
    median_abs = float(np.median(np.abs(finite)))
    p75_abs = float(np.quantile(np.abs(finite), 0.75))
    std = float(np.std(finite))
    # Prefer median absolute magnitude; fall back safely for collapsed margins.
    scale = median_abs if median_abs > 1e-8 else p75_abs
    scale = scale if scale > 1e-8 else std
    return float(max(scale, 1e-8))


def parse_thresholds(raw: str) -> tuple[float, ...]:
    values: list[float] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        value = float(token)
        if value < 0:
            raise ValueError("thresholds must be non-negative")
        values.append(value)
    if not values:
        raise ValueError("at least one threshold is required")
    return tuple(sorted(set(values)))


def classify_states(z0: np.ndarray, z3: np.ndarray, tau: float) -> np.ndarray:
    """
    Return integer states: 0 consensus, 1 A0-specific, 2 A3-specific, 3 uncertain.

    Specific states follow the approved design: the preferred teacher must be
    confidently positive (>= tau), while the other teacher is non-positive.
    """
    z0 = np.asarray(z0)
    z3 = np.asarray(z3)
    if z0.shape != z3.shape:
        raise ValueError("z0 and z3 must have identical shapes")

    states = np.full(z0.shape, 3, dtype=np.int8)
    consensus = (z0 >= tau) & (z3 >= tau)
    a0_specific = (z0 >= tau) & (z3 <= 0.0) & ~consensus
    a3_specific = (z3 >= tau) & (z0 <= 0.0) & ~consensus
    states[consensus] = 0
    states[a0_specific] = 1
    states[a3_specific] = 2
    return states


def summarize_vector(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"count": 0}
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "p25": float(np.quantile(values, 0.25)),
        "median": float(np.median(values)),
        "p75": float(np.quantile(values, 0.75)),
        "p90": float(np.quantile(values, 0.90)),
        "max": float(np.max(values)),
    }


def summarize_states(
    states: np.ndarray,
    positive_groups: np.ndarray,
    user_groups: np.ndarray,
) -> dict[str, Any]:
    states = np.asarray(states, dtype=np.int8)
    total = int(states.size)
    overall: dict[str, Any] = {"count": total}
    for state_id, state_name in enumerate(STATE_NAMES):
        count = int(np.sum(states == state_id))
        overall[state_name] = {
            "count": count,
            "rate": float(count / max(total, 1)),
        }

    by_item_group: dict[str, Any] = {}
    for group_id, group_name in enumerate(GROUP_NAMES):
        mask = positive_groups == group_id
        group_total = int(mask.sum())
        row: dict[str, Any] = {"count": group_total}
        for state_id, state_name in enumerate(STATE_NAMES):
            count = int(np.sum((states == state_id) & mask))
            row[state_name] = {
                "count": count,
                "rate": float(count / max(group_total, 1)),
            }
        by_item_group[group_name] = row

    by_user_group: dict[str, Any] = {}
    user_names = ("low", "mid", "high")
    for group_id, group_name in enumerate(user_names):
        mask = user_groups == group_id
        group_total = int(mask.sum())
        row = {"count": group_total}
        for state_id, state_name in enumerate(STATE_NAMES):
            count = int(np.sum((states == state_id) & mask))
            row[state_name] = {
                "count": count,
                "rate": float(count / max(group_total, 1)),
            }
        by_user_group[group_name] = row

    return {
        "overall": overall,
        "by_positive_item_group": by_item_group,
        "by_user_activity_group": by_user_group,
    }


def build_forbidden_sets(
    train_user_items_dict: dict[int, Iterable[int]],
    num_users: int,
) -> list[set[int]]:
    return [set(int(x) for x in train_user_items_dict.get(u, [])) for u in range(num_users)]


def sample_unseen_pool(
    users: np.ndarray,
    num_items: int,
    forbidden: list[set[int]],
    pool_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample training-unseen item pools. Sparse datasets make rejection cheap."""
    users = np.asarray(users, dtype=np.int64)
    out = rng.integers(0, num_items, size=(users.size, pool_size), dtype=np.int64)
    for row, user_id in enumerate(users.tolist()):
        blocked = forbidden[user_id]
        if len(blocked) >= num_items:
            raise RuntimeError(f"user {user_id} has no unseen training item")
        for col in range(pool_size):
            candidate = int(out[row, col])
            attempts = 0
            while candidate in blocked:
                candidate = int(rng.integers(0, num_items))
                attempts += 1
                if attempts > 10000:
                    raise RuntimeError(
                        f"negative sampling failed for user {user_id}; "
                        "check item id range"
                    )
            out[row, col] = candidate
    return out


def batched_teacher_margins(
    users: np.ndarray,
    positives: np.ndarray,
    candidate_pool: np.ndarray,
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    user_a3: np.ndarray,
    item_a3: np.ndarray,
    chunk_size: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Compute margins for random, teacher-hard and union-hard negatives."""
    n = int(users.size)
    output = {
        name: (
            np.empty(n, dtype=np.float32),
            np.empty(n, dtype=np.float32),
        )
        for name in ("random", "hard_a0", "hard_a3", "hard_union")
    }

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        u = users[start:end]
        p = positives[start:end]
        pool = candidate_pool[start:end]

        ua0 = user_a0[u].astype(np.float32, copy=False)
        ua3 = user_a3[u].astype(np.float32, copy=False)
        pos0 = np.sum(ua0 * item_a0[p], axis=1)
        pos3 = np.sum(ua3 * item_a3[p], axis=1)

        neg0_scores = np.einsum("bd,bkd->bk", ua0, item_a0[pool], optimize=True)
        neg3_scores = np.einsum("bd,bkd->bk", ua3, item_a3[pool], optimize=True)

        # Per-row score standardization makes the union criterion comparable
        # across teachers without changing each teacher's actual margin.
        mean0 = neg0_scores.mean(axis=1, keepdims=True)
        mean3 = neg3_scores.mean(axis=1, keepdims=True)
        std0 = np.maximum(neg0_scores.std(axis=1, keepdims=True), 1e-6)
        std3 = np.maximum(neg3_scores.std(axis=1, keepdims=True), 1e-6)
        union_scores = np.maximum((neg0_scores - mean0) / std0, (neg3_scores - mean3) / std3)

        index_by_mode = {
            "random": np.zeros(end - start, dtype=np.int64),
            "hard_a0": np.argmax(neg0_scores, axis=1),
            "hard_a3": np.argmax(neg3_scores, axis=1),
            "hard_union": np.argmax(union_scores, axis=1),
        }
        rows = np.arange(end - start)
        for mode, idx in index_by_mode.items():
            margin0, margin3 = output[mode]
            margin0[start:end] = pos0 - neg0_scores[rows, idx]
            margin3[start:end] = pos3 - neg3_scores[rows, idx]

        if end % max(chunk_size * 10, 1) == 0 or end == n:
            print(f"C2DREC_MARGIN_PROGRESS = {end}/{n}", flush=True)

    return output


def select_recommended_threshold(
    threshold_rows: list[dict[str, Any]],
    min_specific_count: int,
    min_consensus_rate: float,
) -> dict[str, Any]:
    """Choose the largest robust threshold retaining both specific states."""
    eligible: list[dict[str, Any]] = []
    for row in threshold_rows:
        overall = row["states"]["overall"]
        if (
            overall["a0_specific"]["count"] >= min_specific_count
            and overall["a3_specific"]["count"] >= min_specific_count
            and overall["consensus"]["rate"] >= min_consensus_rate
        ):
            eligible.append(row)
    if eligible:
        return max(eligible, key=lambda x: float(x["tau_normalized"]))
    # Fall back to the row maximizing the smaller specific-state count.
    return max(
        threshold_rows,
        key=lambda x: min(
            int(x["states"]["overall"]["a0_specific"]["count"]),
            int(x["states"]["overall"]["a3_specific"]["count"]),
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
        "--thresholds",
        default=",".join(str(x) for x in DEFAULT_THRESHOLDS),
        help="comma-separated normalized confidence thresholds",
    )
    parser.add_argument("--min_specific_count", type=int, default=300)
    parser.add_argument("--min_consensus_rate", type=float, default=0.10)
    parser.add_argument("--output_dir", default="formal_c2drec_state_results")
    args = parser.parse_args()

    if args.max_samples <= 0:
        raise ValueError("--max_samples must be positive")
    if args.pool_size < 2:
        raise ValueError("--pool_size must be at least 2")
    if args.chunk_size <= 0:
        raise ValueError("--chunk_size must be positive")

    thresholds = parse_thresholds(args.thresholds)
    project_root = Path(args.project_root).resolve()
    a0_path = args.a0_path or discover_embedding_path(
        project_root, args.dataset, args.seed, "a0_path"
    )
    a3_path = args.a3_path or discover_embedding_path(
        project_root, args.dataset, args.seed, "a3_path"
    )

    # Project imports are deferred so utility tests can run without DGL.
    from MITRec.load_data import load_data
    from formal_dynamic_gate_fusion_v4_complementary import (
        build_group_info,
        load_embeddings,
    )

    print("=" * 100)
    print("C²DRec Stage-1 Teacher Complementarity-State Analysis")
    print("=" * 100)
    print("dataset =", args.dataset)
    print("seed =", args.seed)
    print("a0_path =", a0_path)
    print("a3_path =", a3_path)
    print("TRAIN INTERACTIONS ONLY: validation/test targets are not used to define states.", flush=True)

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
        raise ValueError(
            f"teacher embedding shapes differ: A0 users/items={user_a0.shape}/{item_a0.shape}, "
            f"A3 users/items={user_a3.shape}/{item_a3.shape}"
        )
    if user_a0.shape[0] != num_users or item_a0.shape[0] != num_items:
        raise ValueError(
            f"embedding/data size mismatch: embeddings users/items="
            f"{user_a0.shape[0]}/{item_a0.shape[0]}, data={num_users}/{num_items}"
        )
    if user_a0.shape[1] != item_a0.shape[1] or user_a3.shape[1] != item_a3.shape[1]:
        raise ValueError("user and item embedding dimensions must match within each teacher")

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

        threshold_rows: list[dict[str, Any]] = []
        for tau in thresholds:
            states = classify_states(z0, z3, tau)
            row = {
                "tau_normalized": float(tau),
                "tau_a0_raw": float(tau * scale0),
                "tau_a3_raw": float(tau * scale3),
                "states": summarize_states(states, positive_groups, user_groups),
            }
            threshold_rows.append(row)
            print(
                f"C2DREC_STATE_ROW mode={mode} tau={tau:.2f} = "
                + json.dumps(row, ensure_ascii=False),
                flush=True,
            )

        recommended = select_recommended_threshold(
            threshold_rows,
            min_specific_count=args.min_specific_count,
            min_consensus_rate=args.min_consensus_rate,
        )
        overall = recommended["states"]["overall"]
        mode_result = {
            "margin_a0": summarize_vector(margin0),
            "margin_a3": summarize_vector(margin3),
            "margin_correlation": float(np.corrcoef(margin0, margin3)[0, 1]),
            "a0_positive_margin_rate": float(np.mean(margin0 > 0)),
            "a3_positive_margin_rate": float(np.mean(margin3 > 0)),
            "sign_disagreement_rate": float(np.mean((margin0 > 0) != (margin3 > 0))),
            "a0_scale": float(scale0),
            "a3_scale": float(scale3),
            "threshold_rows": threshold_rows,
            "recommended_threshold": recommended,
        }
        all_results[mode] = mode_result
        recommended_by_mode[mode] = {
            "tau_normalized": recommended["tau_normalized"],
            "consensus_rate": overall["consensus"]["rate"],
            "a0_specific_rate": overall["a0_specific"]["rate"],
            "a3_specific_rate": overall["a3_specific"]["rate"],
            "uncertain_rate": overall["uncertain"]["rate"],
            "a0_specific_count": overall["a0_specific"]["count"],
            "a3_specific_count": overall["a3_specific"]["count"],
        }
        print(
            f"C2DREC_RECOMMENDED_{mode.upper()} = "
            + json.dumps(recommended_by_mode[mode], ensure_ascii=False),
            flush=True,
        )

    # The hard-union view is the primary feasibility test because it avoids
    # declaring success only on easy random negatives and challenges both teachers.
    primary = recommended_by_mode["hard_union"]
    enough_a0 = primary["a0_specific_count"] >= args.min_specific_count
    enough_a3 = primary["a3_specific_count"] >= args.min_specific_count
    enough_consensus = primary["consensus_rate"] >= args.min_consensus_rate
    nontrivial_disagreement = (
        primary["a0_specific_rate"] + primary["a3_specific_rate"] >= 0.02
    )
    decision = {
        "primary_mode": "hard_union",
        "checks": {
            "enough_a0_specific": bool(enough_a0),
            "enough_a3_specific": bool(enough_a3),
            "enough_consensus": bool(enough_consensus),
            "specific_states_nontrivial": bool(nontrivial_disagreement),
        },
        "passed_all": bool(
            enough_a0 and enough_a3 and enough_consensus and nontrivial_disagreement
        ),
        "next_step_if_pass": (
            "Train Average-KD and conditional-margin KD on the same student backbone."
        ),
        "next_step_if_fail": (
            "Do not train C²DRec yet; revise negative construction or teacher pair."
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
            "thresholds": list(thresholds),
            "validation_test_targets_used": False,
            "negative_exclusion": "training positives only",
        },
        "embedding_shapes": {
            "user": list(user_a0.shape),
            "item": list(item_a0.shape),
        },
        "popularity_boundaries": {
            "item_median_degree": float(group_info["median_degree"]),
            "item_p90_degree": float(group_info["p90_degree"]),
            "user_median_degree": q50,
            "user_p90_degree": q90,
        },
        "results": all_results,
        "recommended_by_mode": recommended_by_mode,
        "decision": decision,
    }

    output_dir = Path(args.output_dir) / args.dataset / f"seed{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "c2drec_teacher_states.json"
    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("C2DREC_TEACHER_STATE_SUMMARY = " + json.dumps(recommended_by_mode, ensure_ascii=False))
    print("C2DREC_STAGE1_DECISION = " + json.dumps(decision, ensure_ascii=False))
    print("RESULT_SAVED =", output_path)


if __name__ == "__main__":
    main()
