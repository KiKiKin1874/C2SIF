#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GCEF Stage-1: validation-only group-calibrated expert fusion diagnosis.

Purpose
-------
Test the hypothesis that Tail/Mid/Head items prefer different A3 fusion weights
before training another neural gate.

Protocol
--------
- Reuse fixed A0/A3 embeddings.
- Use validation users only for all selection.
- Never read test targets or test masks.
- Compare:
    A0, A3, Fixed-0.5, tuned global alpha, group-wise alpha.
- Search group weights with deterministic coordinate descent.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from MITRec.load_data import load_data
from formal_dynamic_gate_fusion_v4_complementary import (
    apply_mask,
    as_int_set,
    build_group_info,
    load_embeddings,
    normalize_vector,
    topk_unmasked,
)


METRICS = ("recall@10", "recall@20", "ndcg@10", "ndcg@20")
GROUP_NAMES = ("tail", "mid", "head")


def balanced_score(metrics: Mapping[str, float]) -> float:
    vals = [max(float(metrics[k]), 1e-15) for k in METRICS]
    return float(np.prod(vals) ** (1.0 / len(vals)))


def ndcg_at_k(ranking: Sequence[int], targets: Iterable[int], k: int) -> float:
    target_set = as_int_set(targets)
    if not target_set:
        return 0.0
    dcg = 0.0
    for rank, item in enumerate(list(ranking)[:k]):
        if int(item) in target_set:
            dcg += 1.0 / math.log2(rank + 2.0)
    ideal_len = min(len(target_set), int(k))
    idcg = sum(1.0 / math.log2(rank + 2.0) for rank in range(ideal_len))
    return 0.0 if idcg <= 0 else float(dcg / idcg)


def user_metrics(ranking: Sequence[int], targets: Iterable[int]) -> dict[str, float]:
    target_set = as_int_set(targets)
    if not target_set:
        return {k: 0.0 for k in METRICS}
    out: dict[str, float] = {}
    for k in (10, 20):
        rec = [int(x) for x in list(ranking)[:k]]
        hits = sum(1 for x in rec if x in target_set)
        out[f"recall@{k}"] = float(hits / len(target_set))
        out[f"ndcg@{k}"] = ndcg_at_k(rec, target_set, k)
    return out


@dataclass
class UserCache:
    user_id: int
    items: np.ndarray
    z0: np.ndarray
    z3: np.ndarray
    groups: np.ndarray
    targets: tuple[int, ...]
    full_static_top20: tuple[int, ...]


def topk_from_candidates(items: np.ndarray, scores: np.ndarray, k: int = 20) -> np.ndarray:
    if len(items) == 0:
        return np.zeros(0, dtype=np.int64)
    k = min(int(k), len(items))
    idx = np.argpartition(-scores, kth=k - 1)[:k]
    idx = idx[np.argsort(-scores[idx], kind="stable")]
    return items[idx].astype(np.int64, copy=False)


def fuse_scores(z0: np.ndarray, z3: np.ndarray, groups: np.ndarray,
                alphas: Sequence[float]) -> np.ndarray:
    alpha_arr = np.asarray(alphas, dtype=np.float32)
    if alpha_arr.shape != (3,):
        raise ValueError("alphas must contain exactly Tail/Mid/Head weights")
    item_alpha = alpha_arr[groups.astype(np.int64)]
    return (1.0 - item_alpha) * z0 + item_alpha * z3


def discover_embedding_path(project_root: Path, dataset: str, seed: int, key: str) -> str:
    patterns = [
        f"**/{dataset}/**/*seed{seed}*.log",
        f"**/{dataset}/seed{seed}/*.log",
        f"**/*{dataset}*seed{seed}*.log",
    ]
    regex = re.compile(rf"^\s*{re.escape(key)}\s*=\s*(.+?)\s*$")
    seen: set[Path] = set()
    for pattern in patterns:
        for path in project_root.glob(pattern):
            if path in seen or not path.is_file():
                continue
            seen.add(path)
            try:
                for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    m = regex.match(line)
                    if m:
                        candidate = m.group(1).strip().strip("'\"")
                        p = Path(candidate)
                        if not p.is_absolute():
                            p = project_root / p
                        if p.exists():
                            return str(p)
            except OSError:
                continue
    raise FileNotFoundError(
        f"Could not auto-discover {key}. Pass --{key} explicitly."
    )


def build_validation_cache(
    dataset: str,
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    user_a3: np.ndarray,
    item_a3: np.ndarray,
    candidate_k: int,
) -> tuple[list[UserCache], dict]:
    (
        train_edges,
        _valid_edges,
        _test_edges,
        _train_user_items_dict,
        _train_mask_user_items_dict,
        valid_user_items_dict,
        valid_mask_user_items_dict,
        _test_user_items_dict,
        _test_mask_user_items_dict,
        num_users,
        num_items,
        _v_feat,
        _t_feat,
    ) = load_data(dataset)

    group_info = build_group_info(train_edges, num_users, num_items)
    caches: list[UserCache] = []
    mismatch = 0

    user_ids = sorted(
        int(u) for u, items in valid_user_items_dict.items()
        if len(as_int_set(items)) > 0
    )

    for idx, user_id in enumerate(user_ids):
        targets = tuple(sorted(as_int_set(valid_user_items_dict.get(user_id))))
        mask_items = np.asarray(
            sorted(as_int_set(valid_mask_user_items_dict.get(user_id))),
            dtype=np.int64,
        )

        s0 = item_a0 @ user_a0[user_id]
        s3 = item_a3 @ user_a3[user_id]

        s0_masked = s0.astype(np.float32, copy=True)
        s3_masked = s3.astype(np.float32, copy=True)
        apply_mask(s0_masked, mask_items)
        apply_mask(s3_masked, mask_items)

        z0_full = normalize_vector(s0_masked)
        z3_full = normalize_vector(s3_masked)
        apply_mask(z0_full, mask_items)
        apply_mask(z3_full, mask_items)

        c0 = topk_unmasked(s0, mask_items, candidate_k)
        c3 = topk_unmasked(s3, mask_items, candidate_k)
        items = np.asarray(sorted(set(c0.tolist()) | set(c3.tolist())), dtype=np.int64)

        z0 = z0_full[items].astype(np.float32, copy=False)
        z3 = z3_full[items].astype(np.float32, copy=False)
        groups = group_info["item_group"][items].astype(np.int64, copy=False)

        full_static_scores = 0.5 * z0_full + 0.5 * z3_full
        apply_mask(full_static_scores, mask_items)
        full_static_top20 = tuple(topk_unmasked(full_static_scores, np.zeros(0, dtype=np.int64), 20).tolist())

        candidate_static_top20 = tuple(
            topk_from_candidates(items, 0.5 * z0 + 0.5 * z3, 20).tolist()
        )
        if candidate_static_top20 != full_static_top20:
            mismatch += 1

        caches.append(
            UserCache(
                user_id=user_id,
                items=items,
                z0=z0,
                z3=z3,
                groups=groups,
                targets=targets,
                full_static_top20=full_static_top20,
            )
        )

        if (idx + 1) % 1000 == 0:
            print(f"Built validation cache for {idx + 1}/{len(user_ids)} users", flush=True)

    meta = {
        "users": len(caches),
        "candidate_k_per_expert": int(candidate_k),
        "static_top20_mismatch_users": int(mismatch),
        "static_top20_exact_match_rate": float(1.0 - mismatch / max(len(caches), 1)),
        "median_item_degree": float(group_info["median_degree"]),
        "p90_item_degree": float(group_info["p90_degree"]),
    }
    return caches, meta


def evaluate(cache: Sequence[UserCache], alphas: Sequence[float]) -> dict:
    sums = {k: 0.0 for k in METRICS}
    group_targets = {name: 0 for name in GROUP_NAMES}
    group_hits20 = {name: 0 for name in GROUP_NAMES}

    for row in cache:
        scores = fuse_scores(row.z0, row.z3, row.groups, alphas)
        ranking = topk_from_candidates(row.items, scores, 20)
        um = user_metrics(ranking, row.targets)
        for k in METRICS:
            sums[k] += um[k]

        ranking20 = set(int(x) for x in ranking[:20].tolist())
        item_to_group = {int(i): int(g) for i, g in zip(row.items, row.groups)}
        for target in row.targets:
            group_id = item_to_group.get(int(target))
            if group_id is None:
                continue
            name = GROUP_NAMES[group_id]
            group_targets[name] += 1
            if int(target) in ranking20:
                group_hits20[name] += 1

    users = max(len(cache), 1)
    metrics = {k: float(v / users) for k, v in sums.items()}
    metrics["balanced_score"] = balanced_score(metrics)
    metrics["alphas"] = {
        name: float(alphas[i]) for i, name in enumerate(GROUP_NAMES)
    }
    metrics["group_hit20_percent"] = {
        name: (
            None if group_targets[name] == 0
            else float(100.0 * group_hits20[name] / group_targets[name])
        )
        for name in GROUP_NAMES
    }
    metrics["group_target_count"] = group_targets
    return metrics


def better(a: dict, b: dict | None) -> bool:
    if b is None:
        return True
    if a["balanced_score"] > b["balanced_score"] + 1e-12:
        return True
    if abs(a["balanced_score"] - b["balanced_score"]) <= 1e-12:
        # Conservative tie-break: stay closer to Fixed-0.5.
        da = sum(abs(float(x) - 0.5) for x in a["alphas"].values())
        db = sum(abs(float(x) - 0.5) for x in b["alphas"].values())
        return da < db - 1e-12
    return False


def search_global(cache: Sequence[UserCache], grid: Sequence[float]) -> tuple[dict, list[dict]]:
    rows: list[dict] = []
    best = None
    for alpha in grid:
        result = evaluate(cache, (alpha, alpha, alpha))
        rows.append(result)
        if better(result, best):
            best = result
    assert best is not None
    return best, rows


def coordinate_search(
    cache: Sequence[UserCache],
    grid: Sequence[float],
    start: Sequence[float],
    rounds: int,
) -> tuple[dict, list[dict]]:
    current = [float(x) for x in start]
    history: list[dict] = []
    best = evaluate(cache, current)
    history.append({"round": 0, "group": "start", **best})

    for round_idx in range(1, int(rounds) + 1):
        changed = False
        for group_idx, group_name in enumerate(GROUP_NAMES):
            local_best = best
            local_alpha = current[group_idx]
            for candidate in grid:
                trial = current.copy()
                trial[group_idx] = float(candidate)
                result = evaluate(cache, trial)
                history.append({
                    "round": round_idx,
                    "group": group_name,
                    "candidate_alpha": float(candidate),
                    **result,
                })
                if better(result, local_best):
                    local_best = result
                    local_alpha = float(candidate)
            if abs(local_alpha - current[group_idx]) > 1e-12:
                changed = True
                current[group_idx] = local_alpha
                best = local_best
        if not changed:
            break
    return best, history


def metric_deltas(method: Mapping[str, float], baseline: Mapping[str, float]) -> dict:
    return {
        k: float(method[k] - baseline[k])
        for k in (*METRICS, "balanced_score")
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="sports", choices=("sports", "clothing", "baby"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--a0_path", default=None)
    parser.add_argument("--a3_path", default=None)
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--candidate_k", type=int, default=500)
    parser.add_argument("--grid_step", type=float, default=0.1)
    parser.add_argument("--coordinate_rounds", type=int, default=2)
    parser.add_argument("--output_dir", default="formal_gcef_stage1_results")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    a0_path = args.a0_path or discover_embedding_path(
        project_root, args.dataset, args.seed, "a0_path"
    )
    a3_path = args.a3_path or discover_embedding_path(
        project_root, args.dataset, args.seed, "a3_path"
    )

    print("=" * 100)
    print("GCEF Stage-1 Group-wise Fusion Diagnosis")
    print("=" * 100)
    print("dataset =", args.dataset)
    print("seed =", args.seed)
    print("a0_path =", a0_path)
    print("a3_path =", a3_path)
    print("VALIDATION ONLY: test targets are not loaded or evaluated.", flush=True)

    user_a0, item_a0 = load_embeddings(a0_path)
    user_a3, item_a3 = load_embeddings(a3_path)

    cache, cache_meta = build_validation_cache(
        dataset=args.dataset,
        user_a0=user_a0,
        item_a0=item_a0,
        user_a3=user_a3,
        item_a3=item_a3,
        candidate_k=args.candidate_k,
    )
    print("CACHE_DIAGNOSTICS =", cache_meta, flush=True)
    if cache_meta["static_top20_exact_match_rate"] < 0.999:
        raise RuntimeError(
            "Candidate cache does not reproduce full Fixed-0.5 Top-20 closely enough. "
            "Increase --candidate_k."
        )

    def make_grid(start: float, stop: float, step: float) -> list[float]:
        count = int(round((stop - start) / step))
        return [round(start + i * step, 10) for i in range(count + 1)]

    global_grid = make_grid(0.0, 1.0, args.grid_step)
    tail_grid = make_grid(0.2, 0.8, args.grid_step)
    mid_grid = make_grid(0.2, 0.8, args.grid_step)
    head_grid = make_grid(0.2, 0.5, args.grid_step)

    a0 = evaluate(cache, (0.0, 0.0, 0.0))
    a3 = evaluate(cache, (1.0, 1.0, 1.0))
    fixed = evaluate(cache, (0.5, 0.5, 0.5))
    global_best, global_rows = search_global(cache, global_grid)
    global_alpha = next(iter(global_best["alphas"].values()))

    # Constrained coordinate search: Tail/Mid 0.2-0.8; Head 0.2-0.5.
    current = [
        min(max(float(global_alpha), 0.2), 0.8),
        min(max(float(global_alpha), 0.2), 0.8),
        min(max(float(global_alpha), 0.2), 0.5),
    ]
    group_history = []
    group_best = evaluate(cache, current)
    group_history.append({"round": 0, "group": "start", **group_best})
    group_grids = (tail_grid, mid_grid, head_grid)
    for round_idx in range(1, int(args.coordinate_rounds) + 1):
        changed = False
        for group_idx, group_name in enumerate(GROUP_NAMES):
            local_best = group_best
            local_alpha = current[group_idx]
            for candidate in group_grids[group_idx]:
                trial = current.copy()
                trial[group_idx] = float(candidate)
                result = evaluate(cache, trial)
                group_history.append({
                    "round": round_idx,
                    "group": group_name,
                    "candidate_alpha": float(candidate),
                    **result,
                })
                if better(result, local_best):
                    local_best = result
                    local_alpha = float(candidate)
            if abs(local_alpha - current[group_idx]) > 1e-12:
                current[group_idx] = local_alpha
                group_best = local_best
                changed = True
        if not changed:
            break

    deltas_vs_fixed = metric_deltas(group_best, fixed)
    deltas_vs_global = metric_deltas(group_best, global_best)
    alpha_values = list(group_best["alphas"].values())
    alpha_spread = max(alpha_values) - min(alpha_values)

    checks = {
        "group_balanced_above_fixed": group_best["balanced_score"] > fixed["balanced_score"] + 1e-12,
        "group_balanced_above_tuned_global": group_best["balanced_score"] > global_best["balanced_score"] + 1e-12,
        "at_least_three_metrics_not_below_fixed": sum(
            group_best[k] >= fixed[k] - 1e-12 for k in METRICS
        ) >= 3,
        "alpha_groups_are_distinct": alpha_spread >= args.grid_step - 1e-12,
    }
    decision = {
        "checks": checks,
        "passed_all": bool(all(checks.values())),
        "recommendation": (
            "Proceed to test-set GCEF evaluation."
            if all(checks.values())
            else "Stop GCEF; popularity-group asymmetry is not sufficiently supported."
        ),
    }

    result = {
        "dataset": args.dataset,
        "seed": args.seed,
        "protocol": "validation-only",
        "a0_path": a0_path,
        "a3_path": a3_path,
        "cache": cache_meta,
        "baselines": {
            "A0": a0,
            "A3": a3,
            "Fixed_0.5": fixed,
            "Tuned_Global": global_best,
            "Groupwise": group_best,
        },
        "groupwise_minus_fixed": deltas_vs_fixed,
        "groupwise_minus_tuned_global": deltas_vs_global,
        "alpha_spread": float(alpha_spread),
        "decision": decision,
        "global_search": global_rows,
        "coordinate_history": group_history,
    }

    out_dir = Path(args.output_dir) / args.dataset / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "gcef_stage1_groupwise.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print("A0 =", a0, flush=True)
    print("A3 =", a3, flush=True)
    print("FIXED_0_5 =", fixed, flush=True)
    print("TUNED_GLOBAL =", global_best, flush=True)
    print("GROUPWISE =", group_best, flush=True)
    print("GROUPWISE_MINUS_FIXED =", deltas_vs_fixed, flush=True)
    print("GROUPWISE_MINUS_TUNED_GLOBAL =", deltas_vs_global, flush=True)
    print("GCEF_STAGE1_DECISION =", decision, flush=True)
    print("RESULT_SAVED =", str(out_path), flush=True)


if __name__ == "__main__":
    main()
