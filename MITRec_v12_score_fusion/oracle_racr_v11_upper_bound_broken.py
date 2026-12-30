#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Oracle upper-bound analysis for RACR-V1.1 candidate promotion.

IMPORTANT:
- This script intentionally uses evaluation targets to construct an oracle.
- Its output is diagnostic only and must never be reported as a deployable
  recommender result.
- It does not train or modify A0, A3, or RACR model files.

The analysis answers two questions:
1. Does the candidate source Top100(A3) - Top20(A0) contain enough useful
   positives to beat Static Fusion when selection is perfect?
2. Is a fixed promotion boundary/budget sufficient, or would per-user
   intervention decisions be required?
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from MITRec.load_data import load_data
from formal_racr_v11 import MetricAccumulator
from racr_v11_core import (
    as_int_set,
    balanced_metric_score,
    build_group_info,
    compute_ranking_metrics,
    load_embeddings,
    prepare_user_state,
    promote_candidates_at_boundary,
)


CONFIGS = tuple(
    (promote_k, budget)
    for promote_k in (10, 20)
    for budget in (1, 2, 3)
)


class HitAccumulator:
    """Hit@20 accumulator over target occurrences for diagnostic groups."""

    def __init__(self) -> None:
        self.target_count = 0
        self.hit_count = 0

    def add(self, targets: Iterable[int], ranking: Sequence[int]) -> None:
        target_set = as_int_set(targets)
        ranking_set = {int(item) for item in list(ranking)[:20]}
        self.target_count += len(target_set)
        self.hit_count += sum(1 for item in target_set if item in ranking_set)

    def result(self) -> dict[str, float | int | None]:
        percent = (
            None
            if self.target_count == 0
            else 100.0 * self.hit_count / self.target_count
        )
        return {
            "target_count": int(self.target_count),
            "hit_count": int(self.hit_count),
            "hit_at_20_percent": percent,
        }


def choose_oracle_candidates(
    candidates: np.ndarray,
    targets: Iterable[int],
    budget: int,
) -> np.ndarray:
    """Choose true-positive candidates in deterministic A3-rank order."""
    target_set = as_int_set(targets)
    selected = [
        int(item)
        for item in np.asarray(candidates, dtype=np.int64).tolist()
        if int(item) in target_set
    ]
    return np.asarray(selected[: max(int(budget), 0)], dtype=np.int64)


def metric_tuple(metrics: Mapping[str, float]) -> tuple[float, float, float, float]:
    return (
        float(metrics["recall@10"]),
        float(metrics["recall@20"]),
        float(metrics["ndcg@10"]),
        float(metrics["ndcg@20"]),
    )


def choose_per_user_oracle(
    base_ranking: Sequence[int],
    candidates: np.ndarray,
    targets: Iterable[int],
) -> tuple[np.ndarray, dict]:
    """Choose the best no-op/fixed intervention for one user using labels.

    Tie-breaking is conservative:
    1. higher geometric balanced score;
    2. fewer promotions;
    3. no intervention before intervention;
    4. smaller promotion boundary;
    5. smaller budget.
    """
    choices: list[tuple[np.ndarray, dict]] = []

    base_metrics = compute_ranking_metrics(base_ranking, targets, ks=(10, 20))
    choices.append(
        (
            np.asarray(base_ranking, dtype=np.int64),
            {
                "name": "A0_NO_PROMOTION",
                "promote_k": None,
                "budget": 0,
                "selected_count": 0,
                "balanced_score": balanced_metric_score(base_metrics),
                **base_metrics,
            },
        )
    )

    for promote_k, budget in CONFIGS:
        selected = choose_oracle_candidates(candidates, targets, budget)
        ranking = promote_candidates_at_boundary(
            base_ranking,
            selected,
            promote_k=promote_k,
            max_k=20,
        )
        metrics = compute_ranking_metrics(ranking, targets, ks=(10, 20))
        choices.append(
            (
                ranking,
                {
                    "name": f"ORACLE_K{promote_k}_B{budget}",
                    "promote_k": int(promote_k),
                    "budget": int(budget),
                    "selected_count": int(len(selected)),
                    "balanced_score": balanced_metric_score(metrics),
                    **metrics,
                },
            )
        )

    def key(entry: tuple[np.ndarray, dict]) -> tuple:
        info = entry[1]
        promote_k = 0 if info["promote_k"] is None else int(info["promote_k"])
        return (
            -float(info["balanced_score"]),
            int(info["selected_count"]),
            0 if info["name"] == "A0_NO_PROMOTION" else 1,
            promote_k,
            int(info["budget"]),
        )

    return min(choices, key=key)


def relative_delta_percent(
    method: Mapping[str, float],
    baseline: Mapping[str, float],
) -> dict[str, float | None]:
    output: dict[str, float | None] = {}
    for key in ("recall@10", "recall@20", "ndcg@10", "ndcg@20"):
        base = float(baseline[key])
        output[key] = (
            None
            if abs(base) < 1e-12
            else 100.0 * (float(method[key]) - base) / base
        )
    values = [value for value in output.values() if value is not None]
    output["average"] = None if not values else float(np.mean(values))
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default="sports",
        choices=["sports", "clothing", "baby"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--a0_path",
        default="formal_results/sports/seed42/A0/best_embeddings.npz",
    )
    parser.add_argument(
        "--a3_path",
        default="formal_results/sports/seed42/A3/best_embeddings.npz",
    )
    parser.add_argument("--candidate_k", type=int, default=100)
    parser.add_argument("--protected_topk", type=int, default=20)
    parser.add_argument(
        "--output",
        default=(
            "formal_racr_v11_oracle_results/"
            "sports/seed42/racr_v11_oracle_upper_bound.json"
        ),
    )
    args = parser.parse_args()

    (
        train_edges,
        _valid_edges,
        _test_edges,
        _train_user_items,
        _train_mask,
        _valid_user_items,
        _valid_mask,
        test_user_items,
        test_mask,
        num_users,
        num_items,
        _v_feat,
        _t_feat,
    ) = load_data(args.dataset)

    user_a0, item_a0 = load_embeddings(args.a0_path)
    user_a3, item_a3 = load_embeddings(args.a3_path)

    if user_a0.shape[0] != num_users or user_a3.shape[0] != num_users:
        raise ValueError(
            "Embedding user count does not match dataset: "
            f"A0={user_a0.shape[0]}, A3={user_a3.shape[0]}, data={num_users}"
        )
    if item_a0.shape[0] != num_items or item_a3.shape[0] != num_items:
        raise ValueError(
            "Embedding item count does not match dataset: "
            f"A0={item_a0.shape[0]}, A3={item_a3.shape[0]}, data={num_items}"
        )

    group_info = build_group_info(train_edges, num_users, num_items)
    item_group = np.asarray(group_info["item_group"], dtype=np.int64)

    method_acc = {
        "A0": MetricAccumulator(),
        "A3": MetricAccumulator(),
        "StaticFusion": MetricAccumulator(),
        "OraclePerUser": MetricAccumulator(),
    }
    for promote_k, budget in CONFIGS:
        method_acc[f"Oracle_K{promote_k}_B{budget}"] = MetricAccumulator()

    per_user_choice_counts = {"A0_NO_PROMOTION": 0}
    for promote_k, budget in CONFIGS:
        per_user_choice_counts[f"ORACLE_K{promote_k}_B{budget}"] = 0

    total_users = 0
    total_target_occurrences = 0
    candidate_target_occurrences = 0
    users_with_candidate_target = 0
    total_candidate_rows = 0
    total_oracle_promotions = {
        f"Oracle_K{k}_B{b}": 0 for k, b in CONFIGS
    }
    per_user_oracle_promotions = 0

    # Group hit accumulators for baselines and oracle methods.
    group_names = ("tail", "mid", "head", "a0_only", "a3_only")
    tracked_methods = (
        "A0",
        "A3",
        "StaticFusion",
        "OraclePerUser",
    ) + tuple(f"Oracle_K{k}_B{b}" for k, b in CONFIGS)
    group_hits = {
        method: {group: HitAccumulator() for group in group_names}
        for method in tracked_methods
    }

    user_ids = sorted(
        int(user_id)
        for user_id, targets in test_user_items.items()
        if as_int_set(targets)
    )

    for count, user_id in enumerate(user_ids, 1):
        state = prepare_user_state(
            user_id=user_id,
            target_dict=test_user_items,
            mask_dict=test_mask,
            user_a0=user_a0,
            item_a0=item_a0,
            user_a3=user_a3,
            item_a3=item_a3,
            group_info=group_info,
            candidate_k=args.candidate_k,
            protected_topk=args.protected_topk,
        )
        targets = state["targets"]
        if not targets:
            continue

        total_users += 1
        total_target_occurrences += len(targets)
        total_candidate_rows += len(state["candidates"])

        candidate_target_set = {
            int(item)
            for item in state["candidates"].tolist()
            if int(item) in targets
        }
        candidate_target_occurrences += len(candidate_target_set)
        if candidate_target_set:
            users_with_candidate_target += 1

        rankings: dict[str, np.ndarray] = {
            "A0": state["base_top20"],
            "A3": state["a3_top20"],
            "StaticFusion": state["static_top20"],
        }

        for promote_k, budget in CONFIGS:
            method_name = f"Oracle_K{promote_k}_B{budget}"
            selected = choose_oracle_candidates(
                state["candidates"],
                targets,
                budget,
            )
            rankings[method_name] = promote_candidates_at_boundary(
                state["base_top20"],
                selected,
                promote_k=promote_k,
                max_k=20,
            )
            total_oracle_promotions[method_name] += len(selected)

        per_user_ranking, choice_info = choose_per_user_oracle(
            state["base_top20"],
            state["candidates"],
            targets,
        )
        rankings["OraclePerUser"] = per_user_ranking
        per_user_choice_counts[choice_info["name"]] += 1
        per_user_oracle_promotions += int(choice_info["selected_count"])

        for method_name, ranking in rankings.items():
            method_acc[method_name].add(ranking, targets)

        top0 = {int(item) for item in state["base_top20"].tolist()}
        top3 = {int(item) for item in state["a3_top20"].tolist()}
        grouped_targets = {
            "tail": {item for item in targets if item_group[item] == 0},
            "mid": {item for item in targets if item_group[item] == 1},
            "head": {item for item in targets if item_group[item] == 2},
            "a0_only": {item for item in targets if item in top0 and item not in top3},
            "a3_only": {item for item in targets if item in top3 and item not in top0},
        }
        for method_name, ranking in rankings.items():
            for group_name, group_targets in grouped_targets.items():
                group_hits[method_name][group_name].add(
                    group_targets,
                    ranking,
                )

        if count % 500 == 0:
            print(
                f"Oracle users evaluated: {count}/{len(user_ids)}",
                flush=True,
            )

    results = {
        method_name: accumulator.result()
        for method_name, accumulator in method_acc.items()
    }
    static = results["StaticFusion"]

    config_rows = []
    for promote_k, budget in CONFIGS:
        method_name = f"Oracle_K{promote_k}_B{budget}"
        metrics = results[method_name]
        config_rows.append(
            {
                "method": method_name,
                "promote_k": int(promote_k),
                "budget": int(budget),
                "avg_promotions_per_user": (
                    total_oracle_promotions[method_name] / max(total_users, 1)
                ),
                "balanced_score": balanced_metric_score(metrics),
                "relative_to_static_percent": relative_delta_percent(
                    metrics,
                    static,
                ),
                **metrics,
            }
        )

    best_fixed = max(
        config_rows,
        key=lambda row: (
            float(row["balanced_score"]),
            -float(row["avg_promotions_per_user"]),
        ),
    )

    per_user_metrics = results["OraclePerUser"]
    coverage = {
        "users": int(total_users),
        "total_target_occurrences": int(total_target_occurrences),
        "candidate_target_occurrences": int(candidate_target_occurrences),
        "candidate_target_coverage_percent": (
            100.0
            * candidate_target_occurrences
            / max(total_target_occurrences, 1)
        ),
        "users_with_at_least_one_candidate_target": int(
            users_with_candidate_target
        ),
        "users_with_candidate_target_percent": (
            100.0 * users_with_candidate_target / max(total_users, 1)
        ),
        "total_candidate_rows": int(total_candidate_rows),
        "candidate_positive_rate_percent": (
            100.0
            * candidate_target_occurrences
            / max(total_candidate_rows, 1)
        ),
    }

    output = {
        "warning": (
            "ORACLE DIAGNOSTIC ONLY. Test targets are intentionally used "
            "for candidate selection and configuration comparison."
        ),
        "dataset": args.dataset,
        "seed": int(args.seed),
        "candidate_k": int(args.candidate_k),
        "protected_topk": int(args.protected_topk),
        "coverage": coverage,
        "results": results,
        "fixed_oracle_configs": config_rows,
        "best_fixed_oracle": best_fixed,
        "per_user_oracle": {
            **per_user_metrics,
            "balanced_score": balanced_metric_score(per_user_metrics),
            "avg_promotions_per_user": (
                per_user_oracle_promotions / max(total_users, 1)
            ),
            "choice_counts": per_user_choice_counts,
            "relative_to_static_percent": relative_delta_percent(
                per_user_metrics,
                static,
            ),
        },
        "group_hit_at_20": {
            method: {
                group: accumulator.result()
                for group, accumulator in method_groups.items()
            }
            for method, method_groups in group_hits.items()
        },
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n========== ORACLE WARNING ==========")
    print(output["warning"])
    print("\n========== CANDIDATE COVERAGE ==========")
    print(coverage)

    print("\n========== BASELINES ==========")
    for name in ("A0", "A3", "StaticFusion"):
        print(
            name,
            results[name],
            "balanced_score =",
            balanced_metric_score(results[name]),
        )

    print("\n========== FIXED ORACLE CONFIGS ==========")
    for row in sorted(
        config_rows,
        key=lambda value: float(value["balanced_score"]),
        reverse=True,
    ):
        print(row)

    print("\n========== BEST FIXED ORACLE ==========")
    print(best_fixed)

    print("\n========== PER-USER ORACLE ==========")
    print(output["per_user_oracle"])

    print("\n========== A0-ONLY / A3-ONLY HIT@20 ==========")
    methods_to_print = (
        "A0",
        "StaticFusion",
        best_fixed["method"],
        "OraclePerUser",
    )
    for method in methods_to_print:
        print(
            method,
            {
                "a0_only": output["group_hit_at_20"][method]["a0_only"],
                "a3_only": output["group_hit_at_20"][method]["a3_only"],
            },
        )

    print("\nRESULT_SAVED =", output_path)


if __name__ == "__main__":
    main()
