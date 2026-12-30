#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Test-label Oracle Gate/Rank decomposition for RACR-V1.3.

This script is diagnostic only: it uses held-out test targets to compute each
candidate's counterfactual utility and therefore must never be reported as a
deployable model result.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, Mapping, Sequence

import numpy as np
import torch

from formal_racr_v13 import MetricAccumulator, load_v13_model
from racr_v12_core import (
    CANDIDATE_K,
    NO_OP_ACTION,
    PROTECTED_TOPK,
    PROMOTE_K,
    apply_action_to_ranking,
    as_int_set,
    balanced_metric_score,
    build_group_info,
    compute_ranking_metrics,
    load_embeddings,
    prepare_user_state,
)
from racr_v13_oracle_diagnostics_core import (
    build_oracle_policy_actions,
    label_learnability_statistics,
    selected_action_quality,
)

POLICY_NAMES = (
    "learned_gate_learned_rank",
    "oracle_gate_learned_rank",
    "learned_gate_oracle_rank",
    "oracle_gate_oracle_rank",
)


class GroupPolicyBox:
    def __init__(self) -> None:
        self.users = 0
        self.target_count = 0
        self.static_hits = 0
        self.policy_hits = {name: 0 for name in POLICY_NAMES}
        self.intervention_users = {name: 0 for name in POLICY_NAMES}
        self.selected_target_count = {name: 0 for name in POLICY_NAMES}

    def add(
        self,
        *,
        targets: Iterable[int],
        static_ranking: Sequence[int],
        policy_rankings: Mapping[str, Sequence[int]],
        policy_actions: Mapping[str, int],
        candidates: Sequence[int],
    ) -> None:
        target_set = as_int_set(targets)
        if not target_set:
            return
        self.users += 1
        self.target_count += len(target_set)
        static_set = {int(x) for x in list(static_ranking)[:20]}
        self.static_hits += sum(int(item in static_set) for item in target_set)
        for name in POLICY_NAMES:
            ranking_set = {int(x) for x in list(policy_rankings[name])[:20]}
            self.policy_hits[name] += sum(int(item in ranking_set) for item in target_set)
            action = int(policy_actions[name])
            self.intervention_users[name] += int(action != NO_OP_ACTION)
            if action != NO_OP_ACTION:
                selected = int(candidates[action - 1])
                self.selected_target_count[name] += int(selected in target_set)

    def result(self) -> dict:
        static_percent = (
            None if self.target_count == 0
            else 100.0 * self.static_hits / self.target_count
        )
        policies = {}
        for name in POLICY_NAMES:
            hit_percent = (
                None if self.target_count == 0
                else 100.0 * self.policy_hits[name] / self.target_count
            )
            policies[name] = {
                "intervention_user_count": int(self.intervention_users[name]),
                "selected_target_count": int(self.selected_target_count[name]),
                "Hit@20_percent": hit_percent,
                "minus_Static_Hit@20_pp": (
                    None if static_percent is None or hit_percent is None
                    else hit_percent - static_percent
                ),
            }
        return {
            "users": int(self.users),
            "target_count": int(self.target_count),
            "Static_Hit@20_percent": static_percent,
            "policies": policies,
        }


def predict_gate_and_rank(
    model,
    features: np.ndarray,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    device: torch.device,
) -> tuple[float, np.ndarray]:
    if len(features) == 0:
        return 0.0, np.empty(0, dtype=np.float64)
    standardized = ((features - feature_mean) / feature_std).astype(np.float32)
    tensor = torch.from_numpy(standardized).unsqueeze(0).to(device)
    mask = torch.ones((1, len(features)), dtype=torch.bool, device=device)
    model.eval()
    with torch.no_grad():
        output = model(tensor, mask)
        gate_score = float(torch.sigmoid(output["gate_logits"])[0].cpu())
        rank_logits = output["rank_logits"][0].detach().cpu().numpy().astype(np.float64)
    return gate_score, rank_logits


def counterfactual_utilities(
    base_top20: Sequence[int],
    candidates: Sequence[int],
    targets: Iterable[int],
) -> np.ndarray:
    base_metrics = compute_ranking_metrics(base_top20, targets, (10, 20))
    base_score = balanced_metric_score(base_metrics)
    values = np.zeros(len(candidates), dtype=np.float64)
    for offset in range(len(candidates)):
        action = offset + 1
        ranking = apply_action_to_ranking(base_top20, candidates, action, PROMOTE_K)
        action_metrics = compute_ranking_metrics(ranking, targets, (10, 20))
        values[offset] = balanced_metric_score(action_metrics) - base_score
    return values


def pad_rows(rows: list[np.ndarray], fill: float, dtype) -> np.ndarray:
    width = max((len(row) for row in rows), default=1)
    result = np.full((len(rows), max(width, 1)), fill, dtype=dtype)
    for index, row in enumerate(rows):
        if len(row):
            result[index, : len(row)] = row
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["sports", "clothing", "baby"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--a0_path", required=True)
    parser.add_argument("--a3_path", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--result_json", required=True)
    parser.add_argument(
        "--output_dir", default="formal_racr_v13_test_oracle_diagnosis_results"
    )
    parser.add_argument("--candidate_k", type=int, default=CANDIDATE_K)
    parser.add_argument("--protected_topk", type=int, default=PROTECTED_TOPK)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    if args.candidate_k != CANDIDATE_K:
        raise ValueError(f"Diagnosis preserves candidate_k={CANDIDATE_K}")
    if args.protected_topk != PROTECTED_TOPK:
        raise ValueError(f"Diagnosis preserves protected_topk={PROTECTED_TOPK}")

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    result_payload = json.loads(Path(args.result_json).read_text(encoding="utf-8"))
    threshold = float(result_payload["selected_gate_threshold"])
    model, feature_mean, feature_std, _ = load_v13_model(args.model_path, device)
    user_a0, item_a0 = load_embeddings(args.a0_path)
    user_a3, item_a3 = load_embeddings(args.a3_path)

    from MITRec.load_data import load_data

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
    group_info = build_group_info(train_edges, num_users, num_items)
    item_group = np.asarray(group_info["item_group"], dtype=np.int64)
    user_ids = sorted(
        int(user_id)
        for user_id, targets in test_user_items.items()
        if as_int_set(targets)
    )

    accumulators: Dict[str, MetricAccumulator] = {
        "A0": MetricAccumulator(),
        "A3": MetricAccumulator(),
        "StaticFusion": MetricAccumulator(),
        **{name: MetricAccumulator() for name in POLICY_NAMES},
    }
    group_boxes = {
        group: GroupPolicyBox()
        for group in ("tail", "mid", "head", "a0_only_hit", "a3_only_hit")
    }
    action_lists = {name: [] for name in POLICY_NAMES}
    gate_scores: list[float] = []
    utility_rows: list[np.ndarray] = []
    mask_rows: list[np.ndarray] = []
    rank_rows: list[np.ndarray] = []
    a3_rank_rows: list[np.ndarray] = []

    for count, user_id in enumerate(user_ids, 1):
        targets = as_int_set(test_user_items.get(user_id))
        state = prepare_user_state(
            user_id=user_id,
            mask_dict=test_mask,
            user_a0=user_a0,
            item_a0=item_a0,
            user_a3=user_a3,
            item_a3=item_a3,
            group_info=group_info,
            candidate_k=args.candidate_k,
            protected_topk=args.protected_topk,
        )
        gate_score, rank_logits = predict_gate_and_rank(
            model, state["features"], feature_mean, feature_std, device
        )
        utilities = counterfactual_utilities(
            state["base_top20"], state["candidates"], targets
        )
        mask = np.ones(len(utilities), dtype=bool)
        policy_actions = build_oracle_policy_actions(
            np.asarray([gate_score]),
            rank_logits.reshape(1, -1),
            mask.reshape(1, -1),
            utilities.reshape(1, -1),
            threshold=threshold,
        )
        actions = {name: int(values[0]) for name, values in policy_actions.items()}
        rankings = {
            name: apply_action_to_ranking(
                state["base_top20"], state["candidates"], action, PROMOTE_K
            )
            for name, action in actions.items()
        }

        accumulators["A0"].add(state["base_top20"], targets)
        accumulators["A3"].add(state["a3_top20"], targets)
        accumulators["StaticFusion"].add(state["static_top20"], targets)
        for name in POLICY_NAMES:
            accumulators[name].add(rankings[name], targets)
            action_lists[name].append(actions[name])

        a0_set = set(np.asarray(state["base_top20"], dtype=np.int64).tolist())
        a3_set = set(np.asarray(state["a3_top20"], dtype=np.int64).tolist())
        grouped_targets = {
            "tail": {item for item in targets if item_group[item] == 0},
            "mid": {item for item in targets if item_group[item] == 1},
            "head": {item for item in targets if item_group[item] == 2},
            "a0_only_hit": {
                item for item in targets if item in a0_set and item not in a3_set
            },
            "a3_only_hit": {
                item for item in targets if item in a3_set and item not in a0_set
            },
        }
        for group, group_targets in grouped_targets.items():
            group_boxes[group].add(
                targets=group_targets,
                static_ranking=state["static_top20"],
                policy_rankings=rankings,
                policy_actions=actions,
                candidates=state["candidates"],
            )

        gate_scores.append(gate_score)
        utility_rows.append(utilities)
        mask_rows.append(mask)
        rank_rows.append(rank_logits)
        a3_rank_rows.append(
            np.asarray(state["candidate_a3_ranks"], dtype=np.float64)
        )
        if count % 250 == 0:
            print(f"Test-label oracle users: {count}/{len(user_ids)}", flush=True)

    utilities_matrix = pad_rows(utility_rows, 0.0, np.float64)
    mask_matrix = pad_rows(mask_rows, False, bool)
    rank_matrix = pad_rows(rank_rows, -np.inf, np.float64)
    a3_ranks_matrix = pad_rows(a3_rank_rows, np.nan, np.float64)

    metrics = {name: box.result() for name, box in accumulators.items()}
    policies = {}
    for name in POLICY_NAMES:
        actions = np.asarray(action_lists[name], dtype=np.int64)
        policies[name] = {
            "balanced_score": balanced_metric_score(metrics[name]),
            "intervention_user_rate": float(np.mean(actions != NO_OP_ACTION)),
            "metrics": metrics[name],
            "action_quality": selected_action_quality(
                actions, utilities_matrix, mask_matrix
            ),
        }

    learned = policies["learned_gate_learned_rank"]["balanced_score"]
    oracle_gate = policies["oracle_gate_learned_rank"]["balanced_score"]
    oracle_rank = policies["learned_gate_oracle_rank"]["balanced_score"]
    full_oracle = policies["oracle_gate_oracle_rank"]["balanced_score"]
    decomposition = {
        "learned_policy_balanced_score": learned,
        "oracle_gate_gain_over_learned": float(oracle_gate - learned),
        "oracle_rank_gain_over_learned": float(oracle_rank - learned),
        "full_oracle_gain_over_learned": float(full_oracle - learned),
        "rank_is_larger_recoverable_gap": bool(
            (oracle_rank - learned) > (oracle_gate - learned)
        ),
    }

    payload = {
        "dataset": args.dataset,
        "seed": int(args.seed),
        "split": "test_label_oracle",
        "selected_gate_threshold": threshold,
        "baseline_metrics": {
            "A0": metrics["A0"],
            "A3": metrics["A3"],
            "StaticFusion": metrics["StaticFusion"],
        },
        "oracle_policy_results": policies,
        "decomposition": decomposition,
        "test_label_learnability": label_learnability_statistics(
            utilities_matrix, mask_matrix, a3_ranks_matrix
        ),
        "group_closed_loop": {
            name: box.result() for name, box in group_boxes.items()
        },
        "gate_score_summary": {
            "mean": float(np.mean(gate_scores)),
            "std": float(np.std(gate_scores)),
            "min": float(np.min(gate_scores)),
            "median": float(np.median(gate_scores)),
            "max": float(np.max(gate_scores)),
        },
        "interpretation_note": (
            "All policies containing 'oracle' use held-out test targets. They are "
            "upper-bound diagnostics only and cannot be reported as deployable results."
        ),
    }

    out_dir = Path(args.output_dir) / args.dataset / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "racr_v13_test_oracle_rank_diagnosis.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("TEST_BASELINES =", payload["baseline_metrics"])
    for name, values in policies.items():
        print(f"TEST_POLICY_{name} =", values)
    print("TEST_ORACLE_DECOMPOSITION =", decomposition)
    print("TEST_LABEL_LEARNABILITY =", payload["test_label_learnability"])
    for name, values in payload["group_closed_loop"].items():
        print(f"TEST_GROUP_{name} =", values)
    print("RESULT_SAVED =", out_path)


if __name__ == "__main__":
    main()
