#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Route-dev Oracle Gate/Rank decomposition and label learnability diagnosis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from formal_racr_v13 import (
    collect_model_outputs,
    evaluate_records_with_actions,
    evaluate_task_capability,
    load_v13_model,
)
from racr_v12_core import (
    NO_OP_ACTION,
    balanced_metric_score,
    load_user_list_dataset,
    standardize_records,
)
from racr_v13_oracle_diagnostics_core import (
    build_oracle_policy_actions,
    label_learnability_statistics,
    selected_action_quality,
)


def pad_candidate_a3_ranks(records, width: int) -> np.ndarray:
    ranks = np.full((len(records), width), np.nan, dtype=np.float64)
    for row, record in enumerate(records):
        count = min(len(record.candidate_a3_ranks), width)
        if count:
            ranks[row, :count] = np.asarray(record.candidate_a3_ranks[:count], dtype=np.float64)
    return ranks


def summarize_policy(records, name: str, actions: np.ndarray, utilities, mask) -> dict:
    metrics = evaluate_records_with_actions(records, actions, method_name=name)
    method_metrics = metrics[name]
    return {
        "intervention_user_rate": float(np.mean(actions != NO_OP_ACTION)) if len(actions) else 0.0,
        "balanced_score": balanced_metric_score(method_metrics),
        "metrics": method_metrics,
        "action_quality": selected_action_quality(actions, utilities, mask),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["sports", "clothing", "baby"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data_dir", default="formal_racr_v12_data")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--result_json", required=True)
    parser.add_argument("--output_dir", default="formal_racr_v13_oracle_diagnosis_results")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    result = json.loads(Path(args.result_json).read_text(encoding="utf-8"))
    threshold = float(result["selected_gate_threshold"])

    data_path = Path(args.data_dir) / args.dataset / f"seed{args.seed}"
    records = load_user_list_dataset(data_path / "route_dev_user_lists.npz")
    model, feature_mean, feature_std, checkpoint = load_v13_model(args.model_path, device)
    standardized = standardize_records(records, feature_mean, feature_std)
    outputs = collect_model_outputs(
        model, standardized, batch_size=args.batch_size, device=device
    )
    policies = build_oracle_policy_actions(
        outputs["gate_scores"],
        outputs["rank_logits"],
        outputs["candidate_mask"],
        outputs["candidate_utilities"],
        threshold=threshold,
    )

    width = outputs["candidate_mask"].shape[1]
    a3_ranks = pad_candidate_a3_ranks(records, width)
    learnability = label_learnability_statistics(
        outputs["candidate_utilities"],
        outputs["candidate_mask"],
        a3_ranks,
    )
    capability = evaluate_task_capability(outputs)
    policy_results = {
        name: summarize_policy(
            records,
            name,
            actions,
            outputs["candidate_utilities"],
            outputs["candidate_mask"],
        )
        for name, actions in policies.items()
    }

    learned = policy_results["learned_gate_learned_rank"]["balanced_score"]
    oracle_gate = policy_results["oracle_gate_learned_rank"]["balanced_score"]
    oracle_rank = policy_results["learned_gate_oracle_rank"]["balanced_score"]
    full_oracle = policy_results["oracle_gate_oracle_rank"]["balanced_score"]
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
        "split": "route_dev",
        "selected_gate_threshold": threshold,
        "current_task_capability": capability,
        "label_learnability": learnability,
        "oracle_policy_results": policy_results,
        "decomposition": decomposition,
        "checkpoint_training_meta": checkpoint.get("training_meta", {}),
        "interpretation_note": (
            "Oracle policies use route-dev counterfactual utility labels and are "
            "diagnostic upper bounds, not valid model results."
        ),
    }

    out_dir = Path(args.output_dir) / args.dataset / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "racr_v13_oracle_rank_diagnosis.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("CURRENT_GATE_DIAGNOSTICS =", capability["gate"])
    print("CURRENT_CANDIDATE_RANKING_DIAGNOSTICS =", capability["ranking"])
    print("LABEL_LEARNABILITY =", learnability)
    for name, values in policy_results.items():
        print(f"POLICY_{name} =", values)
    print("ORACLE_DECOMPOSITION =", decomposition)
    print("RESULT_SAVED =", out_path)


if __name__ == "__main__":
    main()
