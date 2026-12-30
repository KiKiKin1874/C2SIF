#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Route-dev diagnosis for RACR-V1.3 gate and conditional rank heads."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from formal_racr_v13 import (
    collect_model_outputs,
    evaluate_task_capability,
    load_v13_model,
)
from racr_v12_core import NO_OP_ACTION, load_user_list_dataset, standardize_records
from racr_v13_core import apply_gate_and_rank, gate_diagnostics


def selected_action_diagnostics(outputs: dict, threshold: float) -> dict:
    actions = apply_gate_and_rank(
        outputs["gate_scores"],
        outputs["rank_logits"],
        outputs["candidate_mask"],
        threshold,
    )
    labels = (outputs["target_actions"] != NO_OP_ACTION).astype(np.int64)
    gate = gate_diagnostics(labels, outputs["gate_scores"], threshold)
    predicted = actions != NO_OP_ACTION
    selected_positive = 0
    selected_count = int(np.sum(predicted))
    exact_candidate = 0
    for row, action in enumerate(actions.tolist()):
        if action == NO_OP_ACTION:
            continue
        offset = action - 1
        if outputs["candidate_utilities"][row, offset] > 0:
            selected_positive += 1
        if action == int(outputs["target_actions"][row]):
            exact_candidate += 1
    return {
        **gate,
        "selected_action_counts": {
            str(key): int(value) for key, value in Counter(actions.tolist()).items()
        },
        "selected_candidate_positive_precision": (
            None if selected_count == 0 else selected_positive / selected_count
        ),
        "selected_candidate_exact_precision": (
            None if selected_count == 0 else exact_candidate / selected_count
        ),
        "selected_positive_candidates": int(selected_positive),
        "selected_candidates": int(selected_count),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["sports", "clothing", "baby"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data_dir", default="formal_racr_v12_data")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--result_json", required=True)
    parser.add_argument("--output_dir", default="formal_racr_v13_results")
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
    model, mean, std, checkpoint = load_v13_model(args.model_path, device)
    standardized = standardize_records(records, mean, std)
    outputs = collect_model_outputs(
        model, standardized, batch_size=args.batch_size, device=device
    )
    capability = evaluate_task_capability(outputs)
    selected = selected_action_diagnostics(outputs, threshold)
    list_lengths = np.asarray([len(record.candidate_ids) for record in records], dtype=np.int64)
    label_balance = {
        "users": int(len(records)),
        "noop_users": int(np.sum(outputs["target_actions"] == NO_OP_ACTION)),
        "intervention_users": int(np.sum(outputs["target_actions"] != NO_OP_ACTION)),
        "intervention_user_rate": float(np.mean(outputs["target_actions"] != NO_OP_ACTION)),
        "mean_candidate_list_length": float(np.mean(list_lengths)) if len(list_lengths) else 0.0,
        "max_candidate_list_length": int(np.max(list_lengths)) if len(list_lengths) else 0,
    }
    payload = {
        "dataset": args.dataset,
        "seed": int(args.seed),
        "selected_gate_threshold": threshold,
        "label_balance": label_balance,
        "gate_diagnostics": capability["gate"],
        "candidate_ranking_diagnostics": capability["ranking"],
        "task_score": capability["task_score"],
        "selected_threshold_diagnostics": selected,
        "threshold_selection_table": result.get("threshold_selection_table", []),
        "checkpoint_training_meta": checkpoint.get("training_meta", {}),
    }
    out_dir = Path(args.output_dir) / args.dataset / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "racr_v13_diagnosis.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("LABEL_BALANCE =", label_balance)
    print("GATE_DIAGNOSTICS =", capability["gate"])
    print("CANDIDATE_RANKING_DIAGNOSTICS =", capability["ranking"])
    print("TASK_SCORE =", capability["task_score"])
    print("SELECTED_THRESHOLD_DIAGNOSTICS =", selected)
    print("SELECTED_ACTION_COUNTS =", selected["selected_action_counts"])
    print("RESULT_SAVED =", out_path)


if __name__ == "__main__":
    main()
