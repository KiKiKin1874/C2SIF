#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Route-dev diagnosis for RACR-V1.3F."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from diagnose_racr_v13 import selected_action_diagnostics
from formal_racr_v13 import collect_model_outputs
from formal_racr_v13f import evaluate_v13f_capability, load_v13f_model
from racr_v12_core import NO_OP_ACTION, load_user_list_dataset, standardize_records
from racr_v13_core import compute_task_score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["sports", "clothing", "baby"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data_dir", default="formal_racr_v12_data")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--result_json", required=True)
    parser.add_argument("--output_dir", default="formal_racr_v13f_results")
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
    model, mean, std, checkpoint = load_v13f_model(args.model_path, device)
    standardized = standardize_records(records, mean, std)
    outputs = collect_model_outputs(
        model, standardized, batch_size=args.batch_size, device=device
    )
    capability = evaluate_v13f_capability(outputs)
    task_score = compute_task_score(
        capability["gate"]["average_precision"], capability["ranking"]["mrr"]
    )
    selected = selected_action_diagnostics(outputs, threshold)
    list_lengths = np.asarray(
        [len(record.candidate_ids) for record in records], dtype=np.int64
    )
    label_balance = {
        "users": int(len(records)),
        "noop_users": int(np.sum(outputs["target_actions"] == NO_OP_ACTION)),
        "intervention_users": int(np.sum(outputs["target_actions"] != NO_OP_ACTION)),
        "intervention_user_rate": float(
            np.mean(outputs["target_actions"] != NO_OP_ACTION)
        ),
        "mean_candidate_list_length": (
            float(np.mean(list_lengths)) if len(list_lengths) else 0.0
        ),
        "max_candidate_list_length": (
            int(np.max(list_lengths)) if len(list_lengths) else 0
        ),
    }
    training_meta = checkpoint.get("training_meta", {})
    payload = {
        "dataset": args.dataset,
        "seed": int(args.seed),
        "selected_gate_threshold": threshold,
        "label_balance": label_balance,
        "gate_diagnostics": capability["gate"],
        "candidate_ranking_diagnostics": capability["ranking"],
        "task_score": task_score,
        "selected_threshold_diagnostics": selected,
        "threshold_selection_table": result.get("threshold_selection_table", []),
        "checkpoint_training_meta": training_meta,
        "rank_freeze_verification": {
            "rank_frozen_during_gate_training": training_meta.get(
                "rank_frozen_during_gate_training"
            ),
            "rank_state_unchanged_after_gate_training": training_meta.get(
                "rank_state_unchanged_after_gate_training"
            ),
        },
    }
    out_dir = Path(args.output_dir) / args.dataset / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "racr_v13f_diagnosis.json"
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("LABEL_BALANCE =", label_balance)
    print("BEST_RANK_CHECKPOINT =", training_meta.get("best_rank_checkpoint_row"))
    print("BEST_GATE_CHECKPOINT =", training_meta.get("best_gate_checkpoint_row"))
    print(
        "RANK_STATE_UNCHANGED_AFTER_GATE_TRAINING =",
        training_meta.get("rank_state_unchanged_after_gate_training"),
    )
    print("GATE_DIAGNOSTICS =", capability["gate"])
    print("CANDIDATE_RANKING_DIAGNOSTICS =", capability["ranking"])
    print("TASK_SCORE =", task_score)
    print("SELECTED_THRESHOLD_DIAGNOSTICS =", selected)
    print("SELECTED_ACTION_COUNTS =", selected["selected_action_counts"])
    print("RESULT_SAVED =", out_path)


if __name__ == "__main__":
    main()
