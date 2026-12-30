#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Route-dev diagnostic decomposition for RACR-V1.2."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from formal_racr_v12 import (
    _predict_actions_from_records,
    compute_route_dev_diagnostics,
    evaluate_records,
    load_v12_model,
)
from racr_v12_core import (
    NO_OP_BIASES,
    load_user_list_dataset,
    standardize_records,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["sports", "clothing", "baby"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data_dir", default="formal_racr_v12_data")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--result_json", required=True)
    parser.add_argument("--output_dir", default="formal_racr_v12_results")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    data_path = Path(args.data_dir) / args.dataset / f"seed{args.seed}"
    records = load_user_list_dataset(data_path / "route_dev_user_lists.npz")
    model, mean, std, checkpoint = load_v12_model(args.model_path, device)
    standardized = standardize_records(records, mean, std)
    result_payload = json.loads(Path(args.result_json).read_text(encoding="utf-8"))
    selected_bias = float(result_payload["selected_no_op_bias"])
    targets = np.asarray([record.target_action for record in records], dtype=np.int64)

    rows = []
    for bias in NO_OP_BIASES:
        results, diagnostics, predictions = evaluate_records(
            model,
            standardized,
            no_op_bias=float(bias),
            batch_size=args.batch_size,
            device=device,
        )
        rows.append(
            {
                "no_op_bias": float(bias),
                "recommendation": results["RACR_V12"],
                "routing": diagnostics,
                "predicted_action_counts": {
                    str(key): int(value)
                    for key, value in Counter(predictions.tolist()).items()
                },
            }
        )

    selected_predictions = _predict_actions_from_records(
        model,
        standardized,
        no_op_bias=selected_bias,
        batch_size=args.batch_size,
        device=device,
    )
    selected_diag = compute_route_dev_diagnostics(targets, selected_predictions)
    list_lengths = np.asarray([len(record.candidate_ids) for record in records], dtype=np.int64)
    positive_mask = targets != 0
    random_top1 = (
        None
        if not np.any(positive_mask)
        else float(
            np.mean(
                [
                    1.0 / max(len(record.candidate_ids), 1)
                    for record, is_positive in zip(records, positive_mask.tolist())
                    if is_positive
                ]
            )
        )
    )
    selected_diag["random_candidate_top1_baseline"] = random_top1
    selected_diag["candidate_top1_lift_over_random"] = (
        None
        if random_top1 in (None, 0.0)
        or selected_diag["positive_user_candidate_top1_accuracy"] is None
        else selected_diag["positive_user_candidate_top1_accuracy"] / random_top1
    )

    payload = {
        "dataset": args.dataset,
        "seed": int(args.seed),
        "selected_no_op_bias": selected_bias,
        "label_balance": {
            "users": int(len(records)),
            "noop_users": int(np.sum(targets == 0)),
            "intervention_users": int(np.sum(targets != 0)),
            "intervention_user_rate": float(np.mean(targets != 0)) if len(targets) else 0.0,
            "mean_candidate_list_length": float(np.mean(list_lengths)) if len(list_lengths) else 0.0,
            "max_candidate_list_length": int(np.max(list_lengths)) if len(list_lengths) else 0,
        },
        "selected_bias_diagnostics": selected_diag,
        "selected_action_counts": {
            str(key): int(value)
            for key, value in Counter(selected_predictions.tolist()).items()
        },
        "bias_diagnostics": rows,
        "checkpoint_training_meta": checkpoint.get("training_meta", {}),
    }
    out_dir = Path(args.output_dir) / args.dataset / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "racr_v12_diagnosis.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("LABEL_BALANCE =", payload["label_balance"])
    print("SELECTED_BIAS_DIAGNOSTICS =", selected_diag)
    print("SELECTED_ACTION_COUNTS =", payload["selected_action_counts"])
    print("RESULT_SAVED =", out_path)


if __name__ == "__main__":
    main()
