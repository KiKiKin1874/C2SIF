#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Diagnose complete NO_OP collapse in RACR-V1.2.

This script is read-only:
- does not retrain the model;
- does not modify results;
- does not use test labels;
- inspects route-dev logits, candidate ranking, NO_OP calibration,
  training history, and the saved bias-selection table.
"""

from __future__ import print_function

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from formal_racr_v12 import load_v12_model
from racr_v12_core import (
    NO_OP_ACTION,
    load_user_list_dataset,
    pad_list_records,
    standardize_records,
)


def _move_batch(batch, device):
    output = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            output[key] = value.to(device)
        else:
            output[key] = value
    return output


def _quantile_dict(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return None
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "q01": float(np.quantile(values, 0.01)),
        "q05": float(np.quantile(values, 0.05)),
        "q25": float(np.quantile(values, 0.25)),
        "median": float(np.quantile(values, 0.50)),
        "q75": float(np.quantile(values, 0.75)),
        "q95": float(np.quantile(values, 0.95)),
        "q99": float(np.quantile(values, 0.99)),
        "max": float(np.max(values)),
    }


def _safe_div(numerator, denominator):
    if denominator == 0:
        return None
    return float(numerator) / float(denominator)


def _routing_metrics(targets, predictions):
    targets = np.asarray(targets, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)

    true_intervention = targets != NO_OP_ACTION
    predicted_intervention = predictions != NO_OP_ACTION

    tp = int(np.sum(true_intervention & predicted_intervention))
    fp = int(np.sum((~true_intervention) & predicted_intervention))
    fn = int(np.sum(true_intervention & (~predicted_intervention)))
    tn = int(np.sum((~true_intervention) & (~predicted_intervention)))

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = None
    if precision is not None and recall is not None and precision + recall > 0:
        f1 = 2.0 * precision * recall / (precision + recall)

    positive = true_intervention
    candidate_top1 = None
    if np.any(positive):
        candidate_top1 = float(np.mean(predictions[positive] == targets[positive]))

    return {
        "predicted_intervention_users": int(np.sum(predicted_intervention)),
        "intervention_rate": float(np.mean(predicted_intervention)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "overall_action_accuracy": float(np.mean(predictions == targets)),
        "positive_user_exact_action_accuracy": candidate_top1,
    }


def _print_json(label, value):
    print(label, "=", json.dumps(value, ensure_ascii=False, sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="sports",
                        choices=["sports", "clothing", "baby"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_dir", default="formal_racr_v12_data")
    parser.add_argument(
        "--model_path",
        default="formal_racr_v12_results/sports/seed42/racr_v12_model.pt",
    )
    parser.add_argument(
        "--result_json",
        default="formal_racr_v12_results/sports/seed42/racr_v12_results.json",
    )
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"],
                        default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    result_path = Path(args.result_json)
    result = json.loads(result_path.read_text(encoding="utf-8"))

    data_path = Path(args.data_dir) / args.dataset / ("seed%d" % args.seed)
    records = load_user_list_dataset(data_path / "route_dev_user_lists.npz")
    model, mean, std, checkpoint = load_v12_model(args.model_path, device)
    records_std = standardize_records(records, mean, std)

    print("========== SAVED SELECTION ==========")
    print("selected_no_op_bias =", result.get("selected_no_op_bias"))
    _print_json("selected_bias_row", result.get("selected_bias_row"))
    print()

    print("========== BIAS TABLE ==========")
    for row in result.get("bias_selection_table", []):
        compact = {
            "no_op_bias": row.get("no_op_bias"),
            "balanced_score": row.get("balanced_score"),
            "recall@10": row.get("recall@10"),
            "recall@20": row.get("recall@20"),
            "ndcg@10": row.get("ndcg@10"),
            "ndcg@20": row.get("ndcg@20"),
            "intervention_rate": row.get("intervention_rate"),
            "avg_promotions_per_user": row.get("avg_promotions_per_user"),
            "routing": row.get("route_dev_diagnostics"),
        }
        _print_json("BIAS", compact)
    print()

    history = result.get("model_meta", {}).get("history", [])
    print("========== TRAINING HISTORY ==========")
    if not history:
        print("history = missing")
    else:
        print("epochs =", len(history))
        _print_json("first_epoch", history[0])
        best_loss_row = min(history, key=lambda row: float(row["dev_loss"]))
        best_score_row = max(
            history,
            key=lambda row: (
                float(row["dev_balanced_score"]),
                -float(row["dev_loss"]),
                -float(row["dev_intervention_rate"]),
            ),
        )
        _print_json("min_dev_loss_epoch", best_loss_row)
        _print_json("max_dev_score_epoch", best_score_row)
        _print_json("last_epoch", history[-1])
        print("history_rows:")
        for row in history:
            _print_json("EPOCH", row)
    print()

    loader = DataLoader(
        records_std,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=0,
        collate_fn=pad_list_records,
    )

    all_targets = []
    all_noop = []
    all_max_candidate = []
    all_candidate_only_actions = []
    positive_target_candidate_ranks = []
    positive_target_minus_noop = []
    positive_target_minus_best_other_candidate = []
    positive_best_candidate_minus_noop = []
    candidate_counts = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = _move_batch(batch, device)
            logits = model(
                batch["candidate_features"],
                batch["candidate_mask"],
            )
            action_mask = batch["action_mask"]
            targets = batch["target_actions"]

            noop_logits = logits[:, 0]
            candidate_logits = logits[:, 1:].masked_fill(
                ~batch["candidate_mask"], float("-inf")
            )
            max_candidate_logits, max_candidate_offsets = candidate_logits.max(dim=1)
            has_candidates = batch["candidate_mask"].any(dim=1)
            max_candidate_logits = torch.where(
                has_candidates,
                max_candidate_logits,
                torch.full_like(max_candidate_logits, float("-inf")),
            )
            candidate_only_actions = max_candidate_offsets + 1
            candidate_only_actions = torch.where(
                has_candidates,
                candidate_only_actions,
                torch.zeros_like(candidate_only_actions),
            )

            all_targets.append(targets.cpu().numpy())
            all_noop.append(noop_logits.cpu().numpy())
            all_max_candidate.append(max_candidate_logits.cpu().numpy())
            all_candidate_only_actions.append(
                candidate_only_actions.cpu().numpy()
            )
            candidate_counts.extend(
                batch["candidate_mask"].sum(dim=1).cpu().numpy().tolist()
            )

            for row_index in range(len(targets)):
                target_action = int(targets[row_index].item())
                if target_action == NO_OP_ACTION:
                    continue

                real_count = int(batch["candidate_mask"][row_index].sum().item())
                real_logits = candidate_logits[row_index, :real_count]
                target_offset = target_action - 1
                target_logit = real_logits[target_offset]
                noop_logit = noop_logits[row_index]

                descending = torch.argsort(real_logits, descending=True)
                rank_positions = torch.nonzero(
                    descending == target_offset,
                    as_tuple=False,
                )
                target_rank = int(rank_positions[0, 0].item()) + 1
                positive_target_candidate_ranks.append(target_rank)

                if real_count > 1:
                    competitors = real_logits.clone()
                    competitors[target_offset] = float("-inf")
                    best_other = competitors.max()
                    positive_target_minus_best_other_candidate.append(
                        float((target_logit - best_other).cpu())
                    )

                positive_target_minus_noop.append(
                    float((target_logit - noop_logit).cpu())
                )
                positive_best_candidate_minus_noop.append(
                    float((real_logits.max() - noop_logit).cpu())
                )

    targets = np.concatenate(all_targets).astype(np.int64)
    noop_logits = np.concatenate(all_noop).astype(np.float64)
    max_candidate_logits = np.concatenate(all_max_candidate).astype(np.float64)
    candidate_only_actions = np.concatenate(
        all_candidate_only_actions
    ).astype(np.int64)

    finite = np.isfinite(max_candidate_logits)
    raw_margin = max_candidate_logits[finite] - noop_logits[finite]
    true_intervention = targets != NO_OP_ACTION
    true_noop = targets == NO_OP_ACTION

    print("========== LOGIT DECOMPOSITION ==========")
    _print_json("candidate_count_distribution",
                _quantile_dict(candidate_counts))
    _print_json("max_candidate_minus_noop_all",
                _quantile_dict(raw_margin))
    _print_json(
        "max_candidate_minus_noop_true_noop",
        _quantile_dict(
            max_candidate_logits[true_noop & finite]
            - noop_logits[true_noop & finite]
        ),
    )
    _print_json(
        "max_candidate_minus_noop_true_intervention",
        _quantile_dict(
            max_candidate_logits[true_intervention & finite]
            - noop_logits[true_intervention & finite]
        ),
    )
    _print_json("target_candidate_minus_noop_positive_users",
                _quantile_dict(positive_target_minus_noop))
    _print_json("best_candidate_minus_noop_positive_users",
                _quantile_dict(positive_best_candidate_minus_noop))
    _print_json(
        "target_candidate_minus_best_other_positive_users",
        _quantile_dict(positive_target_minus_best_other_candidate),
    )
    print()

    positive_count = int(np.sum(true_intervention))
    candidate_only_top1 = None
    if positive_count:
        candidate_only_top1 = float(
            np.mean(
                candidate_only_actions[true_intervention]
                == targets[true_intervention]
            )
        )
    ranks = np.asarray(positive_target_candidate_ranks, dtype=np.int64)
    candidate_rank_report = {
        "positive_users": positive_count,
        "candidate_only_top1_accuracy": candidate_only_top1,
        "candidate_only_top5_accuracy": (
            None if ranks.size == 0 else float(np.mean(ranks <= 5))
        ),
        "candidate_only_top10_accuracy": (
            None if ranks.size == 0 else float(np.mean(ranks <= 10))
        ),
        "target_candidate_rank_mean": (
            None if ranks.size == 0 else float(np.mean(ranks))
        ),
        "target_candidate_rank_median": (
            None if ranks.size == 0 else float(np.median(ranks))
        ),
        "random_top1_baseline": (
            None
            if positive_count == 0
            else float(
                np.mean(
                    1.0
                    / np.maximum(
                        np.asarray(candidate_counts, dtype=np.float64)[
                            true_intervention
                        ],
                        1.0,
                    )
                )
            )
        ),
    }

    print("========== CANDIDATE-ONLY RANKING ==========")
    _print_json("candidate_ranking", candidate_rank_report)
    print()

    print("========== WIDE NO_OP BIAS SWEEP ==========")
    wide_biases = [
        -10.0, -7.5, -5.0, -4.0, -3.0, -2.5, -2.0,
        -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5,
        2.0, 3.0, 5.0,
    ]
    for bias in wide_biases:
        adjusted_noop = noop_logits + float(bias)
        predictions = np.where(
            max_candidate_logits > adjusted_noop,
            candidate_only_actions,
            NO_OP_ACTION,
        )
        metrics = _routing_metrics(targets, predictions)
        metrics["no_op_bias"] = float(bias)
        _print_json("SWEEP", metrics)

    print()
    print("========== CHECKPOINT META ==========")
    _print_json("checkpoint_training_meta",
                checkpoint.get("training_meta", {}))


if __name__ == "__main__":
    main()
