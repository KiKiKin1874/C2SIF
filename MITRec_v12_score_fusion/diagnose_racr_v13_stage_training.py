#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Retrain Sports seed42 once to compare Rank warm-up and joint training."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from formal_racr_v13 import (
    _data_loader,
    _train_epoch,
    choose_best_checkpoint_row,
    collect_model_outputs,
    evaluate_dev_loss,
    evaluate_task_capability,
)
from racr_v12_core import (
    V12_FEATURE_NAMES,
    compute_feature_standardization,
    load_user_list_dataset,
    records_feature_matrix,
    set_seed,
    standardize_records,
)
from racr_v13_core import (
    HierarchicalRACRRouter,
    compute_gate_pos_weight,
    set_gate_trainable,
)


def cpu_state_dict(model) -> dict:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def choose_best_warmup_row(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("Warm-up history cannot be empty")
    return min(
        rows,
        key=lambda row: (
            -float(row.get("candidate_mrr") or 0.0),
            -float(row.get("candidate_top1") or 0.0),
            -float(row.get("candidate_top10") or 0.0),
            float(row["train_total_loss"]),
            int(row["epoch"]),
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["sports", "clothing", "baby"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data_dir", default="formal_racr_v12_data")
    parser.add_argument(
        "--output_dir", default="formal_racr_v13_stage_diagnosis_results"
    )
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--embedding_dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--warmup_epochs", type=int, default=10)
    parser.add_argument("--joint_epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--margin", type=float, default=0.20)
    parser.add_argument("--hard_loss_weight", type=float, default=0.20)
    parser.add_argument("--gradient_clip", type=float, default=5.0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    set_seed(args.seed)
    data_path = Path(args.data_dir) / args.dataset / f"seed{args.seed}"
    train_records = load_user_list_dataset(data_path / "route_train_user_lists.npz")
    dev_records = load_user_list_dataset(data_path / "route_dev_user_lists.npz")

    feature_mean, feature_std = compute_feature_standardization(
        records_feature_matrix(train_records)
    )
    train_std = standardize_records(train_records, feature_mean, feature_std)
    dev_std = standardize_records(dev_records, feature_mean, feature_std)
    gate_pos_weight = compute_gate_pos_weight(
        np.asarray([record.target_action for record in train_std], dtype=np.int64)
    )

    model = HierarchicalRACRRouter(
        input_dim=len(V12_FEATURE_NAMES),
        hidden_dim=args.hidden_dim,
        embedding_dim=args.embedding_dim,
        dropout=args.dropout,
    ).to(device)
    train_loader = _data_loader(
        train_std, args.batch_size, True, args.seed, device
    )

    # Stage 1: rank-only warm-up. Evaluate Rank on route-dev after every epoch.
    set_gate_trainable(model, False)
    warmup_optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    warmup_history: list[dict] = []
    warmup_states: dict[int, dict] = {}
    for epoch in range(1, args.warmup_epochs + 1):
        losses = _train_epoch(
            model,
            train_loader,
            warmup_optimizer,
            gate_pos_weight=gate_pos_weight,
            margin=args.margin,
            hard_loss_weight=args.hard_loss_weight,
            gradient_clip=args.gradient_clip,
            device=device,
            include_gate=False,
        )
        capability = evaluate_task_capability(
            collect_model_outputs(
                model, dev_std, batch_size=args.batch_size, device=device
            )
        )
        ranking = capability["ranking"]
        row = {
            "stage": "rank_warmup",
            "epoch": int(epoch),
            "train_total_loss": float(losses["total"]),
            "train_rank_loss": float(losses["rank"]),
            "train_hard_loss": float(losses["hard"]),
            "candidate_top1": ranking["top1_accuracy"],
            "candidate_top5": ranking["top5_accuracy"],
            "candidate_top10": ranking["top10_accuracy"],
            "candidate_mrr": ranking["mrr"],
            "candidate_mean_rank": ranking["mean_rank"],
            "candidate_median_rank": ranking["median_rank"],
        }
        warmup_history.append(row)
        warmup_states[epoch] = cpu_state_dict(model)
        print("WARMUP_STAGE_ROW =", row, flush=True)

    best_warmup_row = choose_best_warmup_row(warmup_history)
    best_warmup_state = warmup_states[int(best_warmup_row["epoch"])]
    final_warmup_row = warmup_history[-1]

    # Preserve the original V1.3 protocol: joint training starts from final warm-up.
    set_gate_trainable(model, True)
    joint_optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    joint_history: list[dict] = []
    best_joint_row = None
    best_joint_state = None
    bad_epochs = 0
    for epoch in range(1, args.joint_epochs + 1):
        train_losses = _train_epoch(
            model,
            train_loader,
            joint_optimizer,
            gate_pos_weight=gate_pos_weight,
            margin=args.margin,
            hard_loss_weight=args.hard_loss_weight,
            gradient_clip=args.gradient_clip,
            device=device,
            include_gate=True,
        )
        dev_losses = evaluate_dev_loss(
            model,
            dev_std,
            gate_pos_weight=gate_pos_weight,
            margin=args.margin,
            hard_loss_weight=args.hard_loss_weight,
            batch_size=args.batch_size,
            device=device,
        )
        capability = evaluate_task_capability(
            collect_model_outputs(
                model, dev_std, batch_size=args.batch_size, device=device
            )
        )
        ranking = capability["ranking"]
        gate = capability["gate"]
        row = {
            "stage": "joint",
            "epoch": int(epoch),
            "train_total_loss": float(train_losses["total"]),
            "train_gate_loss": float(train_losses["gate"]),
            "train_rank_loss": float(train_losses["rank"]),
            "train_hard_loss": float(train_losses["hard"]),
            "dev_total_loss": float(dev_losses["total"]),
            "dev_gate_loss": float(dev_losses["gate"]),
            "dev_rank_loss": float(dev_losses["rank"]),
            "dev_hard_loss": float(dev_losses["hard"]),
            "gate_roc_auc": gate["roc_auc"],
            "gate_average_precision": gate["average_precision"],
            "candidate_top1": ranking["top1_accuracy"],
            "candidate_top5": ranking["top5_accuracy"],
            "candidate_top10": ranking["top10_accuracy"],
            "candidate_mrr": ranking["mrr"],
            "candidate_mean_rank": ranking["mean_rank"],
            "candidate_median_rank": ranking["median_rank"],
            "task_score": capability["task_score"],
        }
        joint_history.append(row)
        print("JOINT_STAGE_ROW =", row, flush=True)

        selected = choose_best_checkpoint_row(joint_history)
        improved = best_joint_row is None or int(selected["epoch"]) == int(epoch)
        if improved:
            best_joint_row = dict(row)
            best_joint_state = cpu_state_dict(model)
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print("STAGE_DIAGNOSIS_EARLY_STOP_EPOCH =", epoch, flush=True)
                break

    if best_joint_state is None or best_joint_row is None:
        raise RuntimeError("No joint checkpoint selected")

    rank_delta = {
        "candidate_top1": float(
            (best_joint_row["candidate_top1"] or 0.0)
            - (best_warmup_row["candidate_top1"] or 0.0)
        ),
        "candidate_top5": float(
            (best_joint_row["candidate_top5"] or 0.0)
            - (best_warmup_row["candidate_top5"] or 0.0)
        ),
        "candidate_top10": float(
            (best_joint_row["candidate_top10"] or 0.0)
            - (best_warmup_row["candidate_top10"] or 0.0)
        ),
        "candidate_mrr": float(
            (best_joint_row["candidate_mrr"] or 0.0)
            - (best_warmup_row["candidate_mrr"] or 0.0)
        ),
        "candidate_mean_rank": float(
            (best_joint_row["candidate_mean_rank"] or 0.0)
            - (best_warmup_row["candidate_mean_rank"] or 0.0)
        ),
    }
    negative_transfer = bool(
        rank_delta["candidate_mrr"] < 0.0
        and rank_delta["candidate_top10"] < 0.0
    )

    out_dir = Path(args.output_dir) / args.dataset / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    warmup_path = out_dir / "racr_v13_best_warmup_rank_checkpoint.pt"
    joint_path = out_dir / "racr_v13_best_joint_checkpoint.pt"
    torch.save(
        {
            "model_state_dict": best_warmup_state,
            "feature_mean": feature_mean,
            "feature_std": feature_std,
            "feature_names": V12_FEATURE_NAMES,
            "model_meta": {
                "hidden_dim": args.hidden_dim,
                "embedding_dim": args.embedding_dim,
                "dropout": args.dropout,
            },
            "stage": "rank_warmup",
            "selected_row": best_warmup_row,
        },
        warmup_path,
    )
    torch.save(
        {
            "model_state_dict": best_joint_state,
            "feature_mean": feature_mean,
            "feature_std": feature_std,
            "feature_names": V12_FEATURE_NAMES,
            "model_meta": {
                "hidden_dim": args.hidden_dim,
                "embedding_dim": args.embedding_dim,
                "dropout": args.dropout,
            },
            "stage": "joint",
            "selected_row": best_joint_row,
        },
        joint_path,
    )

    payload = {
        "dataset": args.dataset,
        "seed": int(args.seed),
        "protocol": (
            "Fresh V1.3 retraining with route-dev Rank diagnostics after every "
            "warm-up and joint epoch. Joint training starts from final warm-up "
            "to match the original V1.3 implementation."
        ),
        "gate_pos_weight": float(gate_pos_weight),
        "best_warmup_row": best_warmup_row,
        "final_warmup_row": final_warmup_row,
        "best_joint_row": best_joint_row,
        "rank_delta_best_joint_minus_best_warmup": rank_delta,
        "negative_transfer_detected": negative_transfer,
        "warmup_history": warmup_history,
        "joint_history": joint_history,
        "warmup_checkpoint": str(warmup_path),
        "joint_checkpoint": str(joint_path),
    }
    result_path = out_dir / "racr_v13_stage_diagnosis.json"
    result_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("BEST_WARMUP_RANK =", best_warmup_row)
    print("FINAL_WARMUP_RANK =", final_warmup_row)
    print("BEST_JOINT_RANK =", best_joint_row)
    print("RANK_DELTA_JOINT_MINUS_WARMUP =", rank_delta)
    print("NEGATIVE_TRANSFER_DETECTED =", negative_transfer)
    print("RESULT_SAVED =", result_path)
    print("WARMUP_MODEL_SAVED =", warmup_path)
    print("JOINT_MODEL_SAVED =", joint_path)


if __name__ == "__main__":
    main()
