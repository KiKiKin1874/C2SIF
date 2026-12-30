#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train and evaluate RACR-V1.3F: independent encoders with frozen Rank.

This is a controlled ablation of RACR-V1.3. It keeps the V1.3 labels,
losses, candidate space, promotion rule, and threshold search unchanged.
Only two mechanisms change:
- Gate and Rank no longer share encoder parameters.
- The best warm-up Rank checkpoint is restored and frozen before Gate training.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np
import torch

from racr_v12_core import (
    CANDIDATE_K,
    METRIC_KEYS,
    NO_OP_ACTION,
    PROTECTED_TOPK,
    PROMOTE_K,
    V12_FEATURE_NAMES,
    as_int_set,
    balanced_metric_score,
    build_group_info,
    compute_feature_standardization,
    load_embeddings,
    load_user_list_dataset,
    records_feature_matrix,
    relative_comparison,
    set_seed,
    standardize_records,
)
from racr_v13_core import (
    TARGET_INTERVENTION_RATES,
    apply_gate_and_rank,
    candidate_ranking_diagnostics,
    compute_gate_pos_weight,
    gate_binary_loss,
    gate_diagnostics,
    hard_negative_margin_loss,
    intervention_rate_threshold,
    rank_listwise_loss,
)
from formal_racr_v13 import (
    _data_loader,
    _move_batch,
    collect_model_outputs,
    evaluate_records_with_actions,
    evaluate_test_once,
    choose_best_threshold_row,
)
from racr_v13f_core import (
    IndependentFrozenRACRRouter,
    clone_rank_state,
    rank_states_equal,
    set_gate_branch_trainable,
    set_rank_trainable,
)


def _finite(value, default: float = 0.0) -> float:
    return default if value is None else float(value)


def choose_best_rank_row(rows: Sequence[Mapping]) -> Dict:
    """Select the best warm-up checkpoint using Rank capability only."""
    if not rows:
        raise ValueError("Rank checkpoint rows cannot be empty")
    return min(
        (dict(row) for row in rows),
        key=lambda row: (
            -_finite(row.get("candidate_mrr")),
            -_finite(row.get("candidate_top1")),
            -_finite(row.get("candidate_top10")),
            -_finite(row.get("candidate_top5")),
            float(row.get("dev_rank_loss", float("inf"))),
            int(row["epoch"]),
        ),
    )


def choose_best_gate_row(rows: Sequence[Mapping]) -> Dict:
    """With Rank fixed, task-score selection is equivalent to maximizing Gate AP."""
    if not rows:
        raise ValueError("Gate checkpoint rows cannot be empty")
    return min(
        (dict(row) for row in rows),
        key=lambda row: (
            -_finite(row.get("gate_average_precision")),
            -_finite(row.get("gate_roc_auc")),
            float(row.get("dev_gate_loss", float("inf"))),
            int(row["epoch"]),
        ),
    )


def _rank_objective(
    rank_logits: torch.Tensor,
    candidate_utilities: torch.Tensor,
    candidate_mask: torch.Tensor,
    *,
    margin: float,
    hard_loss_weight: float,
) -> Dict[str, torch.Tensor]:
    rank = rank_listwise_loss(rank_logits, candidate_utilities, candidate_mask)
    hard = hard_negative_margin_loss(
        rank_logits, candidate_utilities, candidate_mask, margin=margin
    )
    total = rank + float(hard_loss_weight) * hard
    return {"total": total, "rank": rank, "hard": hard}


def _train_rank_epoch(
    model: IndependentFrozenRACRRouter,
    loader,
    optimizer: torch.optim.Optimizer,
    *,
    margin: float,
    hard_loss_weight: float,
    gradient_clip: float,
    device: torch.device,
) -> Dict[str, float]:
    totals = {"total": 0.0, "rank": 0.0, "hard": 0.0}
    seen = 0
    model.train()
    for batch in loader:
        batch = _move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        output = model(batch["candidate_features"], batch["candidate_mask"])
        losses = _rank_objective(
            output["rank_logits"],
            batch["candidate_utilities"],
            batch["candidate_mask"],
            margin=margin,
            hard_loss_weight=hard_loss_weight,
        )
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(list(model.rank_parameters()), float(gradient_clip))
        optimizer.step()
        size = len(batch["target_actions"])
        for key in totals:
            totals[key] += float(losses[key].detach().cpu()) * size
        seen += size
    return {key: value / max(seen, 1) for key, value in totals.items()}


def _train_gate_epoch(
    model: IndependentFrozenRACRRouter,
    loader,
    optimizer: torch.optim.Optimizer,
    *,
    gate_pos_weight: float,
    gradient_clip: float,
    device: torch.device,
) -> Dict[str, float]:
    total = 0.0
    seen = 0
    model.train()
    for batch in loader:
        batch = _move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        output = model(batch["candidate_features"], batch["candidate_mask"])
        loss = gate_binary_loss(
            output["gate_logits"], batch["gate_targets"], gate_pos_weight
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.gate_parameters()), float(gradient_clip))
        optimizer.step()
        size = len(batch["gate_targets"])
        total += float(loss.detach().cpu()) * size
        seen += size
    return {"gate": total / max(seen, 1)}


def evaluate_rank_stage(
    model: IndependentFrozenRACRRouter,
    records,
    *,
    margin: float,
    hard_loss_weight: float,
    batch_size: int,
    device: torch.device,
) -> Dict[str, float]:
    loader = _data_loader(records, batch_size, False, 0, device)
    total_rank = 0.0
    total_hard = 0.0
    seen = 0
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = _move_batch(batch, device)
            output = model(batch["candidate_features"], batch["candidate_mask"])
            losses = _rank_objective(
                output["rank_logits"],
                batch["candidate_utilities"],
                batch["candidate_mask"],
                margin=margin,
                hard_loss_weight=hard_loss_weight,
            )
            size = len(batch["target_actions"])
            total_rank += float(losses["rank"].cpu()) * size
            total_hard += float(losses["hard"].cpu()) * size
            seen += size
    outputs = collect_model_outputs(model, records, batch_size=batch_size, device=device)
    ranking = candidate_ranking_diagnostics(
        outputs["rank_logits"],
        outputs["candidate_mask"],
        outputs["target_actions"],
        outputs["candidate_utilities"],
    )
    return {
        "dev_rank_loss": total_rank / max(seen, 1),
        "dev_hard_loss": total_hard / max(seen, 1),
        "candidate_top1": ranking["top1_accuracy"],
        "candidate_top5": ranking["top5_accuracy"],
        "candidate_top10": ranking["top10_accuracy"],
        "candidate_mrr": ranking["mrr"],
        "candidate_mean_rank": ranking["mean_rank"],
        "candidate_median_rank": ranking["median_rank"],
    }


def evaluate_gate_stage(
    model: IndependentFrozenRACRRouter,
    records,
    *,
    gate_pos_weight: float,
    batch_size: int,
    device: torch.device,
) -> Dict[str, float]:
    loader = _data_loader(records, batch_size, False, 0, device)
    total = 0.0
    seen = 0
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = _move_batch(batch, device)
            output = model(batch["candidate_features"], batch["candidate_mask"])
            loss = gate_binary_loss(
                output["gate_logits"], batch["gate_targets"], gate_pos_weight
            )
            size = len(batch["gate_targets"])
            total += float(loss.cpu()) * size
            seen += size
    outputs = collect_model_outputs(model, records, batch_size=batch_size, device=device)
    labels = (outputs["target_actions"] != NO_OP_ACTION).astype(np.int64)
    gate = gate_diagnostics(labels, outputs["gate_scores"], threshold=0.5)
    return {
        "dev_gate_loss": total / max(seen, 1),
        "gate_roc_auc": gate["roc_auc"],
        "gate_average_precision": gate["average_precision"],
    }


def train_independent_frozen_router(
    train_records,
    dev_records,
    *,
    seed: int,
    hidden_dim: int,
    embedding_dim: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    warmup_epochs: int,
    gate_epochs: int,
    batch_size: int,
    patience: int,
    margin: float,
    hard_loss_weight: float,
    gradient_clip: float,
    device: torch.device,
    checkpoint_path: str | Path,
    quiet: bool = False,
) -> Tuple[IndependentFrozenRACRRouter, np.ndarray, np.ndarray, Dict]:
    if not train_records or not dev_records:
        raise ValueError("Both route-train and route-dev records are required")
    if int(warmup_epochs) < 1 or int(gate_epochs) < 1:
        raise ValueError("warmup_epochs and gate_epochs must both be positive")

    set_seed(seed)
    train_features = records_feature_matrix(train_records)
    feature_mean, feature_std = compute_feature_standardization(train_features)
    train_std = standardize_records(train_records, feature_mean, feature_std)
    dev_std = standardize_records(dev_records, feature_mean, feature_std)
    gate_pos_weight = compute_gate_pos_weight(
        np.asarray([record.target_action for record in train_std], dtype=np.int64)
    )

    model = IndependentFrozenRACRRouter(
        input_dim=len(V12_FEATURE_NAMES),
        hidden_dim=hidden_dim,
        embedding_dim=embedding_dim,
        dropout=dropout,
    ).to(device)
    train_loader = _data_loader(train_std, batch_size, True, seed, device)

    # Stage 1: Rank-only warm-up with an independent rank encoder.
    set_rank_trainable(model, True)
    set_gate_branch_trainable(model, False)
    rank_optimizer = torch.optim.AdamW(
        list(model.rank_parameters()), lr=lr, weight_decay=weight_decay
    )
    rank_history = []
    best_rank_row = None
    best_rank_encoder_state = None
    best_rank_head_state = None
    for epoch in range(1, int(warmup_epochs) + 1):
        train_losses = _train_rank_epoch(
            model,
            train_loader,
            rank_optimizer,
            margin=margin,
            hard_loss_weight=hard_loss_weight,
            gradient_clip=gradient_clip,
            device=device,
        )
        dev = evaluate_rank_stage(
            model,
            dev_std,
            margin=margin,
            hard_loss_weight=hard_loss_weight,
            batch_size=batch_size,
            device=device,
        )
        row = {
            "stage": "rank_warmup",
            "epoch": int(epoch),
            "train_total_loss": float(train_losses["total"]),
            "train_rank_loss": float(train_losses["rank"]),
            "train_hard_loss": float(train_losses["hard"]),
            **dev,
        }
        rank_history.append(row)
        selected = choose_best_rank_row(rank_history)
        if int(selected["epoch"]) == int(epoch):
            best_rank_row = dict(row)
            best_rank_encoder_state = copy.deepcopy(
                {k: v.detach().cpu() for k, v in model.rank_encoder.state_dict().items()}
            )
            best_rank_head_state = copy.deepcopy(
                {k: v.detach().cpu() for k, v in model.rank_head.state_dict().items()}
            )
        if not quiet:
            print("RANK_WARMUP_EPOCH =", row, flush=True)

    if best_rank_encoder_state is None or best_rank_head_state is None:
        raise RuntimeError("No Rank checkpoint was selected")
    model.rank_encoder.load_state_dict(best_rank_encoder_state)
    model.rank_head.load_state_dict(best_rank_head_state)
    model.to(device)
    set_rank_trainable(model, False)
    frozen_rank_before_gate = clone_rank_state(model)

    # Stage 2: Gate-only training with a separate gate encoder.
    set_gate_branch_trainable(model, True)
    gate_optimizer = torch.optim.AdamW(
        list(model.gate_parameters()), lr=lr, weight_decay=weight_decay
    )
    gate_history = []
    best_gate_row = None
    best_gate_encoder_state = None
    best_gate_head_state = None
    bad_epochs = 0
    for epoch in range(1, int(gate_epochs) + 1):
        train_losses = _train_gate_epoch(
            model,
            train_loader,
            gate_optimizer,
            gate_pos_weight=gate_pos_weight,
            gradient_clip=gradient_clip,
            device=device,
        )
        dev = evaluate_gate_stage(
            model,
            dev_std,
            gate_pos_weight=gate_pos_weight,
            batch_size=batch_size,
            device=device,
        )
        row = {
            "stage": "gate_only",
            "epoch": int(epoch),
            "train_gate_loss": float(train_losses["gate"]),
            **dev,
            "frozen_candidate_mrr": best_rank_row["candidate_mrr"],
        }
        gate_history.append(row)
        selected = choose_best_gate_row(gate_history)
        improved = best_gate_row is None or int(selected["epoch"]) == int(epoch)
        if improved:
            best_gate_row = dict(row)
            best_gate_encoder_state = copy.deepcopy(
                {k: v.detach().cpu() for k, v in model.gate_encoder.state_dict().items()}
            )
            best_gate_head_state = copy.deepcopy(
                {k: v.detach().cpu() for k, v in model.gate_head.state_dict().items()}
            )
            bad_epochs = 0
        else:
            bad_epochs += 1
        if not quiet:
            print("GATE_ONLY_EPOCH =", row, flush=True)
        if bad_epochs >= int(patience):
            if not quiet:
                print("GATE_EARLY_STOP_EPOCH =", epoch, flush=True)
            break

    if best_gate_encoder_state is None or best_gate_head_state is None:
        raise RuntimeError("No Gate checkpoint was selected")
    model.gate_encoder.load_state_dict(best_gate_encoder_state)
    model.gate_head.load_state_dict(best_gate_head_state)
    model.to(device).eval()
    frozen_rank_after_gate = clone_rank_state(model)
    rank_unchanged = rank_states_equal(frozen_rank_before_gate, frozen_rank_after_gate)
    if not rank_unchanged:
        raise RuntimeError("Frozen Rank weights changed during Gate-only training")

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": {
            key: value.detach().cpu() for key, value in model.state_dict().items()
        },
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "feature_names": V12_FEATURE_NAMES,
        "model_meta": {
            "architecture": "independent_encoders_frozen_rank",
            "hidden_dim": int(hidden_dim),
            "embedding_dim": int(embedding_dim),
            "dropout": float(dropout),
        },
        "training_meta": {
            "seed": int(seed),
            "gate_pos_weight": float(gate_pos_weight),
            "margin": float(margin),
            "hard_loss_weight": float(hard_loss_weight),
            "warmup_epochs": int(warmup_epochs),
            "gate_epochs_ran": len(gate_history),
            "best_rank_checkpoint_row": best_rank_row,
            "best_gate_checkpoint_row": best_gate_row,
            "rank_frozen_during_gate_training": True,
            "rank_state_unchanged_after_gate_training": True,
        },
    }
    torch.save(checkpoint, checkpoint_path)

    meta = {
        "architecture": "independent_encoders_frozen_rank",
        "input_dim": len(V12_FEATURE_NAMES),
        "hidden_dim": int(hidden_dim),
        "embedding_dim": int(embedding_dim),
        "dropout": float(dropout),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "warmup_epochs_ran": len(rank_history),
        "gate_epochs_ran": len(gate_history),
        "patience": int(patience),
        "margin": float(margin),
        "hard_loss_weight": float(hard_loss_weight),
        "gradient_clip": float(gradient_clip),
        "gate_pos_weight": float(gate_pos_weight),
        "best_rank_checkpoint_row": best_rank_row,
        "best_gate_checkpoint_row": best_gate_row,
        "rank_history": rank_history,
        "gate_history": gate_history,
        "rank_frozen_during_gate_training": True,
        "rank_state_unchanged_after_gate_training": rank_unchanged,
    }
    return model, feature_mean, feature_std, meta


def evaluate_v13f_capability(outputs: Mapping[str, np.ndarray]) -> Dict:
    labels = (outputs["target_actions"] != NO_OP_ACTION).astype(np.int64)
    gate = gate_diagnostics(labels, outputs["gate_scores"], threshold=0.5)
    ranking = candidate_ranking_diagnostics(
        outputs["rank_logits"],
        outputs["candidate_mask"],
        outputs["target_actions"],
        outputs["candidate_utilities"],
    )
    return {"gate": gate, "ranking": ranking}


def select_gate_threshold_v13f(
    model: IndependentFrozenRACRRouter,
    dev_records,
    *,
    rates: Sequence[float],
    batch_size: int,
    device: torch.device,
):
    outputs = collect_model_outputs(model, dev_records, batch_size=batch_size, device=device)
    capability = evaluate_v13f_capability(outputs)
    rows = []
    for target_rate in rates:
        threshold = intervention_rate_threshold(outputs["gate_scores"], target_rate)
        actions = apply_gate_and_rank(
            outputs["gate_scores"],
            outputs["rank_logits"],
            outputs["candidate_mask"],
            threshold,
        )
        results = evaluate_records_with_actions(
            dev_records, actions, method_name="RACR_V13F"
        )
        intervention_rate = float(np.mean(actions != NO_OP_ACTION)) if len(actions) else 0.0
        labels = (outputs["target_actions"] != NO_OP_ACTION).astype(np.int64)
        routing = gate_diagnostics(labels, outputs["gate_scores"], threshold)
        row = {
            "target_intervention_rate": float(target_rate),
            "threshold": float(threshold),
            "intervention_rate": intervention_rate,
            "balanced_score": balanced_metric_score(results["RACR_V13F"]),
            **{key: float(results["RACR_V13F"][key]) for key in METRIC_KEYS},
            "gate_routing": routing,
        }
        rows.append(row)
        print("THRESHOLD_ROW =", row, flush=True)
    return choose_best_threshold_row(rows), rows, capability


def _trusted_torch_load(path: str | Path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_v13f_model(path: str | Path, device: torch.device):
    checkpoint = _trusted_torch_load(path, map_location=device)
    meta = checkpoint["model_meta"]
    model = IndependentFrozenRACRRouter(
        input_dim=len(checkpoint["feature_names"]),
        hidden_dim=int(meta["hidden_dim"]),
        embedding_dim=int(meta["embedding_dim"]),
        dropout=float(meta["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return (
        model,
        np.asarray(checkpoint["feature_mean"], dtype=np.float32),
        np.asarray(checkpoint["feature_std"], dtype=np.float32),
        checkpoint,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["sports", "clothing", "baby"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--a0_path", required=True)
    parser.add_argument("--a3_path", required=True)
    parser.add_argument("--data_dir", default="formal_racr_v12_data")
    parser.add_argument("--output_dir", default="formal_racr_v13f_results")
    parser.add_argument("--candidate_k", type=int, default=CANDIDATE_K)
    parser.add_argument("--protected_topk", type=int, default=PROTECTED_TOPK)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--embedding_dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--warmup_epochs", type=int, default=10)
    parser.add_argument("--gate_epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--margin", type=float, default=0.20)
    parser.add_argument("--hard_loss_weight", type=float, default=0.20)
    parser.add_argument("--gradient_clip", type=float, default=5.0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    if args.candidate_k != CANDIDATE_K:
        raise ValueError(f"RACR-V1.3F fixes candidate_k={CANDIDATE_K}")
    if args.protected_topk != PROTECTED_TOPK:
        raise ValueError(f"RACR-V1.3F fixes protected_topk={PROTECTED_TOPK}")

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    set_seed(args.seed)
    data_path = Path(args.data_dir) / args.dataset / f"seed{args.seed}"
    train_records = load_user_list_dataset(data_path / "route_train_user_lists.npz")
    dev_records = load_user_list_dataset(data_path / "route_dev_user_lists.npz")
    metadata = json.loads(
        (data_path / "racr_v12_metadata.json").read_text(encoding="utf-8")
    )

    out_dir = Path(args.output_dir) / args.dataset / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "racr_v13f_model.pt"
    result_path = out_dir / "racr_v13f_results.json"

    model, feature_mean, feature_std, model_meta = train_independent_frozen_router(
        train_records,
        dev_records,
        seed=args.seed,
        hidden_dim=args.hidden_dim,
        embedding_dim=args.embedding_dim,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        gate_epochs=args.gate_epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        margin=args.margin,
        hard_loss_weight=args.hard_loss_weight,
        gradient_clip=args.gradient_clip,
        device=device,
        checkpoint_path=model_path,
    )

    dev_std = standardize_records(dev_records, feature_mean, feature_std)
    selected, threshold_table, dev_capability = select_gate_threshold_v13f(
        model,
        dev_std,
        rates=TARGET_INTERVENTION_RATES,
        batch_size=args.batch_size,
        device=device,
    )
    selected_threshold = float(selected["threshold"])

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
    test_users = sorted(
        int(user_id) for user_id, targets in test_user_items.items() if as_int_set(targets)
    )
    test_results_raw, behavior = evaluate_test_once(
        user_ids=test_users,
        target_dict=test_user_items,
        mask_dict=test_mask,
        user_a0=user_a0,
        item_a0=item_a0,
        user_a3=user_a3,
        item_a3=item_a3,
        group_info=group_info,
        model=model,
        feature_mean=feature_mean,
        feature_std=feature_std,
        threshold=selected_threshold,
        candidate_k=args.candidate_k,
        protected_topk=args.protected_topk,
        device=device,
    )
    test_results = {
        "A0": test_results_raw["A0"],
        "A3": test_results_raw["A3"],
        "StaticFusion": test_results_raw["StaticFusion"],
        "RACR_V13F": test_results_raw["RACR_V13"],
    }

    checkpoint = _trusted_torch_load(model_path, map_location="cpu")
    checkpoint["selected_gate_threshold"] = selected_threshold
    checkpoint["selected_threshold_row"] = selected
    checkpoint["model_meta"].update(
        {
            "candidate_k": int(args.candidate_k),
            "protected_topk": int(args.protected_topk),
            "promote_k": PROMOTE_K,
            "budget": 1,
        }
    )
    torch.save(checkpoint, model_path)

    payload = {
        "dataset": args.dataset,
        "seed": int(args.seed),
        "method": "RACR-V1.3F Independent Encoders with Frozen Rank",
        "evaluation_protocol": (
            "Frozen A0/A3; reuse V1.2 route lists; independent Rank warm-up; "
            "restore and freeze best Rank checkpoint; independent Gate-only training; "
            "route-dev rate-quantile threshold selection; test once"
        ),
        "test_evaluation_count": 1,
        "fixed_configuration": {
            "candidate_k": int(args.candidate_k),
            "protected_topk": int(args.protected_topk),
            "promote_k": PROMOTE_K,
            "budget": 1,
        },
        "feature_names": V12_FEATURE_NAMES,
        "model_meta": model_meta,
        "route_dev_capability": dev_capability,
        "selected_gate_threshold": selected_threshold,
        "selected_threshold_row": selected,
        "threshold_selection_table": threshold_table,
        "test_results": test_results,
        "routing_behavior": behavior,
        "comparisons": {
            "RACR_V13F_vs_A0": relative_comparison(test_results["RACR_V13F"], test_results["A0"]),
            "RACR_V13F_vs_StaticFusion": relative_comparison(
                test_results["RACR_V13F"], test_results["StaticFusion"]
            ),
        },
        "data_metadata": metadata,
        "model_path": str(model_path),
    }
    result_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("BEST_RANK_CHECKPOINT =", model_meta["best_rank_checkpoint_row"])
    print("BEST_GATE_CHECKPOINT =", model_meta["best_gate_checkpoint_row"])
    print(
        "RANK_STATE_UNCHANGED_AFTER_GATE_TRAINING =",
        model_meta["rank_state_unchanged_after_gate_training"],
    )
    print("SELECTED_GATE_THRESHOLD =", selected_threshold)
    print("SELECTED_TARGET_INTERVENTION_RATE =", selected["target_intervention_rate"])
    print("GATE_DIAGNOSTICS =", dev_capability["gate"])
    print("CANDIDATE_RANKING_DIAGNOSTICS =", dev_capability["ranking"])
    for name, values in test_results.items():
        print(name, "=", values)
    print("RACR_V13F_AVG_PROMOTIONS_PER_USER =", behavior["avg_promotions_per_user"])
    print("RACR_V13F_INTERVENTION_USER_RATE =", behavior["intervention_user_rate"])
    print("RESULT_SAVED =", result_path)
    print("MODEL_SAVED =", model_path)


if __name__ == "__main__":
    main()
