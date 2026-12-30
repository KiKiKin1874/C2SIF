#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train RACR-V1.4-Rank on route-train and evaluate only on route-dev.

This stage deliberately does not train Gate, choose a Gate threshold, access
A0/A3 test embeddings, or run closed-loop analysis. It answers one question:
can stronger candidate supervision materially improve Rank capability over the
validated RACR-V1.3F frozen-rank baseline?
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from racr_v12_core import (
    V12_FEATURE_NAMES,
    compute_feature_standardization,
    load_user_list_dataset,
    records_feature_matrix,
    set_seed,
    standardize_records,
    masked_mean_max,
)
from racr_v13_core import candidate_ranking_diagnostics
from formal_racr_v13 import _data_loader, _move_batch, collect_model_outputs
from racr_v13f_core import (
    IndependentFrozenRACRRouter,
    set_gate_branch_trainable,
    set_rank_trainable,
)
from racr_v14_rank_core import (
    choose_best_rank_checkpoint,
    compute_v14_rank_objective,
    rank_checkpoint_score,
)


V13F_REFERENCE_BY_RUN = {
    ("sports", 42): {
    "candidate_top1": 0.0296220633299285,
    "candidate_top5": 0.12461695607763024,
    "candidate_top10": 0.23289070480081717,
    "candidate_mrr": 0.10040742705604748,
    "candidate_mean_rank": 31.252298263534218,
    "candidate_median_rank": 27.0,
    },
}

V14_MINIMUM_TARGETS = {
    "candidate_top1": 0.04,
    "candidate_top5": 0.16,
    "candidate_top10": 0.28,
    "candidate_mrr": 0.12,
}


def _forward_rank_logits(
    model: IndependentFrozenRACRRouter,
    candidate_features: torch.Tensor,
    candidate_mask: torch.Tensor,
) -> torch.Tensor:
    embeddings = model.rank_encoder(candidate_features)
    mean, maximum = masked_mean_max(embeddings, candidate_mask)
    context = torch.cat([mean, maximum], dim=-1)
    expanded = context.unsqueeze(1).expand(-1, embeddings.shape[1], -1)
    logits = model.rank_head(torch.cat([embeddings, expanded], dim=-1)).squeeze(-1)
    return logits.masked_fill(~candidate_mask, float("-inf"))


def _positive_user_count(
    candidate_utilities: torch.Tensor, candidate_mask: torch.Tensor
) -> int:
    return int((((candidate_utilities > 0) & candidate_mask).any(dim=1)).sum().item())


def _train_rank_epoch(
    model: IndependentFrozenRACRRouter,
    loader,
    optimizer: torch.optim.Optimizer,
    *,
    positive_weight: float,
    margin: float,
    hard_negative_count: int,
    random_negative_count: int,
    bce_weight: float,
    pairwise_weight: float,
    listwise_weight: float,
    gradient_clip: float,
    sampling_seed: int,
    device: torch.device,
) -> Dict[str, float]:
    totals = {"total": 0.0, "bce": 0.0, "pairwise": 0.0, "listwise": 0.0}
    positive_seen = 0
    model.rank_encoder.train()
    model.rank_head.train()
    model.gate_encoder.eval()
    model.gate_head.eval()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(sampling_seed))

    for batch in loader:
        batch = _move_batch(batch, device)
        positive_count = _positive_user_count(
            batch["candidate_utilities"], batch["candidate_mask"]
        )
        if positive_count == 0:
            continue
        optimizer.zero_grad(set_to_none=True)
        rank_logits = _forward_rank_logits(
            model, batch["candidate_features"], batch["candidate_mask"]
        )
        losses = compute_v14_rank_objective(
            rank_logits,
            batch["candidate_utilities"],
            batch["candidate_mask"],
            positive_weight=positive_weight,
            margin=margin,
            hard_negative_count=hard_negative_count,
            random_negative_count=random_negative_count,
            bce_weight=bce_weight,
            pairwise_weight=pairwise_weight,
            listwise_weight=listwise_weight,
            generator=generator,
        )
        nonfinite = [
            name for name, value in losses.items()
            if not bool(torch.isfinite(value).all())
        ]
        if nonfinite:
            raise FloatingPointError(
                f"Non-finite V1.4 Rank training loss components: {nonfinite}"
            )
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(
            list(model.rank_parameters()), float(gradient_clip)
        )
        optimizer.step()
        for key in totals:
            totals[key] += float(losses[key].detach().cpu()) * positive_count
        positive_seen += positive_count

    return {key: value / max(positive_seen, 1) for key, value in totals.items()}


def evaluate_v14_rank(
    model: IndependentFrozenRACRRouter,
    records,
    *,
    positive_weight: float,
    margin: float,
    hard_negative_count: int,
    random_negative_count: int,
    bce_weight: float,
    pairwise_weight: float,
    listwise_weight: float,
    batch_size: int,
    device: torch.device,
) -> Dict[str, float]:
    loader = _data_loader(records, batch_size, False, 0, device)
    totals = {"total": 0.0, "bce": 0.0, "pairwise": 0.0, "listwise": 0.0}
    positive_seen = 0
    model.eval()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(0)
    with torch.no_grad():
        for batch in loader:
            batch = _move_batch(batch, device)
            positive_count = _positive_user_count(
                batch["candidate_utilities"], batch["candidate_mask"]
            )
            if positive_count == 0:
                continue
            rank_logits = _forward_rank_logits(
                model, batch["candidate_features"], batch["candidate_mask"]
            )
            losses = compute_v14_rank_objective(
                rank_logits,
                batch["candidate_utilities"],
                batch["candidate_mask"],
                positive_weight=positive_weight,
                margin=margin,
                hard_negative_count=hard_negative_count,
                random_negative_count=random_negative_count,
                bce_weight=bce_weight,
                pairwise_weight=pairwise_weight,
                listwise_weight=listwise_weight,
                generator=generator,
            )
            nonfinite = [
                name for name, value in losses.items()
                if not bool(torch.isfinite(value).all())
            ]
            if nonfinite:
                raise FloatingPointError(
                    f"Non-finite V1.4 Rank dev loss components: {nonfinite}"
                )
            for key in totals:
                totals[key] += float(losses[key].cpu()) * positive_count
            positive_seen += positive_count

    outputs = collect_model_outputs(
        model, records, batch_size=batch_size, device=device
    )
    ranking = candidate_ranking_diagnostics(
        outputs["rank_logits"],
        outputs["candidate_mask"],
        outputs["target_actions"],
        outputs["candidate_utilities"],
    )
    return {
        "dev_total_loss": totals["total"] / max(positive_seen, 1),
        "dev_bce_loss": totals["bce"] / max(positive_seen, 1),
        "dev_pairwise_loss": totals["pairwise"] / max(positive_seen, 1),
        "dev_listwise_loss": totals["listwise"] / max(positive_seen, 1),
        "candidate_top1": ranking["top1_accuracy"],
        "candidate_top5": ranking["top5_accuracy"],
        "candidate_top10": ranking["top10_accuracy"],
        "candidate_mrr": ranking["mrr"],
        "candidate_mean_rank": ranking["mean_rank"],
        "candidate_median_rank": ranking["median_rank"],
        "positive_users": ranking["positive_users"],
        "random_top1_baseline": ranking["random_top1_baseline"],
    }


def _clone_module_state(module: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in module.state_dict().items()
    }


def _states_equal(
    first: Mapping[str, torch.Tensor], second: Mapping[str, torch.Tensor]
) -> bool:
    return set(first) == set(second) and all(
        torch.equal(first[key], second[key]) for key in first
    )


def train_v14_rank_model(
    train_records,
    dev_records,
    *,
    seed: int,
    hidden_dim: int,
    embedding_dim: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    epochs: int,
    batch_size: int,
    positive_weight: float,
    margin: float,
    hard_negative_count: int,
    random_negative_count: int,
    bce_weight: float,
    pairwise_weight: float,
    listwise_weight: float,
    gradient_clip: float,
    device: torch.device,
    checkpoint_path: str | Path,
    quiet: bool = False,
) -> Tuple[IndependentFrozenRACRRouter, np.ndarray, np.ndarray, Dict]:
    if not train_records or not dev_records:
        raise ValueError("Both route-train and route-dev records are required")
    if int(epochs) < 1:
        raise ValueError("epochs must be positive")

    set_seed(seed)
    train_features = records_feature_matrix(train_records)
    feature_mean, feature_std = compute_feature_standardization(train_features)
    train_std = standardize_records(train_records, feature_mean, feature_std)
    dev_std = standardize_records(dev_records, feature_mean, feature_std)

    model = IndependentFrozenRACRRouter(
        input_dim=len(V12_FEATURE_NAMES),
        hidden_dim=hidden_dim,
        embedding_dim=embedding_dim,
        dropout=dropout,
    ).to(device)
    set_rank_trainable(model, True)
    set_gate_branch_trainable(model, False)
    gate_before = {
        "encoder": _clone_module_state(model.gate_encoder),
        "head": _clone_module_state(model.gate_head),
    }

    optimizer = torch.optim.AdamW(
        list(model.rank_parameters()), lr=lr, weight_decay=weight_decay
    )
    train_loader = _data_loader(train_std, batch_size, True, seed, device)
    history = []
    best_row = None
    best_rank_encoder_state = None
    best_rank_head_state = None

    for epoch in range(1, int(epochs) + 1):
        train_losses = _train_rank_epoch(
            model,
            train_loader,
            optimizer,
            positive_weight=positive_weight,
            margin=margin,
            hard_negative_count=hard_negative_count,
            random_negative_count=random_negative_count,
            bce_weight=bce_weight,
            pairwise_weight=pairwise_weight,
            listwise_weight=listwise_weight,
            gradient_clip=gradient_clip,
            sampling_seed=int(seed) * 1000 + epoch,
            device=device,
        )
        dev = evaluate_v14_rank(
            model,
            dev_std,
            positive_weight=positive_weight,
            margin=margin,
            hard_negative_count=hard_negative_count,
            random_negative_count=random_negative_count,
            bce_weight=bce_weight,
            pairwise_weight=pairwise_weight,
            listwise_weight=listwise_weight,
            batch_size=batch_size,
            device=device,
        )
        candidate_row = {
            "stage": "v14_rank_only",
            "epoch": int(epoch),
            "train_total_loss": float(train_losses["total"]),
            "train_bce_loss": float(train_losses["bce"]),
            "train_pairwise_loss": float(train_losses["pairwise"]),
            "train_listwise_loss": float(train_losses["listwise"]),
            **dev,
        }
        trial_history = history + [candidate_row]
        selected = choose_best_rank_checkpoint(trial_history)
        candidate_row["rank_checkpoint_score"] = rank_checkpoint_score(candidate_row)
        history.append(candidate_row)
        if int(selected["epoch"]) == int(epoch):
            best_row = dict(candidate_row)
            best_rank_encoder_state = copy.deepcopy(
                _clone_module_state(model.rank_encoder)
            )
            best_rank_head_state = copy.deepcopy(_clone_module_state(model.rank_head))
        if not quiet:
            print("V14_RANK_EPOCH =", candidate_row, flush=True)

    if best_rank_encoder_state is None or best_rank_head_state is None:
        raise RuntimeError("No V1.4 Rank checkpoint was selected")
    model.rank_encoder.load_state_dict(best_rank_encoder_state)
    model.rank_head.load_state_dict(best_rank_head_state)
    set_rank_trainable(model, False)
    set_gate_branch_trainable(model, False)
    model.to(device).eval()

    gate_after = {
        "encoder": _clone_module_state(model.gate_encoder),
        "head": _clone_module_state(model.gate_head),
    }
    gate_unchanged = _states_equal(
        gate_before["encoder"], gate_after["encoder"]
    ) and _states_equal(gate_before["head"], gate_after["head"])
    if not gate_unchanged:
        raise RuntimeError("Gate parameters changed during Rank-only training")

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
            "architecture": "independent_encoders_v14_rank_only",
            "hidden_dim": int(hidden_dim),
            "embedding_dim": int(embedding_dim),
            "dropout": float(dropout),
        },
        "training_meta": {
            "seed": int(seed),
            "epochs": int(epochs),
            "positive_weight": float(positive_weight),
            "margin": float(margin),
            "hard_negative_count": int(hard_negative_count),
            "random_negative_count": int(random_negative_count),
            "bce_weight": float(bce_weight),
            "pairwise_weight": float(pairwise_weight),
            "listwise_weight": float(listwise_weight),
            "best_rank_checkpoint_row": best_row,
            "gate_state_unchanged_during_rank_training": True,
        },
    }
    torch.save(checkpoint, checkpoint_path)

    meta = {
        "architecture": "independent_encoders_v14_rank_only",
        "input_dim": len(V12_FEATURE_NAMES),
        "hidden_dim": int(hidden_dim),
        "embedding_dim": int(embedding_dim),
        "dropout": float(dropout),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "epochs": int(epochs),
        "positive_weight": float(positive_weight),
        "margin": float(margin),
        "hard_negative_count": int(hard_negative_count),
        "random_negative_count": int(random_negative_count),
        "bce_weight": float(bce_weight),
        "pairwise_weight": float(pairwise_weight),
        "listwise_weight": float(listwise_weight),
        "gradient_clip": float(gradient_clip),
        "best_rank_checkpoint_row": best_row,
        "rank_history": history,
        "gate_state_unchanged_during_rank_training": gate_unchanged,
    }
    return model, feature_mean, feature_std, meta


def _metric_delta(current: Mapping, baseline: Mapping) -> Dict[str, float]:
    result = {}
    for key in (
        "candidate_top1",
        "candidate_top5",
        "candidate_top10",
        "candidate_mrr",
        "candidate_mean_rank",
    ):
        result[key] = float(current[key]) - float(baseline[key])
    return result


def _acceptance(metrics: Mapping) -> Dict:
    checks = {
        key: bool(float(metrics[key]) >= float(target))
        for key, target in V14_MINIMUM_TARGETS.items()
    }
    return {
        "targets": V14_MINIMUM_TARGETS,
        "checks": checks,
        "passed_all": bool(all(checks.values())),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["sports", "clothing", "baby"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data_dir", default="formal_racr_v12_data")
    parser.add_argument("--output_dir", default="formal_racr_v14_rank_results")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--embedding_dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--positive_weight", type=float, default=20.0)
    parser.add_argument("--margin", type=float, default=0.5)
    parser.add_argument("--hard_negative_count", type=int, default=8)
    parser.add_argument("--random_negative_count", type=int, default=8)
    parser.add_argument("--bce_weight", type=float, default=1.0)
    parser.add_argument("--pairwise_weight", type=float, default=1.0)
    parser.add_argument("--listwise_weight", type=float, default=0.2)
    parser.add_argument("--gradient_clip", type=float, default=5.0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    data_path = Path(args.data_dir) / args.dataset / f"seed{args.seed}"
    train_records = load_user_list_dataset(data_path / "route_train_user_lists.npz")
    dev_records = load_user_list_dataset(data_path / "route_dev_user_lists.npz")

    out_dir = Path(args.output_dir) / args.dataset / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "racr_v14_rank_model.pt"
    result_path = out_dir / "racr_v14_rank_results.json"

    model, feature_mean, feature_std, meta = train_v14_rank_model(
        train_records,
        dev_records,
        seed=args.seed,
        hidden_dim=args.hidden_dim,
        embedding_dim=args.embedding_dim,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        batch_size=args.batch_size,
        positive_weight=args.positive_weight,
        margin=args.margin,
        hard_negative_count=args.hard_negative_count,
        random_negative_count=args.random_negative_count,
        bce_weight=args.bce_weight,
        pairwise_weight=args.pairwise_weight,
        listwise_weight=args.listwise_weight,
        gradient_clip=args.gradient_clip,
        device=device,
        checkpoint_path=model_path,
    )
    dev_std = standardize_records(dev_records, feature_mean, feature_std)
    final_metrics = evaluate_v14_rank(
        model,
        dev_std,
        positive_weight=args.positive_weight,
        margin=args.margin,
        hard_negative_count=args.hard_negative_count,
        random_negative_count=args.random_negative_count,
        bce_weight=args.bce_weight,
        pairwise_weight=args.pairwise_weight,
        listwise_weight=args.listwise_weight,
        batch_size=args.batch_size,
        device=device,
    )
    final_metrics["rank_checkpoint_score"] = meta["best_rank_checkpoint_row"][
        "rank_checkpoint_score"
    ]
    reference = V13F_REFERENCE_BY_RUN.get((args.dataset, int(args.seed)))
    delta = None if reference is None else _metric_delta(final_metrics, reference)
    acceptance = _acceptance(final_metrics)

    payload = {
        "dataset": args.dataset,
        "seed": int(args.seed),
        "method": "RACR-V1.4-Rank BCE + multi-negative pairwise + auxiliary listwise",
        "scope": "route-train/route-dev Rank-only experiment; no Gate and no test evaluation",
        "model_meta": meta,
        "v13f_reference": reference,
        "best_v14_rank": final_metrics,
        "delta_v14_minus_v13f": delta,
        "acceptance": acceptance,
        "model_path": str(model_path),
    }
    result_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("V14_RANK_BEST_CHECKPOINT =", meta["best_rank_checkpoint_row"])
    print(
        "V14_GATE_STATE_UNCHANGED_DURING_RANK_TRAINING =",
        meta["gate_state_unchanged_during_rank_training"],
    )
    print("V13F_RANK_REFERENCE =", reference)
    print("V14_RANK_FINAL =", final_metrics)
    print("V14_MINUS_V13F =", delta)
    print("V14_RANK_ACCEPTANCE =", acceptance)
    print("RESULT_SAVED =", result_path)
    print("MODEL_SAVED =", model_path)


if __name__ == "__main__":
    main()
