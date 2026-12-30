#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train and evaluate RACR-V1.2 no-op-aware listwise routing."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from racr_v12_core import (
    CANDIDATE_K,
    MAX_RANKING_K,
    METRIC_KEYS,
    NO_OP_ACTION,
    NO_OP_BIASES,
    PROTECTED_TOPK,
    PROMOTE_K,
    V12_FEATURE_NAMES,
    ListRecord,
    NoOpAwareListwiseRouter,
    apply_action_to_ranking,
    as_int_set,
    balanced_metric_score,
    build_group_info,
    choose_action,
    compute_feature_standardization,
    compute_intervention_weight,
    compute_listwise_objective,
    compute_ranking_metrics,
    load_embeddings,
    load_user_list_dataset,
    pad_list_records,
    prepare_user_state,
    records_feature_matrix,
    relative_comparison,
    set_seed,
    standardize_records,
)


class ClosedLoopMetricAccumulator:
    def __init__(self, ks: Sequence[int] = (10, 20)) -> None:
        self.ks = tuple(int(k) for k in ks)
        self.users = 0
        self.sums = {f"recall@{k}": 0.0 for k in self.ks}
        self.sums.update({f"ndcg@{k}": 0.0 for k in self.ks})

    def add(self, ranking: Sequence[int], targets: Iterable[int]) -> None:
        if not as_int_set(targets):
            return
        values = compute_ranking_metrics(ranking, targets, self.ks)
        self.users += 1
        for key, value in values.items():
            self.sums[key] += float(value)

    def result(self) -> dict[str, float]:
        denom = max(self.users, 1)
        return {
            "users": int(self.users),
            **{key: value / denom for key, value in self.sums.items()},
        }


def choose_best_bias(rows: Sequence[Mapping]) -> dict:
    if not rows:
        raise ValueError("Bias rows cannot be empty")
    return min(
        (dict(row) for row in rows),
        key=lambda row: (
            -float(row["balanced_score"]),
            float(row.get("intervention_rate", 0.0)),
            -float(row["no_op_bias"]),
        ),
    )


def compute_route_dev_diagnostics(
    target_actions: Sequence[int], predicted_actions: Sequence[int]
) -> dict[str, float | int | None]:
    target = np.asarray(target_actions, dtype=np.int64)
    predicted = np.asarray(predicted_actions, dtype=np.int64)
    if target.shape != predicted.shape:
        raise ValueError("Target and prediction shapes differ")
    true_intervention = target != NO_OP_ACTION
    predicted_intervention = predicted != NO_OP_ACTION
    tp = int(np.sum(true_intervention & predicted_intervention))
    fp = int(np.sum(~true_intervention & predicted_intervention))
    fn = int(np.sum(true_intervention & ~predicted_intervention))
    precision = None if tp + fp == 0 else tp / (tp + fp)
    recall = None if tp + fn == 0 else tp / (tp + fn)
    f1 = (
        None
        if precision is None or recall is None or precision + recall == 0
        else 2.0 * precision * recall / (precision + recall)
    )
    noop_mask = ~true_intervention
    positive_mask = true_intervention
    noop_accuracy = (
        None
        if not np.any(noop_mask)
        else float(np.mean(predicted[noop_mask] == NO_OP_ACTION))
    )
    exact_candidate_correct = true_intervention & (predicted == target)
    candidate_top1 = (
        None
        if not np.any(positive_mask)
        else float(np.mean(predicted[positive_mask] == target[positive_mask]))
    )
    candidate_selection_precision = (
        None
        if not np.any(predicted_intervention)
        else float(np.sum(exact_candidate_correct) / np.sum(predicted_intervention))
    )
    return {
        "users": int(len(target)),
        "true_intervention_users": int(np.sum(true_intervention)),
        "predicted_intervention_users": int(np.sum(predicted_intervention)),
        "intervention_user_precision": precision,
        "intervention_user_recall": recall,
        "intervention_user_f1": f1,
        "noop_accuracy": noop_accuracy,
        "positive_user_candidate_top1_accuracy": candidate_top1,
        "candidate_selection_precision": candidate_selection_precision,
        "overall_action_accuracy": float(np.mean(predicted == target)) if len(target) else None,
        "intervention_rate": float(np.mean(predicted_intervention)) if len(target) else 0.0,
    }


def _move_batch(batch: Mapping, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def _predict_actions_from_records(
    model: NoOpAwareListwiseRouter,
    records: Sequence[ListRecord],
    *,
    no_op_bias: float,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    if not records:
        return np.empty(0, dtype=np.int64)
    loader = DataLoader(
        list(records),
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=0,
        collate_fn=pad_list_records,
    )
    predictions: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = _move_batch(batch, device)
            logits = model(batch["candidate_features"], batch["candidate_mask"])
            action = choose_action(logits, batch["action_mask"], no_op_bias)
            predictions.append(action.cpu().numpy())
    return np.concatenate(predictions).astype(np.int64)


def evaluate_records(
    model: NoOpAwareListwiseRouter,
    records: Sequence[ListRecord],
    *,
    no_op_bias: float,
    batch_size: int,
    device: torch.device,
) -> tuple[dict[str, dict[str, float]], dict, np.ndarray]:
    predictions = _predict_actions_from_records(
        model,
        records,
        no_op_bias=no_op_bias,
        batch_size=batch_size,
        device=device,
    )
    accumulators = {
        "A0": ClosedLoopMetricAccumulator(),
        "A3": ClosedLoopMetricAccumulator(),
        "StaticFusion": ClosedLoopMetricAccumulator(),
        "RACR_V12": ClosedLoopMetricAccumulator(),
    }
    promotions = 0
    for record, action in zip(records, predictions.tolist()):
        racr = apply_action_to_ranking(
            record.base_top20,
            record.candidate_ids,
            action,
            promote_k=PROMOTE_K,
        )
        accumulators["A0"].add(record.base_top20, record.targets)
        accumulators["A3"].add(record.a3_top20, record.targets)
        accumulators["StaticFusion"].add(record.static_top20, record.targets)
        accumulators["RACR_V12"].add(racr, record.targets)
        promotions += int(action != NO_OP_ACTION)
    results = {name: box.result() for name, box in accumulators.items()}
    target_actions = np.asarray([record.target_action for record in records], dtype=np.int64)
    diagnostics = compute_route_dev_diagnostics(target_actions, predictions)
    diagnostics["avg_promotions_per_user"] = promotions / max(len(records), 1)
    return results, diagnostics, predictions


def evaluate_list_loss(
    model: NoOpAwareListwiseRouter,
    records: Sequence[ListRecord],
    *,
    intervention_weight: float,
    margin: float,
    margin_weight: float,
    batch_size: int,
    device: torch.device,
) -> float:
    loader = DataLoader(
        list(records),
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=0,
        collate_fn=pad_list_records,
    )
    total = 0.0
    seen = 0
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = _move_batch(batch, device)
            logits = model(batch["candidate_features"], batch["candidate_mask"])
            losses = compute_listwise_objective(
                logits,
                batch["action_mask"],
                batch["target_actions"],
                intervention_weight=intervention_weight,
                margin=margin,
                margin_weight=margin_weight,
            )
            size = len(batch["target_actions"])
            total += float(losses["total"].cpu()) * size
            seen += size
    return total / max(seen, 1)


def train_listwise_router(
    train_records: Sequence[ListRecord],
    dev_records: Sequence[ListRecord],
    *,
    seed: int,
    hidden_dim: int,
    embedding_dim: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    epochs: int,
    batch_size: int,
    patience: int,
    margin: float,
    margin_weight: float,
    gradient_clip: float,
    device: torch.device,
    checkpoint_path: str | Path,
    quiet: bool = False,
) -> tuple[NoOpAwareListwiseRouter, np.ndarray, np.ndarray, dict]:
    if not train_records or not dev_records:
        raise ValueError("Both route-train and route-dev records are required")
    set_seed(seed)
    train_features = records_feature_matrix(train_records)
    feature_mean, feature_std = compute_feature_standardization(train_features)
    train_std = standardize_records(train_records, feature_mean, feature_std)
    dev_std = standardize_records(dev_records, feature_mean, feature_std)
    intervention_weight = compute_intervention_weight(
        np.asarray([record.target_action for record in train_std], dtype=np.int64)
    )

    model = NoOpAwareListwiseRouter(
        input_dim=len(V12_FEATURE_NAMES),
        hidden_dim=hidden_dim,
        embedding_dim=embedding_dim,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    train_loader = DataLoader(
        list(train_std),
        batch_size=int(batch_size),
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=device.type == "cuda",
        collate_fn=pad_list_records,
    )

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_state = None
    best_score = -float("inf")
    best_dev_loss = float("inf")
    best_intervention_rate = float("inf")
    bad_epochs = 0
    history: list[dict] = []

    for epoch in range(1, int(epochs) + 1):
        model.train()
        running = 0.0
        seen = 0
        for batch in train_loader:
            batch = _move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch["candidate_features"], batch["candidate_mask"])
            losses = compute_listwise_objective(
                logits,
                batch["action_mask"],
                batch["target_actions"],
                intervention_weight=intervention_weight,
                margin=margin,
                margin_weight=margin_weight,
            )
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(gradient_clip))
            optimizer.step()
            size = len(batch["target_actions"])
            running += float(losses["total"].detach().cpu()) * size
            seen += size

        train_loss = running / max(seen, 1)
        dev_loss = evaluate_list_loss(
            model,
            dev_std,
            intervention_weight=intervention_weight,
            margin=margin,
            margin_weight=margin_weight,
            batch_size=batch_size,
            device=device,
        )
        dev_results, dev_diagnostics, _ = evaluate_records(
            model,
            dev_std,
            no_op_bias=0.0,
            batch_size=batch_size,
            device=device,
        )
        dev_score = balanced_metric_score(dev_results["RACR_V12"])
        intervention_rate = float(dev_diagnostics["intervention_rate"])
        row = {
            "epoch": int(epoch),
            "train_loss": float(train_loss),
            "dev_loss": float(dev_loss),
            "dev_balanced_score": float(dev_score),
            "dev_intervention_rate": intervention_rate,
        }
        history.append(row)
        if not quiet:
            print(
                f"Epoch {epoch:03d} | train_loss {train_loss:.6f} | "
                f"dev_loss {dev_loss:.6f} | dev_score {dev_score:.6f} | "
                f"intervention_rate {intervention_rate:.6f}",
                flush=True,
            )

        improved = (
            dev_score > best_score + 1e-12
            or (
                abs(dev_score - best_score) <= 1e-12
                and dev_loss < best_dev_loss - 1e-8
            )
            or (
                abs(dev_score - best_score) <= 1e-12
                and abs(dev_loss - best_dev_loss) <= 1e-8
                and intervention_rate < best_intervention_rate - 1e-12
            )
        )
        if improved:
            best_score = dev_score
            best_dev_loss = dev_loss
            best_intervention_rate = intervention_rate
            best_state = copy.deepcopy(
                {key: value.detach().cpu() for key, value in model.state_dict().items()}
            )
            bad_epochs = 0
            torch.save(
                {
                    "model_state_dict": best_state,
                    "feature_mean": feature_mean,
                    "feature_std": feature_std,
                    "feature_names": V12_FEATURE_NAMES,
                    "model_meta": {
                        "hidden_dim": int(hidden_dim),
                        "embedding_dim": int(embedding_dim),
                        "dropout": float(dropout),
                    },
                    "training_meta": {
                        "seed": int(seed),
                        "intervention_weight": float(intervention_weight),
                        "margin": float(margin),
                        "margin_weight": float(margin_weight),
                        "best_dev_balanced_score": float(best_score),
                        "best_dev_loss": float(best_dev_loss),
                        "best_dev_intervention_rate": float(best_intervention_rate),
                        "epoch": int(epoch),
                    },
                },
                checkpoint_path,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= int(patience):
                if not quiet:
                    print("EARLY_STOP_EPOCH =", epoch)
                break

    if best_state is None:
        raise RuntimeError("No RACR-V1.2 checkpoint was selected")
    model.load_state_dict(best_state)
    model.to(device).eval()
    meta = {
        "input_dim": len(V12_FEATURE_NAMES),
        "hidden_dim": int(hidden_dim),
        "embedding_dim": int(embedding_dim),
        "dropout": float(dropout),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "epochs_ran": len(history),
        "patience": int(patience),
        "margin": float(margin),
        "margin_weight": float(margin_weight),
        "gradient_clip": float(gradient_clip),
        "intervention_weight": float(intervention_weight),
        "best_dev_balanced_score": float(best_score),
        "best_dev_loss": float(best_dev_loss),
        "best_dev_intervention_rate": float(best_intervention_rate),
        "history": history,
    }
    return model, feature_mean, feature_std, meta


def select_noop_bias(
    model: NoOpAwareListwiseRouter,
    dev_records: Sequence[ListRecord],
    *,
    biases: Sequence[float],
    batch_size: int,
    device: torch.device,
) -> tuple[dict, list[dict]]:
    rows = []
    for bias in biases:
        results, diagnostics, _ = evaluate_records(
            model,
            dev_records,
            no_op_bias=float(bias),
            batch_size=batch_size,
            device=device,
        )
        row = {
            "no_op_bias": float(bias),
            "balanced_score": balanced_metric_score(results["RACR_V12"]),
            "intervention_rate": float(diagnostics["intervention_rate"]),
            "avg_promotions_per_user": float(
                diagnostics["avg_promotions_per_user"]
            ),
            **{key: float(results["RACR_V12"][key]) for key in METRIC_KEYS},
            "route_dev_diagnostics": diagnostics,
        }
        rows.append(row)
        print("BIAS_ROW =", row, flush=True)
    return choose_best_bias(rows), rows


def _predict_live_action(
    model: NoOpAwareListwiseRouter,
    features: np.ndarray,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    no_op_bias: float,
    device: torch.device,
) -> int:
    if len(features) == 0:
        return NO_OP_ACTION
    standardized = ((features - feature_mean) / feature_std).astype(np.float32)
    candidate_features = torch.from_numpy(standardized).unsqueeze(0).to(device)
    candidate_mask = torch.ones(
        (1, len(standardized)), dtype=torch.bool, device=device
    )
    action_mask = torch.ones(
        (1, len(standardized) + 1), dtype=torch.bool, device=device
    )
    model.eval()
    with torch.no_grad():
        logits = model(candidate_features, candidate_mask)
        return int(choose_action(logits, action_mask, no_op_bias).item())


def evaluate_test_once(
    *,
    user_ids: Sequence[int],
    target_dict: Mapping[int, Iterable[int]],
    mask_dict: Mapping[int, Iterable[int]],
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    user_a3: np.ndarray,
    item_a3: np.ndarray,
    group_info: Mapping,
    model: NoOpAwareListwiseRouter,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    no_op_bias: float,
    candidate_k: int,
    protected_topk: int,
    device: torch.device,
) -> tuple[dict[str, dict[str, float]], dict]:
    accumulators = {
        "A0": ClosedLoopMetricAccumulator(),
        "A3": ClosedLoopMetricAccumulator(),
        "StaticFusion": ClosedLoopMetricAccumulator(),
        "RACR_V12": ClosedLoopMetricAccumulator(),
    }
    promotions = 0
    selected_a3_ranks: list[int] = []
    selected_gaps: list[float] = []
    evaluated = 0
    for count, user_id in enumerate(user_ids, 1):
        targets = as_int_set(target_dict.get(int(user_id)))
        if not targets:
            continue
        state = prepare_user_state(
            user_id=int(user_id),
            mask_dict=mask_dict,
            user_a0=user_a0,
            item_a0=item_a0,
            user_a3=user_a3,
            item_a3=item_a3,
            group_info=group_info,
            candidate_k=candidate_k,
            protected_topk=protected_topk,
        )
        action = _predict_live_action(
            model,
            state["features"],
            feature_mean,
            feature_std,
            no_op_bias,
            device,
        )
        racr = apply_action_to_ranking(
            state["base_top20"], state["candidates"], action, PROMOTE_K
        )
        accumulators["A0"].add(state["base_top20"], targets)
        accumulators["A3"].add(state["a3_top20"], targets)
        accumulators["StaticFusion"].add(state["static_top20"], targets)
        accumulators["RACR_V12"].add(racr, targets)
        if action != NO_OP_ACTION:
            promotions += 1
            offset = action - 1
            selected_a3_ranks.append(int(state["candidate_a3_ranks"][offset]))
            selected_gaps.append(float(state["candidate_boundary_gaps"][offset]))
        evaluated += 1
        if count % 500 == 0:
            print(f"Test users evaluated: {count}/{len(user_ids)}", flush=True)
    results = {name: box.result() for name, box in accumulators.items()}
    behavior = {
        "users": int(evaluated),
        "avg_promotions_per_user": promotions / max(evaluated, 1),
        "intervention_user_rate": promotions / max(evaluated, 1),
        "selected_candidate_a3_rank_mean": (
            None if not selected_a3_ranks else float(np.mean(selected_a3_ranks))
        ),
        "selected_candidate_boundary_gap_mean": (
            None if not selected_gaps else float(np.mean(selected_gaps))
        ),
    }
    return results, behavior


def _trusted_torch_load(path: str | Path, map_location):
    """Load our own checkpoint across PyTorch 2.0-2.10 defaults."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_v12_model(
    path: str | Path, device: torch.device
) -> tuple[NoOpAwareListwiseRouter, np.ndarray, np.ndarray, dict]:
    checkpoint = _trusted_torch_load(path, map_location=device)
    meta = checkpoint["model_meta"]
    model = NoOpAwareListwiseRouter(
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
    parser.add_argument("--output_dir", default="formal_racr_v12_results")
    parser.add_argument("--candidate_k", type=int, default=CANDIDATE_K)
    parser.add_argument("--protected_topk", type=int, default=PROTECTED_TOPK)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--embedding_dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--margin", type=float, default=0.20)
    parser.add_argument("--margin_weight", type=float, default=0.20)
    parser.add_argument("--gradient_clip", type=float, default=5.0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    if args.candidate_k != CANDIDATE_K:
        raise ValueError(f"RACR-V1.2 fixes candidate_k={CANDIDATE_K}")
    if args.protected_topk != PROTECTED_TOPK:
        raise ValueError(f"RACR-V1.2 fixes protected_topk={PROTECTED_TOPK}")

    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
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
    model_path = out_dir / "racr_v12_model.pt"
    result_path = out_dir / "racr_v12_results.json"

    model, feature_mean, feature_std, model_meta = train_listwise_router(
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
        patience=args.patience,
        margin=args.margin,
        margin_weight=args.margin_weight,
        gradient_clip=args.gradient_clip,
        device=device,
        checkpoint_path=model_path,
    )
    dev_std = standardize_records(dev_records, feature_mean, feature_std)
    selected, bias_table = select_noop_bias(
        model,
        dev_std,
        biases=NO_OP_BIASES,
        batch_size=args.batch_size,
        device=device,
    )
    selected_bias = float(selected["no_op_bias"])
    dev_results, dev_diagnostics, _ = evaluate_records(
        model,
        dev_std,
        no_op_bias=selected_bias,
        batch_size=args.batch_size,
        device=device,
    )

    from MITRec.load_data import load_data

    user_a0, item_a0 = load_embeddings(args.a0_path)
    user_a3, item_a3 = load_embeddings(args.a3_path)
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
        int(user_id)
        for user_id, targets in test_user_items.items()
        if as_int_set(targets)
    )
    test_results, behavior = evaluate_test_once(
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
        no_op_bias=selected_bias,
        candidate_k=args.candidate_k,
        protected_topk=args.protected_topk,
        device=device,
    )

    checkpoint = _trusted_torch_load(model_path, map_location="cpu")
    checkpoint["selected_no_op_bias"] = selected_bias
    checkpoint["selected_bias_row"] = selected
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
        "method": "RACR-V1.2 No-op-aware Listwise Counterfactual Routing",
        "evaluation_protocol": (
            "Frozen A0/A3; route-train labels train listwise action model; "
            "route-dev selects checkpoint and one no_op_bias; test evaluated once"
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
        "selected_no_op_bias": selected_bias,
        "selected_bias_row": selected,
        "bias_selection_table": bias_table,
        "route_dev_results": dev_results,
        "route_dev_diagnostics": dev_diagnostics,
        "test_results": test_results,
        "routing_behavior": behavior,
        "comparisons": {
            "RACR_V12_vs_A0": relative_comparison(
                test_results["RACR_V12"], test_results["A0"]
            ),
            "RACR_V12_vs_StaticFusion": relative_comparison(
                test_results["RACR_V12"], test_results["StaticFusion"]
            ),
        },
        "data_metadata": metadata,
        "model_path": str(model_path),
    }
    result_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("SELECTED_NO_OP_BIAS =", selected_bias)
    for name, values in test_results.items():
        print(name, "=", values)
    print(
        "RACR_V12_AVG_PROMOTIONS_PER_USER =",
        behavior["avg_promotions_per_user"],
    )
    print(
        "RACR_V12_INTERVENTION_USER_RATE =",
        behavior["intervention_user_rate"],
    )
    print("RESULT_SAVED =", result_path)
    print("MODEL_SAVED =", model_path)


if __name__ == "__main__":
    main()
