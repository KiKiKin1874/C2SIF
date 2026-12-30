#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train and evaluate RACR-V1.3 joint hierarchical routing."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from racr_v12_core import (
    CANDIDATE_K,
    METRIC_KEYS,
    NO_OP_ACTION,
    PROTECTED_TOPK,
    PROMOTE_K,
    V12_FEATURE_NAMES,
    ListRecord,
    apply_action_to_ranking,
    as_int_set,
    balanced_metric_score,
    build_group_info,
    compute_feature_standardization,
    compute_ranking_metrics,
    load_embeddings,
    load_user_list_dataset,
    prepare_user_state,
    records_feature_matrix,
    relative_comparison,
    set_seed,
    standardize_records,
)
from racr_v13_core import (
    TARGET_INTERVENTION_RATES,
    HierarchicalRACRRouter,
    apply_gate_and_rank,
    candidate_ranking_diagnostics,
    compute_gate_pos_weight,
    compute_hierarchical_objective,
    compute_task_score,
    gate_diagnostics,
    intervention_rate_threshold,
    pad_v13_records,
    set_gate_trainable,
)


class MetricAccumulator:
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

    def result(self) -> Dict[str, float]:
        denominator = max(self.users, 1)
        return {
            "users": int(self.users),
            **{key: value / denominator for key, value in self.sums.items()},
        }


def _move_batch(batch: Mapping, device: torch.device) -> Dict:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def choose_best_checkpoint_row(rows: Sequence[Mapping]) -> Dict:
    if not rows:
        raise ValueError("Checkpoint rows cannot be empty")
    return min(
        (dict(row) for row in rows),
        key=lambda row: (
            -float(row["task_score"]),
            -float(row.get("candidate_top1") or 0.0),
            float(row["dev_total_loss"]),
            int(row["epoch"]),
        ),
    )


def choose_best_threshold_row(rows: Sequence[Mapping]) -> Dict:
    if not rows:
        raise ValueError("Threshold rows cannot be empty")
    return min(
        (dict(row) for row in rows),
        key=lambda row: (
            -float(row["balanced_score"]),
            float(row["intervention_rate"]),
            -float(row["threshold"]),
            float(row.get("target_intervention_rate", 0.0)),
        ),
    )


def _data_loader(
    records: Sequence[ListRecord],
    batch_size: int,
    shuffle: bool,
    seed: int,
    device: torch.device,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return DataLoader(
        list(records),
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        generator=generator if shuffle else None,
        num_workers=0,
        pin_memory=device.type == "cuda",
        collate_fn=pad_v13_records,
    )


def collect_model_outputs(
    model: HierarchicalRACRRouter,
    records: Sequence[ListRecord],
    *,
    batch_size: int,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    max_candidates = max(1, max((len(record.candidate_ids) for record in records), default=0))
    count = len(records)
    gate_scores = np.zeros(count, dtype=np.float64)
    rank_logits = np.full((count, max_candidates), -np.inf, dtype=np.float64)
    candidate_mask = np.zeros((count, max_candidates), dtype=bool)
    utilities = np.zeros((count, max_candidates), dtype=np.float32)
    target_actions = np.asarray([record.target_action for record in records], dtype=np.int64)

    loader = _data_loader(records, batch_size, False, 0, device)
    model.eval()
    offset = 0
    with torch.no_grad():
        for batch in loader:
            batch = _move_batch(batch, device)
            output = model(batch["candidate_features"], batch["candidate_mask"])
            size = len(batch["target_actions"])
            width = batch["candidate_mask"].shape[1]
            gate_scores[offset:offset + size] = torch.sigmoid(
                output["gate_logits"]
            ).cpu().numpy()
            rank_logits[offset:offset + size, :width] = output["rank_logits"].cpu().numpy()
            candidate_mask[offset:offset + size, :width] = batch["candidate_mask"].cpu().numpy()
            utilities[offset:offset + size, :width] = batch["candidate_utilities"].cpu().numpy()
            offset += size
    return {
        "gate_scores": gate_scores,
        "rank_logits": rank_logits,
        "candidate_mask": candidate_mask,
        "candidate_utilities": utilities,
        "target_actions": target_actions,
    }


def evaluate_task_capability(outputs: Mapping[str, np.ndarray]) -> Dict:
    gate_labels = (outputs["target_actions"] != NO_OP_ACTION).astype(np.int64)
    gate = gate_diagnostics(gate_labels, outputs["gate_scores"], threshold=0.5)
    ranking = candidate_ranking_diagnostics(
        outputs["rank_logits"],
        outputs["candidate_mask"],
        outputs["target_actions"],
        outputs["candidate_utilities"],
    )
    task_score = compute_task_score(gate["average_precision"], ranking["mrr"])
    return {"gate": gate, "ranking": ranking, "task_score": task_score}


def evaluate_dev_loss(
    model: HierarchicalRACRRouter,
    records: Sequence[ListRecord],
    *,
    gate_pos_weight: float,
    margin: float,
    hard_loss_weight: float,
    batch_size: int,
    device: torch.device,
) -> Dict[str, float]:
    loader = _data_loader(records, batch_size, False, 0, device)
    totals = {"total": 0.0, "gate": 0.0, "rank": 0.0, "hard": 0.0}
    seen = 0
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = _move_batch(batch, device)
            output = model(batch["candidate_features"], batch["candidate_mask"])
            losses = compute_hierarchical_objective(
                output["gate_logits"],
                output["rank_logits"],
                batch["candidate_mask"],
                batch["candidate_utilities"],
                gate_targets=batch["gate_targets"],
                gate_pos_weight=gate_pos_weight,
                margin=margin,
                hard_loss_weight=hard_loss_weight,
                include_gate=True,
            )
            size = len(batch["gate_targets"])
            for key in totals:
                totals[key] += float(losses[key].cpu()) * size
            seen += size
    return {key: value / max(seen, 1) for key, value in totals.items()}


def _train_epoch(
    model: HierarchicalRACRRouter,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    gate_pos_weight: float,
    margin: float,
    hard_loss_weight: float,
    gradient_clip: float,
    device: torch.device,
    include_gate: bool,
) -> Dict[str, float]:
    totals = {"total": 0.0, "gate": 0.0, "rank": 0.0, "hard": 0.0}
    seen = 0
    model.train()
    for batch in loader:
        batch = _move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        output = model(batch["candidate_features"], batch["candidate_mask"])
        losses = compute_hierarchical_objective(
            output["gate_logits"],
            output["rank_logits"],
            batch["candidate_mask"],
            batch["candidate_utilities"],
            gate_targets=batch["gate_targets"],
            gate_pos_weight=gate_pos_weight,
            margin=margin,
            hard_loss_weight=hard_loss_weight,
            include_gate=include_gate,
        )
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(gradient_clip))
        optimizer.step()
        size = len(batch["gate_targets"])
        for key in totals:
            totals[key] += float(losses[key].detach().cpu()) * size
        seen += size
    return {key: value / max(seen, 1) for key, value in totals.items()}


def train_hierarchical_router(
    train_records: Sequence[ListRecord],
    dev_records: Sequence[ListRecord],
    *,
    seed: int,
    hidden_dim: int,
    embedding_dim: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    warmup_epochs: int,
    joint_epochs: int,
    batch_size: int,
    patience: int,
    margin: float,
    hard_loss_weight: float,
    gradient_clip: float,
    device: torch.device,
    checkpoint_path: str | Path,
    quiet: bool = False,
) -> Tuple[HierarchicalRACRRouter, np.ndarray, np.ndarray, Dict]:
    if not train_records or not dev_records:
        raise ValueError("Both route-train and route-dev records are required")
    set_seed(seed)
    train_features = records_feature_matrix(train_records)
    feature_mean, feature_std = compute_feature_standardization(train_features)
    train_std = standardize_records(train_records, feature_mean, feature_std)
    dev_std = standardize_records(dev_records, feature_mean, feature_std)
    gate_pos_weight = compute_gate_pos_weight(
        np.asarray([record.target_action for record in train_std], dtype=np.int64)
    )

    model = HierarchicalRACRRouter(
        input_dim=len(V12_FEATURE_NAMES),
        hidden_dim=hidden_dim,
        embedding_dim=embedding_dim,
        dropout=dropout,
    ).to(device)
    train_loader = _data_loader(train_std, batch_size, True, seed, device)

    warmup_history = []
    set_gate_trainable(model, False)
    warmup_optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    for epoch in range(1, int(warmup_epochs) + 1):
        losses = _train_epoch(
            model,
            train_loader,
            warmup_optimizer,
            gate_pos_weight=gate_pos_weight,
            margin=margin,
            hard_loss_weight=hard_loss_weight,
            gradient_clip=gradient_clip,
            device=device,
            include_gate=False,
        )
        row = {"stage": "rank_warmup", "epoch": epoch, **losses}
        warmup_history.append(row)
        if not quiet:
            print("WARMUP_EPOCH =", row, flush=True)

    set_gate_trainable(model, True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history = []
    best_row = None
    best_state = None
    bad_epochs = 0

    for epoch in range(1, int(joint_epochs) + 1):
        train_losses = _train_epoch(
            model,
            train_loader,
            optimizer,
            gate_pos_weight=gate_pos_weight,
            margin=margin,
            hard_loss_weight=hard_loss_weight,
            gradient_clip=gradient_clip,
            device=device,
            include_gate=True,
        )
        dev_losses = evaluate_dev_loss(
            model,
            dev_std,
            gate_pos_weight=gate_pos_weight,
            margin=margin,
            hard_loss_weight=hard_loss_weight,
            batch_size=batch_size,
            device=device,
        )
        capability = evaluate_task_capability(
            collect_model_outputs(model, dev_std, batch_size=batch_size, device=device)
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
            "task_score": float(capability["task_score"]),
        }
        history.append(row)
        if not quiet:
            print("JOINT_EPOCH =", row, flush=True)

        candidate_rows = history
        selected = choose_best_checkpoint_row(candidate_rows)
        improved = best_row is None or int(selected["epoch"]) == int(epoch)
        if improved:
            best_row = dict(row)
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
                        "gate_pos_weight": float(gate_pos_weight),
                        "margin": float(margin),
                        "hard_loss_weight": float(hard_loss_weight),
                        "warmup_epochs": int(warmup_epochs),
                        "best_checkpoint_row": best_row,
                    },
                },
                checkpoint_path,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= int(patience):
                if not quiet:
                    print("EARLY_STOP_EPOCH =", epoch, flush=True)
                break

    if best_state is None:
        raise RuntimeError("No RACR-V1.3 checkpoint was selected")
    model.load_state_dict(best_state)
    model.to(device).eval()
    meta = {
        "input_dim": len(V12_FEATURE_NAMES),
        "hidden_dim": int(hidden_dim),
        "embedding_dim": int(embedding_dim),
        "dropout": float(dropout),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "warmup_epochs_ran": len(warmup_history),
        "joint_epochs_ran": len(history),
        "patience": int(patience),
        "margin": float(margin),
        "hard_loss_weight": float(hard_loss_weight),
        "gradient_clip": float(gradient_clip),
        "gate_pos_weight": float(gate_pos_weight),
        "best_checkpoint_row": best_row,
        "warmup_history": warmup_history,
        "joint_history": history,
    }
    return model, feature_mean, feature_std, meta


def evaluate_records_with_actions(
    records: Sequence[ListRecord], actions: np.ndarray, method_name: str = "RACR_V13"
) -> Dict[str, Dict[str, float]]:
    accumulators = {
        "A0": MetricAccumulator(),
        "A3": MetricAccumulator(),
        "StaticFusion": MetricAccumulator(),
        method_name: MetricAccumulator(),
    }
    for record, action in zip(records, actions.tolist()):
        ranking = apply_action_to_ranking(
            record.base_top20, record.candidate_ids, int(action), PROMOTE_K
        )
        accumulators["A0"].add(record.base_top20, record.targets)
        accumulators["A3"].add(record.a3_top20, record.targets)
        accumulators["StaticFusion"].add(record.static_top20, record.targets)
        accumulators[method_name].add(ranking, record.targets)
    return {name: box.result() for name, box in accumulators.items()}


def select_gate_threshold(
    model: HierarchicalRACRRouter,
    dev_records: Sequence[ListRecord],
    *,
    rates: Sequence[float],
    batch_size: int,
    device: torch.device,
) -> Tuple[Dict, Sequence[Dict], Dict]:
    outputs = collect_model_outputs(model, dev_records, batch_size=batch_size, device=device)
    capability = evaluate_task_capability(outputs)
    rows = []
    for target_rate in rates:
        threshold = intervention_rate_threshold(outputs["gate_scores"], target_rate)
        actions = apply_gate_and_rank(
            outputs["gate_scores"],
            outputs["rank_logits"],
            outputs["candidate_mask"],
            threshold,
        )
        results = evaluate_records_with_actions(dev_records, actions)
        intervention_rate = float(np.mean(actions != NO_OP_ACTION)) if len(actions) else 0.0
        gate_labels = (outputs["target_actions"] != NO_OP_ACTION).astype(np.int64)
        routing = gate_diagnostics(gate_labels, outputs["gate_scores"], threshold)
        row = {
            "target_intervention_rate": float(target_rate),
            "threshold": float(threshold),
            "intervention_rate": intervention_rate,
            "balanced_score": balanced_metric_score(results["RACR_V13"]),
            **{key: float(results["RACR_V13"][key]) for key in METRIC_KEYS},
            "gate_routing": routing,
        }
        rows.append(row)
        print("THRESHOLD_ROW =", row, flush=True)
    return choose_best_threshold_row(rows), rows, capability


def _predict_live(
    model: HierarchicalRACRRouter,
    features: np.ndarray,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    threshold: float,
    device: torch.device,
) -> Tuple[int, float]:
    if len(features) == 0:
        return NO_OP_ACTION, 0.0
    standardized = ((features - feature_mean) / feature_std).astype(np.float32)
    feature_tensor = torch.from_numpy(standardized).unsqueeze(0).to(device)
    mask = torch.ones((1, len(features)), dtype=torch.bool, device=device)
    model.eval()
    with torch.no_grad():
        output = model(feature_tensor, mask)
        gate_score = float(torch.sigmoid(output["gate_logits"])[0].cpu())
        if not gate_score > float(threshold):
            return NO_OP_ACTION, gate_score
        best = int(torch.argmax(output["rank_logits"][0]).item())
    return best + 1, gate_score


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
    model: HierarchicalRACRRouter,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    threshold: float,
    candidate_k: int,
    protected_topk: int,
    device: torch.device,
) -> Tuple[Dict[str, Dict[str, float]], Dict]:
    accumulators = {
        "A0": MetricAccumulator(),
        "A3": MetricAccumulator(),
        "StaticFusion": MetricAccumulator(),
        "RACR_V13": MetricAccumulator(),
    }
    interventions = 0
    gate_scores = []
    selected_a3_ranks = []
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
        action, gate_score = _predict_live(
            model,
            state["features"],
            feature_mean,
            feature_std,
            threshold,
            device,
        )
        racr = apply_action_to_ranking(
            state["base_top20"], state["candidates"], action, PROMOTE_K
        )
        accumulators["A0"].add(state["base_top20"], targets)
        accumulators["A3"].add(state["a3_top20"], targets)
        accumulators["StaticFusion"].add(state["static_top20"], targets)
        accumulators["RACR_V13"].add(racr, targets)
        gate_scores.append(gate_score)
        if action != NO_OP_ACTION:
            interventions += 1
            selected_a3_ranks.append(int(state["candidate_a3_ranks"][action - 1]))
        if count % 500 == 0:
            print(f"Test users evaluated: {count}/{len(user_ids)}", flush=True)
    users = len(gate_scores)
    behavior = {
        "users": int(users),
        "avg_promotions_per_user": interventions / max(users, 1),
        "intervention_user_rate": interventions / max(users, 1),
        "gate_score_mean": None if not gate_scores else float(np.mean(gate_scores)),
        "selected_candidate_a3_rank_mean": (
            None if not selected_a3_ranks else float(np.mean(selected_a3_ranks))
        ),
    }
    return {name: box.result() for name, box in accumulators.items()}, behavior


def _trusted_torch_load(path: str | Path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_v13_model(
    path: str | Path, device: torch.device
) -> Tuple[HierarchicalRACRRouter, np.ndarray, np.ndarray, Dict]:
    checkpoint = _trusted_torch_load(path, map_location=device)
    meta = checkpoint["model_meta"]
    model = HierarchicalRACRRouter(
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
    parser.add_argument("--output_dir", default="formal_racr_v13_results")
    parser.add_argument("--candidate_k", type=int, default=CANDIDATE_K)
    parser.add_argument("--protected_topk", type=int, default=PROTECTED_TOPK)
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

    if args.candidate_k != CANDIDATE_K:
        raise ValueError(f"RACR-V1.3 fixes candidate_k={CANDIDATE_K}")
    if args.protected_topk != PROTECTED_TOPK:
        raise ValueError(f"RACR-V1.3 fixes protected_topk={PROTECTED_TOPK}")

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    set_seed(args.seed)
    data_path = Path(args.data_dir) / args.dataset / f"seed{args.seed}"
    train_records = load_user_list_dataset(data_path / "route_train_user_lists.npz")
    dev_records = load_user_list_dataset(data_path / "route_dev_user_lists.npz")
    metadata = json.loads((data_path / "racr_v12_metadata.json").read_text(encoding="utf-8"))

    out_dir = Path(args.output_dir) / args.dataset / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "racr_v13_model.pt"
    result_path = out_dir / "racr_v13_results.json"

    model, feature_mean, feature_std, model_meta = train_hierarchical_router(
        train_records,
        dev_records,
        seed=args.seed,
        hidden_dim=args.hidden_dim,
        embedding_dim=args.embedding_dim,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        joint_epochs=args.joint_epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        margin=args.margin,
        hard_loss_weight=args.hard_loss_weight,
        gradient_clip=args.gradient_clip,
        device=device,
        checkpoint_path=model_path,
    )
    dev_std = standardize_records(dev_records, feature_mean, feature_std)
    selected, threshold_table, dev_capability = select_gate_threshold(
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
        threshold=selected_threshold,
        candidate_k=args.candidate_k,
        protected_topk=args.protected_topk,
        device=device,
    )

    checkpoint = _trusted_torch_load(model_path, map_location="cpu")
    checkpoint["selected_gate_threshold"] = selected_threshold
    checkpoint["selected_threshold_row"] = selected
    checkpoint["model_meta"].update({
        "candidate_k": int(args.candidate_k),
        "protected_topk": int(args.protected_topk),
        "promote_k": PROMOTE_K,
        "budget": 1,
    })
    torch.save(checkpoint, model_path)

    payload = {
        "dataset": args.dataset,
        "seed": int(args.seed),
        "method": "RACR-V1.3 Joint Hierarchical Counterfactual Routing",
        "evaluation_protocol": (
            "Frozen A0/A3; reuse V1.2 route lists; rank warm-up; joint gate/rank training; "
            "route-dev task checkpointing and rate-quantile threshold selection; test once"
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
            "RACR_V13_vs_A0": relative_comparison(test_results["RACR_V13"], test_results["A0"]),
            "RACR_V13_vs_StaticFusion": relative_comparison(
                test_results["RACR_V13"], test_results["StaticFusion"]
            ),
        },
        "data_metadata": metadata,
        "model_path": str(model_path),
    }
    result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("SELECTED_GATE_THRESHOLD =", selected_threshold)
    print("SELECTED_TARGET_INTERVENTION_RATE =", selected["target_intervention_rate"])
    print("GATE_DIAGNOSTICS =", dev_capability["gate"])
    print("CANDIDATE_RANKING_DIAGNOSTICS =", dev_capability["ranking"])
    for name, values in test_results.items():
        print(name, "=", values)
    print("RACR_V13_AVG_PROMOTIONS_PER_USER =", behavior["avg_promotions_per_user"])
    print("RACR_V13_INTERVENTION_USER_RATE =", behavior["intervention_user_rate"])
    print("RESULT_SAVED =", result_path)
    print("MODEL_SAVED =", model_path)


if __name__ == "__main__":
    main()
