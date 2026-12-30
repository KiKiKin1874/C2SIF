#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train the RACR-V1.5 residual Top-K reranker on route-train/dev only.

The frozen RACR-V1.4R model provides candidate scores and a Top-10 shortlist.
V1.5 learns only to reorder that shortlist.  It does not train Gate, access
A0/A3 test embeddings, choose an intervention threshold, or run closed-loop
evaluation.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from racr_v12_core import (
    V12_FEATURE_NAMES,
    load_user_list_dataset,
    masked_mean_max,
    set_seed,
    standardize_records,
)
from formal_racr_v13 import _data_loader, _move_batch
from racr_v13f_core import IndependentFrozenRACRRouter
from racr_v15_rerank_core import (
    TopKReranker,
    choose_best_rerank_checkpoint,
    compose_topk_features,
    gather_topk,
    listwise_rerank_loss,
    rerank_checkpoint_score,
    rerank_metrics,
    select_topk,
)


V15_TARGETS = {
    "candidate_top1": 0.05,
    "candidate_mrr": 0.12,
    "conditional_top1": 0.20,
}


@dataclass
class ShortlistDataset:
    features: torch.Tensor
    base_logits: torch.Tensor
    utilities: torch.Tensor
    mask: torch.Tensor
    covered: np.ndarray
    stage1_positive_ranks: np.ndarray

    @property
    def positive_users(self) -> int:
        return int(len(self.stage1_positive_ranks))

    @property
    def covered_users(self) -> int:
        return int(np.sum(self.covered))


def _trusted_torch_load(path: str | Path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_frozen_stage1(
    checkpoint_path: str | Path, device: torch.device
) -> Tuple[IndependentFrozenRACRRouter, np.ndarray, np.ndarray, Dict]:
    checkpoint = _trusted_torch_load(checkpoint_path, map_location="cpu")
    model_meta = checkpoint.get("model_meta", {})
    model = IndependentFrozenRACRRouter(
        input_dim=len(V12_FEATURE_NAMES),
        hidden_dim=int(model_meta.get("hidden_dim", 64)),
        embedding_dim=int(model_meta.get("embedding_dim", 32)),
        dropout=float(model_meta.get("dropout", 0.10)),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["feature_std"], dtype=np.float32)
    if mean.shape != (len(V12_FEATURE_NAMES),) or std.shape != mean.shape:
        raise ValueError("Unexpected V1.4 feature-standardization shape")
    return model, mean, std, checkpoint


def _stage1_forward(
    model: IndependentFrozenRACRRouter,
    candidate_features: torch.Tensor,
    candidate_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    embeddings = model.rank_encoder(candidate_features)
    mean, maximum = masked_mean_max(embeddings, candidate_mask)
    context = torch.cat([mean, maximum], dim=-1)
    expanded = context.unsqueeze(1).expand(-1, embeddings.shape[1], -1)
    logits = model.rank_head(torch.cat([embeddings, expanded], dim=-1)).squeeze(-1)
    logits = logits.masked_fill(~candidate_mask, float("-inf"))
    return logits, embeddings, context


def _positive_rank_and_coverage(
    logits: np.ndarray,
    utilities: np.ndarray,
    mask: np.ndarray,
    topk_indices: np.ndarray,
    topk_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    ranks = []
    covered = []
    for row in range(len(logits)):
        valid = np.flatnonzero(mask[row])
        order = valid[np.argsort(-logits[row, valid], kind="stable")]
        positive_positions = np.flatnonzero(utilities[row, order] > 0)
        if positive_positions.size == 0:
            raise RuntimeError("Positive user without a positive candidate")
        ranks.append(int(positive_positions[0]) + 1)
        shortlist = topk_indices[row, topk_mask[row]]
        covered.append(bool(np.any(utilities[row, shortlist] > 0)))
    return np.asarray(ranks, dtype=np.int64), np.asarray(covered, dtype=bool)


def extract_shortlists(
    records,
    model: IndependentFrozenRACRRouter,
    *,
    topk: int,
    batch_size: int,
    device: torch.device,
) -> ShortlistDataset:
    feature_parts = []
    logit_parts = []
    utility_parts = []
    mask_parts = []
    rank_parts = []
    coverage_parts = []

    loader = _data_loader(records, batch_size, False, 0, device)
    with torch.no_grad():
        for batch in loader:
            batch = _move_batch(batch, device)
            positive_users = (
                (batch["candidate_utilities"] > 0) & batch["candidate_mask"]
            ).any(dim=1)
            if not bool(positive_users.any()):
                continue
            features = batch["candidate_features"][positive_users]
            utilities = batch["candidate_utilities"][positive_users]
            mask = batch["candidate_mask"][positive_users]
            logits, embeddings, context = _stage1_forward(model, features, mask)
            top_indices, top_mask = select_topk(logits, mask, k=topk)
            top_raw = gather_topk(features, top_indices)
            top_embeddings = gather_topk(embeddings, top_indices)
            top_logits = gather_topk(logits, top_indices)
            top_utilities = gather_topk(utilities, top_indices)
            composed = compose_topk_features(
                top_raw, top_embeddings, context, top_logits, top_mask
            )

            ranks, covered = _positive_rank_and_coverage(
                logits.cpu().numpy(),
                utilities.cpu().numpy(),
                mask.cpu().numpy(),
                top_indices.cpu().numpy(),
                top_mask.cpu().numpy(),
            )
            feature_parts.append(composed.cpu())
            logit_parts.append(top_logits.cpu())
            utility_parts.append(top_utilities.cpu())
            mask_parts.append(top_mask.cpu())
            rank_parts.append(ranks)
            coverage_parts.append(covered)

    if not feature_parts:
        raise RuntimeError("No positive users were found while extracting V1.5 shortlists")
    return ShortlistDataset(
        features=torch.cat(feature_parts, dim=0).to(torch.float32),
        base_logits=torch.cat(logit_parts, dim=0).to(torch.float32),
        utilities=torch.cat(utility_parts, dim=0).to(torch.float32),
        mask=torch.cat(mask_parts, dim=0).to(torch.bool),
        covered=np.concatenate(coverage_parts),
        stage1_positive_ranks=np.concatenate(rank_parts),
    )


def compute_reranker_standardization(
    train: ShortlistDataset,
) -> Tuple[torch.Tensor, torch.Tensor]:
    covered = torch.as_tensor(train.covered, dtype=torch.bool)
    valid = train.mask & covered.unsqueeze(1)
    matrix = train.features[valid]
    if matrix.numel() == 0:
        raise RuntimeError("No covered shortlist candidates for V1.5 training")
    mean = matrix.mean(dim=0)
    std = matrix.std(dim=0, unbiased=False).clamp_min(1e-6)
    return mean, std


def standardize_shortlists(
    data: ShortlistDataset, mean: torch.Tensor, std: torch.Tensor
) -> ShortlistDataset:
    features = (data.features - mean.view(1, 1, -1)) / std.view(1, 1, -1)
    features = torch.where(data.mask.unsqueeze(-1), features, torch.zeros_like(features))
    return ShortlistDataset(
        features=features,
        base_logits=data.base_logits,
        utilities=data.utilities,
        mask=data.mask,
        covered=data.covered.copy(),
        stage1_positive_ranks=data.stage1_positive_ranks.copy(),
    )


def _covered_loader(
    data: ShortlistDataset, batch_size: int, shuffle: bool, seed: int
) -> DataLoader:
    indices = np.flatnonzero(data.covered)
    if indices.size == 0:
        raise RuntimeError("No covered positive users are available")
    index_tensor = torch.as_tensor(indices, dtype=torch.long)
    dataset = TensorDataset(
        data.features[index_tensor],
        data.base_logits[index_tensor],
        data.utilities[index_tensor],
        data.mask[index_tensor],
    )
    generator = torch.Generator().manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        generator=generator if shuffle else None,
        num_workers=0,
    )


def _train_epoch(
    model: TopKReranker,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    residual_weight: float,
    gradient_clip: float,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    totals = {"total": 0.0, "listwise": 0.0, "residual": 0.0}
    users = 0
    for features, base, utilities, mask in loader:
        features = features.to(device)
        base = base.to(device)
        utilities = utilities.to(device)
        mask = mask.to(device)
        optimizer.zero_grad(set_to_none=True)
        output = model(features, mask, base)
        listwise = listwise_rerank_loss(output["final_logits"], utilities, mask)
        residual = (
            output["delta_logits"].square() * mask.to(output["delta_logits"].dtype)
        ).sum() / mask.sum().clamp_min(1)
        total = listwise + float(residual_weight) * residual
        if not bool(torch.isfinite(total)):
            raise FloatingPointError("Non-finite V1.5 training loss")
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(gradient_clip))
        optimizer.step()
        size = int(features.shape[0])
        totals["total"] += float(total.detach().cpu()) * size
        totals["listwise"] += float(listwise.detach().cpu()) * size
        totals["residual"] += float(residual.detach().cpu()) * size
        users += size
    return {key: value / max(users, 1) for key, value in totals.items()}


def predict_reranker(
    model: TopKReranker,
    data: ShortlistDataset,
    *,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    scores = data.base_logits.clone()
    covered_indices = np.flatnonzero(data.covered)
    if covered_indices.size == 0:
        return scores.numpy()
    model.eval()
    with torch.no_grad():
        for start in range(0, len(covered_indices), int(batch_size)):
            idx = covered_indices[start : start + int(batch_size)]
            index = torch.as_tensor(idx, dtype=torch.long)
            output = model(
                data.features[index].to(device),
                data.mask[index].to(device),
                data.base_logits[index].to(device),
            )
            scores[index] = output["final_logits"].cpu()
    return scores.numpy()


def evaluate_reranker(
    model: TopKReranker,
    data: ShortlistDataset,
    *,
    batch_size: int,
    device: torch.device,
) -> Dict[str, float]:
    loader = _covered_loader(data, batch_size, False, 0)
    total_loss = 0.0
    users = 0
    model.eval()
    with torch.no_grad():
        for features, base, utilities, mask in loader:
            features = features.to(device)
            base = base.to(device)
            utilities = utilities.to(device)
            mask = mask.to(device)
            output = model(features, mask, base)
            loss = listwise_rerank_loss(output["final_logits"], utilities, mask)
            size = int(features.shape[0])
            total_loss += float(loss.cpu()) * size
            users += size
    predicted = predict_reranker(model, data, batch_size=batch_size, device=device)
    metrics = rerank_metrics(
        data.stage1_positive_ranks,
        data.covered,
        data.utilities.numpy(),
        predicted,
        data.mask.numpy(),
    )
    metrics["dev_loss"] = total_loss / max(users, 1)
    return metrics


def baseline_metrics(data: ShortlistDataset) -> Dict[str, float]:
    return rerank_metrics(
        data.stage1_positive_ranks,
        data.covered,
        data.utilities.numpy(),
        data.base_logits.numpy(),
        data.mask.numpy(),
    )


def _numeric_summary(values: np.ndarray) -> Dict[str, Optional[float]]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"count": 0, "mean": None, "median": None, "p25": None, "p75": None}
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p25": float(np.percentile(values, 25)),
        "p75": float(np.percentile(values, 75)),
    }


def shortlist_diagnostics(data: ShortlistDataset) -> Dict:
    gaps = []
    positive_shortlist_ranks = []
    for row in np.flatnonzero(data.covered):
        valid = np.flatnonzero(data.mask[row].numpy())
        utilities = data.utilities[row].numpy()
        scores = data.base_logits[row].numpy()
        positive = valid[utilities[valid] > 0]
        negative = valid[utilities[valid] <= 0]
        if positive.size == 0:
            continue
        best_positive = positive[np.argmax(scores[positive])]
        positive_order = valid[np.argsort(-scores[valid], kind="stable")]
        positive_shortlist_ranks.append(
            int(np.flatnonzero(positive_order == best_positive)[0]) + 1
        )
        if negative.size:
            gaps.append(float(scores[best_positive] - np.max(scores[negative])))
    return {
        "positive_users": data.positive_users,
        "covered_users": data.covered_users,
        "top10_coverage": float(data.covered_users / max(data.positive_users, 1)),
        "top10_oracle_end_to_end_top1": float(data.covered_users / max(data.positive_users, 1)),
        "conditional_random_top1": 0.1,
        "end_to_end_random_top1_given_coverage": float(
            data.covered_users / max(data.positive_users, 1) / 10.0
        ),
        "stage1_positive_rank": _numeric_summary(data.stage1_positive_ranks),
        "positive_rank_inside_shortlist": _numeric_summary(
            np.asarray(positive_shortlist_ranks, dtype=np.float64)
        ),
        "positive_minus_best_negative_score_gap": _numeric_summary(np.asarray(gaps)),
    }


def train_v15(
    train_data: ShortlistDataset,
    dev_data: ShortlistDataset,
    *,
    seed: int,
    hidden_dim: int,
    embedding_dim: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    epochs: int,
    patience: int,
    batch_size: int,
    residual_weight: float,
    gradient_clip: float,
    device: torch.device,
) -> Tuple[TopKReranker, torch.Tensor, torch.Tensor, Dict]:
    set_seed(seed)
    feature_mean, feature_std = compute_reranker_standardization(train_data)
    train_std = standardize_shortlists(train_data, feature_mean, feature_std)
    dev_std = standardize_shortlists(dev_data, feature_mean, feature_std)
    model = TopKReranker(
        input_dim=int(train_std.features.shape[-1]),
        hidden_dim=hidden_dim,
        embedding_dim=embedding_dim,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    train_loader = _covered_loader(train_std, batch_size, True, seed)
    history = []
    best_state = None
    best_row = None
    stale = 0
    for epoch in range(1, int(epochs) + 1):
        train_loss = _train_epoch(
            model,
            train_loader,
            optimizer,
            residual_weight=residual_weight,
            gradient_clip=gradient_clip,
            device=device,
        )
        metrics = evaluate_reranker(model, dev_std, batch_size=batch_size, device=device)
        row = {
            "stage": "v15_top10_reranker",
            "epoch": int(epoch),
            "train_total_loss": float(train_loss["total"]),
            "train_listwise_loss": float(train_loss["listwise"]),
            "train_residual_loss": float(train_loss["residual"]),
            **metrics,
        }
        row["rerank_checkpoint_score"] = rerank_checkpoint_score(row)
        history.append(row)
        selected = choose_best_rerank_checkpoint(history)
        if int(selected["epoch"]) == int(epoch):
            best_row = dict(row)
            best_state = copy.deepcopy(
                {key: value.detach().cpu() for key, value in model.state_dict().items()}
            )
            stale = 0
        else:
            stale += 1
        print("V15_RERANK_EPOCH =", row, flush=True)
        if stale >= int(patience):
            break
    if best_state is None or best_row is None:
        raise RuntimeError("No V1.5 reranker checkpoint selected")
    model.load_state_dict(best_state, strict=True)
    model.to(device).eval()
    meta = {
        "architecture": "frozen_v14_top10_residual_reranker",
        "input_dim": int(train_std.features.shape[-1]),
        "hidden_dim": int(hidden_dim),
        "embedding_dim": int(embedding_dim),
        "dropout": float(dropout),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "epochs_requested": int(epochs),
        "epochs_run": int(len(history)),
        "patience": int(patience),
        "batch_size": int(batch_size),
        "residual_weight": float(residual_weight),
        "gradient_clip": float(gradient_clip),
        "best_checkpoint": best_row,
        "history": history,
    }
    return model, feature_mean, feature_std, meta


def _metric_delta(current: Mapping, baseline: Mapping) -> Dict[str, float]:
    keys = (
        "candidate_top1",
        "candidate_top3",
        "candidate_top5",
        "candidate_top10",
        "candidate_mrr",
        "candidate_mean_rank",
        "conditional_top1",
        "conditional_mrr",
    )
    return {key: float(current[key]) - float(baseline[key]) for key in keys}


def _acceptance(metrics: Mapping, baseline: Mapping) -> Dict:
    checks = {
        "candidate_top1": float(metrics["candidate_top1"]) >= V15_TARGETS["candidate_top1"],
        "candidate_mrr": float(metrics["candidate_mrr"]) >= V15_TARGETS["candidate_mrr"],
        "conditional_top1": float(metrics["conditional_top1"]) >= V15_TARGETS["conditional_top1"],
        "top10_coverage_preserved": math.isclose(
            float(metrics["candidate_top10"]),
            float(baseline["candidate_top10"]),
            rel_tol=0.0,
            abs_tol=1e-12,
        ),
        "improves_top1_over_v14": float(metrics["candidate_top1"]) > float(baseline["candidate_top1"]),
    }
    return {"targets": V15_TARGETS, "checks": checks, "passed_all": bool(all(checks.values()))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["sports", "clothing", "baby"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data_dir", default="formal_racr_v12_data")
    parser.add_argument("--stage1_dir", default="formal_racr_v14_rank_pair05_list05_results")
    parser.add_argument("--stage1_model", default=None)
    parser.add_argument("--output_dir", default="formal_racr_v15_rerank_results")
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--embedding_dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--residual_weight", type=float, default=0.01)
    parser.add_argument("--gradient_clip", type=float, default=5.0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    data_path = Path(args.data_dir) / args.dataset / f"seed{args.seed}"
    stage1_path = Path(args.stage1_model) if args.stage1_model else (
        Path(args.stage1_dir) / args.dataset / f"seed{args.seed}" / "racr_v14_rank_model.pt"
    )
    if not stage1_path.exists():
        raise FileNotFoundError(
            f"V1.4R checkpoint not found: {stage1_path}. Expected the pairwise=0.5/listwise=0.5 run."
        )
    train_records = load_user_list_dataset(data_path / "route_train_user_lists.npz")
    dev_records = load_user_list_dataset(data_path / "route_dev_user_lists.npz")
    stage1, feature_mean, feature_std, stage1_checkpoint = load_frozen_stage1(stage1_path, device)
    stage1_training = stage1_checkpoint.get("training_meta", {})
    expected_stage1 = {"bce_weight": 1.0, "pairwise_weight": 0.5, "listwise_weight": 0.5}
    mismatches = {
        key: {"expected": expected, "actual": stage1_training.get(key)}
        for key, expected in expected_stage1.items()
        if stage1_training.get(key) is None
        or not math.isclose(float(stage1_training[key]), float(expected), rel_tol=0.0, abs_tol=1e-9)
    }
    if mismatches:
        raise ValueError(
            "The supplied stage-one checkpoint is not the fixed V1.4R "
            f"BCE1.0/Pairwise0.5/Listwise0.5 model: {mismatches}"
        )
    train_std = standardize_records(train_records, feature_mean, feature_std)
    dev_std = standardize_records(dev_records, feature_mean, feature_std)

    train_shortlists = extract_shortlists(
        train_std, stage1, topk=args.topk, batch_size=args.batch_size, device=device
    )
    dev_shortlists = extract_shortlists(
        dev_std, stage1, topk=args.topk, batch_size=args.batch_size, device=device
    )
    train_diag = shortlist_diagnostics(train_shortlists)
    dev_diag = shortlist_diagnostics(dev_shortlists)
    stage1_baseline = baseline_metrics(dev_shortlists)

    model, rerank_mean, rerank_std, meta = train_v15(
        train_shortlists,
        dev_shortlists,
        seed=args.seed,
        hidden_dim=args.hidden_dim,
        embedding_dim=args.embedding_dim,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        residual_weight=args.residual_weight,
        gradient_clip=args.gradient_clip,
        device=device,
    )
    dev_standardized = standardize_shortlists(dev_shortlists, rerank_mean, rerank_std)
    final = evaluate_reranker(model, dev_standardized, batch_size=args.batch_size, device=device)
    final["rerank_checkpoint_score"] = meta["best_checkpoint"]["rerank_checkpoint_score"]
    delta = _metric_delta(final, stage1_baseline)
    acceptance = _acceptance(final, stage1_baseline)

    out_dir = Path(args.output_dir) / args.dataset / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "racr_v15_reranker_model.pt"
    result_path = out_dir / "racr_v15_reranker_results.json"
    torch.save(
        {
            "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "reranker_feature_mean": rerank_mean,
            "reranker_feature_std": rerank_std,
            "stage1_model_path": str(stage1_path),
            "stage1_training_meta": stage1_checkpoint.get("training_meta", {}),
            "model_meta": meta,
        },
        model_path,
    )
    payload = {
        "dataset": args.dataset,
        "seed": int(args.seed),
        "method": "RACR-V1.5 frozen V1.4R Top-10 residual reranker",
        "scope": "route-train/dev reranking diagnosis only; no Gate and no test/closed-loop evaluation",
        "stage1_model_path": str(stage1_path),
        "stage1_training_meta": stage1_checkpoint.get("training_meta", {}),
        "train_shortlist_diagnostics": train_diag,
        "dev_shortlist_diagnostics": dev_diag,
        "v14_stage1_baseline": stage1_baseline,
        "v15_rerank_final": final,
        "v15_minus_v14": delta,
        "acceptance": acceptance,
        "model_meta": meta,
        "model_path": str(model_path),
    }
    result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("V15_STAGE1_MODEL =", stage1_path)
    print("V15_STAGE1_TRAINING_META =", stage1_checkpoint.get("training_meta", {}))
    print("V15_TRAIN_SHORTLIST_DIAGNOSTICS =", train_diag)
    print("V15_DEV_SHORTLIST_DIAGNOSTICS =", dev_diag)
    print("V14_STAGE1_BASELINE =", stage1_baseline)
    print("V15_RERANK_BEST_CHECKPOINT =", meta["best_checkpoint"])
    print("V15_RERANK_FINAL =", final)
    print("V15_MINUS_V14 =", delta)
    print("V15_RERANK_ACCEPTANCE =", acceptance)
    print("RESULT_SAVED =", result_path)
    print("MODEL_SAVED =", model_path)


if __name__ == "__main__":
    main()
