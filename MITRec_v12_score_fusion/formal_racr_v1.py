#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""RACR-V1: Risk-Aware Asymmetric Complementary Routing.

A0 is the stable backbone. A3 can only add a bounded positive residual on the
union of A0/A3 Top-K candidates. The router is trained on a validation-user
split; gamma/tau are selected on route-dev; test is evaluated once.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


METRIC_KEYS = ["recall@10", "recall@20", "ndcg@10", "ndcg@20"]
RACR_FEATURE_NAMES = [
    "z0",
    "z3",
    "positive_residual",
    "abs_z3_minus_z0",
    "rank0_percentile",
    "rank3_percentile",
    "rank3_minus_rank0",
    "top0_flag",
    "top3_flag",
    "a0_only_flag",
    "a3_only_flag",
    "both_top_flag",
    "a0_confidence",
    "item_popularity_norm",
    "user_activity_norm",
    "tail_flag",
    "mid_flag",
    "head_flag",
]
FEATURE_INDEX = {name: idx for idx, name in enumerate(RACR_FEATURE_NAMES)}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def as_int_set(values) -> set[int]:
    if values is None:
        return set()
    if isinstance(values, set):
        return {int(x) for x in values}
    if isinstance(values, np.ndarray):
        return {int(x) for x in values.tolist()}
    return {int(x) for x in list(values)}


def load_embeddings(path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path) as data:
        if "user_h" not in data or "item_h" not in data:
            raise KeyError(f"{path} must contain user_h and item_h")
        user_h = data["user_h"].astype(np.float32, copy=False)
        item_h = data["item_h"].astype(np.float32, copy=False)
    return user_h, item_h


def normalize_vector(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).copy()
    finite = np.isfinite(x)
    if not np.all(finite):
        if np.any(finite):
            floor = float(np.min(x[finite])) - 1.0
            x[~finite] = floor
        else:
            x.fill(0.0)
    std = float(np.std(x))
    if std < 1e-8:
        std = 1.0
    return ((x - float(np.mean(x))) / std).astype(np.float32)


def normalize_rows(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32).copy()
    for row in range(scores.shape[0]):
        finite = np.isfinite(scores[row])
        if not np.all(finite):
            if np.any(finite):
                scores[row, ~finite] = float(np.min(scores[row, finite])) - 1.0
            else:
                scores[row].fill(0.0)
    means = scores.mean(axis=1, keepdims=True)
    stds = scores.std(axis=1, keepdims=True)
    stds[stds < 1e-8] = 1.0
    return ((scores - means) / stds).astype(np.float32)


def positive_residual(z0, z3, tau: float):
    """Bounded non-negative A3 residual; supports torch and NumPy."""
    if float(tau) < 0:
        raise ValueError("tau must be non-negative")
    if isinstance(z0, torch.Tensor) or isinstance(z3, torch.Tensor):
        return torch.clamp(torch.relu(z3 - z0), min=0.0, max=float(tau))
    return np.clip(np.maximum(np.asarray(z3) - np.asarray(z0), 0.0), 0.0, float(tau)).astype(np.float32)


def apply_racr_scores(z0, residual, route, candidate_mask, gamma: float):
    """Apply asymmetric residual; non-candidates and zero-route entries equal z0."""
    return z0 + float(gamma) * route * residual * candidate_mask


def candidate_union_mask(top0_flag, top3_flag):
    if isinstance(top0_flag, torch.Tensor) or isinstance(top3_flag, torch.Tensor):
        return torch.logical_or(top0_flag > 0, top3_flag > 0).to(dtype=torch.float32)
    return np.logical_or(np.asarray(top0_flag) > 0, np.asarray(top3_flag) > 0).astype(np.float32)


class RiskAwareRouter(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.10,
        initial_route_prob: float = 0.10,
    ) -> None:
        super().__init__()
        if not 0.0 < initial_route_prob < 1.0:
            raise ValueError("initial_route_prob must be in (0, 1)")
        second_dim = max(1, hidden_dim // 2)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, second_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(second_dim, 1),
        )
        last = self.net[-1]
        nn.init.zeros_(last.weight)
        bias = math.log(initial_route_prob / (1.0 - initial_route_prob))
        nn.init.constant_(last.bias, bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(features).squeeze(-1))


def build_feature_matrix_from_precomputed(
    *,
    z0: np.ndarray,
    z3: np.ndarray,
    rank0_pct: np.ndarray,
    rank3_pct: np.ndarray,
    top0_flag: np.ndarray,
    top3_flag: np.ndarray,
    item_pop: np.ndarray,
    user_activity: float,
    item_group: np.ndarray,
) -> np.ndarray:
    z0 = np.asarray(z0, dtype=np.float32)
    z3 = np.asarray(z3, dtype=np.float32)
    rank0_pct = np.asarray(rank0_pct, dtype=np.float32)
    rank3_pct = np.asarray(rank3_pct, dtype=np.float32)
    top0_flag = np.asarray(top0_flag, dtype=np.float32)
    top3_flag = np.asarray(top3_flag, dtype=np.float32)
    item_pop = np.asarray(item_pop, dtype=np.float32)
    item_group = np.asarray(item_group, dtype=np.int64)

    lengths = {len(z0), len(z3), len(rank0_pct), len(rank3_pct), len(top0_flag), len(top3_flag), len(item_pop), len(item_group)}
    if len(lengths) != 1:
        raise ValueError("All precomputed feature arrays must have equal length")

    raw_diff = z3 - z0
    pos_residual = np.maximum(raw_diff, 0.0).astype(np.float32)
    abs_diff = np.abs(raw_diff).astype(np.float32)
    rank_diff = (rank3_pct - rank0_pct).astype(np.float32)
    both = (top0_flag * top3_flag).astype(np.float32)
    a0_only = (top0_flag * (1.0 - top3_flag)).astype(np.float32)
    a3_only = (top3_flag * (1.0 - top0_flag)).astype(np.float32)
    a0_confidence = (1.0 - rank0_pct).astype(np.float32)
    user_act = np.full(len(z0), float(user_activity), dtype=np.float32)
    tail = (item_group == 0).astype(np.float32)
    mid = (item_group == 1).astype(np.float32)
    head = (item_group == 2).astype(np.float32)

    return np.stack(
        [
            z0,
            z3,
            pos_residual,
            abs_diff,
            rank0_pct,
            rank3_pct,
            rank_diff,
            top0_flag,
            top3_flag,
            a0_only,
            a3_only,
            both,
            a0_confidence,
            item_pop,
            user_act,
            tail,
            mid,
            head,
        ],
        axis=1,
    ).astype(np.float32)


def protection_loss(backbone_margin: torch.Tensor, racr_margin: torch.Tensor) -> torch.Tensor:
    active = backbone_margin > 0
    if not torch.any(active):
        return backbone_margin.sum() * 0.0
    return torch.relu(backbone_margin[active] - racr_margin[active]).mean()


def sparse_route_loss(effective_route: torch.Tensor, budget: float) -> torch.Tensor:
    if effective_route.numel() == 0:
        return effective_route.sum() * 0.0
    excess = torch.relu(effective_route.mean() - float(budget))
    return excess * excess


def split_route_users(
    valid_user_ids: Sequence[int], seed: int, train_fraction: float = 0.8
) -> Tuple[List[int], List[int]]:
    users = np.asarray(sorted({int(x) for x in valid_user_ids}), dtype=np.int64)
    if len(users) < 2:
        raise ValueError("At least two validation users are required")
    rng = np.random.default_rng(int(seed))
    rng.shuffle(users)
    split = int(round(float(train_fraction) * len(users)))
    split = min(max(split, 1), len(users) - 1)
    return users[:split].tolist(), users[split:].tolist()


def balanced_metric_score(metrics: Mapping[str, float]) -> float:
    values = [max(float(metrics[key]), 0.0) for key in METRIC_KEYS]
    if any(value <= 0.0 for value in values):
        return 0.0
    return float(math.prod(values) ** (1.0 / len(values)))


def choose_best_grid_row(rows: Sequence[Mapping[str, float]]) -> Dict[str, float]:
    if not rows:
        raise ValueError("Grid rows cannot be empty")
    # Highest score; then lowest route/intervention; then smaller gamma/tau.
    best = min(
        (dict(row) for row in rows),
        key=lambda row: (
            -float(row["balanced_score"]),
            float(row.get("route_mean", row.get("intervention_mean", 0.0))),
            float(row["gamma"]),
            float(row["tau"]),
        ),
    )
    return best


def build_result_payload(
    *,
    dataset: str,
    seed: int,
    train_users: int,
    dev_users: int,
    selected_gamma: float,
    selected_tau: float,
    degree_thresholds: Mapping[str, float],
    loss_weights: Mapping[str, float],
    route_budget: float,
    test_results: Mapping,
    comparisons: Mapping,
    selection_table: Sequence[Mapping],
    model_path: str,
    gate_meta: Mapping,
) -> Dict:
    return {
        "dataset": dataset,
        "seed": int(seed),
        "method": "Risk-Aware Asymmetric Complementary Routing V1",
        "evaluation_protocol": "A0/A3 fixed; validation users split route-train/route-dev; gamma/tau selected on route-dev; test evaluated once",
        "test_evaluation_count": 1,
        "feature_names": list(RACR_FEATURE_NAMES),
        "validation_split": {
            "route_train_users": int(train_users),
            "route_dev_users": int(dev_users),
        },
        "selected_gamma": float(selected_gamma),
        "selected_tau": float(selected_tau),
        "degree_thresholds_from_train": {
            "median": float(degree_thresholds["median"]),
            "p90": float(degree_thresholds["p90"]),
        },
        "loss_weights": {key: float(value) for key, value in loss_weights.items()},
        "route_budget": float(route_budget),
        "gate_meta": dict(gate_meta),
        "selection_table": list(selection_table),
        "test_results": dict(test_results),
        "comparisons": dict(comparisons),
        "model_path": str(model_path),
    }


def build_group_info(train_edges: np.ndarray, num_users: int, num_items: int) -> Dict[str, np.ndarray | float]:
    train_edges = np.asarray(train_edges, dtype=np.int64)
    item_degree = np.bincount(train_edges[:, 1], minlength=num_items).astype(np.float32)
    user_degree = np.bincount(train_edges[:, 0], minlength=num_users).astype(np.float32)
    active = item_degree[item_degree > 0]
    if active.size == 0:
        raise RuntimeError("No active item in train edges")
    median_degree = float(np.median(active))
    p90_degree = float(np.percentile(active, 90))
    group = np.zeros(num_items, dtype=np.int64)
    group[item_degree > median_degree] = 1
    group[item_degree > p90_degree] = 2
    return {
        "item_degree": item_degree,
        "user_degree": user_degree,
        "item_group": group,
        "item_pop_norm": normalize_vector(np.log1p(item_degree)),
        "user_act_norm": normalize_vector(np.log1p(user_degree)),
        "median_degree": median_degree,
        "p90_degree": p90_degree,
    }


def get_mask_array(mask_dict: Mapping[int, Iterable[int]], user_id: int) -> np.ndarray:
    return np.asarray(sorted(as_int_set(mask_dict.get(int(user_id)))), dtype=np.int64)


def apply_mask(scores: np.ndarray, mask_items: np.ndarray) -> np.ndarray:
    if mask_items.size:
        valid = mask_items[(mask_items >= 0) & (mask_items < scores.shape[-1])]
        if valid.size:
            scores[..., valid] = -np.inf
    return scores


def topk_indices_1d(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(int(k), int(scores.shape[0]))
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    candidate = np.argpartition(-scores, kth=k - 1)[:k]
    candidate = candidate[np.argsort(-scores[candidate])]
    return candidate.astype(np.int64)


def topk_indices(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(int(k), int(scores.shape[1]))
    if k <= 0:
        return np.empty((scores.shape[0], 0), dtype=np.int64)
    candidate = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    rows = np.arange(scores.shape[0])[:, None]
    order = np.argsort(-scores[rows, candidate], axis=1)
    return candidate[rows, order].astype(np.int64)


def rank_percent_rows(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores, axis=1)
    ranks = np.empty_like(order, dtype=np.int64)
    rows = np.arange(scores.shape[0])[:, None]
    ranks[rows, order] = np.arange(scores.shape[1], dtype=np.int64)[None, :]
    return (ranks.astype(np.float32) / float(max(scores.shape[1] - 1, 1))).astype(np.float32)


def _make_user_state(
    user_id: int,
    scores0: np.ndarray,
    scores3: np.ndarray,
    group_info: Mapping,
    candidate_k: int,
) -> Dict[str, np.ndarray]:
    z0 = normalize_vector(scores0)
    z3 = normalize_vector(scores3)
    rank0 = rank_percent_rows(z0[None, :])[0]
    rank3 = rank_percent_rows(z3[None, :])[0]
    top0_items = topk_indices_1d(z0, candidate_k)
    top3_items = topk_indices_1d(z3, candidate_k)
    top0_flag = np.zeros(len(z0), dtype=np.float32)
    top3_flag = np.zeros(len(z0), dtype=np.float32)
    top0_flag[top0_items] = 1.0
    top3_flag[top3_items] = 1.0
    union_items = np.flatnonzero(candidate_union_mask(top0_flag, top3_flag)).astype(np.int64)
    return {
        "z0": z0,
        "z3": z3,
        "rank0": rank0,
        "rank3": rank3,
        "top0_flag": top0_flag,
        "top3_flag": top3_flag,
        "union_items": union_items,
        "item_pop": np.asarray(group_info["item_pop_norm"], dtype=np.float32),
        "user_activity": float(group_info["user_act_norm"][int(user_id)]),
        "item_group": np.asarray(group_info["item_group"], dtype=np.int64),
    }


def _features_for_items(state: Mapping[str, np.ndarray], items: Sequence[int]) -> np.ndarray:
    items = np.asarray(items, dtype=np.int64)
    return build_feature_matrix_from_precomputed(
        z0=state["z0"][items],
        z3=state["z3"][items],
        rank0_pct=state["rank0"][items],
        rank3_pct=state["rank3"][items],
        top0_flag=state["top0_flag"][items],
        top3_flag=state["top3_flag"][items],
        item_pop=state["item_pop"][items],
        user_activity=float(state["user_activity"]),
        item_group=state["item_group"][items],
    )


def build_pairwise_route_dataset(
    user_ids: Sequence[int],
    target_dict: Mapping[int, Iterable[int]],
    mask_dict: Mapping[int, Iterable[int]],
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    user_a3: np.ndarray,
    item_a3: np.ndarray,
    group_info: Mapping,
    candidate_k: int,
    negatives_per_positive: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = random.Random(int(seed))
    x_pos_all: List[np.ndarray] = []
    x_neg_all: List[np.ndarray] = []

    for index, user_id in enumerate(user_ids):
        user_id = int(user_id)
        positives = sorted(as_int_set(target_dict.get(user_id)))
        if not positives:
            continue
        scores0 = item_a0 @ user_a0[user_id]
        scores3 = item_a3 @ user_a3[user_id]
        mask_items = get_mask_array(mask_dict, user_id)
        apply_mask(scores0, mask_items)
        apply_mask(scores3, mask_items)
        state = _make_user_state(user_id, scores0, scores3, group_info, candidate_k)
        positive_set = set(positives)
        negatives = [int(i) for i in state["union_items"] if int(i) not in positive_set]
        if not negatives:
            continue
        all_items = sorted(positive_set | set(negatives))
        features = _features_for_items(state, all_items)
        item_to_row = {item: idx for idx, item in enumerate(all_items)}

        for pos_item in positives:
            if pos_item < 0 or pos_item >= item_a0.shape[0]:
                continue
            if negatives_per_positive > 0 and len(negatives) > negatives_per_positive:
                sampled = rng.sample(negatives, negatives_per_positive)
            else:
                sampled = negatives
            pos_feat = features[item_to_row[pos_item]]
            for neg_item in sampled:
                x_pos_all.append(pos_feat)
                x_neg_all.append(features[item_to_row[neg_item]])

        if (index + 1) % 1000 == 0:
            print(f"Built RACR pairs for {index + 1} users", flush=True)

    if not x_pos_all:
        raise RuntimeError("No RACR pairwise samples were built")
    return np.asarray(x_pos_all, dtype=np.float32), np.asarray(x_neg_all, dtype=np.float32)


def _candidate_mask_from_features(features: torch.Tensor) -> torch.Tensor:
    return torch.maximum(
        features[:, FEATURE_INDEX["top0_flag"]],
        features[:, FEATURE_INDEX["top3_flag"]],
    )


def compute_racr_losses(
    router: nn.Module,
    x_pos: torch.Tensor,
    x_neg: torch.Tensor,
    *,
    gamma: float,
    tau: float,
    benefit_weight: float,
    protect_weight: float,
    sparse_weight: float,
    route_budget: float,
    negative_benefit_weight: float = 0.25,
    rank_margin: float = 0.0,
) -> Dict[str, torch.Tensor]:
    route_pos = router(x_pos)
    route_neg = router(x_neg)
    cand_pos = _candidate_mask_from_features(x_pos)
    cand_neg = _candidate_mask_from_features(x_neg)
    residual_pos = torch.clamp(x_pos[:, FEATURE_INDEX["positive_residual"]], max=float(tau))
    residual_neg = torch.clamp(x_neg[:, FEATURE_INDEX["positive_residual"]], max=float(tau))
    z0_pos = x_pos[:, FEATURE_INDEX["z0"]]
    z0_neg = x_neg[:, FEATURE_INDEX["z0"]]
    score_pos = apply_racr_scores(z0_pos, residual_pos, route_pos, cand_pos, gamma)
    score_neg = apply_racr_scores(z0_neg, residual_neg, route_neg, cand_neg, gamma)

    rank = F.softplus(-(score_pos - score_neg)).mean()

    r0_pos = x_pos[:, FEATURE_INDEX["rank0_percentile"]]
    r3_pos = x_pos[:, FEATURE_INDEX["rank3_percentile"]]
    benefit_target_pos = (
        (r3_pos + float(rank_margin) < r0_pos)
        & (residual_pos > 0)
        & (cand_pos > 0)
    ).to(dtype=route_pos.dtype)
    benefit_pos = F.binary_cross_entropy(route_pos, benefit_target_pos)
    benefit_neg = F.binary_cross_entropy(route_neg, torch.zeros_like(route_neg))
    benefit = benefit_pos + float(negative_benefit_weight) * benefit_neg

    backbone_margin = z0_pos - z0_neg
    racr_margin = score_pos - score_neg
    protect = protection_loss(backbone_margin, racr_margin)
    effective_route = torch.cat([route_pos * cand_pos, route_neg * cand_neg], dim=0)
    sparse = sparse_route_loss(effective_route, route_budget)
    total = rank + float(benefit_weight) * benefit + float(protect_weight) * protect + float(sparse_weight) * sparse
    return {
        "total": total,
        "rank": rank,
        "benefit": benefit,
        "protect": protect,
        "sparse": sparse,
        "route_mean": effective_route.mean(),
    }


def train_router(
    x_pos_train: np.ndarray,
    x_neg_train: np.ndarray,
    x_pos_dev: np.ndarray,
    x_neg_dev: np.ndarray,
    *,
    seed: int,
    hidden_dim: int,
    dropout: float,
    initial_route_prob: float,
    lr: float,
    weight_decay: float,
    epochs: int,
    batch_size: int,
    patience: int,
    benefit_weight: float,
    protect_weight: float,
    sparse_weight: float,
    route_budget: float,
    negative_benefit_weight: float,
    rank_margin: float,
    train_gamma: float,
    train_tau: float,
    device: torch.device,
) -> Tuple[RiskAwareRouter, Dict]:
    set_seed(seed)
    model = RiskAwareRouter(
        len(RACR_FEATURE_NAMES), hidden_dim, dropout, initial_route_prob
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    xp_train = torch.from_numpy(x_pos_train).to(device)
    xn_train = torch.from_numpy(x_neg_train).to(device)
    xp_dev = torch.from_numpy(x_pos_dev).to(device)
    xn_dev = torch.from_numpy(x_neg_dev).to(device)
    indices = np.arange(len(x_pos_train))
    best_state = None
    best_dev = float("inf")
    bad_epochs = 0
    history: List[Dict] = []

    for epoch in range(1, int(epochs) + 1):
        model.train()
        np.random.shuffle(indices)
        total_loss = 0.0
        total_seen = 0
        for start in range(0, len(indices), int(batch_size)):
            idx = indices[start : start + int(batch_size)]
            losses = compute_racr_losses(
                model,
                xp_train[idx],
                xn_train[idx],
                gamma=train_gamma,
                tau=train_tau,
                benefit_weight=benefit_weight,
                protect_weight=protect_weight,
                sparse_weight=sparse_weight,
                route_budget=route_budget,
                negative_benefit_weight=negative_benefit_weight,
                rank_margin=rank_margin,
            )
            optimizer.zero_grad()
            losses["total"].backward()
            optimizer.step()
            total_loss += float(losses["total"].detach().cpu()) * len(idx)
            total_seen += len(idx)

        model.eval()
        with torch.no_grad():
            dev_losses = compute_racr_losses(
                model,
                xp_dev,
                xn_dev,
                gamma=train_gamma,
                tau=train_tau,
                benefit_weight=benefit_weight,
                protect_weight=protect_weight,
                sparse_weight=sparse_weight,
                route_budget=route_budget,
                negative_benefit_weight=negative_benefit_weight,
                rank_margin=rank_margin,
            )
        dev_value = float(dev_losses["total"].detach().cpu())
        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(total_seen, 1),
            **{f"dev_{key}": float(value.detach().cpu()) for key, value in dev_losses.items()},
        }
        history.append(row)
        print(
            "Epoch {:03d} | train {:.6f} | dev {:.6f} | rank {:.6f} | benefit {:.6f} | protect {:.6f} | sparse {:.6f} | route {:.4f}".format(
                epoch,
                row["train_loss"],
                row["dev_total"],
                row["dev_rank"],
                row["dev_benefit"],
                row["dev_protect"],
                row["dev_sparse"],
                row["dev_route_mean"],
            ),
            flush=True,
        )
        if dev_value < best_dev - 1e-7:
            best_dev = dev_value
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= int(patience):
                print(f"Early stop at epoch {epoch}", flush=True)
                break

    if best_state is None:
        raise RuntimeError("Router training did not produce a best state")
    model.load_state_dict(best_state)
    model.eval()
    meta = {
        "input_dim": len(RACR_FEATURE_NAMES),
        "hidden_dim": int(hidden_dim),
        "dropout": float(dropout),
        "initial_route_prob": float(initial_route_prob),
        "best_dev_loss": float(best_dev),
        "epochs_ran": int(epoch),
        "history": history,
    }
    return model, meta


def ndcg_for_hits(hits: Sequence[int], num_targets: int, k: int) -> float:
    dcg = sum(
        (1.0 / math.log2(rank + 2.0)) for rank, hit in enumerate(hits[:k]) if hit
    )
    ideal_len = min(int(num_targets), int(k))
    idcg = sum(1.0 / math.log2(rank + 2.0) for rank in range(ideal_len))
    return 0.0 if idcg <= 0 else float(dcg / idcg)


def make_empty_acc(ks: Sequence[int]) -> Dict[str, float]:
    acc: Dict[str, float] = {"users": 0}
    for k in ks:
        acc[f"recall@{k}"] = 0.0
        acc[f"ndcg@{k}"] = 0.0
    return acc


def update_metric_accumulator(
    acc: MutableMapping[str, float], rec_items: Sequence[int], target_items, ks: Sequence[int]
) -> None:
    target_set = as_int_set(target_items)
    if not target_set:
        return
    acc["users"] += 1
    for k in ks:
        hits = [1 if int(item) in target_set else 0 for item in rec_items[:k]]
        acc[f"recall@{k}"] += sum(hits) / float(len(target_set))
        acc[f"ndcg@{k}"] += ndcg_for_hits(hits, len(target_set), k)


def finalize_metric_accumulator(acc: Mapping[str, float], ks: Sequence[int]) -> Dict[str, float]:
    users = max(int(acc["users"]), 1)
    result: Dict[str, float] = {"users": int(acc["users"])}
    for k in ks:
        result[f"recall@{k}"] = float(acc[f"recall@{k}"] / users)
        result[f"ndcg@{k}"] = float(acc[f"ndcg@{k}"] / users)
    return result


def _score_batch(
    batch_user_ids: Sequence[int],
    mask_dict: Mapping[int, Iterable[int]],
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    user_a3: np.ndarray,
    item_a3: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    users = np.asarray(batch_user_ids, dtype=np.int64)
    scores0 = user_a0[users] @ item_a0.T
    scores3 = user_a3[users] @ item_a3.T
    for row, user_id in enumerate(batch_user_ids):
        mask_items = get_mask_array(mask_dict, int(user_id))
        apply_mask(scores0[row], mask_items)
        apply_mask(scores3[row], mask_items)
    return scores0.astype(np.float32), scores3.astype(np.float32)


def _route_for_state(
    router: RiskAwareRouter,
    state: Mapping[str, np.ndarray],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    items = np.asarray(state["union_items"], dtype=np.int64)
    if items.size == 0:
        return items, np.empty(0, dtype=np.float32)
    features = _features_for_items(state, items)
    with torch.no_grad():
        route = router(torch.from_numpy(features).to(device)).detach().cpu().numpy().astype(np.float32)
    return items, route


def _racr_recommendation(
    state: Mapping[str, np.ndarray],
    union_items: np.ndarray,
    route: np.ndarray,
    *,
    gamma: float,
    tau: float,
    max_k: int,
) -> Tuple[np.ndarray, float, float]:
    base_top = topk_indices_1d(state["z0"], max_k)
    pool = np.unique(np.concatenate([base_top, union_items])).astype(np.int64)
    pool_scores = state["z0"][pool].copy()
    if union_items.size:
        index_map = {int(item): idx for idx, item in enumerate(pool.tolist())}
        pool_positions = np.asarray([index_map[int(item)] for item in union_items], dtype=np.int64)
        residual = positive_residual(state["z0"][union_items], state["z3"][union_items], tau)
        pool_scores[pool_positions] = state["z0"][union_items] + float(gamma) * route * residual
        intervention = float(np.mean(float(gamma) * route * (residual > 0).astype(np.float32)))
        route_mean = float(np.mean(route))
    else:
        intervention = 0.0
        route_mean = 0.0
    order = np.argsort(-pool_scores)[:max_k]
    return pool[order], route_mean, intervention


def evaluate_racr_methods(
    *,
    user_ids: Sequence[int],
    target_dict: Mapping[int, Iterable[int]],
    mask_dict: Mapping[int, Iterable[int]],
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    user_a3: np.ndarray,
    item_a3: np.ndarray,
    router: RiskAwareRouter,
    group_info: Mapping,
    candidate_k: int,
    gamma: float,
    tau: float,
    ks: Sequence[int],
    eval_batch_size: int,
    device: torch.device,
) -> Dict[str, Dict[str, float] | float]:
    max_k = max(ks)
    acc = {name: make_empty_acc(ks) for name in ["A0", "A3", "StaticFusion", "RACR"]}
    route_values: List[float] = []
    intervention_values: List[float] = []
    routeable_total = 0
    scored_total = 0
    router.eval()

    for start in range(0, len(user_ids), int(eval_batch_size)):
        batch_users = [int(x) for x in user_ids[start : start + int(eval_batch_size)]]
        scores0, scores3 = _score_batch(batch_users, mask_dict, user_a0, item_a0, user_a3, item_a3)
        z0_batch = normalize_rows(scores0)
        z3_batch = normalize_rows(scores3)
        for row, user_id in enumerate(batch_users):
            state = _make_user_state(user_id, scores0[row], scores3[row], group_info, candidate_k)
            # Reuse batch normalization exactly; _make_user_state is equivalent but assign explicitly.
            state["z0"] = z0_batch[row]
            state["z3"] = z3_batch[row]
            union_items, route = _route_for_state(router, state, device)
            racr_rec, route_mean, intervention = _racr_recommendation(
                state, union_items, route, gamma=gamma, tau=tau, max_k=max_k
            )
            recs = {
                "A0": topk_indices_1d(state["z0"], max_k),
                "A3": topk_indices_1d(state["z3"], max_k),
                "StaticFusion": topk_indices_1d(0.5 * state["z0"] + 0.5 * state["z3"], max_k),
                "RACR": racr_rec,
            }
            targets = target_dict.get(user_id)
            for name, rec in recs.items():
                update_metric_accumulator(acc[name], rec.tolist(), targets, ks)
            if route.size:
                route_values.extend(route.tolist())
                intervention_values.append(intervention)
            routeable_total += int(union_items.size)
            scored_total += int(item_a0.shape[0])
        print(f"Evaluated users {min(start + eval_batch_size, len(user_ids))}/{len(user_ids)}", flush=True)

    result: Dict[str, Dict[str, float] | float] = {
        name: finalize_metric_accumulator(acc[name], ks) for name in acc
    }
    route_array = np.asarray(route_values, dtype=np.float64)
    result["racr_route_mean_routeable"] = float(route_array.mean()) if route_array.size else 0.0
    result["racr_route_std_routeable"] = float(route_array.std()) if route_array.size else 0.0
    result["racr_intervention_mean_per_user"] = float(np.mean(intervention_values)) if intervention_values else 0.0
    result["racr_routeable_fraction"] = float(routeable_total / max(scored_total, 1))
    return result


def select_gamma_tau_on_dev(
    *,
    user_ids: Sequence[int],
    target_dict: Mapping[int, Iterable[int]],
    mask_dict: Mapping[int, Iterable[int]],
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    user_a3: np.ndarray,
    item_a3: np.ndarray,
    router: RiskAwareRouter,
    group_info: Mapping,
    candidate_k: int,
    gamma_candidates: Sequence[float],
    tau_candidates: Sequence[float],
    ks: Sequence[int],
    eval_batch_size: int,
    device: torch.device,
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    combos = [(float(g), float(t)) for g in gamma_candidates for t in tau_candidates]
    accs = {(g, t): make_empty_acc(ks) for g, t in combos}
    intervention_sums = {(g, t): 0.0 for g, t in combos}
    route_sums = {(g, t): 0.0 for g, t in combos}
    user_counts = {(g, t): 0 for g, t in combos}
    max_k = max(ks)
    router.eval()

    for start in range(0, len(user_ids), int(eval_batch_size)):
        batch_users = [int(x) for x in user_ids[start : start + int(eval_batch_size)]]
        scores0, scores3 = _score_batch(batch_users, mask_dict, user_a0, item_a0, user_a3, item_a3)
        z0_batch = normalize_rows(scores0)
        z3_batch = normalize_rows(scores3)
        for row, user_id in enumerate(batch_users):
            state = _make_user_state(user_id, scores0[row], scores3[row], group_info, candidate_k)
            state["z0"] = z0_batch[row]
            state["z3"] = z3_batch[row]
            union_items, route = _route_for_state(router, state, device)
            for gamma, tau in combos:
                rec, route_mean, intervention = _racr_recommendation(
                    state, union_items, route, gamma=gamma, tau=tau, max_k=max_k
                )
                update_metric_accumulator(accs[(gamma, tau)], rec.tolist(), target_dict.get(user_id), ks)
                intervention_sums[(gamma, tau)] += intervention
                route_sums[(gamma, tau)] += route_mean
                user_counts[(gamma, tau)] += 1
        print(f"Grid-evaluated users {min(start + eval_batch_size, len(user_ids))}/{len(user_ids)}", flush=True)

    rows: List[Dict[str, float]] = []
    for gamma, tau in combos:
        metrics = finalize_metric_accumulator(accs[(gamma, tau)], ks)
        count = max(user_counts[(gamma, tau)], 1)
        row = {
            "gamma": gamma,
            "tau": tau,
            **{key: float(metrics[key]) for key in METRIC_KEYS},
            "balanced_score": balanced_metric_score(metrics),
            "route_mean": float(intervention_sums[(gamma, tau)] / count),
            "raw_route_mean": float(route_sums[(gamma, tau)] / count),
        }
        rows.append(row)
    return choose_best_grid_row(rows), rows


def relative_change(result: Mapping[str, float], baseline: Mapping[str, float]) -> Dict:
    changes = {
        key: (float(result[key]) - float(baseline[key])) / max(float(baseline[key]), 1e-12) * 100.0
        for key in METRIC_KEYS
    }
    values = list(changes.values())
    return {
        "changes_percent": changes,
        "average_percent": float(np.mean(values)),
        "worst_percent": float(np.min(values)),
        "positive_count": int(sum(value > 0 for value in values)),
    }


def _parse_float_list(text: str) -> List[float]:
    values = [float(part.strip()) for part in text.split(",") if part.strip()]
    if not values:
        raise ValueError("Candidate list cannot be empty")
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("sports", "clothing", "baby"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--a0_path", required=True)
    parser.add_argument("--a3_path", required=True)
    parser.add_argument("--output_dir", default="formal_racr_v1_results")
    parser.add_argument("--candidate_k", type=int, default=100)
    parser.add_argument("--negatives_per_positive", type=int, default=20)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--initial_route_prob", type=float, default=0.10)
    parser.add_argument("--route_budget", type=float, default=0.15)
    parser.add_argument("--benefit_weight", type=float, default=1.0)
    parser.add_argument("--protect_weight", type=float, default=2.0)
    parser.add_argument("--sparse_weight", type=float, default=1.0)
    parser.add_argument("--negative_benefit_weight", type=float, default=0.25)
    parser.add_argument("--rank_margin", type=float, default=0.0)
    parser.add_argument("--train_gamma", type=float, default=1.0)
    parser.add_argument("--train_tau", type=float, default=1.0)
    parser.add_argument("--gamma_candidates", default="0.25,0.5,0.75,1.0")
    parser.add_argument("--tau_candidates", default="0.25,0.5,0.75,1.0")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--train_batch_size", type=int, default=4096)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    print("=" * 120)
    print("RACR-V1: RISK-AWARE ASYMMETRIC COMPLEMENTARY ROUTING")
    print("=" * 120)
    print("dataset =", args.dataset)
    print("seed =", args.seed)
    print("device =", device)

    user_a0, item_a0 = load_embeddings(args.a0_path)
    user_a3, item_a3 = load_embeddings(args.a3_path)
    if user_a0.shape != user_a3.shape or item_a0.shape != item_a3.shape:
        raise RuntimeError("A0/A3 embedding shapes differ")

    from MITRec.load_data import load_data

    (
        train_edges,
        _valid_edges,
        _test_edges,
        _train_user_items_dict,
        _train_mask_user_items_dict,
        valid_user_items_dict,
        valid_mask_user_items_dict,
        test_user_items_dict,
        test_mask_user_items_dict,
        num_users,
        num_items,
        _v_feat,
        _t_feat,
    ) = load_data(args.dataset)
    if num_users != user_a0.shape[0] or num_items != item_a0.shape[0]:
        raise RuntimeError("Embedding shape does not match dataset user/item counts")

    group_info = build_group_info(train_edges, num_users, num_items)
    valid_users = sorted(int(u) for u, items in valid_user_items_dict.items() if as_int_set(items))
    test_users = sorted(int(u) for u, items in test_user_items_dict.items() if as_int_set(items))
    route_train_users, route_dev_users = split_route_users(valid_users, args.seed)
    if set(route_train_users) & set(route_dev_users):
        raise AssertionError("route-train and route-dev overlap")
    print("valid users =", len(valid_users))
    print("route train users =", len(route_train_users))
    print("route dev users =", len(route_dev_users))
    print("test users =", len(test_users))

    print("Building route-train pairs...", flush=True)
    x_pos_train, x_neg_train = build_pairwise_route_dataset(
        route_train_users,
        valid_user_items_dict,
        valid_mask_user_items_dict,
        user_a0,
        item_a0,
        user_a3,
        item_a3,
        group_info,
        args.candidate_k,
        args.negatives_per_positive,
        args.seed,
    )
    print("Building route-dev pairs...", flush=True)
    x_pos_dev, x_neg_dev = build_pairwise_route_dataset(
        route_dev_users,
        valid_user_items_dict,
        valid_mask_user_items_dict,
        user_a0,
        item_a0,
        user_a3,
        item_a3,
        group_info,
        args.candidate_k,
        args.negatives_per_positive,
        args.seed + 100003,
    )
    print("route-train pairs =", x_pos_train.shape)
    print("route-dev pairs =", x_pos_dev.shape)

    router, gate_meta = train_router(
        x_pos_train,
        x_neg_train,
        x_pos_dev,
        x_neg_dev,
        seed=args.seed,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        initial_route_prob=args.initial_route_prob,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        batch_size=args.train_batch_size,
        patience=args.patience,
        benefit_weight=args.benefit_weight,
        protect_weight=args.protect_weight,
        sparse_weight=args.sparse_weight,
        route_budget=args.route_budget,
        negative_benefit_weight=args.negative_benefit_weight,
        rank_margin=args.rank_margin,
        train_gamma=args.train_gamma,
        train_tau=args.train_tau,
        device=device,
    )

    best_grid, selection_table = select_gamma_tau_on_dev(
        user_ids=route_dev_users,
        target_dict=valid_user_items_dict,
        mask_dict=valid_mask_user_items_dict,
        user_a0=user_a0,
        item_a0=item_a0,
        user_a3=user_a3,
        item_a3=item_a3,
        router=router,
        group_info=group_info,
        candidate_k=args.candidate_k,
        gamma_candidates=_parse_float_list(args.gamma_candidates),
        tau_candidates=_parse_float_list(args.tau_candidates),
        ks=[10, 20],
        eval_batch_size=args.eval_batch_size,
        device=device,
    )
    selected_gamma = float(best_grid["gamma"])
    selected_tau = float(best_grid["tau"])
    print("SELECTION_TABLE =", json.dumps(selection_table, ensure_ascii=False))
    print("SELECTED_GAMMA =", selected_gamma)
    print("SELECTED_TAU =", selected_tau)

    print("Evaluating TEST exactly once...", flush=True)
    test_results = evaluate_racr_methods(
        user_ids=test_users,
        target_dict=test_user_items_dict,
        mask_dict=test_mask_user_items_dict,
        user_a0=user_a0,
        item_a0=item_a0,
        user_a3=user_a3,
        item_a3=item_a3,
        router=router,
        group_info=group_info,
        candidate_k=args.candidate_k,
        gamma=selected_gamma,
        tau=selected_tau,
        ks=[10, 20],
        eval_batch_size=args.eval_batch_size,
        device=device,
    )
    comparisons = {
        "A3_vs_A0": relative_change(test_results["A3"], test_results["A0"]),
        "StaticFusion_vs_A0": relative_change(test_results["StaticFusion"], test_results["A0"]),
        "RACR_vs_A0": relative_change(test_results["RACR"], test_results["A0"]),
        "RACR_vs_StaticFusion": relative_change(test_results["RACR"], test_results["StaticFusion"]),
    }

    out_dir = Path(args.output_dir) / args.dataset / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "racr_v1_model.pt"
    torch.save(
        {
            "model_state_dict": router.state_dict(),
            "gate_meta": gate_meta,
            "selected_gamma": selected_gamma,
            "selected_tau": selected_tau,
            "args": vars(args),
        },
        model_path,
    )
    result = build_result_payload(
        dataset=args.dataset,
        seed=args.seed,
        train_users=len(route_train_users),
        dev_users=len(route_dev_users),
        selected_gamma=selected_gamma,
        selected_tau=selected_tau,
        degree_thresholds={"median": group_info["median_degree"], "p90": group_info["p90_degree"]},
        loss_weights={
            "benefit": args.benefit_weight,
            "protect": args.protect_weight,
            "sparse": args.sparse_weight,
            "negative_benefit": args.negative_benefit_weight,
        },
        route_budget=args.route_budget,
        test_results=test_results,
        comparisons=comparisons,
        selection_table=selection_table,
        model_path=str(model_path),
        gate_meta=gate_meta,
    )
    result["candidate_policy"] = f"Top{args.candidate_k}(A0) union Top{args.candidate_k}(A3)"
    result["residual_policy"] = "A0 backbone plus bounded non-negative A3 residual"
    result["args"] = vars(args)
    result_path = out_dir / "racr_v1_results.json"
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nTEST RESULTS")
    for name in ["A0", "A3", "StaticFusion", "RACR"]:
        print(name, "=", test_results[name])
    print("COMPARISONS =", json.dumps(comparisons, ensure_ascii=False, indent=2))
    print("SELECTED_GAMMA =", selected_gamma)
    print("SELECTED_TAU =", selected_tau)
    print("RACR_ROUTE_MEAN =", test_results["racr_route_mean_routeable"])
    print("RACR_INTERVENTION_MEAN =", test_results["racr_intervention_mean_per_user"])
    print("RESULT_SAVED =", result_path)
    print("MODEL_SAVED =", model_path)


if __name__ == "__main__":
    main()
