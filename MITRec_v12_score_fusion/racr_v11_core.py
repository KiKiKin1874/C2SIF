#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Core utilities for RACR-V1.1 counterfactual utility routing."""

from __future__ import annotations

import math
import random
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

METRIC_KEYS = ["recall@10", "recall@20", "ndcg@10", "ndcg@20"]
FEATURE_NAMES = [
    "z0",
    "z3",
    "z3_minus_z0",
    "abs_z3_minus_z0",
    "rank0_percentile",
    "rank3_percentile",
    "rank0_minus_rank3",
    "a0_top100_flag",
    "a3_only_top100_flag",
    "gap_to_boundary",
    "a0_boundary_margin",
    "item_popularity_norm",
    "user_activity_norm",
    "tail_flag",
    "mid_flag",
    "head_flag",
    "promote_k10_flag",
    "promote_k20_flag",
]


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def as_int_set(values) -> set[int]:
    if values is None:
        return set()
    if isinstance(values, set):
        return {int(x) for x in values}
    if isinstance(values, np.ndarray):
        return {int(x) for x in values.tolist()}
    return {int(x) for x in values}


def load_embeddings(path):
    with np.load(path) as data:
        return (
            data["user_h"].astype(np.float32, copy=False),
            data["item_h"].astype(np.float32, copy=False),
        )


def normalize_vector(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).copy()
    finite = np.isfinite(x)
    if not np.all(finite):
        if np.any(finite):
            x[~finite] = float(np.min(x[finite])) - 1.0
        else:
            x.fill(0.0)
    std = float(np.std(x))
    if std < 1e-8:
        std = 1.0
    return ((x - float(np.mean(x))) / std).astype(np.float32)


def apply_mask(scores: np.ndarray, mask_items: np.ndarray) -> np.ndarray:
    if mask_items.size:
        valid = mask_items[(mask_items >= 0) & (mask_items < scores.shape[-1])]
        if valid.size:
            scores[..., valid] = -np.inf
    return scores


def get_mask_array(mask_dict: Mapping[int, Iterable[int]], user_id: int) -> np.ndarray:
    return np.asarray(sorted(as_int_set(mask_dict.get(int(user_id)))), dtype=np.int64)


def topk_indices_1d(scores: np.ndarray, k: int) -> np.ndarray:
    scores = np.asarray(scores)
    k = min(max(int(k), 0), len(scores))
    if k == 0:
        return np.empty(0, dtype=np.int64)
    candidate = np.argpartition(-scores, kth=k - 1)[:k]
    order = np.argsort(-scores[candidate], kind="stable")
    return candidate[order].astype(np.int64)


def rank_percentiles(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-np.asarray(scores), kind="stable")
    ranks = np.empty_like(order, dtype=np.int64)
    ranks[order] = np.arange(len(order), dtype=np.int64)
    return (ranks.astype(np.float32) / float(max(len(order) - 1, 1))).astype(np.float32)


def candidate_items_a3_minus_a0(
    scores0: np.ndarray,
    scores3: np.ndarray,
    candidate_k: int = 100,
    protected_topk: int = 20,
) -> np.ndarray:
    """Return A3 Top-K candidates not already protected by A0 Top-K.

    The order follows the A3 ranking, which is later used as a deterministic
    tie-breaker when predicted net utilities are identical.
    """
    top0_protected = set(topk_indices_1d(scores0, protected_topk).tolist())
    top3 = topk_indices_1d(scores3, candidate_k)
    return np.asarray([int(i) for i in top3 if int(i) not in top0_protected], dtype=np.int64)


def promote_candidates_at_boundary(
    base_ranking: Sequence[int],
    selected_items: Sequence[int],
    promote_k: int,
    max_k: int = 20,
) -> np.ndarray:
    """Insert selected candidates immediately before the K-th base item.

    Candidates already present in the base ranking are ignored. If the number
    of selected items exceeds available Top-K slots, truncation naturally keeps
    the highest-net-utility items because callers pass them in descending order.
    """
    base = [int(x) for x in list(base_ranking)[:max_k]]
    seen = set(base)
    selected = []
    for item in selected_items:
        item = int(item)
        if item not in seen and item not in selected:
            selected.append(item)
    if not selected:
        return np.asarray(base, dtype=np.int64)
    insert_at = min(max(int(promote_k) - len(selected), 0), len(base))
    merged = base[:insert_at] + selected + base[insert_at:]
    return np.asarray(merged[:max_k], dtype=np.int64)


def compute_ranking_metrics(
    ranking: Sequence[int], target_items: Iterable[int], ks: Sequence[int] = (10, 20)
) -> dict[str, float]:
    target = as_int_set(target_items)
    result: dict[str, float] = {}
    if not target:
        for k in ks:
            result[f"recall@{k}"] = 0.0
            result[f"ndcg@{k}"] = 0.0
        return result
    ranking = [int(x) for x in ranking]
    for k in ks:
        top = ranking[: int(k)]
        hits = [1 if item in target else 0 for item in top]
        result[f"recall@{k}"] = float(sum(hits)) / float(len(target))
        dcg = sum(hit / math.log2(rank + 2.0) for rank, hit in enumerate(hits))
        ideal = min(len(target), int(k))
        idcg = sum(1.0 / math.log2(rank + 2.0) for rank in range(ideal))
        result[f"ndcg@{k}"] = 0.0 if idcg == 0 else float(dcg / idcg)
    return result


def compute_counterfactual_utility(
    base_ranking: Sequence[int],
    candidate: int,
    target_items: Iterable[int],
    promote_k: int,
    ks: Sequence[int] = (10, 20),
) -> float:
    """Arithmetic mean of metric changes after one boundary promotion."""
    before = compute_ranking_metrics(base_ranking, target_items, ks)
    after_ranking = promote_candidates_at_boundary(base_ranking, [candidate], promote_k, max_k=max(ks))
    after = compute_ranking_metrics(after_ranking, target_items, ks)
    keys = [f"recall@{k}" for k in ks] + [f"ndcg@{k}" for k in ks]
    return float(np.mean([after[key] - before[key] for key in keys]))


def classify_utility(utility: float, epsilon: float = 1e-12) -> tuple[float, float]:
    if float(utility) > float(epsilon):
        return 1.0, 0.0
    if float(utility) < -float(epsilon):
        return 0.0, 1.0
    return 0.0, 0.0


def build_candidate_features(
    *,
    items: np.ndarray,
    promote_k: int,
    z0: np.ndarray,
    z3: np.ndarray,
    rank0_pct: np.ndarray,
    rank3_pct: np.ndarray,
    top0_100: set[int],
    item_pop_norm: np.ndarray,
    user_activity_norm: float,
    item_group: np.ndarray,
) -> np.ndarray:
    items = np.asarray(items, dtype=np.int64)
    if items.size == 0:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
    if promote_k <= 0 or promote_k > len(z0):
        raise ValueError("promote_k must be within the item ranking")
    order0 = topk_indices_1d(z0, min(promote_k + 1, len(z0)))
    boundary = float(z0[order0[promote_k - 1]])
    if promote_k < len(z0):
        next_score = float(z0[order0[promote_k]])
        boundary_margin = max(boundary - next_score, 0.0)
    else:
        boundary_margin = 0.0
    z0_i = z0[items].astype(np.float32)
    z3_i = z3[items].astype(np.float32)
    diff = z3_i - z0_i
    a0_top100 = np.asarray([1.0 if int(i) in top0_100 else 0.0 for i in items], dtype=np.float32)
    groups = item_group[items]
    return np.stack(
        [
            z0_i,
            z3_i,
            diff,
            np.abs(diff),
            rank0_pct[items],
            rank3_pct[items],
            rank0_pct[items] - rank3_pct[items],
            a0_top100,
            1.0 - a0_top100,
            np.maximum(boundary - z0_i, 0.0),
            np.full(len(items), boundary_margin, dtype=np.float32),
            item_pop_norm[items],
            np.full(len(items), float(user_activity_norm), dtype=np.float32),
            (groups == 0).astype(np.float32),
            (groups == 1).astype(np.float32),
            (groups == 2).astype(np.float32),
            np.full(len(items), 1.0 if promote_k == 10 else 0.0, dtype=np.float32),
            np.full(len(items), 1.0 if promote_k == 20 else 0.0, dtype=np.float32),
        ],
        axis=1,
    ).astype(np.float32)


class TwoHeadUtilityRouter(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, dropout: float = 0.10):
        super().__init__()
        second_dim = max(1, int(hidden_dim) // 2)
        self.shared = nn.Sequential(
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), second_dim),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
        )
        self.benefit_head = nn.Linear(second_dim, 1)
        self.harm_head = nn.Linear(second_dim, 1)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.shared(features)
        return self.benefit_head(hidden).squeeze(-1), self.harm_head(hidden).squeeze(-1)


def compute_feature_standardization(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float32)
    mean = x.mean(axis=0).astype(np.float32)
    std = x.std(axis=0).astype(np.float32)
    std[std < 1e-8] = 1.0
    return mean, std


def apply_feature_standardization(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((np.asarray(x, dtype=np.float32) - mean) / std).astype(np.float32)


def select_candidates_by_net_utility(
    items: np.ndarray,
    p_benefit: np.ndarray,
    p_harm: np.ndarray,
    *,
    harm_lambda: float,
    threshold: float,
    budget: int,
) -> tuple[np.ndarray, np.ndarray]:
    items = np.asarray(items, dtype=np.int64)
    q = np.asarray(p_benefit, dtype=np.float64) - float(harm_lambda) * np.asarray(p_harm, dtype=np.float64)
    valid = np.flatnonzero(q >= float(threshold))
    if valid.size == 0 or int(budget) <= 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    # Stable sorting preserves A3 rank for exact q ties.
    order = valid[np.argsort(-q[valid], kind="stable")]
    order = order[: int(budget)]
    return items[order], q[order]


def split_route_users(
    valid_user_ids: Sequence[int], seed: int, train_fraction: float = 0.8
) -> tuple[list[int], list[int]]:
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


def choose_best_grid_row(rows: Sequence[Mapping]) -> dict:
    if not rows:
        raise ValueError("Grid rows cannot be empty")
    return min(
        (dict(row) for row in rows),
        key=lambda row: (
            -float(row["balanced_score"]),
            float(row.get("avg_promotions", 0.0)),
            int(row["budget"]),
            -float(row["threshold"]),
            float(row["harm_lambda"]),
            int(row["promote_k"]),
        ),
    )


def build_group_info(train_edges: np.ndarray, num_users: int, num_items: int) -> dict:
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
