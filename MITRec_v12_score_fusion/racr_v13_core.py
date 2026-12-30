#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Core model, losses, and diagnostics for RACR-V1.3.

RACR-V1.3 separates two tasks that collapsed in the V1.2 unified action
softmax:
1. a user-level gate decides whether any intervention should occur;
2. a conditional rank head orders A3 complementary candidates.
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from racr_v12_core import (
    NO_OP_ACTION,
    V12_FEATURE_NAMES,
    ListRecord,
    masked_mean_max,
    pad_list_records,
)

TARGET_INTERVENTION_RATES = (0.00, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30)


class HierarchicalRACRRouter(nn.Module):
    """Shared candidate encoder with separate gate and rank heads."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        embedding_dim: int = 32,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.embedding_dim = int(embedding_dim)
        self.dropout = float(dropout)

        self.candidate_encoder = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.embedding_dim),
            nn.GELU(),
        )
        context_dim = 2 * self.embedding_dim
        self.rank_head = nn.Sequential(
            nn.Linear(self.embedding_dim + context_dim, self.embedding_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.embedding_dim, 1),
        )
        self.gate_head = nn.Sequential(
            nn.Linear(context_dim, self.embedding_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.embedding_dim, 1),
        )

    def forward(
        self,
        candidate_features: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if candidate_features.ndim != 3:
            raise ValueError("candidate_features must be [batch, candidates, features]")
        if candidate_mask.shape != candidate_features.shape[:2]:
            raise ValueError("candidate_mask shape does not match candidate_features")

        encoded = self.candidate_encoder(candidate_features)
        mean, maximum = masked_mean_max(encoded, candidate_mask)
        context = torch.cat([mean, maximum], dim=-1)
        expanded = context.unsqueeze(1).expand(-1, encoded.shape[1], -1)
        rank_logits = self.rank_head(torch.cat([encoded, expanded], dim=-1)).squeeze(-1)
        rank_logits = rank_logits.masked_fill(~candidate_mask, float("-inf"))
        gate_logits = self.gate_head(context).squeeze(-1)
        return {
            "gate_logits": gate_logits,
            "rank_logits": rank_logits,
            "candidate_embeddings": encoded,
            "context": context,
        }


def set_gate_trainable(model: HierarchicalRACRRouter, trainable: bool) -> None:
    """Freeze/unfreeze only the user-level gate head."""
    for parameter in model.gate_head.parameters():
        parameter.requires_grad = bool(trainable)


def compute_gate_pos_weight(target_actions: np.ndarray) -> float:
    """Return the full NO_OP/intervention ratio required by V1.3."""
    targets = np.asarray(target_actions, dtype=np.int64)
    intervention = int(np.sum(targets != NO_OP_ACTION))
    noop = int(np.sum(targets == NO_OP_ACTION))
    if intervention == 0 or noop == 0:
        return 1.0
    return float(noop / intervention)


def masked_utility_soft_targets(
    candidate_utilities: torch.Tensor,
    candidate_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Normalize strictly positive utilities within each user's candidate list."""
    if candidate_utilities.shape != candidate_mask.shape:
        raise ValueError("candidate utility and mask shapes differ")
    positive = torch.clamp(candidate_utilities, min=0.0)
    positive = positive * candidate_mask.to(positive.dtype)
    mass = positive.sum(dim=1, keepdim=True)
    positive_users = mass.squeeze(1) > 0
    targets = torch.where(
        mass > 0,
        positive / mass.clamp_min(torch.finfo(positive.dtype).eps),
        torch.zeros_like(positive),
    )
    return targets, positive_users


def rank_listwise_loss(
    rank_logits: torch.Tensor,
    candidate_utilities: torch.Tensor,
    candidate_mask: torch.Tensor,
) -> torch.Tensor:
    """Soft-utility listwise loss, computed only on intervention users."""
    targets, positive_users = masked_utility_soft_targets(
        candidate_utilities, candidate_mask
    )
    if not bool(positive_users.any()):
        # Preserve a differentiable zero for callers that backpropagate.
        finite_logits = torch.where(
            candidate_mask, rank_logits, torch.zeros_like(rank_logits)
        )
        return finite_logits.sum() * 0.0
    masked_logits = rank_logits.masked_fill(~candidate_mask, float("-inf"))
    selected_mask = candidate_mask[positive_users]
    log_probs = F.log_softmax(masked_logits[positive_users], dim=1)
    log_probs = torch.where(selected_mask, log_probs, torch.zeros_like(log_probs))
    per_user = -(targets[positive_users] * log_probs).sum(dim=1)
    return per_user.mean()


def hard_negative_margin_loss(
    rank_logits: torch.Tensor,
    candidate_utilities: torch.Tensor,
    candidate_mask: torch.Tensor,
    margin: float = 0.20,
) -> torch.Tensor:
    """Separate the best positive-utility candidate from the hardest nonpositive."""
    losses = []
    for row in range(rank_logits.shape[0]):
        valid = candidate_mask[row]
        positive = valid & (candidate_utilities[row] > 0)
        negative = valid & (candidate_utilities[row] <= 0)
        if not bool(positive.any()) or not bool(negative.any()):
            continue
        positive_utilities = candidate_utilities[row].masked_fill(~positive, float("-inf"))
        best_positive_index = int(torch.argmax(positive_utilities).item())
        positive_score = rank_logits[row, best_positive_index]
        hardest_negative = rank_logits[row].masked_fill(~negative, float("-inf")).max()
        losses.append(F.softplus(float(margin) - positive_score + hardest_negative))
    if not losses:
        finite_logits = torch.where(
            candidate_mask, rank_logits, torch.zeros_like(rank_logits)
        )
        return finite_logits.sum() * 0.0
    return torch.stack(losses).mean()


def gate_binary_loss(
    gate_logits: torch.Tensor,
    gate_targets: torch.Tensor,
    pos_weight: float,
) -> torch.Tensor:
    weight = torch.tensor(
        float(pos_weight), dtype=gate_logits.dtype, device=gate_logits.device
    )
    return F.binary_cross_entropy_with_logits(
        gate_logits, gate_targets.to(gate_logits.dtype), pos_weight=weight
    )


def compute_hierarchical_objective(
    gate_logits: torch.Tensor,
    rank_logits: torch.Tensor,
    candidate_mask: torch.Tensor,
    candidate_utilities: torch.Tensor,
    *,
    gate_targets: torch.Tensor,
    gate_pos_weight: float,
    margin: float,
    hard_loss_weight: float,
    include_gate: bool = True,
) -> Dict[str, torch.Tensor]:
    rank = rank_listwise_loss(rank_logits, candidate_utilities, candidate_mask)
    hard = hard_negative_margin_loss(
        rank_logits, candidate_utilities, candidate_mask, margin=margin
    )
    if include_gate:
        gate = gate_binary_loss(gate_logits, gate_targets, gate_pos_weight)
    else:
        gate = gate_logits.sum() * 0.0
    total = gate + rank + float(hard_loss_weight) * hard
    return {"total": total, "gate": gate, "rank": rank, "hard": hard}


def pad_v13_records(records: Sequence[ListRecord]) -> Dict[str, object]:
    """V1.2 collation plus padded candidate utilities."""
    batch = dict(pad_list_records(records))
    candidate_mask = batch["candidate_mask"]
    utilities = torch.zeros(candidate_mask.shape, dtype=torch.float32)
    for row, record in enumerate(records):
        count = len(record.candidate_utilities)
        if count:
            utilities[row, :count] = torch.from_numpy(
                np.asarray(record.candidate_utilities, dtype=np.float32)
            )
    batch["candidate_utilities"] = utilities
    batch["gate_targets"] = (batch["target_actions"] != NO_OP_ACTION).float()
    return batch


def _average_ranks(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        average = (start + 1 + end) / 2.0
        ranks[order[start:end]] = average
        start = end
    return ranks


def binary_roc_auc(labels: np.ndarray, scores: np.ndarray) -> Optional[float]:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    positive = labels == 1
    negative = labels == 0
    n_pos = int(np.sum(positive))
    n_neg = int(np.sum(negative))
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _average_ranks(scores)
    rank_sum = float(np.sum(ranks[positive]))
    return float(
        (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    )


def binary_average_precision(
    labels: np.ndarray, scores: np.ndarray
) -> Optional[float]:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    positive_count = int(np.sum(labels == 1))
    if positive_count == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    y = (labels[order] == 1).astype(np.int64)
    cumulative = np.cumsum(y)
    precision = cumulative / np.arange(1, len(y) + 1)
    return float(np.sum(precision[y == 1]) / positive_count)


def candidate_ranking_diagnostics(
    rank_logits: np.ndarray,
    candidate_mask: np.ndarray,
    target_actions: np.ndarray,
    candidate_utilities: Optional[np.ndarray] = None,
) -> Dict[str, Optional[float]]:
    """Evaluate rank quality only on users with an intervention target.

    When utilities are supplied, rank is measured against the first useful
    candidate encountered in the model ordering (any-positive). Otherwise it
    is measured against the deterministic target action.
    """
    logits = np.asarray(rank_logits, dtype=np.float64)
    mask = np.asarray(candidate_mask, dtype=bool)
    actions = np.asarray(target_actions, dtype=np.int64)
    utilities = None if candidate_utilities is None else np.asarray(candidate_utilities)
    ranks = []
    random_baselines = []
    exact_top1 = []
    for row in range(len(actions)):
        if actions[row] == NO_OP_ACTION:
            continue
        valid_indices = np.flatnonzero(mask[row])
        if valid_indices.size == 0:
            continue
        ordered = valid_indices[
            np.argsort(-logits[row, valid_indices], kind="mergesort")
        ]
        target_offset = int(actions[row]) - 1
        exact_top1.append(int(ordered[0] == target_offset))
        if utilities is not None:
            positive = set(
                np.flatnonzero(mask[row] & (utilities[row] > 0)).tolist()
            )
            positions = [idx + 1 for idx, item in enumerate(ordered) if int(item) in positive]
            if not positions:
                continue
            rank = min(positions)
        else:
            positions = np.flatnonzero(ordered == target_offset)
            if positions.size == 0:
                continue
            rank = int(positions[0]) + 1
        ranks.append(rank)
        random_baselines.append(1.0 / float(valid_indices.size))
    if not ranks:
        return {
            "positive_users": 0,
            "top1_accuracy": None,
            "top5_accuracy": None,
            "top10_accuracy": None,
            "mrr": None,
            "mean_rank": None,
            "median_rank": None,
            "exact_target_top1_accuracy": None,
            "random_top1_baseline": None,
        }
    ranks_array = np.asarray(ranks, dtype=np.float64)
    return {
        "positive_users": int(len(ranks)),
        "top1_accuracy": float(np.mean(ranks_array <= 1)),
        "top5_accuracy": float(np.mean(ranks_array <= 5)),
        "top10_accuracy": float(np.mean(ranks_array <= 10)),
        "mrr": float(np.mean(1.0 / ranks_array)),
        "mean_rank": float(np.mean(ranks_array)),
        "median_rank": float(np.median(ranks_array)),
        "exact_target_top1_accuracy": float(np.mean(exact_top1)) if exact_top1 else None,
        "random_top1_baseline": float(np.mean(random_baselines)),
    }


def gate_diagnostics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Optional[float]]:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    predicted = scores > float(threshold)
    positive = labels == 1
    negative = ~positive
    tp = int(np.sum(positive & predicted))
    fp = int(np.sum(negative & predicted))
    fn = int(np.sum(positive & ~predicted))
    tn = int(np.sum(negative & ~predicted))
    precision = None if tp + fp == 0 else float(tp / (tp + fp))
    recall = None if tp + fn == 0 else float(tp / (tp + fn))
    f1 = (
        None
        if precision is None or recall is None or precision + recall == 0
        else float(2 * precision * recall / (precision + recall))
    )
    return {
        "users": int(len(labels)),
        "positive_rate": float(np.mean(positive)) if len(labels) else 0.0,
        "roc_auc": binary_roc_auc(labels, scores),
        "average_precision": binary_average_precision(labels, scores),
        "threshold": float(threshold),
        "predicted_intervention_rate": float(np.mean(predicted)) if len(labels) else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def compute_task_score(gate_ap: Optional[float], candidate_mrr: Optional[float]) -> float:
    if gate_ap is None or candidate_mrr is None:
        return 0.0
    return float(math.sqrt(max(float(gate_ap), 0.0) * max(float(candidate_mrr), 0.0)))


def intervention_rate_threshold(scores: np.ndarray, target_rate: float) -> float:
    """Return a deterministic score threshold for approximately the top rate."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        return 1.0
    if target_rate <= 0.0:
        maximum = float(np.max(scores))
        return maximum + max(1.0, abs(maximum)) * 1e-6
    if target_rate >= 1.0:
        minimum = float(np.min(scores))
        return minimum - max(1.0, abs(minimum)) * 1e-6
    count = int(round(float(target_rate) * len(scores)))
    count = min(max(count, 1), len(scores) - 1)
    ordered = np.sort(scores)[::-1]
    upper = float(ordered[count - 1])
    lower = float(ordered[count])
    if upper > lower:
        return (upper + lower) / 2.0
    # Tied scores cannot produce an exact count with a scalar threshold. The
    # next representable value keeps monotonicity and is deterministic.
    return float(np.nextafter(upper, -np.inf))


def apply_gate_and_rank(
    gate_scores: np.ndarray,
    rank_logits: np.ndarray,
    candidate_mask: np.ndarray,
    threshold: float,
) -> np.ndarray:
    gate_scores = np.asarray(gate_scores, dtype=np.float64)
    logits = np.asarray(rank_logits, dtype=np.float64)
    mask = np.asarray(candidate_mask, dtype=bool)
    if logits.shape != mask.shape or logits.shape[0] != len(gate_scores):
        raise ValueError("Gate/rank/mask shapes are inconsistent")
    actions = np.zeros(len(gate_scores), dtype=np.int64)
    for row in range(len(gate_scores)):
        if not (gate_scores[row] > float(threshold)):
            continue
        valid = np.flatnonzero(mask[row])
        if valid.size == 0:
            continue
        best = valid[int(np.argmax(logits[row, valid]))]
        actions[row] = int(best) + 1
    return actions


def records_candidate_utilities(records: Sequence[ListRecord]) -> np.ndarray:
    max_count = max(1, max((len(record.candidate_ids) for record in records), default=0))
    output = np.zeros((len(records), max_count), dtype=np.float32)
    for row, record in enumerate(records):
        count = len(record.candidate_utilities)
        if count:
            output[row, :count] = record.candidate_utilities
    return output
