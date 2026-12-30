#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Core components for RACR-V1.5 Top-K residual reranking.

The frozen RACR-V1.4R ranker supplies a Top-K shortlist.  This module learns a
small residual correction *within* that shortlist.  It never changes shortlist
coverage: users whose positive candidate is outside Top-K retain their original
stage-one rank.
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _masked_mean_max(values: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if values.ndim != 3 or mask.shape != values.shape[:2]:
        raise ValueError("values must be [batch, candidates, features] with matching mask")
    weights = mask.unsqueeze(-1).to(values.dtype)
    mean = (values * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
    maximum = values.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(dim=1).values
    maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
    return mean, maximum


def select_topk(
    scores: torch.Tensor, candidate_mask: torch.Tensor, *, k: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return descending Top-K indices and a mask for real shortlist entries."""
    if scores.ndim != 2 or candidate_mask.shape != scores.shape:
        raise ValueError("scores and candidate_mask must have the same [batch, candidates] shape")
    if int(k) < 1:
        raise ValueError("k must be positive")
    batch, width = scores.shape
    take = min(int(k), int(width))
    safe_scores = scores.masked_fill(~candidate_mask, float("-inf"))
    top_scores, top_indices = torch.topk(safe_scores, k=take, dim=1, largest=True, sorted=True)
    top_mask = torch.isfinite(top_scores)
    if take < int(k):
        pad = int(k) - take
        top_indices = torch.cat(
            [top_indices, torch.zeros(batch, pad, dtype=torch.long, device=scores.device)], dim=1
        )
        top_mask = torch.cat(
            [top_mask, torch.zeros(batch, pad, dtype=torch.bool, device=scores.device)], dim=1
        )
    return top_indices, top_mask


def gather_topk(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather candidate-axis entries for 2-D or 3-D tensors."""
    if values.ndim == 2:
        return torch.gather(values, 1, indices)
    if values.ndim == 3:
        expanded = indices.unsqueeze(-1).expand(-1, -1, values.shape[-1])
        return torch.gather(values, 1, expanded)
    raise ValueError("values must be 2-D or 3-D")


def compose_topk_features(
    raw_features: torch.Tensor,
    candidate_embeddings: torch.Tensor,
    context: torch.Tensor,
    stage1_logits: torch.Tensor,
    topk_mask: torch.Tensor,
) -> torch.Tensor:
    """Build shortlist features from frozen stage-one representations.

    Output concatenates:
      raw standardized features;
      raw feature deviation from shortlist mean;
      frozen candidate embedding;
      frozen user/list context;
      six score/rank scalars.
    """
    if raw_features.ndim != 3:
        raise ValueError("raw_features must be 3-D")
    if candidate_embeddings.shape[:2] != raw_features.shape[:2]:
        raise ValueError("candidate_embeddings shortlist shape differs")
    if stage1_logits.shape != raw_features.shape[:2] or topk_mask.shape != stage1_logits.shape:
        raise ValueError("stage1_logits/topk_mask shape differs")
    if context.ndim != 2 or context.shape[0] != raw_features.shape[0]:
        raise ValueError("context must be [batch, context_features]")

    mask_f = topk_mask.unsqueeze(-1).to(raw_features.dtype)
    raw_mean = (raw_features * mask_f).sum(dim=1, keepdim=True) / mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)
    raw_delta = raw_features - raw_mean

    safe_logits = torch.where(topk_mask, stage1_logits, torch.zeros_like(stage1_logits))
    count = topk_mask.sum(dim=1, keepdim=True).clamp_min(1)
    score_mean = safe_logits.sum(dim=1, keepdim=True) / count.to(safe_logits.dtype)
    centered = torch.where(topk_mask, safe_logits - score_mean, torch.zeros_like(safe_logits))
    score_var = centered.square().sum(dim=1, keepdim=True) / count.to(safe_logits.dtype)
    score_z = centered / score_var.sqrt().clamp_min(1e-6)

    masked_logits = stage1_logits.masked_fill(~topk_mask, float("-inf"))
    score_prob = torch.softmax(masked_logits, dim=1)
    score_prob = torch.where(topk_mask, score_prob, torch.zeros_like(score_prob))
    top_score = masked_logits.max(dim=1, keepdim=True).values
    bottom_score = stage1_logits.masked_fill(~topk_mask, float("inf")).min(dim=1, keepdim=True).values
    top_score = torch.where(torch.isfinite(top_score), top_score, torch.zeros_like(top_score))
    bottom_score = torch.where(torch.isfinite(bottom_score), bottom_score, torch.zeros_like(bottom_score))
    gap_top = top_score - safe_logits
    gap_bottom = safe_logits - bottom_score

    positions = torch.arange(stage1_logits.shape[1], device=stage1_logits.device, dtype=stage1_logits.dtype)
    rank_norm = positions.unsqueeze(0).expand_as(stage1_logits) / max(stage1_logits.shape[1] - 1, 1)
    rank_norm = torch.where(topk_mask, rank_norm, torch.zeros_like(rank_norm))

    score_features = torch.stack(
        [safe_logits, score_z, score_prob, rank_norm, gap_top, gap_bottom], dim=-1
    )
    expanded_context = context.unsqueeze(1).expand(-1, raw_features.shape[1], -1)
    combined = torch.cat(
        [raw_features, raw_delta, candidate_embeddings, expanded_context, score_features], dim=-1
    )
    combined = torch.where(topk_mask.unsqueeze(-1), combined, torch.zeros_like(combined))
    if not bool(torch.isfinite(combined).all()):
        raise FloatingPointError("Non-finite feature produced for V1.5 reranker")
    return combined


class TopKReranker(nn.Module):
    """Residual shortlist reranker initialized to preserve stage-one ordering."""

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
        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.embedding_dim),
            nn.GELU(),
        )
        self.head_hidden = nn.Sequential(
            nn.Linear(self.embedding_dim * 3, self.embedding_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )
        self.delta_output = nn.Linear(self.embedding_dim, 1)
        nn.init.zeros_(self.delta_output.weight)
        nn.init.zeros_(self.delta_output.bias)

    def forward(
        self, features: torch.Tensor, mask: torch.Tensor, stage1_logits: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        if features.ndim != 3 or mask.shape != features.shape[:2]:
            raise ValueError("features/mask shape mismatch")
        if stage1_logits.shape != mask.shape:
            raise ValueError("stage1_logits shape mismatch")
        encoded = self.encoder(features)
        mean, maximum = _masked_mean_max(encoded, mask)
        context = torch.cat([mean, maximum], dim=-1).unsqueeze(1).expand(-1, encoded.shape[1], -1)
        hidden = self.head_hidden(torch.cat([encoded, context], dim=-1))
        delta = self.delta_output(hidden).squeeze(-1)
        delta = torch.where(mask, delta, torch.zeros_like(delta))
        final = stage1_logits + delta
        final = final.masked_fill(~mask, float("-inf"))
        return {"final_logits": final, "delta_logits": delta}


def listwise_rerank_loss(
    logits: torch.Tensor, utilities: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Utility-weighted listwise cross entropy on covered positive users."""
    if logits.shape != utilities.shape or mask.shape != logits.shape:
        raise ValueError("logits, utilities, and mask must have equal shapes")
    positive = torch.clamp(utilities, min=0.0) * mask.to(utilities.dtype)
    mass = positive.sum(dim=1, keepdim=True)
    positive_users = mass.squeeze(1) > 0
    if not bool(positive_users.any()):
        finite = torch.where(mask, logits, torch.zeros_like(logits))
        return finite.sum() * 0.0
    targets = positive[positive_users] / mass[positive_users].clamp_min(
        torch.finfo(utilities.dtype).eps
    )
    selected_logits = logits[positive_users].masked_fill(~mask[positive_users], float("-inf"))
    log_probs = F.log_softmax(selected_logits, dim=1)
    # Padding entries have -inf log-probability. Multiplying 0 targets by
    # -inf yields NaN, so replace masked log-probabilities before reduction.
    log_probs = torch.where(mask[positive_users], log_probs, torch.zeros_like(log_probs))
    return -(targets * log_probs).sum(dim=1).mean()


def rerank_checkpoint_score(row: Mapping[str, object]) -> float:
    keys = ("candidate_top1", "candidate_top3", "candidate_top5", "candidate_mrr")
    values = []
    for key in keys:
        value = float(row.get(key, 0.0) or 0.0)
        if not math.isfinite(value) or value <= 0:
            return 0.0
        values.append(value)
    return float(math.prod(values) ** (1.0 / len(values)))


def choose_best_rerank_checkpoint(rows: Sequence[Mapping[str, object]]) -> Dict[str, object]:
    if not rows:
        raise ValueError("rows cannot be empty")
    enriched = []
    for row in rows:
        copied = dict(row)
        copied["rerank_checkpoint_score"] = rerank_checkpoint_score(copied)
        enriched.append(copied)
    return min(
        enriched,
        key=lambda row: (
            -float(row["rerank_checkpoint_score"]),
            -float(row.get("candidate_top1", 0.0)),
            -float(row.get("candidate_mrr", 0.0)),
            float(row.get("dev_loss", float("inf"))),
            int(row.get("epoch", 10**9)),
        ),
    )


def _summary_from_ranks(ranks: np.ndarray) -> Dict[str, float]:
    ranks = np.asarray(ranks, dtype=np.float64)
    if ranks.size == 0:
        return {
            "top1": 0.0,
            "top3": 0.0,
            "top5": 0.0,
            "top10": 0.0,
            "mrr": 0.0,
            "mean_rank": float("nan"),
            "median_rank": float("nan"),
        }
    return {
        "top1": float(np.mean(ranks <= 1)),
        "top3": float(np.mean(ranks <= 3)),
        "top5": float(np.mean(ranks <= 5)),
        "top10": float(np.mean(ranks <= 10)),
        "mrr": float(np.mean(1.0 / ranks)),
        "mean_rank": float(np.mean(ranks)),
        "median_rank": float(np.median(ranks)),
    }


def rerank_metrics(
    stage1_positive_ranks: np.ndarray,
    covered: np.ndarray,
    topk_utilities: np.ndarray,
    rerank_logits: np.ndarray,
    topk_mask: np.ndarray,
) -> Dict[str, float]:
    """Compute conditional shortlist and end-to-end ranks for all positive users."""
    stage1_positive_ranks = np.asarray(stage1_positive_ranks, dtype=np.int64)
    covered = np.asarray(covered, dtype=bool)
    utilities = np.asarray(topk_utilities)
    scores = np.asarray(rerank_logits)
    masks = np.asarray(topk_mask, dtype=bool)
    count = len(stage1_positive_ranks)
    if not (len(covered) == len(utilities) == len(scores) == len(masks) == count):
        raise ValueError("rerank metric arrays have inconsistent lengths")

    final_ranks = stage1_positive_ranks.astype(np.int64).copy()
    conditional_ranks = []
    for row in range(count):
        if not covered[row]:
            continue
        valid = np.flatnonzero(masks[row])
        order = valid[np.argsort(-scores[row, valid], kind="stable")]
        positive_positions = np.flatnonzero(utilities[row, order] > 0)
        if positive_positions.size == 0:
            continue
        rank = int(positive_positions[0]) + 1
        final_ranks[row] = rank
        conditional_ranks.append(rank)

    overall = _summary_from_ranks(final_ranks)
    conditional = _summary_from_ranks(np.asarray(conditional_ranks, dtype=np.int64))
    return {
        "positive_users": int(count),
        "covered_users": int(np.sum(covered)),
        "top10_coverage": float(np.mean(covered)) if count else 0.0,
        "candidate_top1": overall["top1"],
        "candidate_top3": overall["top3"],
        "candidate_top5": overall["top5"],
        "candidate_top10": overall["top10"],
        "candidate_mrr": overall["mrr"],
        "candidate_mean_rank": overall["mean_rank"],
        "candidate_median_rank": overall["median_rank"],
        "conditional_top1": conditional["top1"],
        "conditional_top3": conditional["top3"],
        "conditional_top5": conditional["top5"],
        "conditional_mrr": conditional["mrr"],
    }
