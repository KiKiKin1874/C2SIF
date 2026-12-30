#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rank-only losses and checkpoint selection for RACR-V1.4-Rank.

The V1.3F independent-encoder architecture is retained. This module changes
only the conditional candidate-ranking objective for intervention users:

    L = 1.0 * weighted candidate BCE
      + 1.0 * multi-negative pairwise margin loss
      + 0.2 * soft-utility listwise loss

NO_OP users are excluded from every Rank loss. Padding candidates are always
masked. The best positive-utility candidate is contrasted with model-scored
hard negatives and additional sampled negatives from the same user list.
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F

from racr_v13_core import rank_listwise_loss


def _differentiable_zero(
    rank_logits: torch.Tensor, candidate_mask: torch.Tensor
) -> torch.Tensor:
    finite = torch.where(candidate_mask, rank_logits, torch.zeros_like(rank_logits))
    return finite.sum() * 0.0


def _positive_user_mask(
    candidate_utilities: torch.Tensor, candidate_mask: torch.Tensor
) -> torch.Tensor:
    return ((candidate_utilities > 0) & candidate_mask).any(dim=1)


def candidate_weighted_bce_loss(
    rank_logits: torch.Tensor,
    candidate_utilities: torch.Tensor,
    candidate_mask: torch.Tensor,
    *,
    positive_weight: float = 20.0,
) -> torch.Tensor:
    """Candidate-level weighted BCE on intervention users only.

    A valid candidate is positive iff its counterfactual utility is strictly
    positive. Each intervention user's valid-candidate loss is averaged first,
    then users are averaged, so users with longer lists do not dominate.
    """
    if rank_logits.shape != candidate_utilities.shape:
        raise ValueError("rank_logits and candidate_utilities shapes differ")
    if candidate_mask.shape != rank_logits.shape:
        raise ValueError("candidate_mask shape differs from rank_logits")
    if float(positive_weight) <= 0:
        raise ValueError("positive_weight must be positive")

    positive_users = _positive_user_mask(candidate_utilities, candidate_mask)
    if not bool(positive_users.any()):
        return _differentiable_zero(rank_logits, candidate_mask)

    selected_logits = rank_logits[positive_users]
    selected_mask = candidate_mask[positive_users]
    selected_targets = (
        (candidate_utilities[positive_users] > 0) & selected_mask
    ).to(selected_logits.dtype)

    pos_weight = torch.tensor(
        float(positive_weight),
        dtype=selected_logits.dtype,
        device=selected_logits.device,
    )
    # Rank logits use -inf at padding positions so ranking operators can ignore
    # them. BCEWithLogits(-inf, 0) is NaN in PyTorch, and multiplying that NaN
    # by a zero mask afterwards does not remove it. Replace padding logits with
    # finite zeros *before* evaluating BCE; they are still excluded below.
    valid_logits = selected_logits[selected_mask]
    if not bool(torch.isfinite(valid_logits).all()):
        raise FloatingPointError("Non-finite Rank logit found at a valid candidate")
    safe_logits = torch.where(
        selected_mask, selected_logits, torch.zeros_like(selected_logits)
    )
    elementwise = F.binary_cross_entropy_with_logits(
        safe_logits,
        selected_targets,
        pos_weight=pos_weight,
        reduction="none",
    )
    valid = selected_mask.to(elementwise.dtype)
    per_user = (elementwise * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
    return per_user.mean()


def multi_negative_pairwise_loss(
    rank_logits: torch.Tensor,
    candidate_utilities: torch.Tensor,
    candidate_mask: torch.Tensor,
    *,
    margin: float = 0.5,
    hard_negative_count: int = 8,
    random_negative_count: int = 8,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Contrast the best positive candidate with multiple within-user negatives.

    Hard negatives are the highest currently scored nonpositive candidates.
    Random negatives are sampled without replacement from the remaining
    nonpositive candidates. Selection indices are discrete; gradients flow only
    through the selected positive and negative scores.
    """
    if rank_logits.shape != candidate_utilities.shape:
        raise ValueError("rank_logits and candidate_utilities shapes differ")
    if candidate_mask.shape != rank_logits.shape:
        raise ValueError("candidate_mask shape differs from rank_logits")
    if int(hard_negative_count) < 0 or int(random_negative_count) < 0:
        raise ValueError("negative counts must be nonnegative")
    if int(hard_negative_count) + int(random_negative_count) == 0:
        return _differentiable_zero(rank_logits, candidate_mask)

    losses = []
    for row in range(rank_logits.shape[0]):
        valid = candidate_mask[row]
        positive = valid & (candidate_utilities[row] > 0)
        negative = valid & (candidate_utilities[row] <= 0)
        if not bool(positive.any()) or not bool(negative.any()):
            continue

        positive_utilities = candidate_utilities[row].masked_fill(
            ~positive, float("-inf")
        )
        best_positive_index = int(torch.argmax(positive_utilities).item())
        positive_score = rank_logits[row, best_positive_index]

        negative_indices = torch.nonzero(negative, as_tuple=False).squeeze(1)
        negative_scores_detached = rank_logits[row, negative_indices].detach()
        hard_count = min(int(hard_negative_count), int(negative_indices.numel()))
        if hard_count:
            hard_positions = torch.topk(
                negative_scores_detached, k=hard_count, largest=True, sorted=True
            ).indices
            hard_indices = negative_indices[hard_positions]
        else:
            hard_indices = negative_indices[:0]

        selected_parts = [hard_indices]
        random_count = int(random_negative_count)
        if random_count > 0 and negative_indices.numel() > hard_count:
            remaining_mask = torch.ones(
                negative_indices.numel(), dtype=torch.bool, device=negative_indices.device
            )
            if hard_count:
                remaining_mask[hard_positions] = False
            remaining_indices = negative_indices[remaining_mask]
            take = min(random_count, int(remaining_indices.numel()))
            if take:
                permutation = torch.randperm(
                    int(remaining_indices.numel()), generator=generator, device="cpu"
                )[:take].to(remaining_indices.device)
                selected_parts.append(remaining_indices[permutation])

        selected_indices = torch.cat(selected_parts)
        if selected_indices.numel() == 0:
            continue
        selected_negative_scores = rank_logits[row, selected_indices]
        per_negative = F.softplus(
            float(margin) - positive_score + selected_negative_scores
        )
        losses.append(per_negative.mean())

    if not losses:
        return _differentiable_zero(rank_logits, candidate_mask)
    return torch.stack(losses).mean()


def compute_v14_rank_objective(
    rank_logits: torch.Tensor,
    candidate_utilities: torch.Tensor,
    candidate_mask: torch.Tensor,
    *,
    positive_weight: float = 20.0,
    margin: float = 0.5,
    hard_negative_count: int = 8,
    random_negative_count: int = 8,
    bce_weight: float = 1.0,
    pairwise_weight: float = 1.0,
    listwise_weight: float = 0.2,
    generator: Optional[torch.Generator] = None,
) -> Dict[str, torch.Tensor]:
    """Return the V1.4-Rank composite objective and all components."""
    bce = candidate_weighted_bce_loss(
        rank_logits,
        candidate_utilities,
        candidate_mask,
        positive_weight=positive_weight,
    )
    pairwise = multi_negative_pairwise_loss(
        rank_logits,
        candidate_utilities,
        candidate_mask,
        margin=margin,
        hard_negative_count=hard_negative_count,
        random_negative_count=random_negative_count,
        generator=generator,
    )
    listwise = rank_listwise_loss(
        rank_logits, candidate_utilities, candidate_mask
    )
    total = (
        float(bce_weight) * bce
        + float(pairwise_weight) * pairwise
        + float(listwise_weight) * listwise
    )
    return {
        "total": total,
        "bce": bce,
        "pairwise": pairwise,
        "listwise": listwise,
    }


def rank_checkpoint_score(row: Mapping[str, object]) -> float:
    """Geometric mean of Top-1, Top-5, Top-10 and MRR."""
    values = []
    for key in (
        "candidate_top1",
        "candidate_top5",
        "candidate_top10",
        "candidate_mrr",
    ):
        value = row.get(key)
        if value is None:
            return 0.0
        numeric = float(value)
        if not math.isfinite(numeric) or numeric <= 0.0:
            return 0.0
        values.append(numeric)
    return float(math.prod(values) ** (1.0 / len(values)))


def choose_best_rank_checkpoint(rows: Sequence[Mapping[str, object]]) -> Dict:
    """Choose the highest balanced Rank checkpoint; break ties conservatively."""
    if not rows:
        raise ValueError("Rank checkpoint rows cannot be empty")
    enriched = []
    for row in rows:
        copied = dict(row)
        copied["rank_checkpoint_score"] = rank_checkpoint_score(copied)
        enriched.append(copied)
    return min(
        enriched,
        key=lambda row: (
            -float(row["rank_checkpoint_score"]),
            -float(row.get("candidate_mrr") or 0.0),
            -float(row.get("candidate_top1") or 0.0),
            float(row.get("dev_total_loss", float("inf"))),
            int(row.get("epoch", 10**9)),
        ),
    )
