#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Loss helpers for PCAEF-V1.

Feature indices follow formal_dynamic_gate_fusion_v4_complementary.py:
6 rank0_percentile, 7 rank3_percentile, 11 both_top_flag,
14 tail_flag, 15 mid_flag, 16 head_flag.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def _require_features(features: torch.Tensor) -> None:
    if features.ndim != 2 or features.shape[1] < 17:
        raise ValueError("PCAEF-V1 expects a [N, >=17] feature tensor")


def build_confidence_weights(
    features: torch.Tensor,
    *,
    rank_conf_scale: float = 0.10,
    floor: float = 0.25,
) -> torch.Tensor:
    """Return confidence weights from A0/A3 rank disagreement.

    Small expert disagreement receives the floor weight; large disagreement
    smoothly approaches one. This makes ambiguous pairs stay close to static
    fusion while retaining supervision for clear expert-preference cases.
    """
    _require_features(features)
    if rank_conf_scale <= 0:
        raise ValueError("rank_conf_scale must be positive")
    if not 0.0 <= floor <= 1.0:
        raise ValueError("floor must be in [0, 1]")
    gap = torch.abs(features[:, 6] - features[:, 7])
    strength = torch.clamp(gap / float(rank_conf_scale), min=0.0, max=1.0)
    return float(floor) + (1.0 - float(floor)) * strength


def group_weighted_anchor_loss(
    alpha: torch.Tensor,
    features: torch.Tensor,
    *,
    head_anchor_boost: float = 4.0,
    consensus_anchor_boost: float = 2.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Anchor risky Head/consensus samples more strongly to alpha=0.5."""
    _require_features(features)
    if alpha.ndim != 1 or alpha.shape[0] != features.shape[0]:
        raise ValueError("alpha/features shape mismatch")
    head = features[:, 16].to(alpha.dtype)
    consensus = features[:, 11].to(alpha.dtype)
    weights = (
        torch.ones_like(alpha)
        + float(head_anchor_boost) * head
        + float(consensus_anchor_boost) * consensus
    )
    loss = (weights * (alpha - 0.5).pow(2)).mean()
    return loss, {
        "mean_weight": float(weights.detach().mean().cpu()),
        "head_count": int((head > 0.5).sum().item()),
        "consensus_count": int((consensus > 0.5).sum().item()),
    }


def weighted_preference_loss(
    alpha: torch.Tensor,
    target: torch.Tensor,
    features: torch.Tensor,
    *,
    rank_conf_scale: float = 0.10,
    head_preference_weight: float = 0.25,
    confidence_floor: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Confidence-weighted expert-preference regression.

    Tail/Mid samples keep full confidence weighting. Head samples receive a
    smaller preference weight because the closed-loop experiments showed that
    aggressive Head correction is consistently risky.
    """
    _require_features(features)
    if alpha.shape != target.shape or alpha.ndim != 1:
        raise ValueError("alpha/target shape mismatch")
    confidence = build_confidence_weights(
        features,
        rank_conf_scale=rank_conf_scale,
        floor=confidence_floor,
    ).to(alpha.dtype)
    head = features[:, 16] > 0.5
    group_weight = torch.where(
        head,
        torch.full_like(alpha, float(head_preference_weight)),
        torch.ones_like(alpha),
    )
    weights = confidence * group_weight
    per_sample = F.mse_loss(alpha, target.to(alpha.dtype), reduction="none")
    loss = (weights * per_sample).mean()

    tail_mid = ~head
    head_mean = float(weights[head].detach().mean().cpu()) if bool(head.any()) else 0.0
    tail_mid_mean = (
        float(weights[tail_mid].detach().mean().cpu())
        if bool(tail_mid.any())
        else 0.0
    )
    return loss, {
        "mean_weight": float(weights.detach().mean().cpu()),
        "head_mean_weight": head_mean,
        "tail_mid_mean_weight": tail_mid_mean,
    }


def a0_protection_loss(
    alpha: torch.Tensor,
    features: torch.Tensor,
    *,
    rank_margin: float = 0.0,
    rank_conf_scale: float = 0.10,
    confidence_floor: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Penalize increasing A3 weight when A0 clearly ranks a positive better."""
    _require_features(features)
    if alpha.ndim != 1 or alpha.shape[0] != features.shape[0]:
        raise ValueError("alpha/features shape mismatch")
    rank0 = features[:, 6]
    rank3 = features[:, 7]
    a0_better = rank0 + float(rank_margin) < rank3
    if not bool(a0_better.any()):
        return alpha.sum() * 0.0, {"protected_count": 0, "violation_rate": 0.0}
    confidence = build_confidence_weights(
        features,
        rank_conf_scale=rank_conf_scale,
        floor=confidence_floor,
    ).to(alpha.dtype)
    violation = F.relu(alpha - 0.5).pow(2)
    loss = (confidence[a0_better] * violation[a0_better]).mean()
    violation_rate = float((alpha[a0_better] > 0.5).float().detach().mean().cpu())
    return loss, {
        "protected_count": int(a0_better.sum().item()),
        "violation_rate": violation_rate,
    }
