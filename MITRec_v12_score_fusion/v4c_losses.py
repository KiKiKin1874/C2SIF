#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Pure loss helpers for CAGate-V4C symmetric expert routing."""

from __future__ import annotations

from typing import Dict, Tuple

import torch


def _zero_like(reference: torch.Tensor) -> torch.Tensor:
    """Return a differentiable scalar zero on the same device/dtype."""
    return reference.sum() * 0.0


def balanced_direction_loss(
    alpha: torch.Tensor,
    targets: torch.Tensor,
    margin_a0: float = 0.40,
    margin_a3: float = 0.60,
    weight_a0: float = 0.50,
    weight_a3: float = 0.50,
) -> Tuple[torch.Tensor, Dict[str, object]]:
    """Apply explicit, balanced, two-sided margin supervision.

    ``alpha`` is the A3 expert weight. ``targets`` follows the existing V4B
    convention: values below 0.5 indicate A0 preference, values above 0.5
    indicate A3 preference, and exactly 0.5 is neutral.

    For A0-side samples, alpha should be <= ``margin_a0``.
    For A3-side samples, alpha should be >= ``margin_a3``.
    Each side is averaged independently before the configured side weights are
    applied, preventing the more frequent side from dominating by sample count.
    """
    if alpha.shape != targets.shape:
        raise ValueError(
            f"alpha and targets must have identical shapes, got {alpha.shape} and {targets.shape}"
        )
    if not (0.0 <= margin_a0 < margin_a3 <= 1.0):
        raise ValueError(
            "Expected 0 <= margin_a0 < margin_a3 <= 1, "
            f"got margin_a0={margin_a0}, margin_a3={margin_a3}"
        )
    if weight_a0 < 0.0 or weight_a3 < 0.0 or (weight_a0 + weight_a3) <= 0.0:
        raise ValueError("direction weights must be non-negative and not both zero")

    a0_mask = targets < 0.5
    a3_mask = targets > 0.5
    neutral_mask = ~(a0_mask | a3_mask)
    zero = _zero_like(alpha)

    if bool(a0_mask.any()):
        a0_loss = torch.relu(alpha[a0_mask] - float(margin_a0)).mean()
        a0_correct = (alpha[a0_mask] <= 0.5).float().mean()
        a0_margin_satisfied = (alpha[a0_mask] <= float(margin_a0)).float().mean()
    else:
        a0_loss = zero
        a0_correct = zero.detach()
        a0_margin_satisfied = zero.detach()

    if bool(a3_mask.any()):
        a3_loss = torch.relu(float(margin_a3) - alpha[a3_mask]).mean()
        a3_correct = (alpha[a3_mask] >= 0.5).float().mean()
        a3_margin_satisfied = (alpha[a3_mask] >= float(margin_a3)).float().mean()
    else:
        a3_loss = zero
        a3_correct = zero.detach()
        a3_margin_satisfied = zero.detach()

    loss = float(weight_a0) * a0_loss + float(weight_a3) * a3_loss
    stats: Dict[str, object] = {
        "a0_count": int(a0_mask.sum().item()),
        "a3_count": int(a3_mask.sum().item()),
        "neutral_count": int(neutral_mask.sum().item()),
        "a0_loss": a0_loss,
        "a3_loss": a3_loss,
        "a0_direction_accuracy": a0_correct,
        "a3_direction_accuracy": a3_correct,
        "a0_margin_satisfied": a0_margin_satisfied,
        "a3_margin_satisfied": a3_margin_satisfied,
    }
    return loss, stats
