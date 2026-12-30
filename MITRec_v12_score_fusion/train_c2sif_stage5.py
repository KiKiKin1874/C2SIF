#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
C²SIF Stage-5: complementarity-conditioned compressed single-index fusion.

The exact Fixed-0.5 fusion can be represented as one 2d-dimensional inner
product. Stage-5 compresses that exact single-index space to target_dim (d by
default), learns a bounded user-specific expert weight, and adds orthogonal
shared/complementary low-rank residuals.

Training and checkpoint selection use train/validation information only. The
script does not use test targets or test masks.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import train_c2drec_stage2 as s2

METRICS = s2.METRICS
STATE_NAMES = s2.STATE_NAMES


def _validate_teacher_shapes(
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    user_a3: np.ndarray,
    item_a3: np.ndarray,
) -> None:
    if user_a0.ndim != 2 or user_a3.ndim != 2:
        raise ValueError("User embeddings must be rank-2 arrays")
    if item_a0.ndim != 2 or item_a3.ndim != 2:
        raise ValueError("Item embeddings must be rank-2 arrays")
    if user_a0.shape != user_a3.shape:
        raise ValueError("A0/A3 user embedding shapes differ")
    if item_a0.shape != item_a3.shape:
        raise ValueError("A0/A3 item embedding shapes differ")
    if user_a0.shape[1] != item_a0.shape[1]:
        raise ValueError("User/item teacher dimensions differ")


def exact_fusion_embeddings(
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    user_a3: np.ndarray,
    item_a3: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return one 2d space exactly equal to 0.5*A0 + 0.5*A3 scoring."""
    user_a0 = np.asarray(user_a0, dtype=np.float32)
    item_a0 = np.asarray(item_a0, dtype=np.float32)
    user_a3 = np.asarray(user_a3, dtype=np.float32)
    item_a3 = np.asarray(item_a3, dtype=np.float32)
    _validate_teacher_shapes(user_a0, item_a0, user_a3, item_a3)
    user = np.concatenate((0.5 * user_a0, 0.5 * user_a3), axis=1)
    item = np.concatenate((item_a0, item_a3), axis=1)
    return user.astype(np.float32), item.astype(np.float32)


def uncentered_pca_basis(matrix: np.ndarray, target_dim: int) -> np.ndarray:
    """Top right singular subspace without centering, with deterministic signs."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("matrix must be rank 2")
    full_dim = int(matrix.shape[1])
    target_dim = int(target_dim)
    if target_dim <= 0 or target_dim > full_dim:
        raise ValueError("target_dim must be in [1, matrix.shape[1]]")
    gram = (matrix.T @ matrix) / max(int(matrix.shape[0]), 1)
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1][:target_dim]
    basis = eigenvectors[:, order]
    # Eigenvector signs are arbitrary. Canonicalize for reproducible checkpoints.
    for column in range(basis.shape[1]):
        pivot = int(np.argmax(np.abs(basis[:, column])))
        if basis[pivot, column] < 0:
            basis[:, column] *= -1.0
    return basis.astype(np.float32)


def compact_user_features(
    user_a0: np.ndarray,
    user_a3: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Six compact standardized features used by the bounded user gate."""
    user_a0 = np.asarray(user_a0, dtype=np.float32)
    user_a3 = np.asarray(user_a3, dtype=np.float32)
    if user_a0.shape != user_a3.shape or user_a0.ndim != 2:
        raise ValueError("A0/A3 user embeddings must have identical rank-2 shapes")
    eps = 1e-8
    norm0 = np.linalg.norm(user_a0, axis=1)
    norm3 = np.linalg.norm(user_a3, axis=1)
    dot = np.sum(user_a0 * user_a3, axis=1)
    cosine = dot / np.maximum(norm0 * norm3, eps)
    relative_norm = (norm0 - norm3) / np.maximum(norm0 + norm3, eps)
    mean_abs_difference = np.mean(np.abs(user_a0 - user_a3), axis=1)
    mean_product = np.mean(user_a0 * user_a3, axis=1)
    raw = np.stack(
        (
            np.log1p(norm0),
            np.log1p(norm3),
            cosine,
            relative_norm,
            mean_abs_difference,
            mean_product,
        ),
        axis=1,
    ).astype(np.float32)
    mean = raw.mean(axis=0).astype(np.float32)
    std = raw.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, np.float32(1.0), std).astype(np.float32)
    standardized = ((raw - mean) / std).astype(np.float32)
    return standardized, mean, std


def efficiency_report(
    num_users: int,
    num_items: int,
    teacher_dim: int,
    target_dim: int,
    dtype_bytes: int = 4,
) -> dict[str, Any]:
    exact_dim = int(2 * teacher_dim)
    target_dim = int(target_dim)
    exact_item_bytes = int(num_items * exact_dim * dtype_bytes)
    compressed_item_bytes = int(num_items * target_dim * dtype_bytes)
    exact_user_bytes = int(num_users * exact_dim * dtype_bytes)
    compressed_user_bytes = int(num_users * target_dim * dtype_bytes)
    return {
        "teacher_dimension": int(teacher_dim),
        "exact_consolidated_dimension": exact_dim,
        "target_dimension": target_dim,
        "fixed_two_expert_item_index_count": 2,
        "exact_consolidated_item_index_count": 1,
        "item_index_count": 1,
        "exact_item_index_bytes": exact_item_bytes,
        "compressed_item_index_bytes": compressed_item_bytes,
        "item_index_bytes_saved": exact_item_bytes - compressed_item_bytes,
        "item_index_storage_ratio_vs_exact_2d": float(target_dim / exact_dim),
        "exact_user_embedding_bytes": exact_user_bytes,
        "compressed_user_embedding_bytes": compressed_user_bytes,
        "total_embedding_storage_ratio_vs_exact_2d": float(target_dim / exact_dim),
        "dot_product_dimension_ratio_vs_exact_2d": float(target_dim / exact_dim),
        "estimated_dot_product_multiply_reduction": float(1.0 - target_dim / exact_dim),
    }


def _orthogonal_bases(dim: int, rank: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    dim = int(dim)
    rank = int(rank)
    if rank <= 0:
        raise ValueError("rank must be positive")
    if 2 * rank > dim:
        raise ValueError("2 * rank must not exceed target_dim")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    matrix = torch.randn(dim, 2 * rank, generator=generator)
    q, _ = torch.linalg.qr(matrix, mode="reduced")
    return q[:, :rank].T.contiguous(), q[:, rank:2 * rank].T.contiguous()


class C2SIFCompressedStudent(nn.Module):
    """One compressed item index with a bounded user-specific query adapter."""

    def __init__(
        self,
        user_a0: np.ndarray,
        item_a0: np.ndarray,
        user_a3: np.ndarray,
        item_a3: np.ndarray,
        target_dim: int,
        rank: int = 16,
        alpha_range: float = 0.15,
        seed: int = 42,
    ):
        super().__init__()
        user_a0 = np.asarray(user_a0, dtype=np.float32)
        item_a0 = np.asarray(item_a0, dtype=np.float32)
        user_a3 = np.asarray(user_a3, dtype=np.float32)
        item_a3 = np.asarray(item_a3, dtype=np.float32)
        _validate_teacher_shapes(user_a0, item_a0, user_a3, item_a3)
        if not 0.0 < float(alpha_range) < 0.5:
            raise ValueError("alpha_range must be between 0 and 0.5")

        teacher_dim = int(user_a0.shape[1])
        full_dim = 2 * teacher_dim
        target_dim = int(target_dim)
        if target_dim <= 0 or target_dim > full_dim:
            raise ValueError("target_dim must be in [1, 2*teacher_dim]")

        fixed_user, item_full = exact_fusion_embeddings(
            user_a0, item_a0, user_a3, item_a3
        )
        projection = uncentered_pca_basis(item_full, target_dim)
        fixed_user_compressed = fixed_user @ projection
        item_compressed = item_full @ projection
        features, feature_mean, feature_std = compact_user_features(user_a0, user_a3)
        shared_basis, comp_basis = _orthogonal_bases(target_dim, rank, seed)

        self.teacher_dim = teacher_dim
        self.target_dim = target_dim
        self.alpha_range = float(alpha_range)
        self.rank = int(rank)

        self.register_buffer("user_a0", torch.from_numpy(user_a0))
        self.register_buffer("user_a3", torch.from_numpy(user_a3))
        self.register_buffer("projection", torch.from_numpy(projection))
        self.register_buffer("fixed_user_base", torch.from_numpy(fixed_user_compressed.astype(np.float32)))
        self.register_buffer("item_base", torch.from_numpy(item_compressed.astype(np.float32)))
        self.register_buffer("user_features", torch.from_numpy(features))
        self.register_buffer("feature_mean", torch.from_numpy(feature_mean))
        self.register_buffer("feature_std", torch.from_numpy(feature_std))
        self.register_buffer("shared_basis_init", shared_basis.clone())
        self.register_buffer("comp_basis_init", comp_basis.clone())

        self.gate = nn.Linear(features.shape[1], 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

        self.user_shared_code = nn.Parameter(torch.zeros(user_a0.shape[0], rank))
        self.item_shared_code = nn.Parameter(torch.zeros(item_a0.shape[0], rank))
        self.user_comp_code = nn.Parameter(torch.zeros(user_a0.shape[0], rank))
        self.item_comp_code = nn.Parameter(torch.zeros(item_a0.shape[0], rank))
        self.shared_basis = nn.Parameter(shared_basis)
        self.comp_basis = nn.Parameter(comp_basis)

    @staticmethod
    def _project(code: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
        return code @ basis

    def alpha(self, users: torch.Tensor) -> torch.Tensor:
        logits = self.gate(self.user_features[users]).squeeze(-1)
        return 0.5 + self.alpha_range * torch.tanh(logits)

    def all_alpha(self) -> torch.Tensor:
        users = torch.arange(self.user_features.shape[0], device=self.user_features.device)
        return self.alpha(users)

    def _adaptive_user_base(self, users: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha(users).unsqueeze(-1)
        full_query = torch.cat(
            (alpha * self.user_a0[users], (1.0 - alpha) * self.user_a3[users]),
            dim=1,
        )
        return full_query @ self.projection

    def _shared_selected(
        self,
        users: torch.Tensor,
        positives: torch.Tensor,
        negatives: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        user = self.fixed_user_base[users] + self._project(
            self.user_shared_code[users], self.shared_basis
        )
        positive = self.item_base[positives] + self._project(
            self.item_shared_code[positives], self.shared_basis
        )
        negative = self.item_base[negatives] + self._project(
            self.item_shared_code[negatives], self.shared_basis
        )
        return user, positive, negative

    def _full_selected(
        self,
        users: torch.Tensor,
        positives: torch.Tensor,
        negatives: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        user = (
            self._adaptive_user_base(users)
            + self._project(self.user_shared_code[users], self.shared_basis)
            + self._project(self.user_comp_code[users], self.comp_basis)
        )
        positive = (
            self.item_base[positives]
            + self._project(self.item_shared_code[positives], self.shared_basis)
            + self._project(self.item_comp_code[positives], self.comp_basis)
        )
        negative = (
            self.item_base[negatives]
            + self._project(self.item_shared_code[negatives], self.shared_basis)
            + self._project(self.item_comp_code[negatives], self.comp_basis)
        )
        return user, positive, negative

    def shared_margin(
        self,
        users: torch.Tensor,
        positives: torch.Tensor,
        negatives: torch.Tensor,
    ) -> torch.Tensor:
        user, positive, negative = self._shared_selected(users, positives, negatives)
        return (user * positive).sum(-1) - (user * negative).sum(-1)

    def margin(
        self,
        users: torch.Tensor,
        positives: torch.Tensor,
        negatives: torch.Tensor,
    ) -> torch.Tensor:
        user, positive, negative = self._full_selected(users, positives, negatives)
        return (user * positive).sum(-1) - (user * negative).sum(-1)

    def initial_compressed_embeddings(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.fixed_user_base, self.item_base

    def full_embeddings(self) -> tuple[torch.Tensor, torch.Tensor]:
        users = torch.arange(self.user_a0.shape[0], device=self.user_a0.device)
        user = (
            self._adaptive_user_base(users)
            + self._project(self.user_shared_code, self.shared_basis)
            + self._project(self.user_comp_code, self.comp_basis)
        )
        item = (
            self.item_base
            + self._project(self.item_shared_code, self.shared_basis)
            + self._project(self.item_comp_code, self.comp_basis)
        )
        return user, item

    def selected_anchor(
        self,
        users: torch.Tensor,
        positives: torch.Tensor,
        negatives: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shared = (
            self.user_shared_code[users].pow(2).mean()
            + self.item_shared_code[positives].pow(2).mean()
            + self.item_shared_code[negatives].pow(2).mean()
        ) / 3.0
        comp = (
            self.user_comp_code[users].pow(2).mean()
            + self.item_comp_code[positives].pow(2).mean()
            + self.item_comp_code[negatives].pow(2).mean()
        ) / 3.0
        shared = shared + 0.01 * (self.shared_basis - self.shared_basis_init).pow(2).mean()
        comp = comp + 0.01 * (self.comp_basis - self.comp_basis_init).pow(2).mean()
        gate_anchor = self.gate.weight.pow(2).mean() + self.gate.bias.pow(2).mean()
        return shared, comp, gate_anchor

    def subspace_orthogonality(self) -> torch.Tensor:
        shared = F.normalize(self.shared_basis, dim=1, eps=1e-8)
        comp = F.normalize(self.comp_basis, dim=1, eps=1e-8)
        return (shared @ comp.T).pow(2).mean()


def _balanced_group_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    states: torch.Tensor,
    state_ids: Sequence[int],
) -> torch.Tensor:
    values = []
    for state_id in state_ids:
        mask = states == int(state_id)
        if bool(mask.any()):
            values.append(F.smooth_l1_loss(prediction[mask], target[mask]))
    return torch.stack(values).mean() if values else prediction.sum() * 0.0


def stage5_losses(
    shared_margin: torch.Tensor,
    full_margin: torch.Tensor,
    margin0: torch.Tensor,
    margin3: torch.Tensor,
    states: torch.Tensor,
    alpha: torch.Tensor,
    alpha_range: float = 0.15,
) -> dict[str, torch.Tensor]:
    fusion_margin = 0.5 * (margin0 + margin3)
    fusion_preserve = F.smooth_l1_loss(shared_margin, fusion_margin)

    predicted_residual = full_margin - shared_margin
    target_residual = (alpha.detach() - 0.5) * (margin0 - margin3)
    complementary_kd = _balanced_group_loss(
        predicted_residual, target_residual, states, (1, 2)
    )

    dominant_target = torch.full_like(alpha, 0.5)
    dominant_target = torch.where(
        states == 1,
        torch.full_like(alpha, 0.5 + float(alpha_range)),
        dominant_target,
    )
    dominant_target = torch.where(
        states == 2,
        torch.full_like(alpha, 0.5 - float(alpha_range)),
        dominant_target,
    )
    gate_dominant = _balanced_group_loss(alpha, dominant_target, states, (1, 2))

    stable_mask = (states == 0) | (states == 3)
    if bool(stable_mask.any()):
        gate_stable = F.smooth_l1_loss(
            alpha[stable_mask], torch.full_like(alpha[stable_mask], 0.5)
        )
        complementary_zero = F.smooth_l1_loss(
            predicted_residual[stable_mask],
            torch.zeros_like(predicted_residual[stable_mask]),
        )
    else:
        gate_stable = alpha.sum() * 0.0
        complementary_zero = predicted_residual.sum() * 0.0

    return {
        "fusion_preserve": fusion_preserve,
        "complementary_kd": complementary_kd,
        "gate_dominant": gate_dominant,
        "gate_stable": gate_stable,
        "complementary_zero": complementary_zero,
    }


def state_distribution(states: np.ndarray) -> dict[str, Any]:
    total = max(int(states.size), 1)
    result = {
        name: {
            "count": int(np.sum(states == state_id)),
            "rate": float(np.mean(states == state_id)),
        }
        for state_id, name in enumerate(STATE_NAMES)
    }
    result["total"] = total
    return result


def metric_delta(method: Mapping[str, float], baseline: Mapping[str, float]) -> dict[str, float]:
    return {
        key: float(method[key] - baseline[key])
        for key in list(METRICS) + ["balanced_score"]
    }


def metric_ratio(method: Mapping[str, float], baseline: Mapping[str, float]) -> dict[str, float]:
    result = {}
    for key in list(METRICS) + ["balanced_score"]:
        denominator = max(abs(float(baseline[key])), 1e-15)
        result[key] = float(method[key] / denominator)
    return result


def build_decision(
    fixed_metrics: Mapping[str, float],
    compressed_initial_metrics: Mapping[str, float],
    best_metrics: Mapping[str, float],
    efficiency: Mapping[str, Any],
    quality_tolerance: float,
    best_epoch: int,
    alpha_std: float,
) -> dict[str, Any]:
    floor = 1.0 - float(quality_tolerance)
    ratios = metric_ratio(best_metrics, fixed_metrics)
    metric_floor_wins = sum(ratios[key] >= floor - 1e-12 for key in METRICS)
    checks = {
        "single_item_index": int(efficiency["item_index_count"]) == 1,
        "item_storage_at_most_half_of_exact_2d": float(
            efficiency["item_index_storage_ratio_vs_exact_2d"]
        ) <= 0.5 + 1e-12,
        "dot_product_dimension_at_most_half_of_exact_2d": float(
            efficiency["dot_product_dimension_ratio_vs_exact_2d"]
        ) <= 0.5 + 1e-12,
        "balanced_within_quality_floor": ratios["balanced_score"] >= floor - 1e-12,
        "at_least_three_metrics_within_quality_floor": metric_floor_wins >= 3,
        "compressed_model_improves_epoch0": float(best_metrics["balanced_score"])
        > float(compressed_initial_metrics["balanced_score"]) + 1e-12,
        "learned_checkpoint_after_epoch_zero": int(best_epoch) > 0,
        "gate_is_nonconstant": float(alpha_std) >= 1e-4,
    }
    return {
        "quality_tolerance": float(quality_tolerance),
        "quality_floor_ratio": floor,
        "metric_floor_wins": int(metric_floor_wins),
        "ratios_vs_fixed_0.5": ratios,
        "checks": checks,
        "passed_all": bool(all(checks.values())),
        "interpretation": (
            "Pass supports C²SIF as a half-dimensional, one-index alternative that preserves Fixed-0.5 quality."
            if all(checks.values())
            else "Do not evaluate test yet; inspect compression loss, alpha diagnostics, and validation quality floor."
        ),
    }


@torch.no_grad()
def heldout_diagnostics(
    model: C2SIFCompressedStudent,
    dataset: TensorDataset,
    indices: np.ndarray,
    scale0: float,
    scale3: float,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    loader = DataLoader(
        torch.utils.data.Subset(dataset, indices.tolist()),
        batch_size=batch_size,
        shuffle=False,
    )
    accum = {
        name: {
            "count": 0,
            "alpha_sum": 0.0,
            "alpha_sq_sum": 0.0,
            "shared_error": 0.0,
            "full_error": 0.0,
            "comp_abs": 0.0,
        }
        for name in STATE_NAMES
    }
    model.eval()
    for users, positives, negatives, z0, z3, states in loader:
        users = users.to(device)
        positives = positives.to(device)
        negatives = negatives.to(device)
        z0 = z0.to(device)
        z3 = z3.to(device)
        states = states.to(device)
        margin0 = z0 * scale0
        margin3 = z3 * scale3
        fusion = 0.5 * (margin0 + margin3)
        alpha = model.alpha(users)
        adaptive_target = alpha * margin0 + (1.0 - alpha) * margin3
        shared = model.shared_margin(users, positives, negatives)
        full = model.margin(users, positives, negatives)
        comp = full - shared
        for state_id, name in enumerate(STATE_NAMES):
            mask = states == state_id
            count = int(mask.sum().item())
            if count == 0:
                continue
            row = accum[name]
            row["count"] += count
            row["alpha_sum"] += float(alpha[mask].sum().item())
            row["alpha_sq_sum"] += float(alpha[mask].pow(2).sum().item())
            row["shared_error"] += float(torch.abs(shared[mask] - fusion[mask]).sum().item())
            row["full_error"] += float(torch.abs(full[mask] - adaptive_target[mask]).sum().item())
            row["comp_abs"] += float(torch.abs(comp[mask]).sum().item())

    result = {}
    for name, row in accum.items():
        count = int(row["count"])
        if count == 0:
            result[name] = {
                "count": 0,
                "mean_alpha": None,
                "std_alpha": None,
                "mean_abs_shared_vs_fixed_fusion_error": None,
                "mean_abs_full_vs_adaptive_target_error": None,
                "mean_abs_complementary_contribution": None,
            }
            continue
        mean_alpha = row["alpha_sum"] / count
        variance = max(row["alpha_sq_sum"] / count - mean_alpha * mean_alpha, 0.0)
        result[name] = {
            "count": count,
            "mean_alpha": mean_alpha,
            "std_alpha": math.sqrt(variance),
            "mean_abs_shared_vs_fixed_fusion_error": row["shared_error"] / count,
            "mean_abs_full_vs_adaptive_target_error": row["full_error"] / count,
            "mean_abs_complementary_contribution": row["comp_abs"] / count,
        }

    all_alpha = model.all_alpha().detach().cpu().numpy()
    lower = 0.5 - model.alpha_range
    upper = 0.5 + model.alpha_range
    result["all_users_alpha"] = {
        "count": int(all_alpha.size),
        "mean": float(all_alpha.mean()),
        "std": float(all_alpha.std()),
        "min": float(all_alpha.min()),
        "max": float(all_alpha.max()),
        "lower_bound": float(lower),
        "upper_bound": float(upper),
        "near_lower_bound_rate": float(np.mean(all_alpha <= lower + 1e-3)),
        "near_upper_bound_rate": float(np.mean(all_alpha >= upper - 1e-3)),
    }
    shared_basis = F.normalize(model.shared_basis, dim=1, eps=1e-8)
    comp_basis = F.normalize(model.comp_basis, dim=1, eps=1e-8)
    cosine = torch.abs(shared_basis @ comp_basis.T)
    result["subspace"] = {
        "orthogonality_loss": float(model.subspace_orthogonality().cpu()),
        "mean_abs_cosine": float(cosine.mean().cpu()),
        "max_abs_cosine": float(cosine.max().cpu()),
    }
    return result


def train_stage5(
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    user_a3: np.ndarray,
    item_a3: np.ndarray,
    dataset: TensorDataset,
    train_indices: np.ndarray,
    holdout_indices: np.ndarray,
    valid_user_items_dict: Mapping[int, Iterable[int]],
    valid_mask_user_items_dict: Mapping[int, Iterable[int]],
    scale0: float,
    scale3: float,
    device: torch.device,
    target_dim: int,
    rank: int,
    alpha_range: float,
    epochs: int,
    batch_size: int,
    eval_batch_size: int,
    lr: float,
    bpr_weight: float,
    fusion_preserve_weight: float,
    comp_kd_weight: float,
    gate_dominant_weight: float,
    gate_stable_weight: float,
    comp_zero_weight: float,
    orth_weight: float,
    shared_anchor_weight: float,
    comp_anchor_weight: float,
    gate_anchor_weight: float,
    patience: int,
    seed: int,
) -> tuple[C2SIFCompressedStudent, dict[str, Any]]:
    s2.set_seed(seed)
    model = C2SIFCompressedStudent(
        user_a0=user_a0,
        item_a0=item_a0,
        user_a3=user_a3,
        item_a3=item_a3,
        target_dim=target_dim,
        rank=rank,
        alpha_range=alpha_range,
        seed=seed,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        torch.utils.data.Subset(dataset, train_indices.tolist()),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    with torch.no_grad():
        initial_user, initial_item = model.initial_compressed_embeddings()
        initial_metrics = s2.evaluate_embeddings(
            initial_user,
            initial_item,
            valid_user_items_dict,
            valid_mask_user_items_dict,
            device,
            eval_batch_size,
        )

    best_score = float(initial_metrics["balanced_score"])
    best_epoch = 0
    best_metrics = copy.deepcopy(initial_metrics)
    best_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
    history = []
    patience_count = 0

    for epoch in range(1, epochs + 1):
        model.train()
        sums = {
            "total": 0.0,
            "bpr": 0.0,
            "fusion_preserve": 0.0,
            "comp_kd": 0.0,
            "gate_dominant": 0.0,
            "gate_stable": 0.0,
            "comp_zero": 0.0,
            "orth": 0.0,
            "shared_anchor": 0.0,
            "comp_anchor": 0.0,
            "gate_anchor": 0.0,
            "alpha_mean": 0.0,
            "alpha_std": 0.0,
        }
        batches = 0
        for users, positives, negatives, z0, z3, states in loader:
            users = users.to(device)
            positives = positives.to(device)
            negatives = negatives.to(device)
            z0 = z0.to(device)
            z3 = z3.to(device)
            states = states.to(device)
            margin0 = z0 * scale0
            margin3 = z3 * scale3
            alpha = model.alpha(users)
            shared_margin = model.shared_margin(users, positives, negatives)
            full_margin = model.margin(users, positives, negatives)
            losses = stage5_losses(
                shared_margin,
                full_margin,
                margin0,
                margin3,
                states,
                alpha,
                alpha_range=alpha_range,
            )
            bpr = F.softplus(-full_margin).mean()
            orth = model.subspace_orthogonality()
            shared_anchor, comp_anchor, gate_anchor = model.selected_anchor(
                users, positives, negatives
            )
            total = (
                bpr_weight * bpr
                + fusion_preserve_weight * losses["fusion_preserve"]
                + comp_kd_weight * losses["complementary_kd"]
                + gate_dominant_weight * losses["gate_dominant"]
                + gate_stable_weight * losses["gate_stable"]
                + comp_zero_weight * losses["complementary_zero"]
                + orth_weight * orth
                + shared_anchor_weight * shared_anchor
                + comp_anchor_weight * comp_anchor
                + gate_anchor_weight * gate_anchor
            )
            if not bool(torch.isfinite(total)):
                raise FloatingPointError("Non-finite Stage-5 loss at epoch {}".format(epoch))
            optimizer.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            sums["total"] += float(total.detach().cpu())
            sums["bpr"] += float(bpr.detach().cpu())
            sums["fusion_preserve"] += float(losses["fusion_preserve"].detach().cpu())
            sums["comp_kd"] += float(losses["complementary_kd"].detach().cpu())
            sums["gate_dominant"] += float(losses["gate_dominant"].detach().cpu())
            sums["gate_stable"] += float(losses["gate_stable"].detach().cpu())
            sums["comp_zero"] += float(losses["complementary_zero"].detach().cpu())
            sums["orth"] += float(orth.detach().cpu())
            sums["shared_anchor"] += float(shared_anchor.detach().cpu())
            sums["comp_anchor"] += float(comp_anchor.detach().cpu())
            sums["gate_anchor"] += float(gate_anchor.detach().cpu())
            sums["alpha_mean"] += float(alpha.mean().detach().cpu())
            sums["alpha_std"] += float(alpha.std(unbiased=False).detach().cpu())
            batches += 1

        model.eval()
        with torch.no_grad():
            user_embedding, item_embedding = model.full_embeddings()
            metrics = s2.evaluate_embeddings(
                user_embedding,
                item_embedding,
                valid_user_items_dict,
                valid_mask_user_items_dict,
                device,
                eval_batch_size,
            )
            all_alpha = model.all_alpha()
        row = {"epoch": epoch}
        for key, value in sums.items():
            row["train_{}".format(key)] = value / max(batches, 1)
        row["all_user_alpha_mean"] = float(all_alpha.mean().cpu())
        row["all_user_alpha_std"] = float(all_alpha.std(unbiased=False).cpu())
        row["all_user_alpha_min"] = float(all_alpha.min().cpu())
        row["all_user_alpha_max"] = float(all_alpha.max().cpu())
        row.update(metrics)
        history.append(row)
        print("C2SIF_STAGE5_EPOCH = {}".format(json.dumps(row, ensure_ascii=False)), flush=True)

        score = float(metrics["balanced_score"])
        if score > best_score + 1e-12:
            best_score = score
            best_epoch = epoch
            best_metrics = copy.deepcopy(metrics)
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                break

    model.load_state_dict(best_state)
    diagnostics = heldout_diagnostics(
        model=model,
        dataset=dataset,
        indices=holdout_indices,
        scale0=scale0,
        scale3=scale3,
        device=device,
        batch_size=batch_size,
    )
    return model, {
        "method": "c2sif_complementarity_conditioned_compressed_single_index",
        "initial_compressed_metrics": initial_metrics,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "heldout_diagnostics": diagnostics,
        "history": history,
    }


def discover_stage2_result(project_root: Path, dataset: str, seed: int) -> Path:
    candidates = [
        project_root / "formal_c2drec_stage2b_results" / "kd02" / dataset / "seed{}".format(seed) / "c2drec_stage2_smoke.json",
        project_root / "formal_c2drec_stage2_results" / dataset / "seed{}".format(seed) / "c2drec_stage2_smoke.json",
        project_root / "formal_c2drec_stage2_results" / dataset / "seed{}".format(seed) / "c2drec_stage2_formal.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("Could not find Stage-2 result. Pass --stage2_result explicitly.")


def run_selftest() -> None:
    user_a0 = np.array([[1.0, 2.0], [0.5, -1.0], [1.2, 0.3]], dtype=np.float32)
    item_a0 = np.array([[2.0, 0.0], [1.0, 1.0], [0.2, -0.7]], dtype=np.float32)
    user_a3 = np.array([[0.0, 1.0], [2.0, 1.0], [-0.5, 0.8]], dtype=np.float32)
    item_a3 = np.array([[1.0, 3.0], [-1.0, 2.0], [0.6, 0.4]], dtype=np.float32)

    exact_user, exact_item = exact_fusion_embeddings(user_a0, item_a0, user_a3, item_a3)
    actual = torch.from_numpy(exact_user) @ torch.from_numpy(exact_item).T
    expected = 0.5 * (
        torch.from_numpy(user_a0) @ torch.from_numpy(item_a0).T
        + torch.from_numpy(user_a3) @ torch.from_numpy(item_a3).T
    )
    assert torch.allclose(actual, expected, atol=1e-6)

    model = C2SIFCompressedStudent(
        user_a0, item_a0, user_a3, item_a3,
        target_dim=2, rank=1, alpha_range=0.15, seed=7,
    )
    alpha = model.all_alpha()
    assert torch.allclose(alpha, torch.full_like(alpha, 0.5), atol=1e-7)
    full_user, full_item = model.full_embeddings()
    initial_user, initial_item = model.initial_compressed_embeddings()
    assert torch.allclose(full_user, initial_user, atol=1e-6)
    assert torch.allclose(full_item, initial_item, atol=1e-6)

    shared = torch.tensor([0.8, 1.0, 0.9, -0.2], requires_grad=True)
    full = torch.tensor([0.82, 1.1, 0.75, -0.15], requires_grad=True)
    margin0 = torch.tensor([0.8, 1.4, 0.5, -0.2])
    margin3 = torch.tensor([0.82, 0.6, 1.3, -0.1])
    states = torch.tensor([0, 1, 2, 3])
    alpha_loss = torch.tensor([0.5, 0.62, 0.38, 0.5], requires_grad=True)
    losses = stage5_losses(shared, full, margin0, margin3, states, alpha_loss)
    total = sum(losses.values())
    total.backward()
    assert torch.isfinite(total)
    assert alpha_loss.grad is not None

    report = efficiency_report(10, 20, teacher_dim=2, target_dim=2)
    assert math.isclose(report["item_index_storage_ratio_vs_exact_2d"], 0.5)
    print("C2SIF_STAGE5_SELFTEST = PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("selftest", "smoke", "formal"), default="smoke")
    parser.add_argument("--dataset", choices=("sports", "clothing", "baby"), default="sports")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--stage2_result", default=None)
    parser.add_argument("--target_dim", type=int, default=None)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha_range", type=float, default=0.15)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--bpr_weight", type=float, default=1.0)
    parser.add_argument("--fusion_preserve_weight", type=float, default=0.50)
    parser.add_argument("--comp_kd_weight", type=float, default=0.20)
    parser.add_argument("--gate_dominant_weight", type=float, default=0.10)
    parser.add_argument("--gate_stable_weight", type=float, default=0.10)
    parser.add_argument("--comp_zero_weight", type=float, default=0.10)
    parser.add_argument("--orth_weight", type=float, default=0.01)
    parser.add_argument("--shared_anchor_weight", type=float, default=1e-4)
    parser.add_argument("--comp_anchor_weight", type=float, default=5e-4)
    parser.add_argument("--gate_anchor_weight", type=float, default=1e-4)
    parser.add_argument("--quality_tolerance", type=float, default=0.005)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--output_dir", default="formal_c2sif_stage5_results/dim1x")
    args = parser.parse_args()

    if args.mode == "selftest":
        run_selftest()
        return

    defaults = {
        "smoke": {"max_samples": 15000, "epochs": 6},
        "formal": {"max_samples": 30000, "epochs": 12},
    }
    max_samples = args.max_samples or defaults[args.mode]["max_samples"]
    epochs = args.epochs or defaults[args.mode]["epochs"]
    if not 0.0 < args.quality_tolerance < 0.1:
        raise ValueError("quality_tolerance must be in (0, 0.1)")

    project_root = Path(args.project_root).resolve()
    stage2_path = (
        Path(args.stage2_result).resolve()
        if args.stage2_result
        else discover_stage2_result(project_root, args.dataset, args.seed)
    )
    with stage2_path.open("r", encoding="utf-8") as handle:
        stage2 = json.load(handle)
    if stage2.get("dataset") != args.dataset or int(stage2.get("seed")) != args.seed:
        raise ValueError("Stage-2 result dataset/seed does not match requested run")

    delta = float(stage2["config"]["delta"])
    pool_size = int(stage2["config"]["pool_size"])
    holdout_rate = float(stage2["config"]["holdout_rate"])
    a0_path = stage2["a0_path"]
    a3_path = stage2["a3_path"]

    from MITRec.load_data import load_data
    from formal_dynamic_gate_fusion_v4_complementary import load_embeddings

    print("=" * 100)
    print("C²SIF Stage-5: Complementarity-Conditioned Compressed Single-Index Fusion")
    print("=" * 100)
    print("dataset =", args.dataset)
    print("seed =", args.seed)
    print("stage2_result =", str(stage2_path))
    print("a0_path =", a0_path)
    print("a3_path =", a3_path)
    print("TRAIN/VALIDATION ONLY; TEST TARGETS AND TEST MASKS ARE NOT USED.", flush=True)

    user_a0, item_a0 = load_embeddings(a0_path)
    user_a3, item_a3 = load_embeddings(a3_path)
    user_a0 = np.asarray(user_a0, dtype=np.float32)
    item_a0 = np.asarray(item_a0, dtype=np.float32)
    user_a3 = np.asarray(user_a3, dtype=np.float32)
    item_a3 = np.asarray(item_a3, dtype=np.float32)
    _validate_teacher_shapes(user_a0, item_a0, user_a3, item_a3)

    loaded = load_data(args.dataset)
    train_edges = loaded[0]
    train_user_items_dict = loaded[3]
    valid_user_items_dict = loaded[5]
    valid_mask_user_items_dict = loaded[6]
    num_users = int(loaded[9])
    num_items = int(loaded[10])
    if user_a0.shape[0] != num_users or item_a0.shape[0] != num_items:
        raise ValueError("Embedding counts do not match dataset")

    teacher_dim = int(user_a0.shape[1])
    target_dim = int(args.target_dim or teacher_dim)
    if target_dim != teacher_dim:
        print("WARNING: primary protocol uses target_dim == teacher_dim; requested", target_dim)

    samples = s2.build_hard_union_samples(
        np.asarray(train_edges, dtype=np.int64),
        train_user_items_dict,
        num_users,
        num_items,
        user_a0,
        item_a0,
        user_a3,
        item_a3,
        max_samples=max_samples,
        pool_size=pool_size,
        chunk_size=512,
        seed=args.seed,
        delta=delta,
    )
    torch_dataset = TensorDataset(
        torch.from_numpy(samples.users).long(),
        torch.from_numpy(samples.positives).long(),
        torch.from_numpy(samples.negatives).long(),
        torch.from_numpy(samples.z0).float(),
        torch.from_numpy(samples.z3).float(),
        torch.from_numpy(samples.states).long(),
    )
    rng = np.random.default_rng(args.seed + 1009)
    order = rng.permutation(len(torch_dataset))
    holdout_count = max(1, int(round(len(torch_dataset) * holdout_rate)))
    holdout_indices = order[:holdout_count]
    train_indices = order[holdout_count:]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    exact_user, exact_item = exact_fusion_embeddings(user_a0, item_a0, user_a3, item_a3)
    fixed_metrics = s2.evaluate_embeddings(
        torch.from_numpy(exact_user),
        torch.from_numpy(exact_item),
        valid_user_items_dict,
        valid_mask_user_items_dict,
        device,
        args.eval_batch_size,
    )
    a0_metrics = s2.evaluate_embeddings(
        torch.from_numpy(user_a0),
        torch.from_numpy(item_a0),
        valid_user_items_dict,
        valid_mask_user_items_dict,
        device,
        args.eval_batch_size,
    )
    a3_metrics = s2.evaluate_embeddings(
        torch.from_numpy(user_a3),
        torch.from_numpy(item_a3),
        valid_user_items_dict,
        valid_mask_user_items_dict,
        device,
        args.eval_batch_size,
    )

    model, summary = train_stage5(
        user_a0=user_a0,
        item_a0=item_a0,
        user_a3=user_a3,
        item_a3=item_a3,
        dataset=torch_dataset,
        train_indices=train_indices,
        holdout_indices=holdout_indices,
        valid_user_items_dict=valid_user_items_dict,
        valid_mask_user_items_dict=valid_mask_user_items_dict,
        scale0=samples.scale0,
        scale3=samples.scale3,
        device=device,
        target_dim=target_dim,
        rank=args.rank,
        alpha_range=args.alpha_range,
        epochs=epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        lr=args.lr,
        bpr_weight=args.bpr_weight,
        fusion_preserve_weight=args.fusion_preserve_weight,
        comp_kd_weight=args.comp_kd_weight,
        gate_dominant_weight=args.gate_dominant_weight,
        gate_stable_weight=args.gate_stable_weight,
        comp_zero_weight=args.comp_zero_weight,
        orth_weight=args.orth_weight,
        shared_anchor_weight=args.shared_anchor_weight,
        comp_anchor_weight=args.comp_anchor_weight,
        gate_anchor_weight=args.gate_anchor_weight,
        patience=args.patience,
        seed=args.seed,
    )

    efficiency = efficiency_report(
        num_users=num_users,
        num_items=num_items,
        teacher_dim=teacher_dim,
        target_dim=target_dim,
    )
    alpha_std = float(summary["heldout_diagnostics"]["all_users_alpha"]["std"])
    decision = build_decision(
        fixed_metrics=fixed_metrics,
        compressed_initial_metrics=summary["initial_compressed_metrics"],
        best_metrics=summary["best_metrics"],
        efficiency=efficiency,
        quality_tolerance=args.quality_tolerance,
        best_epoch=summary["best_epoch"],
        alpha_std=alpha_std,
    )

    config = {
        "target_dim": target_dim,
        "teacher_dim": teacher_dim,
        "rank": args.rank,
        "alpha_range": args.alpha_range,
        "delta": delta,
        "pool_size": pool_size,
        "max_samples": max_samples,
        "epochs": epochs,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "lr": args.lr,
        "bpr_weight": args.bpr_weight,
        "fusion_preserve_weight": args.fusion_preserve_weight,
        "comp_kd_weight": args.comp_kd_weight,
        "gate_dominant_weight": args.gate_dominant_weight,
        "gate_stable_weight": args.gate_stable_weight,
        "comp_zero_weight": args.comp_zero_weight,
        "orth_weight": args.orth_weight,
        "shared_anchor_weight": args.shared_anchor_weight,
        "comp_anchor_weight": args.comp_anchor_weight,
        "gate_anchor_weight": args.gate_anchor_weight,
        "quality_tolerance": args.quality_tolerance,
        "holdout_rate": holdout_rate,
    }
    result = {
        "mode": args.mode,
        "dataset": args.dataset,
        "seed": args.seed,
        "stage2_result": str(stage2_path),
        "a0_path": a0_path,
        "a3_path": a3_path,
        "protocol": {
            "checkpoint_selection": "validation balanced_score",
            "test_usage": "not used",
            "primary_objective": "quality within 0.5% of Fixed-0.5 with half-dimensional one-index retrieval",
        },
        "config": config,
        "state_distribution": state_distribution(samples.states),
        "teacher_scales": {"a0": samples.scale0, "a3": samples.scale3},
        "validation_baselines": {
            "a0": a0_metrics,
            "a3": a3_metrics,
            "fixed_0.5_exact_2d": fixed_metrics,
        },
        "stage5": summary,
        "stage5_minus_fixed_0.5": metric_delta(summary["best_metrics"], fixed_metrics),
        "stage5_ratio_vs_fixed_0.5": metric_ratio(summary["best_metrics"], fixed_metrics),
        "stage5_minus_compressed_epoch0": metric_delta(
            summary["best_metrics"], summary["initial_compressed_metrics"]
        ),
        "efficiency": efficiency,
        "decision": decision,
    }

    out_dir = Path(args.output_dir) / args.dataset / "seed{}".format(args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "c2sif_stage5_{}.json".format(args.mode)
    model_path = out_dir / "c2sif_stage5_{}_student.pt".format(args.mode)
    result_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with torch.no_grad():
        deploy_user, deploy_item = model.full_embeddings()
    torch.save(
        {
            "model_state_dict": {
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            },
            "deploy_user_embeddings": deploy_user.detach().cpu(),
            "deploy_item_embeddings": deploy_item.detach().cpu(),
            "config": config,
            "best_epoch": summary["best_epoch"],
            "best_metrics": summary["best_metrics"],
            "efficiency": efficiency,
        },
        model_path,
    )

    print("C2SIF_STAGE5_FIXED_0.5 =", json.dumps(fixed_metrics, ensure_ascii=False), flush=True)
    print("C2SIF_STAGE5_COMPRESSED_EPOCH0 =", json.dumps(summary["initial_compressed_metrics"], ensure_ascii=False), flush=True)
    print("C2SIF_STAGE5_BEST =", json.dumps({
        "best_epoch": summary["best_epoch"],
        "best_metrics": summary["best_metrics"],
    }, ensure_ascii=False), flush=True)
    print("C2SIF_STAGE5_MINUS_FIXED_0.5 =", json.dumps(result["stage5_minus_fixed_0.5"], ensure_ascii=False), flush=True)
    print("C2SIF_STAGE5_MINUS_COMPRESSED_EPOCH0 =", json.dumps(result["stage5_minus_compressed_epoch0"], ensure_ascii=False), flush=True)
    print("C2SIF_STAGE5_ALPHA =", json.dumps(summary["heldout_diagnostics"]["all_users_alpha"], ensure_ascii=False), flush=True)
    print("C2SIF_STAGE5_EFFICIENCY =", json.dumps(efficiency, ensure_ascii=False), flush=True)
    print("C2SIF_STAGE5_DECISION =", json.dumps(decision, ensure_ascii=False), flush=True)
    print("RESULT_SAVED =", str(result_path), flush=True)
    print("MODEL_SAVED =", str(model_path), flush=True)


if __name__ == "__main__":
    main()
