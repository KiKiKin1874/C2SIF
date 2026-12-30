#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent-encoder frozen-rank router for the RACR-V1.3F ablation.

V1.3F changes only representation sharing and training flow:
1. the rank branch owns a private encoder and rank head;
2. the gate branch owns a private encoder and gate head;
3. the best rank checkpoint is restored and frozen before gate training.

Candidate generation, labels, listwise loss, hard-negative loss, gate loss,
threshold search, promotion position, and budget remain identical to V1.3.
"""

from __future__ import annotations

from typing import Dict, Iterable

import torch
import torch.nn as nn

from racr_v12_core import masked_mean_max


class IndependentFrozenRACRRouter(nn.Module):
    """Two disjoint candidate encoders for rank and gate tasks."""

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

        self.rank_encoder = self._make_encoder()
        self.gate_encoder = self._make_encoder()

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

    def _make_encoder(self) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.embedding_dim),
            nn.GELU(),
        )

    def rank_parameters(self) -> Iterable[nn.Parameter]:
        yield from self.rank_encoder.parameters()
        yield from self.rank_head.parameters()

    def gate_parameters(self) -> Iterable[nn.Parameter]:
        yield from self.gate_encoder.parameters()
        yield from self.gate_head.parameters()

    def forward(
        self,
        candidate_features: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if candidate_features.ndim != 3:
            raise ValueError("candidate_features must be [batch, candidates, features]")
        if candidate_mask.shape != candidate_features.shape[:2]:
            raise ValueError("candidate_mask shape does not match candidate_features")

        rank_embeddings = self.rank_encoder(candidate_features)
        rank_mean, rank_maximum = masked_mean_max(rank_embeddings, candidate_mask)
        rank_context = torch.cat([rank_mean, rank_maximum], dim=-1)
        expanded_rank_context = rank_context.unsqueeze(1).expand(
            -1, rank_embeddings.shape[1], -1
        )
        rank_logits = self.rank_head(
            torch.cat([rank_embeddings, expanded_rank_context], dim=-1)
        ).squeeze(-1)
        rank_logits = rank_logits.masked_fill(~candidate_mask, float("-inf"))

        gate_embeddings = self.gate_encoder(candidate_features)
        gate_mean, gate_maximum = masked_mean_max(gate_embeddings, candidate_mask)
        gate_context = torch.cat([gate_mean, gate_maximum], dim=-1)
        gate_logits = self.gate_head(gate_context).squeeze(-1)

        return {
            "gate_logits": gate_logits,
            "rank_logits": rank_logits,
            "rank_candidate_embeddings": rank_embeddings,
            "rank_context": rank_context,
            "gate_candidate_embeddings": gate_embeddings,
            "gate_context": gate_context,
        }


def _set_parameters_trainable(parameters: Iterable[nn.Parameter], trainable: bool) -> None:
    for parameter in parameters:
        parameter.requires_grad = bool(trainable)


def set_rank_trainable(model: IndependentFrozenRACRRouter, trainable: bool) -> None:
    """Freeze or unfreeze only the rank encoder and rank head."""
    _set_parameters_trainable(model.rank_parameters(), trainable)


def set_gate_branch_trainable(
    model: IndependentFrozenRACRRouter, trainable: bool
) -> None:
    """Freeze or unfreeze only the gate encoder and gate head."""
    _set_parameters_trainable(model.gate_parameters(), trainable)


def clone_rank_state(model: IndependentFrozenRACRRouter) -> Dict[str, torch.Tensor]:
    """Return a CPU copy of all rank-branch tensors for equality checks."""
    state = {}
    for prefix, module in (
        ("rank_encoder", model.rank_encoder),
        ("rank_head", model.rank_head),
    ):
        for name, value in module.state_dict().items():
            state[f"{prefix}.{name}"] = value.detach().cpu().clone()
    return state


def rank_states_equal(
    first: Dict[str, torch.Tensor], second: Dict[str, torch.Tensor]
) -> bool:
    if set(first) != set(second):
        return False
    return all(torch.equal(first[key], second[key]) for key in first)
