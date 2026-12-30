#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pure NumPy helpers for RACR-V1.3 oracle and label diagnostics."""

from __future__ import annotations

from typing import Dict, Mapping, Optional

import numpy as np

NO_OP_ACTION = 0


def _validate_matrices(
    rank_logits: np.ndarray,
    candidate_mask: np.ndarray,
    candidate_utilities: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    logits = np.asarray(rank_logits, dtype=np.float64)
    mask = np.asarray(candidate_mask, dtype=bool)
    utilities = np.asarray(candidate_utilities, dtype=np.float64)
    if logits.shape != mask.shape or utilities.shape != mask.shape:
        raise ValueError("rank logits, candidate mask, and utilities must share shape")
    if logits.ndim != 2:
        raise ValueError("candidate matrices must be two-dimensional")
    return logits, mask, utilities


def _learned_rank_action(logits_row: np.ndarray, mask_row: np.ndarray) -> int:
    valid = np.flatnonzero(mask_row)
    if valid.size == 0:
        return NO_OP_ACTION
    best = valid[int(np.argmax(logits_row[valid]))]
    return int(best) + 1


def _oracle_rank_action(utility_row: np.ndarray, mask_row: np.ndarray) -> int:
    positive = np.flatnonzero(mask_row & (utility_row > 0.0))
    if positive.size == 0:
        return NO_OP_ACTION
    best = positive[int(np.argmax(utility_row[positive]))]
    return int(best) + 1


def build_oracle_policy_actions(
    gate_scores: np.ndarray,
    rank_logits: np.ndarray,
    candidate_mask: np.ndarray,
    candidate_utilities: np.ndarray,
    *,
    threshold: float,
) -> Dict[str, np.ndarray]:
    """Build four policies that isolate Gate and Rank errors.

    Oracle Gate intervenes iff at least one valid candidate has strictly
    positive counterfactual utility. Oracle Rank selects the valid candidate
    with maximum positive utility. For a learned-Gate false positive with no
    beneficial candidate, Oracle Rank emits NO_OP.
    """
    logits, mask, utilities = _validate_matrices(
        rank_logits, candidate_mask, candidate_utilities
    )
    scores = np.asarray(gate_scores, dtype=np.float64)
    if scores.shape != (logits.shape[0],):
        raise ValueError("gate score count does not match candidate rows")

    policies = {
        "learned_gate_learned_rank": np.zeros(len(scores), dtype=np.int64),
        "oracle_gate_learned_rank": np.zeros(len(scores), dtype=np.int64),
        "learned_gate_oracle_rank": np.zeros(len(scores), dtype=np.int64),
        "oracle_gate_oracle_rank": np.zeros(len(scores), dtype=np.int64),
    }
    for row in range(len(scores)):
        learned_gate = bool(scores[row] > float(threshold))
        oracle_action = _oracle_rank_action(utilities[row], mask[row])
        oracle_gate = oracle_action != NO_OP_ACTION
        learned_action = _learned_rank_action(logits[row], mask[row])

        if learned_gate:
            policies["learned_gate_learned_rank"][row] = learned_action
            policies["learned_gate_oracle_rank"][row] = oracle_action
        if oracle_gate:
            policies["oracle_gate_learned_rank"][row] = learned_action
            policies["oracle_gate_oracle_rank"][row] = oracle_action
    return policies


def selected_action_quality(
    actions: np.ndarray,
    candidate_utilities: np.ndarray,
    candidate_mask: np.ndarray,
) -> Dict[str, Optional[float]]:
    actions = np.asarray(actions, dtype=np.int64)
    utilities = np.asarray(candidate_utilities, dtype=np.float64)
    mask = np.asarray(candidate_mask, dtype=bool)
    if utilities.shape != mask.shape or actions.shape != (utilities.shape[0],):
        raise ValueError("actions/utilities/mask shapes are inconsistent")

    selected = 0
    positive = 0
    exact = 0
    invalid = 0
    selected_utility = []
    for row, action in enumerate(actions.tolist()):
        if action == NO_OP_ACTION:
            continue
        selected += 1
        offset = int(action) - 1
        if offset < 0 or offset >= utilities.shape[1] or not mask[row, offset]:
            invalid += 1
            continue
        value = float(utilities[row, offset])
        selected_utility.append(value)
        if value > 0.0:
            positive += 1
        valid = np.flatnonzero(mask[row])
        if valid.size and value == float(np.max(utilities[row, valid])) and value > 0.0:
            exact += 1

    return {
        "selected_candidates": int(selected),
        "invalid_selected_candidates": int(invalid),
        "selected_positive_candidates": int(positive),
        "selected_exact_best_candidates": int(exact),
        "selected_candidate_positive_precision": (
            None if selected == 0 else float(positive / selected)
        ),
        "selected_candidate_exact_precision": (
            None if selected == 0 else float(exact / selected)
        ),
        "selected_utility_mean": (
            None if not selected_utility else float(np.mean(selected_utility))
        ),
    }


def _summary(values: list[float]) -> Mapping[str, Optional[float]]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p90": None,
            "max": None,
        }
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
        "min": float(np.min(array)),
        "p25": float(np.quantile(array, 0.25)),
        "median": float(np.quantile(array, 0.50)),
        "p75": float(np.quantile(array, 0.75)),
        "p90": float(np.quantile(array, 0.90)),
        "max": float(np.max(array)),
    }


def label_learnability_statistics(
    candidate_utilities: np.ndarray,
    candidate_mask: np.ndarray,
    candidate_a3_ranks: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Summarize sparsity and ambiguity of positive candidate labels."""
    utilities = np.asarray(candidate_utilities, dtype=np.float64)
    mask = np.asarray(candidate_mask, dtype=bool)
    if utilities.shape != mask.shape or utilities.ndim != 2:
        raise ValueError("utilities and mask must be equally shaped 2-D arrays")
    ranks = None
    if candidate_a3_ranks is not None:
        ranks = np.asarray(candidate_a3_ranks, dtype=np.float64)
        if ranks.shape != utilities.shape:
            raise ValueError("candidate A3 ranks must match utilities")

    positive_counts: list[float] = []
    best_second_positive_gaps: list[float] = []
    best_nonpositive_gaps: list[float] = []
    entropies: list[float] = []
    normalized_entropies: list[float] = []
    best_a3_ranks: list[float] = []
    positive_users = 0
    single_positive_users = 0
    total_valid_candidates = 0
    total_positive_candidates = 0

    for row in range(utilities.shape[0]):
        valid = mask[row]
        total_valid_candidates += int(np.sum(valid))
        positive = valid & (utilities[row] > 0.0)
        count = int(np.sum(positive))
        total_positive_candidates += count
        if count == 0:
            continue
        positive_users += 1
        single_positive_users += int(count == 1)
        positive_counts.append(float(count))

        positive_values = np.sort(utilities[row, positive])[::-1]
        best = float(positive_values[0])
        if count >= 2:
            best_second_positive_gaps.append(best - float(positive_values[1]))

        nonpositive = valid & ~positive
        if bool(np.any(nonpositive)):
            best_nonpositive = float(np.max(utilities[row, nonpositive]))
            best_nonpositive_gaps.append(best - best_nonpositive)

        probabilities = positive_values / np.sum(positive_values)
        entropy = float(
            -np.sum(probabilities * np.log(np.clip(probabilities, 1e-12, 1.0)))
        )
        entropies.append(entropy)
        normalized_entropies.append(
            0.0 if count == 1 else float(entropy / np.log(float(count)))
        )

        if ranks is not None:
            best_mask = positive & np.isclose(utilities[row], best)
            tied_ranks = ranks[row, best_mask]
            if tied_ranks.size:
                best_a3_ranks.append(float(np.min(tied_ranks)))

    users = int(utilities.shape[0])
    return {
        "users": users,
        "positive_users": int(positive_users),
        "positive_user_rate": float(positive_users / users) if users else 0.0,
        "single_positive_users": int(single_positive_users),
        "single_positive_user_rate_among_positive": (
            None if positive_users == 0 else float(single_positive_users / positive_users)
        ),
        "valid_candidates": int(total_valid_candidates),
        "positive_candidates": int(total_positive_candidates),
        "candidate_positive_rate": (
            0.0
            if total_valid_candidates == 0
            else float(total_positive_candidates / total_valid_candidates)
        ),
        "positive_candidates_per_positive_user": _summary(positive_counts),
        "best_minus_second_positive_utility_gap": _summary(
            best_second_positive_gaps
        ),
        "best_positive_minus_best_nonpositive_utility_gap": _summary(
            best_nonpositive_gaps
        ),
        "soft_target_entropy": _summary(entropies),
        "soft_target_normalized_entropy": _summary(normalized_entropies),
        "best_candidate_a3_rank": _summary(best_a3_ranks),
    }
