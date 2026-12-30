
import numpy as np

from racr_v13_oracle_diagnostics_core import (
    build_oracle_policy_actions,
    label_learnability_statistics,
    selected_action_quality,
)


def test_build_oracle_policies_separates_gate_and_rank_errors():
    gate_scores = np.array([0.9, 0.8, 0.1, 0.9])
    rank_logits = np.array([
        [0.1, 0.9, -1.0],
        [0.8, 0.2, -1.0],
        [0.1, 0.7, -1.0],
        [0.3, 0.2, -1.0],
    ])
    mask = np.array([
        [True, True, False],
        [True, True, False],
        [True, True, False],
        [True, True, False],
    ])
    utilities = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 3.0, 0.0],
        [0.0, 0.0, 0.0],
    ])

    policies = build_oracle_policy_actions(
        gate_scores, rank_logits, mask, utilities, threshold=0.5
    )

    assert policies["learned_gate_learned_rank"].tolist() == [2, 1, 0, 1]
    assert policies["oracle_gate_learned_rank"].tolist() == [2, 1, 2, 0]
    assert policies["learned_gate_oracle_rank"].tolist() == [1, 2, 0, 0]
    assert policies["oracle_gate_oracle_rank"].tolist() == [1, 2, 2, 0]


def test_selected_action_quality_counts_positive_and_exact_best():
    actions = np.array([1, 2, 0, 1])
    utilities = np.array([
        [1.0, 0.0],
        [0.5, 2.0],
        [1.0, 0.0],
        [0.0, -1.0],
    ])
    mask = np.ones_like(utilities, dtype=bool)

    result = selected_action_quality(actions, utilities, mask)

    assert result["selected_candidates"] == 3
    assert result["selected_positive_candidates"] == 2
    assert result["selected_exact_best_candidates"] == 2
    assert result["selected_candidate_positive_precision"] == 2 / 3
    assert result["selected_candidate_exact_precision"] == 2 / 3


def test_label_statistics_expose_sparse_and_ambiguous_positive_sets():
    utilities = np.array([
        [1.0, 0.0, -1.0],
        [1.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
    ])
    mask = np.ones_like(utilities, dtype=bool)
    a3_ranks = np.array([
        [4, 5, 6],
        [9, 2, 8],
        [1, 2, 3],
    ])

    result = label_learnability_statistics(utilities, mask, a3_ranks)

    assert result["users"] == 3
    assert result["positive_users"] == 2
    assert result["positive_user_rate"] == 2 / 3
    assert result["single_positive_user_rate_among_positive"] == 0.5
    assert result["positive_candidates_per_positive_user"]["mean"] == 1.5
    assert result["best_candidate_a3_rank"]["min"] == 2.0
    assert result["best_candidate_a3_rank"]["max"] == 4.0
    assert result["soft_target_entropy"]["mean"] > 0.0
