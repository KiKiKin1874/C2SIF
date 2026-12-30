# -*- coding: utf-8 -*-
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_c2sif_cross_dataset_ablation import (
    build_mask_dict,
    build_user_item_dict,
    embeddings_from_factorization,
    fidelity_diagnostics,
    item_pca_embeddings,
    prepare_score_optimal_factorization,
    random_orthogonal_embeddings,
    summarize_metric_rows,
    validate_dimension_freeze,
)


def test_build_user_item_dict_deduplicates_and_sorts():
    pairs = np.asarray([
        [1, 5],
        [0, 3],
        [1, 2],
        [1, 5],
    ])
    result = build_user_item_dict(
        pairs,
        num_users=3,
        num_items=8,
    )
    assert result[0] == [3]
    assert result[1] == [2, 5]
    assert result[2] == []


def test_build_mask_dict_unions_groups():
    train = np.asarray([
        [0, 1],
        [0, 2],
        [1, 4],
    ])
    valid = np.asarray([
        [0, 3],
        [1, 4],
        [1, 5],
    ])
    result = build_mask_dict(
        [train, valid],
        num_users=2,
        num_items=7,
    )
    assert result[0] == [1, 2, 3]
    assert result[1] == [4, 5]


def test_random_projection_is_deterministic_and_same_budget():
    rng = np.random.default_rng(5)
    users = rng.normal(size=(17, 10)).astype(np.float32)
    items = rng.normal(size=(23, 10)).astype(np.float32)

    u1, i1, p1 = random_orthogonal_embeddings(
        users,
        items,
        target_dim=6,
        projection_seed=101,
        device=torch.device("cpu"),
    )
    u2, i2, p2 = random_orthogonal_embeddings(
        users,
        items,
        target_dim=6,
        projection_seed=101,
        device=torch.device("cpu"),
    )

    assert tuple(u1.shape) == (17, 6)
    assert tuple(i1.shape) == (23, 6)
    torch.testing.assert_close(u1, u2)
    torch.testing.assert_close(i1, i2)
    torch.testing.assert_close(p1, p2)

    identity = p1.T @ p1
    torch.testing.assert_close(
        identity,
        torch.eye(6),
        rtol=1e-5,
        atol=1e-5,
    )


def test_item_pca_returns_requested_dimension():
    rng = np.random.default_rng(7)
    users = rng.normal(size=(19, 12)).astype(np.float32)
    items = rng.normal(size=(29, 12)).astype(np.float32)

    compressed_users, compressed_items, metadata = (
        item_pca_embeddings(
            users,
            items,
            target_dim=7,
            device=torch.device("cpu"),
        )
    )

    assert tuple(compressed_users.shape) == (19, 7)
    assert tuple(compressed_items.shape) == (29, 7)
    assert metadata["target_dim"] == 7
    assert 0.0 <= metadata["explained_variance_ratio"] <= 1.0


def test_score_optimal_full_rank_reconstructs_scores():
    rng = np.random.default_rng(11)
    users = rng.normal(size=(21, 8)).astype(np.float32)
    items = rng.normal(size=(25, 8)).astype(np.float32)

    factors = prepare_score_optimal_factorization(
        users,
        items,
        torch.device("cpu"),
    )
    compressed_users, compressed_items = (
        embeddings_from_factorization(
            factors,
            target_dim=8,
        )
    )

    exact = torch.from_numpy(users) @ torch.from_numpy(items).T
    reconstructed = compressed_users @ compressed_items.T

    torch.testing.assert_close(
        exact,
        reconstructed,
        rtol=3e-4,
        atol=3e-4,
    )


def test_fidelity_is_perfect_for_identical_embeddings():
    rng = np.random.default_rng(13)
    users = rng.normal(size=(20, 9)).astype(np.float32)
    items = rng.normal(size=(30, 9)).astype(np.float32)

    user_tensor = torch.from_numpy(users)
    item_tensor = torch.from_numpy(items)

    result = fidelity_diagnostics(
        user_tensor,
        item_tensor,
        user_tensor,
        item_tensor,
        sample_users=np.arange(12),
        sample_items=np.arange(20),
        topk=5,
    )

    assert (
        result[
            "row_centered_relative_frobenius_error"
        ]
        < 1e-7
    )
    assert result["top5_overlap"] == 1.0


def test_summarize_metric_rows():
    rows = [
        {
            "recall@10": 0.1,
            "recall@20": 0.2,
            "ndcg@10": 0.3,
            "ndcg@20": 0.4,
            "balanced_score": 0.25,
        },
        {
            "recall@10": 0.2,
            "recall@20": 0.3,
            "ndcg@10": 0.4,
            "ndcg@20": 0.5,
            "balanced_score": 0.35,
        },
    ]
    result = summarize_metric_rows(rows)
    assert abs(
        result["balanced_score"]["mean"] - 0.3
    ) < 1e-12


def test_validate_dimension_freeze_accepts_expected_entries(tmp_path):
    path = tmp_path / "freeze.json"
    path.write_text(
        json.dumps({
            "selection_source": "validation_only",
            "frozen_datasets": {
                "sports": {
                    "selected_dimension": 288,
                    "exact_dimension": 384,
                },
                "baby": {
                    "selected_dimension": 320,
                    "exact_dimension": 512,
                },
                "clothing": {
                    "selected_dimension": 384,
                    "exact_dimension": 512,
                },
            },
        }),
        encoding="utf-8",
    )

    result = validate_dimension_freeze(path)

    assert result["baby"]["selected_dimension"] == 320
    assert result["clothing"]["selected_dimension"] == 384
