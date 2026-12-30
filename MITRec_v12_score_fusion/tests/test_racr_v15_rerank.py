from __future__ import annotations

import numpy as np
import pytest
import torch

from racr_v15_rerank_core import (
    TopKReranker,
    compose_topk_features,
    listwise_rerank_loss,
    rerank_metrics,
    select_topk,
)


def test_select_topk_respects_mask_and_descending_score():
    scores = torch.tensor([[0.2, 5.0, 0.8, -1.0]])
    mask = torch.tensor([[True, False, True, True]])
    idx, top_mask = select_topk(scores, mask, k=3)
    assert idx.tolist() == [[2, 0, 3]]
    assert top_mask.tolist() == [[True, True, True]]


def test_compose_topk_features_is_finite_and_has_expected_width():
    raw = torch.tensor([[[1.0, 2.0], [3.0, 5.0], [4.0, 9.0]]])
    emb = torch.tensor([[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]])
    context = torch.tensor([[0.7, 0.8, 0.9, 1.0]])
    logits = torch.tensor([[2.0, 1.0, -1.0]])
    mask = torch.tensor([[True, True, True]])
    features = compose_topk_features(raw, emb, context, logits, mask)
    # raw + raw-minus-mean + embedding + context + 6 scalar score/rank features
    assert features.shape == (1, 3, 2 + 2 + 2 + 4 + 6)
    assert torch.isfinite(features).all()


def test_listwise_loss_rewards_positive_candidate():
    utilities = torch.tensor([[1.0, 0.0, 0.0]])
    mask = torch.tensor([[True, True, True]])
    good = torch.tensor([[3.0, 0.0, -1.0]], requires_grad=True)
    bad = torch.tensor([[-1.0, 3.0, 0.0]], requires_grad=True)
    good_loss = listwise_rerank_loss(good, utilities, mask)
    bad_loss = listwise_rerank_loss(bad, utilities, mask)
    assert good_loss < bad_loss
    bad_loss.backward()
    assert bad.grad[0, 0] < 0
    assert bad.grad[0, 1] > 0


def test_zero_initialized_reranker_preserves_stage1_scores():
    model = TopKReranker(input_dim=14, hidden_dim=16, embedding_dim=8, dropout=0.0)
    features = torch.randn(2, 4, 14)
    mask = torch.ones(2, 4, dtype=torch.bool)
    base = torch.randn(2, 4)
    output = model(features, mask, base)
    torch.testing.assert_close(output["final_logits"], base)
    torch.testing.assert_close(output["delta_logits"], torch.zeros_like(base))


def test_rerank_metrics_reports_conditional_and_end_to_end_metrics():
    stage1_positive_ranks = np.asarray([4, 12, 1], dtype=np.int64)
    covered = np.asarray([True, False, True])
    topk_utilities = np.asarray(
        [
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    rerank_logits = np.asarray(
        [
            [0.0, 3.0, 1.0],
            [0.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    topk_mask = np.asarray(
        [[True, True, True], [False, False, False], [True, True, True]]
    )
    metrics = rerank_metrics(
        stage1_positive_ranks,
        covered,
        topk_utilities,
        rerank_logits,
        topk_mask,
    )
    assert metrics["positive_users"] == 3
    assert metrics["covered_users"] == 2
    assert metrics["conditional_top1"] == pytest.approx(1.0)
    assert metrics["candidate_top1"] == pytest.approx(2 / 3)
    assert metrics["candidate_top10"] == pytest.approx(2 / 3)
    assert metrics["candidate_mrr"] == pytest.approx((1 + 1 / 12 + 1) / 3)


def test_checkpoint_selection_prefers_balanced_reranking_metrics():
    from racr_v15_rerank_core import choose_best_rerank_checkpoint

    rows = [
        {"epoch": 1, "candidate_top1": 0.04, "candidate_top3": 0.10, "candidate_top5": 0.15, "candidate_mrr": 0.08, "dev_loss": 1.0},
        {"epoch": 2, "candidate_top1": 0.05, "candidate_top3": 0.12, "candidate_top5": 0.16, "candidate_mrr": 0.10, "dev_loss": 1.2},
    ]
    best = choose_best_rerank_checkpoint(rows)
    assert best["epoch"] == 2
    assert best["rerank_checkpoint_score"] > 0


def test_listwise_loss_ignores_padding_without_nan():
    logits = torch.tensor([[1.0, 0.0, float("-inf")]], requires_grad=True)
    utilities = torch.tensor([[1.0, 0.0, 0.0]])
    mask = torch.tensor([[True, True, False]])
    loss = listwise_rerank_loss(logits, utilities, mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad[:,:2]).all()
