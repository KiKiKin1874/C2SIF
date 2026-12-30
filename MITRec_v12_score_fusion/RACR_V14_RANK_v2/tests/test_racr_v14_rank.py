from __future__ import annotations

import math

import numpy as np
import torch

from racr_v14_rank_core import (
    candidate_weighted_bce_loss,
    multi_negative_pairwise_loss,
    compute_v14_rank_objective,
    rank_checkpoint_score,
    choose_best_rank_checkpoint,
)


def _base_tensors():
    logits = torch.tensor(
        [[3.0, -2.0, -1.0, -9.0], [0.5, 0.1, -0.2, -9.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    utilities = torch.tensor(
        [[1.0, 0.0, -0.2, 0.0], [0.0, 0.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    mask = torch.tensor(
        [[True, True, True, False], [True, True, True, False]],
        dtype=torch.bool,
    )
    return logits, utilities, mask


def test_candidate_bce_uses_only_positive_users_and_ignores_padding():
    good, utilities, mask = _base_tensors()
    bad = good.detach().clone()
    bad[0] = torch.tensor([-3.0, 2.0, 1.0, 99.0])
    bad.requires_grad_(True)

    good_loss = candidate_weighted_bce_loss(
        good, utilities, mask, positive_weight=20.0
    )
    bad_loss = candidate_weighted_bce_loss(
        bad, utilities, mask, positive_weight=20.0
    )
    assert torch.isfinite(good_loss)
    assert good_loss < bad_loss

    changed_noop = good.detach().clone()
    changed_noop[1, :3] = torch.tensor([100.0, -100.0, 50.0])
    changed_noop[0, 3] = 1234.0
    changed_noop.requires_grad_(True)
    changed_loss = candidate_weighted_bce_loss(
        changed_noop, utilities, mask, positive_weight=20.0
    )
    assert torch.allclose(good_loss, changed_loss, atol=1e-7)


def test_pairwise_loss_decreases_when_positive_outranks_negatives():
    utilities = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    mask = torch.ones_like(utilities, dtype=torch.bool)
    good = torch.tensor([[3.0, 0.5, 0.0, -0.5]], requires_grad=True)
    bad = torch.tensor([[-2.0, 1.0, 0.5, 0.0]], requires_grad=True)

    good_loss = multi_negative_pairwise_loss(
        good,
        utilities,
        mask,
        margin=0.5,
        hard_negative_count=3,
        random_negative_count=0,
    )
    bad_loss = multi_negative_pairwise_loss(
        bad,
        utilities,
        mask,
        margin=0.5,
        hard_negative_count=3,
        random_negative_count=0,
    )
    assert good_loss < bad_loss


def test_combined_objective_pushes_positive_up_and_negatives_down():
    logits, utilities, mask = _base_tensors()
    losses = compute_v14_rank_objective(
        logits,
        utilities,
        mask,
        positive_weight=20.0,
        margin=0.5,
        hard_negative_count=2,
        random_negative_count=0,
        bce_weight=1.0,
        pairwise_weight=1.0,
        listwise_weight=0.2,
    )
    losses["total"].backward()
    assert logits.grad is not None
    assert logits.grad[0, 0] < 0  # gradient descent raises the positive logit
    assert logits.grad[0, 1] > 0  # gradient descent lowers negative logits
    assert logits.grad[0, 2] > 0
    assert torch.all(logits.grad[1] == 0)  # NO_OP user is excluded from Rank
    assert logits.grad[0, 3] == 0  # padding is excluded


def test_no_positive_user_returns_differentiable_zero():
    logits = torch.randn(2, 4, requires_grad=True)
    utilities = torch.zeros(2, 4)
    mask = torch.ones(2, 4, dtype=torch.bool)
    losses = compute_v14_rank_objective(
        logits,
        utilities,
        mask,
        positive_weight=20.0,
        margin=0.5,
        hard_negative_count=2,
        random_negative_count=2,
        bce_weight=1.0,
        pairwise_weight=1.0,
        listwise_weight=0.2,
    )
    assert losses["total"].item() == 0.0
    losses["total"].backward()
    assert torch.all(logits.grad == 0)


def test_rank_checkpoint_score_and_selection_use_all_four_metrics():
    weak = {
        "epoch": 1,
        "candidate_top1": 0.03,
        "candidate_top5": 0.12,
        "candidate_top10": 0.23,
        "candidate_mrr": 0.10,
        "dev_total_loss": 4.0,
    }
    balanced = {
        "epoch": 2,
        "candidate_top1": 0.04,
        "candidate_top5": 0.16,
        "candidate_top10": 0.28,
        "candidate_mrr": 0.12,
        "dev_total_loss": 4.2,
    }
    assert rank_checkpoint_score(balanced) > rank_checkpoint_score(weak)
    selected = choose_best_rank_checkpoint([weak, balanced])
    assert selected["epoch"] == 2
    expected = (0.04 * 0.16 * 0.28 * 0.12) ** 0.25
    assert math.isclose(selected["rank_checkpoint_score"], expected, rel_tol=1e-7)

from pathlib import Path

from racr_v12_core import ListRecord, V12_FEATURE_NAMES
from train_racr_v14_rank import train_v14_rank_model


def _make_record(user_id: int, positive: bool) -> ListRecord:
    utilities = np.asarray(
        [1.0, 0.0, 0.0, 0.0] if positive else [0.0, 0.0, 0.0, 0.0],
        dtype=np.float32,
    )
    features = np.zeros((4, len(V12_FEATURE_NAMES)), dtype=np.float32)
    features[:, 0] = 2.0 if positive else -2.0
    if positive:
        features[0, 1] = 4.0
        features[1:, 1] = -2.0
    return ListRecord(
        user_id=user_id,
        candidate_ids=np.asarray([100, 101, 102, 103], dtype=np.int64),
        candidate_features=features,
        candidate_utilities=utilities,
        candidate_a3_ranks=np.asarray([1, 2, 3, 4], dtype=np.int64),
        candidate_boundary_gaps=np.asarray([0.1, 0.2, 0.3, 0.4], dtype=np.float32),
        target_action=1 if positive else 0,
        targets=np.asarray([7], dtype=np.int64),
        base_top20=np.arange(20, dtype=np.int64),
        a3_top20=np.arange(20, 40, dtype=np.int64),
        static_top20=np.arange(40, 60, dtype=np.int64),
    )


def test_rank_only_training_saves_best_checkpoint_and_never_updates_gate(tmp_path: Path):
    torch.set_num_threads(1)
    records = [_make_record(i, i % 2 == 0) for i in range(20)]
    path = tmp_path / "v14_rank.pt"
    model, mean, std, meta = train_v14_rank_model(
        records,
        records,
        seed=11,
        hidden_dim=16,
        embedding_dim=8,
        dropout=0.0,
        lr=0.01,
        weight_decay=0.0,
        epochs=2,
        batch_size=10,
        positive_weight=20.0,
        margin=0.5,
        hard_negative_count=2,
        random_negative_count=1,
        bce_weight=1.0,
        pairwise_weight=1.0,
        listwise_weight=0.2,
        gradient_clip=5.0,
        device=torch.device("cpu"),
        checkpoint_path=path,
        quiet=True,
    )
    assert path.exists()
    assert meta["architecture"] == "independent_encoders_v14_rank_only"
    assert meta["gate_state_unchanged_during_rank_training"] is True
    assert meta["best_rank_checkpoint_row"]["rank_checkpoint_score"] >= 0
    assert len(meta["rank_history"]) == 2
    assert np.isfinite(mean).all() and np.isfinite(std).all()
    assert all(not p.requires_grad for p in model.gate_parameters())


def test_candidate_bce_is_finite_when_padding_logits_are_negative_infinity():
    logits = torch.tensor(
        [[2.0, -1.0, float("-inf")], [0.2, -0.3, float("-inf")]],
        dtype=torch.float32,
        requires_grad=True,
    )
    utilities = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float32
    )
    mask = torch.tensor(
        [[True, True, False], [True, True, False]], dtype=torch.bool
    )

    loss = candidate_weighted_bce_loss(
        logits, utilities, mask, positive_weight=20.0
    )

    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert logits.grad[0, 2] == 0
