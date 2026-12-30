from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from racr_v12_core import ListRecord, V12_FEATURE_NAMES, pad_list_records

from racr_v13_core import (
    HierarchicalRACRRouter,
    apply_gate_and_rank,
    binary_average_precision,
    binary_roc_auc,
    candidate_ranking_diagnostics,
    compute_gate_pos_weight,
    compute_hierarchical_objective,
    compute_task_score,
    hard_negative_margin_loss,
    intervention_rate_threshold,
    masked_utility_soft_targets,
    rank_listwise_loss,
    set_gate_trainable,
)
from formal_racr_v13 import (
    choose_best_checkpoint_row,
    choose_best_threshold_row,
    train_hierarchical_router,
)
from racr_v13_closed_loop_analysis import ClosedLoopBox


def make_record(
    user_id: int,
    target_action: int,
    utilities: np.ndarray,
    feature_shift: float = 0.0,
) -> ListRecord:
    utilities = np.asarray(utilities, dtype=np.float32)
    count = len(utilities)
    features = np.zeros((count, len(V12_FEATURE_NAMES)), dtype=np.float32)
    if count:
        features[:, 0] = np.arange(count, dtype=np.float32) + feature_shift
        features[:, 1] = utilities * 10.0
    return ListRecord(
        user_id=user_id,
        candidate_ids=np.arange(100, 100 + count, dtype=np.int64),
        candidate_features=features,
        candidate_utilities=utilities,
        candidate_a3_ranks=np.arange(count, dtype=np.int64),
        candidate_boundary_gaps=np.arange(count, dtype=np.float32),
        target_action=target_action,
        targets=np.asarray([7], dtype=np.int64),
        base_top20=np.arange(20, dtype=np.int64),
        a3_top20=np.arange(20, 40, dtype=np.int64),
        static_top20=np.arange(40, 60, dtype=np.int64),
    )


def test_router_outputs_gate_and_masked_rank_logits():
    model = HierarchicalRACRRouter(input_dim=len(V12_FEATURE_NAMES), hidden_dim=16, embedding_dim=8)
    features = torch.randn(2, 3, len(V12_FEATURE_NAMES))
    mask = torch.tensor([[True, True, False], [True, True, True]])
    output = model(features, mask)
    assert output["gate_logits"].shape == (2,)
    assert output["rank_logits"].shape == (2, 3)
    assert torch.isneginf(output["rank_logits"][0, 2])


def test_gate_weight_uses_full_noop_to_intervention_ratio():
    targets = np.array([0, 0, 0, 1], dtype=np.int64)
    assert compute_gate_pos_weight(targets) == pytest.approx(3.0)


def test_soft_utility_targets_ignore_nonpositive_and_sum_to_one():
    utilities = torch.tensor([[0.0, 0.2, -0.1, 0.6], [0.0, -1.0, 0.0, 0.0]])
    mask = torch.tensor([[True, True, True, True], [True, True, False, False]])
    targets, positive_users = masked_utility_soft_targets(utilities, mask)
    assert positive_users.tolist() == [True, False]
    torch.testing.assert_close(targets[0].sum(), torch.tensor(1.0))
    assert targets[0, 0] == 0
    assert targets[0, 2] == 0
    assert targets[0, 3] > targets[0, 1]
    assert torch.all(targets[1] == 0)


def test_rank_loss_is_zero_for_all_noop_users():
    logits = torch.tensor([[1.0, 0.0], [0.2, 0.1]], requires_grad=True)
    utilities = torch.zeros_like(logits)
    mask = torch.ones_like(logits, dtype=torch.bool)
    loss = rank_listwise_loss(logits, utilities, mask)
    assert loss.item() == pytest.approx(0.0)


def test_rank_loss_is_positive_for_intervention_user():
    logits = torch.tensor([[0.0, 1.0]], requires_grad=True)
    utilities = torch.tensor([[1.0, 0.0]])
    mask = torch.ones_like(logits, dtype=torch.bool)
    loss = rank_listwise_loss(logits, utilities, mask)
    assert loss.item() > 0
    loss.backward()
    assert logits.grad is not None


def test_hard_negative_loss_excludes_positive_and_padding():
    logits_good = torch.tensor([[3.0, 1.0, 999.0]])
    logits_bad = torch.tensor([[0.0, 2.0, 999.0]])
    utilities = torch.tensor([[1.0, 0.0, 0.0]])
    mask = torch.tensor([[True, True, False]])
    good = hard_negative_margin_loss(logits_good, utilities, mask, margin=0.2)
    bad = hard_negative_margin_loss(logits_bad, utilities, mask, margin=0.2)
    assert good < bad


def test_hierarchical_objective_has_separate_components():
    model = HierarchicalRACRRouter(input_dim=len(V12_FEATURE_NAMES), hidden_dim=16, embedding_dim=8)
    records = [make_record(1, 0, np.array([0.0, 0.0])), make_record(2, 1, np.array([1.0, 0.0]))]
    batch = pad_list_records(records)
    utilities = torch.zeros_like(batch["candidate_features"][:, :, 0])
    for row, record in enumerate(records):
        utilities[row, : len(record.candidate_utilities)] = torch.from_numpy(record.candidate_utilities)
    output = model(batch["candidate_features"], batch["candidate_mask"])
    losses = compute_hierarchical_objective(
        output["gate_logits"], output["rank_logits"], batch["candidate_mask"], utilities,
        gate_targets=(batch["target_actions"] != 0).float(), gate_pos_weight=1.0,
        margin=0.2, hard_loss_weight=0.2,
    )
    assert set(losses) == {"total", "gate", "rank", "hard"}
    losses["total"].backward()
    assert torch.isfinite(losses["total"])


def test_set_gate_trainable_freezes_only_gate_head():
    model = HierarchicalRACRRouter(input_dim=len(V12_FEATURE_NAMES), hidden_dim=16, embedding_dim=8)
    set_gate_trainable(model, False)
    assert not any(p.requires_grad for p in model.gate_head.parameters())
    assert all(p.requires_grad for p in model.rank_head.parameters())
    assert all(p.requires_grad for p in model.candidate_encoder.parameters())
    set_gate_trainable(model, True)
    assert all(p.requires_grad for p in model.gate_head.parameters())


def test_binary_auc_and_ap_are_perfect_for_perfect_order():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert binary_roc_auc(y, scores) == pytest.approx(1.0)
    assert binary_average_precision(y, scores) == pytest.approx(1.0)


def test_candidate_diagnostics_report_rank_metrics():
    logits = np.array([[0.1, 0.9, 0.2], [0.8, 0.1, 0.0]])
    mask = np.ones_like(logits, dtype=bool)
    target_actions = np.array([2, 1])  # one-based candidate actions
    diag = candidate_ranking_diagnostics(logits, mask, target_actions)
    assert diag["top1_accuracy"] == pytest.approx(1.0)
    assert diag["mrr"] == pytest.approx(1.0)


def test_task_score_requires_both_gate_and_rank_quality():
    assert compute_task_score(0.25, 0.36) == pytest.approx(0.3)
    assert compute_task_score(0.0, 0.9) == 0.0


def test_thresholds_order_intervention_rates_monotonically():
    scores = np.linspace(0.0, 1.0, 100)
    thresholds = [intervention_rate_threshold(scores, rate) for rate in [0.0, 0.1, 0.2, 0.5]]
    assert thresholds[0] > thresholds[1] > thresholds[2] > thresholds[3]


def test_apply_gate_and_rank_never_selects_more_than_one_candidate():
    gate_scores = np.array([0.9, 0.1])
    rank_logits = np.array([[0.1, 0.7, 0.2], [0.9, 0.0, 0.0]])
    mask = np.array([[True, True, True], [True, True, False]])
    actions = apply_gate_and_rank(gate_scores, rank_logits, mask, threshold=0.5)
    assert actions.tolist() == [2, 0]


def test_checkpoint_selection_prefers_task_score_then_top1_then_loss():
    rows = [
        {"task_score": 0.2, "candidate_top1": 0.5, "dev_total_loss": 1.0, "epoch": 1},
        {"task_score": 0.3, "candidate_top1": 0.1, "dev_total_loss": 2.0, "epoch": 2},
        {"task_score": 0.3, "candidate_top1": 0.2, "dev_total_loss": 3.0, "epoch": 3},
    ]
    assert choose_best_checkpoint_row(rows)["epoch"] == 3


def test_threshold_selection_prefers_score_then_fewer_interventions():
    rows = [
        {"balanced_score": 0.1, "intervention_rate": 0.2, "threshold": 0.5},
        {"balanced_score": 0.1, "intervention_rate": 0.1, "threshold": 0.8},
    ]
    assert choose_best_threshold_row(rows)["threshold"] == 0.8


def test_tiny_training_runs_two_stages_and_saves_checkpoint(tmp_path: Path):
    rng = np.random.default_rng(3)
    records = []
    for user_id in range(20):
        positive = user_id % 2 == 0
        utilities = np.array([1.0, 0.0, 0.0], dtype=np.float32) if positive else np.zeros(3, dtype=np.float32)
        record = make_record(user_id, 1 if positive else 0, utilities)
        record.candidate_features[:] = rng.normal(size=record.candidate_features.shape)
        record.candidate_features[:, 0] += 3.0 if positive else -3.0
        if positive:
            record.candidate_features[0, 1] += 5.0
        records.append(record)
    checkpoint = tmp_path / "v13.pt"
    model, mean, std, meta = train_hierarchical_router(
        records, records, seed=9, hidden_dim=16, embedding_dim=8, dropout=0.0,
        lr=0.01, weight_decay=0.0, warmup_epochs=1, joint_epochs=1,
        batch_size=10, patience=3, margin=0.2, hard_loss_weight=0.2,
        gradient_clip=5.0, device=torch.device("cpu"), checkpoint_path=checkpoint,
        quiet=True,
    )
    assert checkpoint.exists()
    assert meta["warmup_epochs_ran"] == 1
    assert meta["joint_epochs_ran"] >= 1
    assert np.isfinite(mean).all() and np.isfinite(std).all()
    assert isinstance(model, HierarchicalRACRRouter)


def test_closed_loop_box_reports_group_behavior():
    box = ClosedLoopBox()
    box.add(targets={5}, static_ranking=[5], racr_ranking=[1], intervened=True, selected_item=1)
    result = box.result()
    assert result["target_count"] == 1
    assert result["Static_Hit@20_percent"] == 100.0
    assert result["RACR_Hit@20_percent"] == 0.0
    assert result["intervention_user_count"] == 1
