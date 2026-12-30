from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from racr_v12_core import (
    NO_OP_ACTION,
    V12_FEATURE_NAMES,
    ListRecord,
    NoOpAwareListwiseRouter,
    action_margin_loss,
    apply_action_to_ranking,
    build_v12_candidate_features,
    candidate_items_a3_minus_a0,
    choose_action,
    compute_feature_standardization,
    compute_intervention_weight,
    compute_listwise_objective,
    load_user_list_dataset,
    masked_mean_max,
    pad_list_records,
    save_user_list_dataset,
    select_target_action,
    topk_indices_1d,
)
from formal_racr_v12 import (
    ClosedLoopMetricAccumulator,
    choose_best_bias,
    compute_route_dev_diagnostics,
    load_v12_model,
    train_listwise_router,
)
from racr_v12_closed_loop_analysis import ClosedLoopBox


def make_record(
    user_id: int = 1,
    candidate_count: int = 2,
    target_action: int = 0,
) -> ListRecord:
    feature_dim = len(V12_FEATURE_NAMES)
    candidates = np.arange(100, 100 + candidate_count, dtype=np.int64)
    return ListRecord(
        user_id=user_id,
        candidate_ids=candidates,
        candidate_features=np.arange(
            max(candidate_count, 1) * feature_dim, dtype=np.float32
        ).reshape(max(candidate_count, 1), feature_dim)[:candidate_count],
        candidate_utilities=np.zeros(candidate_count, dtype=np.float32),
        candidate_a3_ranks=np.arange(candidate_count, dtype=np.int64),
        candidate_boundary_gaps=np.arange(candidate_count, dtype=np.float32),
        target_action=target_action,
        targets=np.asarray([7], dtype=np.int64),
        base_top20=np.arange(20, dtype=np.int64),
        a3_top20=np.arange(20, 40, dtype=np.int64),
        static_top20=np.arange(40, 60, dtype=np.int64),
    )


def test_noop_action_preserves_a0_top20_exactly():
    base = np.arange(20)
    result = apply_action_to_ranking(
        base, candidate_ids=np.array([90]), action_index=NO_OP_ACTION
    )
    np.testing.assert_array_equal(result, base)


def test_candidate_action_promotes_exactly_one_item_to_top10_boundary():
    base = np.arange(20)
    result = apply_action_to_ranking(
        base,
        candidate_ids=np.array([99, 98]),
        action_index=1,
        promote_k=10,
    )
    assert result[9] == 99
    assert len(result) == 20
    assert len(set(result.tolist())) == 20


def test_target_action_prefers_utility_then_rank_then_gap_then_item_id():
    action = select_target_action(
        candidate_ids=np.array([30, 20, 10]),
        utilities=np.array([0.2, 0.2, 0.2]),
        a3_ranks=np.array([4, 2, 2]),
        boundary_gaps=np.array([0.1, 0.3, 0.3]),
    )
    assert action == 3


def test_target_action_is_noop_without_strictly_positive_utility():
    action = select_target_action(
        candidate_ids=np.array([30, 20]),
        utilities=np.array([0.0, -0.1]),
        a3_ranks=np.array([1, 0]),
        boundary_gaps=np.array([0.1, 0.2]),
    )
    assert action == 0


def test_padding_mask_excludes_padding_from_mean_and_max():
    encoded = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [999.0, 999.0]]])
    mask = torch.tensor([[True, True, False]])
    mean, maximum = masked_mean_max(encoded, mask)
    torch.testing.assert_close(mean, torch.tensor([[2.0, 3.0]]))
    torch.testing.assert_close(maximum, torch.tensor([[3.0, 4.0]]))


def test_empty_candidate_list_has_zero_context_and_only_noop_valid():
    batch = pad_list_records([make_record(candidate_count=0, target_action=0)])
    assert batch["candidate_mask"].shape == (1, 1)
    assert not bool(batch["candidate_mask"][0, 0])
    assert bool(batch["action_mask"][0, 0])
    assert not bool(batch["action_mask"][0, 1])


def test_candidate_set_is_top100_a3_minus_top20_a0():
    a0 = np.arange(120, dtype=np.float32)
    a3 = np.arange(120, dtype=np.float32)[::-1]
    candidates = candidate_items_a3_minus_a0(
        a0, a3, candidate_k=100, protected_topk=20
    )
    protected = set(topk_indices_1d(a0, 20).tolist())
    assert not protected.intersection(candidates.tolist())
    assert len(candidates) <= 100


def test_features_have_fixed_order_and_finite_values():
    item_count = 12
    z0 = np.linspace(-2, 2, item_count).astype(np.float32)
    z3 = z0[::-1].copy()
    rank0 = np.linspace(0, 1, item_count).astype(np.float32)
    rank3 = rank0[::-1].copy()
    features = build_v12_candidate_features(
        items=np.array([2, 5]),
        z0=z0,
        z3=z3,
        rank0_pct=rank0,
        rank3_pct=rank3,
        item_pop_norm=np.zeros(item_count, dtype=np.float32),
        user_activity_norm=0.25,
        item_group=np.array([0, 1, 2] * 4, dtype=np.int64),
        candidate_k=100,
    )
    assert features.shape == (2, len(V12_FEATURE_NAMES))
    assert np.isfinite(features).all()


def test_user_list_dataset_round_trip(tmp_path: Path):
    records = [make_record(user_id=1, candidate_count=0), make_record(user_id=2)]
    path = tmp_path / "lists.npz"
    save_user_list_dataset(path, records)
    loaded = load_user_list_dataset(path)
    assert len(loaded) == 2
    assert loaded[0].user_id == 1
    assert loaded[0].candidate_ids.size == 0
    np.testing.assert_array_equal(loaded[1].candidate_ids, records[1].candidate_ids)
    np.testing.assert_allclose(
        loaded[1].candidate_features, records[1].candidate_features
    )


def test_router_returns_noop_plus_candidate_logits():
    model = NoOpAwareListwiseRouter(input_dim=len(V12_FEATURE_NAMES))
    features = torch.randn(2, 4, len(V12_FEATURE_NAMES))
    mask = torch.tensor(
        [[True, True, False, False], [True, True, True, True]],
        dtype=torch.bool,
    )
    logits = model(features, mask)
    assert logits.shape == (2, 5)
    assert torch.isneginf(logits[0, 3:]).all()


def test_padding_cannot_be_selected_even_with_large_raw_value():
    logits = torch.tensor([[0.0, 1.0, 999.0]])
    action_mask = torch.tensor([[True, True, False]])
    selected = choose_action(logits, action_mask, no_op_bias=0.0)
    assert selected.item() == 1


def test_intervention_weight_uses_square_root_ratio():
    targets = np.array([0, 0, 0, 1])
    assert compute_intervention_weight(targets) == pytest.approx(np.sqrt(3.0))


def test_weighted_listwise_loss_is_finite_and_backpropagates():
    model = NoOpAwareListwiseRouter(input_dim=len(V12_FEATURE_NAMES))
    records = [make_record(user_id=1, target_action=0), make_record(user_id=2, target_action=1)]
    batch = pad_list_records(records)
    logits = model(batch["candidate_features"], batch["candidate_mask"])
    losses = compute_listwise_objective(
        logits,
        batch["action_mask"],
        batch["target_actions"],
        intervention_weight=np.sqrt(1.0),
        margin=0.2,
        margin_weight=0.2,
    )
    losses["total"].backward()
    assert torch.isfinite(losses["total"])
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_margin_loss_rewards_correct_action_separation():
    mask = torch.tensor([[True, True]])
    targets = torch.tensor([0])
    good = action_margin_loss(torch.tensor([[2.0, 0.0]]), mask, targets, margin=0.2)
    bad = action_margin_loss(torch.tensor([[0.0, 2.0]]), mask, targets, margin=0.2)
    assert good < bad


def test_feature_standardization_avoids_zero_division():
    x = np.ones((2, len(V12_FEATURE_NAMES)), dtype=np.float32)
    x[1, 1] = 4.0
    mean, std = compute_feature_standardization(x)
    assert std[0] == pytest.approx(1.0)
    assert np.isfinite(mean).all()
    assert np.isfinite(std).all()


def test_bias_tie_break_prefers_fewer_interventions_then_larger_bias():
    rows = [
        {"balanced_score": 0.1, "intervention_rate": 0.2, "no_op_bias": 0.0},
        {"balanced_score": 0.1, "intervention_rate": 0.1, "no_op_bias": 0.5},
        {"balanced_score": 0.1, "intervention_rate": 0.1, "no_op_bias": 1.0},
    ]
    assert choose_best_bias(rows)["no_op_bias"] == 1.0


def test_route_dev_diagnostics_separate_user_detection_and_candidate_top1():
    targets = np.array([0, 1, 2, 0])
    predictions = np.array([0, 1, 1, 2])
    diagnostics = compute_route_dev_diagnostics(targets, predictions)
    assert diagnostics["intervention_user_precision"] == pytest.approx(2.0 / 3.0)
    assert diagnostics["intervention_user_recall"] == pytest.approx(1.0)
    assert diagnostics["positive_user_candidate_top1_accuracy"] == pytest.approx(0.5)
    assert diagnostics["candidate_selection_precision"] == pytest.approx(1.0 / 3.0)
    assert diagnostics["noop_accuracy"] == pytest.approx(0.5)


def test_closed_loop_metric_accumulator_matches_expected():
    acc = ClosedLoopMetricAccumulator()
    acc.add(np.array([5, 1]), {5})
    result = acc.result()
    assert result["users"] == 1
    assert result["recall@10"] == pytest.approx(1.0)


def test_closed_loop_box_reports_hit_and_intervention_counts():
    box = ClosedLoopBox()
    box.add(
        targets={5},
        static_ranking=[5],
        racr_ranking=[1],
        intervened=True,
        selected_item=1,
    )
    result = box.result()
    assert result["target_count"] == 1
    assert result["Static_Hit@20_percent"] == 100.0
    assert result["RACR_Hit@20_percent"] == 0.0
    assert result["intervention_user_count"] == 1


def test_tiny_listwise_training_saves_checkpoint(tmp_path: Path):
    rng = np.random.default_rng(7)
    records = []
    for user_id in range(8):
        record = make_record(user_id=user_id, candidate_count=2, target_action=1 if user_id % 2 else 0)
        features = rng.normal(size=record.candidate_features.shape).astype(np.float32)
        if record.target_action == 1:
            features[0, 0] += 4.0
        else:
            features[:, 0] -= 4.0
        record.candidate_features[:] = features
        records.append(record)
    checkpoint = tmp_path / "tiny.pt"
    model, mean, std, meta = train_listwise_router(
        records,
        records,
        seed=11,
        hidden_dim=16,
        embedding_dim=8,
        dropout=0.0,
        lr=0.01,
        weight_decay=0.0,
        epochs=2,
        batch_size=4,
        patience=2,
        margin=0.2,
        margin_weight=0.2,
        gradient_clip=5.0,
        device=torch.device("cpu"),
        checkpoint_path=checkpoint,
        quiet=True,
    )
    assert checkpoint.exists()
    assert np.isfinite(mean).all() and np.isfinite(std).all()
    assert meta["epochs_ran"] >= 1
    assert len(meta["history"]) >= 1
    loaded_model, loaded_mean, loaded_std, _ = load_v12_model(
        checkpoint, torch.device("cpu")
    )
    assert isinstance(loaded_model, NoOpAwareListwiseRouter)
    np.testing.assert_allclose(loaded_mean, mean)
    np.testing.assert_allclose(loaded_std, std)
