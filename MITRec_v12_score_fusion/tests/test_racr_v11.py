import math

import numpy as np
import pytest
import torch

from racr_v11_core import (
    FEATURE_NAMES,
    TwoHeadUtilityRouter,
    apply_feature_standardization,
    balanced_metric_score,
    build_candidate_features,
    candidate_items_a3_minus_a0,
    choose_best_grid_row,
    classify_utility,
    compute_counterfactual_utility,
    compute_feature_standardization,
    compute_ranking_metrics,
    promote_candidates_at_boundary,
    select_candidates_by_net_utility,
    split_route_users,
)


def test_candidate_set_is_a3_topk_minus_a0_protected_topk():
    scores0 = np.array([10, 9, 8, 7, 6, 5], dtype=np.float32)
    scores3 = np.array([1, 2, 10, 9, 8, 7], dtype=np.float32)
    items = candidate_items_a3_minus_a0(scores0, scores3, candidate_k=4, protected_topk=2)
    assert items.tolist() == [2, 3, 4, 5]


def test_promotion_inserts_selected_before_requested_boundary():
    base = np.arange(20, dtype=np.int64)
    promoted = promote_candidates_at_boundary(base, [100, 101], promote_k=20, max_k=20)
    assert promoted.tolist() == list(range(18)) + [100, 101]
    promoted10 = promote_candidates_at_boundary(base, [100, 101], promote_k=10, max_k=20)
    assert promoted10.tolist() == list(range(8)) + [100, 101] + list(range(8, 18))


def test_promotion_with_empty_selection_preserves_ranking_exactly():
    base = np.arange(20, dtype=np.int64)
    out = promote_candidates_at_boundary(base, [], promote_k=20, max_k=20)
    assert np.array_equal(out, base)


def test_counterfactual_utility_positive_for_relevant_a3_candidate():
    base = np.arange(20, dtype=np.int64)
    utility = compute_counterfactual_utility(base, candidate=99, target_items={99}, promote_k=20)
    assert utility > 0.0


def test_counterfactual_utility_negative_when_irrelevant_candidate_displaces_boundary_target():
    base = np.arange(20, dtype=np.int64)
    utility = compute_counterfactual_utility(base, candidate=99, target_items={19}, promote_k=20)
    assert utility < 0.0


def test_counterfactual_utility_zero_when_ranking_metrics_do_not_change():
    base = np.arange(20, dtype=np.int64)
    utility = compute_counterfactual_utility(base, candidate=99, target_items={5}, promote_k=20)
    assert utility == pytest.approx(0.0)


def test_classify_utility_has_benefit_harm_and_neutral_states():
    assert classify_utility(0.01, epsilon=1e-8) == (1.0, 0.0)
    assert classify_utility(-0.01, epsilon=1e-8) == (0.0, 1.0)
    assert classify_utility(0.0, epsilon=1e-8) == (0.0, 0.0)


def test_ranking_metrics_match_expected_single_target_values():
    metrics = compute_ranking_metrics(np.array([3, 2, 1, 0]), {2}, ks=(2, 4))
    assert metrics["recall@2"] == pytest.approx(1.0)
    assert metrics["ndcg@2"] == pytest.approx(1.0 / math.log2(3.0))
    assert metrics["recall@4"] == pytest.approx(1.0)


def test_candidate_features_include_promotion_k_one_hot_and_boundary_gap():
    z0 = np.array([1.0, 0.8, 0.1, -0.4], dtype=np.float32)
    z3 = np.array([0.5, 0.7, 1.2, 0.9], dtype=np.float32)
    rank0 = np.array([0.0, 0.33, 0.66, 1.0], dtype=np.float32)
    rank3 = np.array([0.66, 0.33, 0.0, 1.0], dtype=np.float32)
    features = build_candidate_features(
        items=np.array([2], dtype=np.int64),
        promote_k=2,
        z0=z0,
        z3=z3,
        rank0_pct=rank0,
        rank3_pct=rank3,
        top0_100={0, 1, 2},
        item_pop_norm=np.zeros(4, dtype=np.float32),
        user_activity_norm=0.0,
        item_group=np.array([0, 1, 2, 0], dtype=np.int64),
    )
    idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
    assert features.shape == (1, len(FEATURE_NAMES))
    assert features[0, idx["promote_k10_flag"]] == 0.0
    assert features[0, idx["promote_k20_flag"]] == 0.0
    assert features[0, idx["gap_to_boundary"]] == pytest.approx(0.7)


def test_promotion_k_flags_for_ten_and_twenty():
    arrays = dict(
        items=np.array([2], dtype=np.int64),
        z0=np.linspace(1, -1, 25, dtype=np.float32),
        z3=np.linspace(-1, 1, 25, dtype=np.float32),
        rank0_pct=np.linspace(0, 1, 25, dtype=np.float32),
        rank3_pct=np.linspace(1, 0, 25, dtype=np.float32),
        top0_100={0, 1, 2},
        item_pop_norm=np.zeros(25, dtype=np.float32),
        user_activity_norm=0.0,
        item_group=np.zeros(25, dtype=np.int64),
    )
    idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
    f10 = build_candidate_features(promote_k=10, **arrays)
    f20 = build_candidate_features(promote_k=20, **arrays)
    assert f10[0, idx["promote_k10_flag"]] == 1.0
    assert f10[0, idx["promote_k20_flag"]] == 0.0
    assert f20[0, idx["promote_k10_flag"]] == 0.0
    assert f20[0, idx["promote_k20_flag"]] == 1.0


def test_two_head_router_returns_two_logits_per_row():
    model = TwoHeadUtilityRouter(len(FEATURE_NAMES), hidden_dim=16, dropout=0.0)
    benefit, harm = model(torch.zeros(7, len(FEATURE_NAMES)))
    assert benefit.shape == (7,)
    assert harm.shape == (7,)


def test_feature_standardization_uses_train_statistics_and_avoids_zero_division():
    x = np.array([[1.0, 2.0], [3.0, 2.0]], dtype=np.float32)
    mean, std = compute_feature_standardization(x)
    transformed = apply_feature_standardization(x, mean, std)
    assert transformed[:, 0].mean() == pytest.approx(0.0)
    assert np.all(np.isfinite(transformed))
    assert std[1] == pytest.approx(1.0)


def test_net_utility_selection_respects_threshold_and_budget():
    items = np.array([10, 11, 12], dtype=np.int64)
    p_benefit = np.array([0.9, 0.8, 0.7])
    p_harm = np.array([0.1, 0.6, 0.0])
    selected, q = select_candidates_by_net_utility(
        items,
        p_benefit,
        p_harm,
        harm_lambda=1.0,
        threshold=0.3,
        budget=2,
    )
    assert selected.tolist() == [10, 12]
    assert q.tolist() == pytest.approx([0.8, 0.7])


def test_route_user_split_is_deterministic_and_disjoint():
    users = list(range(20))
    train1, dev1 = split_route_users(users, seed=42)
    train2, dev2 = split_route_users(users, seed=42)
    assert train1 == train2 and dev1 == dev2
    assert set(train1).isdisjoint(dev1)
    assert sorted(train1 + dev1) == users


def test_balanced_score_is_geometric_mean():
    metrics = {
        "recall@10": 0.16,
        "recall@20": 0.08,
        "ndcg@10": 0.04,
        "ndcg@20": 0.02,
    }
    assert balanced_metric_score(metrics) == pytest.approx(math.prod(metrics.values()) ** 0.25)


def test_grid_tie_break_prefers_fewer_promotions_then_smaller_budget():
    rows = [
        {"balanced_score": 0.1, "avg_promotions": 0.4, "budget": 3, "threshold": 0.1, "harm_lambda": 1.0, "promote_k": 20},
        {"balanced_score": 0.1, "avg_promotions": 0.2, "budget": 2, "threshold": 0.2, "harm_lambda": 1.0, "promote_k": 20},
        {"balanced_score": 0.1, "avg_promotions": 0.2, "budget": 1, "threshold": 0.2, "harm_lambda": 1.0, "promote_k": 20},
    ]
    best = choose_best_grid_row(rows)
    assert best["budget"] == 1


def test_binary_pos_weight_is_finite_for_imbalanced_and_empty_positive_labels():
    from formal_racr_v11 import compute_binary_pos_weight

    assert compute_binary_pos_weight(np.array([1, 0, 0, 0], dtype=np.float32), cap=50.0) == pytest.approx(3.0)
    assert compute_binary_pos_weight(np.zeros(4, dtype=np.float32), cap=50.0) == pytest.approx(1.0)


def test_two_head_loss_is_finite_and_backpropagates():
    from formal_racr_v11 import compute_two_head_loss

    model = TwoHeadUtilityRouter(len(FEATURE_NAMES), hidden_dim=8, dropout=0.0)
    x = torch.randn(6, len(FEATURE_NAMES))
    benefit = torch.tensor([1, 0, 0, 1, 0, 0], dtype=torch.float32)
    harm = torch.tensor([0, 1, 0, 0, 1, 0], dtype=torch.float32)
    b_logit, h_logit = model(x)
    losses = compute_two_head_loss(
        b_logit,
        h_logit,
        benefit,
        harm,
        benefit_pos_weight=2.0,
        harm_pos_weight=2.0,
        exclusivity_weight=0.1,
    )
    assert set(losses) == {"total", "benefit", "harm", "exclusive"}
    assert all(torch.isfinite(v) for v in losses.values())
    losses["total"].backward()
    assert any(p.grad is not None for p in model.parameters())


def test_closed_loop_hit_type_classification():
    from racr_v11_closed_loop_analysis import classify_hit_type

    assert classify_hit_type(True, True) == "both_hit"
    assert classify_hit_type(True, False) == "a0_only_hit"
    assert classify_hit_type(False, True) == "a3_only_hit"
    assert classify_hit_type(False, False) == "neither_hit"


def test_closed_loop_box_reports_hit_delta_and_candidate_routing_statistics():
    from racr_v11_closed_loop_analysis import ClosedLoopBox

    box = ClosedLoopBox()
    box.add(
        candidate=True,
        promoted=True,
        p_benefit=0.8,
        p_harm=0.1,
        net_utility=0.7,
        static_hit20=False,
        racr_hit20=True,
    )
    box.add(
        candidate=False,
        promoted=False,
        p_benefit=None,
        p_harm=None,
        net_utility=None,
        static_hit20=True,
        racr_hit20=True,
    )
    result = box.to_dict()
    assert result["target_count"] == 2
    assert result["candidate_target_count"] == 1
    assert result["promoted_target_count"] == 1
    assert result["candidate_target_promotion_rate_percent"] == pytest.approx(100.0)
    assert result["RACR_minus_Static_Hit@20_pp"] == pytest.approx(50.0)


def test_train_router_runs_on_tiny_synthetic_data():
    from formal_racr_v11 import train_router

    rng = np.random.default_rng(7)
    train = {
        "features": rng.normal(size=(32, len(FEATURE_NAMES))).astype(np.float32),
        "benefit_labels": np.array([1, 0] * 16, dtype=np.float32),
        "harm_labels": np.array([0, 1] * 16, dtype=np.float32),
    }
    dev = {
        "features": rng.normal(size=(16, len(FEATURE_NAMES))).astype(np.float32),
        "benefit_labels": np.array([1, 0] * 8, dtype=np.float32),
        "harm_labels": np.array([0, 1] * 8, dtype=np.float32),
    }
    model, mean, std, meta = train_router(
        train,
        dev,
        seed=1,
        hidden_dim=8,
        dropout=0.0,
        lr=0.001,
        weight_decay=0.0,
        epochs=2,
        batch_size=8,
        patience=2,
        exclusivity_weight=0.1,
        pos_weight_cap=10.0,
        device=torch.device("cpu"),
    )
    assert isinstance(model, TwoHeadUtilityRouter)
    assert mean.shape == (len(FEATURE_NAMES),)
    assert std.shape == (len(FEATURE_NAMES),)
    assert meta["epochs_ran"] == 2


def test_counterfactual_generator_keeps_non_neutral_rows_and_limits_neutrals():
    from generate_counterfactual_labels import generate_split_dataset
    from racr_v11_core import build_group_info

    # One user, six items, one validation target. A3 ranks item 5 first while
    # A0 protects items 0 and 1. The generated data must contain the useful
    # item-5 intervention and no more than the configured neutral budget per K.
    user_a0 = np.array([[1.0, 0.0]], dtype=np.float32)
    item_a0 = np.stack([np.array([25 - i, 0], dtype=np.float32) for i in range(25)])
    user_a3 = np.array([[0.0, 1.0]], dtype=np.float32)
    item_a3 = np.stack([np.array([0, i + 1], dtype=np.float32) for i in range(25)])
    group = build_group_info(np.array([[0, 0], [0, 1]], dtype=np.int64), 1, 25)
    data = generate_split_dataset(
        user_ids=[0],
        target_dict={0: [24]},
        mask_dict={0: []},
        user_a0=user_a0,
        item_a0=item_a0,
        user_a3=user_a3,
        item_a3=item_a3,
        group_info=group,
        candidate_k=5,
        protected_topk=2,
        promotion_ks=[2],
        neutral_per_user_per_k=1,
        utility_epsilon=1e-12,
        batch_size=1,
        seed=1,
    )
    assert np.any(data["benefit_labels"] == 1.0)
    assert np.sum((data["benefit_labels"] == 0) & (data["harm_labels"] == 0)) <= 1
