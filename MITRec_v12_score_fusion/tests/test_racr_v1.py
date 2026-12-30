import math

import numpy as np
import pytest
import torch

from formal_racr_v1 import (
    RACR_FEATURE_NAMES,
    RiskAwareRouter,
    apply_racr_scores,
    balanced_metric_score,
    build_feature_matrix_from_precomputed,
    build_result_payload,
    candidate_union_mask,
    choose_best_grid_row,
    positive_residual,
    protection_loss,
    sparse_route_loss,
    split_route_users,
)


def test_zero_route_returns_backbone_exactly():
    z0 = torch.tensor([0.2, -0.1, 0.8])
    residual = torch.tensor([0.4, 0.2, 0.1])
    route = torch.zeros(3)
    mask = torch.ones(3)
    assert torch.equal(apply_racr_scores(z0, residual, route, mask, 1.0), z0)


def test_non_candidate_items_remain_backbone_exactly():
    z0 = torch.tensor([0.2, -0.1])
    residual = torch.tensor([0.4, 0.4])
    route = torch.ones(2)
    mask = torch.tensor([1.0, 0.0])
    out = apply_racr_scores(z0, residual, route, mask, 1.0)
    assert out[1].item() == z0[1].item()
    assert out[0].item() > z0[0].item()


def test_positive_residual_never_negative_and_is_clipped():
    z0 = torch.tensor([1.0, 0.0])
    z3 = torch.tensor([0.0, 2.0])
    out = positive_residual(z0, z3, tau=0.5)
    assert torch.allclose(out, torch.tensor([0.0, 0.5]))


def test_router_initial_probability_is_ten_percent():
    router = RiskAwareRouter(5, 64, 0.1, 0.10)
    router.eval()
    out = router(torch.zeros(16, 5))
    assert torch.allclose(out, torch.full((16,), 0.10), atol=1e-5)


def test_candidate_union_is_exact_logical_or():
    top0 = np.array([1, 0, 1, 0], dtype=np.float32)
    top3 = np.array([0, 1, 1, 0], dtype=np.float32)
    assert np.array_equal(candidate_union_mask(top0, top3), np.array([1, 1, 1, 0], dtype=np.float32))


def test_feature_flags_are_mutually_consistent():
    z0 = np.array([1.0, 0.5, -0.1], dtype=np.float32)
    z3 = np.array([0.2, 0.8, -0.2], dtype=np.float32)
    r0 = np.array([0.0, 0.2, 0.8], dtype=np.float32)
    r3 = np.array([0.3, 0.1, 0.9], dtype=np.float32)
    top0 = np.array([1, 1, 0], dtype=np.float32)
    top3 = np.array([0, 1, 0], dtype=np.float32)
    matrix = build_feature_matrix_from_precomputed(
        z0=z0,
        z3=z3,
        rank0_pct=r0,
        rank3_pct=r3,
        top0_flag=top0,
        top3_flag=top3,
        item_pop=np.zeros(3, dtype=np.float32),
        user_activity=0.0,
        item_group=np.array([0, 1, 2], dtype=np.int64),
    )
    idx = {name: i for i, name in enumerate(RACR_FEATURE_NAMES)}
    assert matrix[0, idx["a0_only_flag"]] == 1.0
    assert matrix[0, idx["a3_only_flag"]] == 0.0
    assert matrix[1, idx["both_top_flag"]] == 1.0
    assert matrix[2, idx["a0_only_flag"]] == 0.0
    assert matrix[2, idx["a3_only_flag"]] == 0.0
    assert matrix[2, idx["both_top_flag"]] == 0.0


def test_protection_loss_zero_when_racr_margin_preserved():
    m0 = torch.tensor([0.4, -0.2])
    mr = torch.tensor([0.5, -1.0])
    assert protection_loss(m0, mr).item() == pytest.approx(0.0)


def test_protection_loss_positive_when_positive_backbone_margin_is_reduced():
    m0 = torch.tensor([0.4, 0.2, -0.3])
    mr = torch.tensor([0.1, 0.3, -1.0])
    assert protection_loss(m0, mr).item() == pytest.approx(0.15)


def test_sparse_loss_respects_budget():
    at_budget = torch.tensor([0.15, 0.15])
    above_budget = torch.tensor([0.3, 0.2])
    assert sparse_route_loss(at_budget, 0.15).item() == pytest.approx(0.0)
    assert sparse_route_loss(above_budget, 0.15).item() > 0.0


def test_route_split_is_deterministic_and_disjoint():
    users = list(range(20))
    train1, dev1 = split_route_users(users, seed=42)
    train2, dev2 = split_route_users(users, seed=42)
    assert train1 == train2 and dev1 == dev2
    assert set(train1).isdisjoint(dev1)
    assert sorted(train1 + dev1) == users
    assert len(train1) == 16
    assert len(dev1) == 4


def test_route_split_keeps_nonempty_parts_for_two_users():
    train, dev = split_route_users([5, 9], seed=1)
    assert len(train) == 1
    assert len(dev) == 1
    assert set(train).isdisjoint(dev)


def test_balanced_metric_score_is_geometric_mean():
    metrics = {
        "recall@10": 0.16,
        "recall@20": 0.08,
        "ndcg@10": 0.04,
        "ndcg@20": 0.02,
    }
    expected = math.prod(metrics.values()) ** 0.25
    assert balanced_metric_score(metrics) == pytest.approx(expected)


def test_grid_tie_break_prefers_lower_route_then_gamma_then_tau():
    rows = [
        {"balanced_score": 0.1, "route_mean": 0.12, "gamma": 0.5, "tau": 0.5},
        {"balanced_score": 0.1, "route_mean": 0.10, "gamma": 1.0, "tau": 1.0},
        {"balanced_score": 0.1, "route_mean": 0.10, "gamma": 0.5, "tau": 1.0},
        {"balanced_score": 0.1, "route_mean": 0.10, "gamma": 0.5, "tau": 0.5},
    ]
    best = choose_best_grid_row(rows)
    assert best["gamma"] == 0.5
    assert best["tau"] == 0.5


def test_result_payload_contains_protocol_metadata():
    payload = build_result_payload(
        dataset="sports",
        seed=42,
        train_users=100,
        dev_users=25,
        selected_gamma=0.5,
        selected_tau=0.75,
        degree_thresholds={"median": 3.0, "p90": 12.0},
        loss_weights={"benefit": 1.0, "protect": 2.0, "sparse": 1.0},
        route_budget=0.15,
        test_results={"RACR": {"recall@10": 0.1}},
        comparisons={},
        selection_table=[],
        model_path="x.pt",
        gate_meta={"input_dim": len(RACR_FEATURE_NAMES)},
    )
    assert payload["evaluation_protocol"] == "A0/A3 fixed; validation users split route-train/route-dev; gamma/tau selected on route-dev; test evaluated once"
    assert payload["test_evaluation_count"] == 1
    assert payload["feature_names"] == RACR_FEATURE_NAMES
    assert payload["validation_split"] == {"route_train_users": 100, "route_dev_users": 25}
    assert payload["selected_gamma"] == 0.5
    assert payload["selected_tau"] == 0.75
    assert payload["model_path"] == "x.pt"


def test_hit_type_classification():
    from racr_v1_closed_loop_analysis import classify_hit_type

    assert classify_hit_type(True, True) == "both_hit"
    assert classify_hit_type(True, False) == "a0_only_hit"
    assert classify_hit_type(False, True) == "a3_only_hit"
    assert classify_hit_type(False, False) == "neither_hit"


def test_group_aggregator_reports_route_and_hit_delta():
    from racr_v1_closed_loop_analysis import ClosedLoopBox

    box = ClosedLoopBox()
    box.add(route=0.2, correction=0.1, static_hit20=True, racr_hit20=True)
    box.add(route=0.6, correction=0.0, static_hit20=False, racr_hit20=True)
    result = box.to_dict()
    assert result["target_count"] == 2
    assert result["route_mean"] == pytest.approx(0.4)
    assert result["correction_mean"] == pytest.approx(0.05)
    assert result["Static_Hit@20_percent"] == pytest.approx(50.0)
    assert result["RACR_Hit@20_percent"] == pytest.approx(100.0)
    assert result["RACR_minus_Static_Hit@20_pp"] == pytest.approx(50.0)


def test_racr_loss_components_are_finite_and_backward_works():
    from formal_racr_v1 import compute_racr_losses

    router = RiskAwareRouter(len(RACR_FEATURE_NAMES), 16, 0.0, 0.10)
    x_pos = torch.zeros(4, len(RACR_FEATURE_NAMES))
    x_neg = torch.zeros(4, len(RACR_FEATURE_NAMES))
    idx = {name: i for i, name in enumerate(RACR_FEATURE_NAMES)}
    x_pos[:, idx["z0"]] = 0.5
    x_neg[:, idx["z0"]] = 0.0
    x_pos[:, idx["positive_residual"]] = 0.4
    x_neg[:, idx["positive_residual"]] = 0.2
    x_pos[:, idx["rank0_percentile"]] = 0.2
    x_pos[:, idx["rank3_percentile"]] = 0.1
    x_pos[:, idx["top0_flag"]] = 1.0
    x_pos[:, idx["top3_flag"]] = 1.0
    x_neg[:, idx["top0_flag"]] = 1.0
    x_neg[:, idx["top3_flag"]] = 1.0

    losses = compute_racr_losses(
        router,
        x_pos,
        x_neg,
        gamma=1.0,
        tau=0.5,
        benefit_weight=1.0,
        protect_weight=2.0,
        sparse_weight=1.0,
        route_budget=0.15,
    )
    assert set(losses) == {"total", "rank", "benefit", "protect", "sparse", "route_mean"}
    assert all(torch.isfinite(value) for value in losses.values())
    losses["total"].backward()
    assert any(parameter.grad is not None for parameter in router.parameters())
