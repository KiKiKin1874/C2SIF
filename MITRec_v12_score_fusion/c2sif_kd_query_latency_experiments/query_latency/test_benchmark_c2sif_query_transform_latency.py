# -*- coding: utf-8 -*-
import numpy as np
import pytest
import torch

from benchmark_c2sif_query_transform_latency import (
    build_score_optimal_with_query_transform,
    summarize_samples,
)


def test_query_transform_reproduces_materialized_c2sif_users():
    torch.manual_seed(7)
    users = torch.randn(40, 12, dtype=torch.float64)
    items = torch.randn(35, 12, dtype=torch.float64)
    compressed_users, compressed_items, transform, audit = (
        build_score_optimal_with_query_transform(users, items, target_dim=7)
    )
    reproduced = users @ transform
    torch.testing.assert_close(
        reproduced,
        compressed_users,
        rtol=1e-9,
        atol=1e-9,
    )
    assert compressed_items.shape == (35, 7)
    assert audit["relative_user_reproduction_error"] < 1e-10


def test_summary_reports_batch_qps():
    result = summarize_samples([0.001, 0.002, 0.003], batch_size=4)
    assert result["mean_seconds"] == pytest.approx(0.002)
    assert result["queries_per_second_from_mean"] == pytest.approx(2000.0)


def test_query_transform_dimension_validation():
    users = torch.randn(10, 4)
    items = torch.randn(12, 5)
    with pytest.raises(ValueError):
        build_score_optimal_with_query_transform(users, items, target_dim=3)
