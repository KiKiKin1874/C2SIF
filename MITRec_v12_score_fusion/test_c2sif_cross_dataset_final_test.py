# -*- coding: utf-8 -*-
import json
from pathlib import Path

import numpy as np
import pytest

from evaluate_c2sif_cross_dataset_final_test import (
    build_mask_dict,
    build_user_item_dict,
    parse_dataset_path_pairs,
    summarize_metric_rows,
    validate_frozen_entry,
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


def test_build_mask_dict_unions_train_and_validation():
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


def test_parse_dataset_path_pairs():
    result = parse_dataset_path_pairs([
        "sports=a.json",
        "baby=b.json",
    ])
    assert result == {
        "sports": "a.json",
        "baby": "b.json",
    }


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
    assert abs(result["balanced_score"]["mean"] - 0.3) < 1e-12


def test_validate_frozen_entry_accepts_validation_only_selection(tmp_path):
    path = tmp_path / "baby_validation.json"
    path.write_text(
        json.dumps({
            "dataset": "baby",
            "protocol": {
                "split": "validation",
                "exact_dimension": 512,
                "quality_floor": 0.995,
                "test_targets_used": False,
            },
            "selection": {
                "selected_dimension": 320,
                "selected_retention": 0.9968528,
                "quality_floor": 0.995,
                "passed": True,
            },
        }),
        encoding="utf-8",
    )
    entry = validate_frozen_entry("baby", path)
    assert entry["exact_dimension"] == 512
    assert entry["selected_dimension"] == 320
    assert entry["test_targets_used_for_selection"] is False


def test_validate_frozen_entry_rejects_test_contamination(tmp_path):
    path = tmp_path / "bad_validation.json"
    path.write_text(
        json.dumps({
            "dataset": "baby",
            "protocol": {
                "split": "validation",
                "exact_dimension": 512,
                "test_targets_used": True,
            },
            "selection": {
                "selected_dimension": 320,
                "selected_retention": 0.9968528,
                "quality_floor": 0.995,
                "passed": True,
            },
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="test targets"):
        validate_frozen_entry("baby", path)
