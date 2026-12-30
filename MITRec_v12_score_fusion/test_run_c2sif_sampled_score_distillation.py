# -*- coding: utf-8 -*-
import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from run_c2sif_sampled_score_distillation import (
    DistillationCandidate,
    distillation_loss,
    row_centered_fidelity,
    select_candidate,
    verify_file_hash,
)


def test_distillation_loss_is_zero_for_exact_scores():
    teacher_a = torch.tensor([1.0, 2.0, -1.0])
    teacher_b = torch.tensor([0.5, 1.5, 2.0])
    loss, parts = distillation_loss(
        teacher_a,
        teacher_b,
        teacher_a.clone(),
        teacher_b.clone(),
        teacher_scale=2.0,
        pairwise_weight=0.5,
    )
    assert float(loss) == pytest.approx(0.0, abs=1e-12)
    assert parts["score_mse"] == pytest.approx(0.0, abs=1e-12)
    assert parts["pairwise_mse"] == pytest.approx(0.0, abs=1e-12)


def test_candidate_selection_uses_validation_balanced_then_fidelity():
    candidates = [
        {
            "candidate_id": "a",
            "aggregate": {
                "balanced_score": {"mean": 0.0600},
                "top20_overlap": {"mean": 0.9700},
                "training_seconds": {"mean": 10.0},
            },
        },
        {
            "candidate_id": "b",
            "aggregate": {
                "balanced_score": {"mean": 0.0600},
                "top20_overlap": {"mean": 0.9800},
                "training_seconds": {"mean": 20.0},
            },
        },
        {
            "candidate_id": "c",
            "aggregate": {
                "balanced_score": {"mean": 0.0599},
                "top20_overlap": {"mean": 0.9990},
                "training_seconds": {"mean": 1.0},
            },
        },
    ]
    selected = select_candidate(candidates)
    assert selected["candidate_id"] == "b"


def test_row_centered_fidelity_detects_user_constant_invariance():
    exact = np.asarray([[1.0, 2.0, 3.0], [4.0, 1.0, -2.0]])
    shifted = exact + np.asarray([[7.0], [-3.0]])
    result = row_centered_fidelity(exact, shifted, topk=2)
    assert result["row_centered_relative_frobenius_error"] == pytest.approx(
        0.0, abs=1e-12
    )
    assert result["top2_overlap"] == pytest.approx(1.0)


def test_file_hash_verification_is_strict(tmp_path):
    path = tmp_path / "checkpoint.pt"
    path.write_bytes(b"frozen")
    expected = hashlib.sha256(b"frozen").hexdigest()
    assert verify_file_hash(path, expected) == expected
    with pytest.raises(ValueError):
        verify_file_hash(path, "0" * 64)


def test_candidate_schema_rejects_invalid_pairwise_weight():
    with pytest.raises(ValueError):
        DistillationCandidate(
            candidate_id="bad",
            steps=10,
            batch_size=32,
            learning_rate=0.01,
            pairwise_weight=1.2,
        )
