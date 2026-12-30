from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)

from racr_v12_core import ListRecord, V12_FEATURE_NAMES
from racr_v13f_core import IndependentFrozenRACRRouter, set_rank_trainable, set_gate_branch_trainable
from formal_racr_v13f import train_independent_frozen_router


def make_record(user_id: int, positive: bool) -> ListRecord:
    utilities = np.asarray([1.0, 0.0, 0.0] if positive else [0.0, 0.0, 0.0], dtype=np.float32)
    features = np.zeros((3, len(V12_FEATURE_NAMES)), dtype=np.float32)
    features[:, 0] = 2.0 if positive else -2.0
    features[0, 1] = 5.0 if positive else -1.0
    return ListRecord(
        user_id=user_id,
        candidate_ids=np.asarray([100, 101, 102], dtype=np.int64),
        candidate_features=features,
        candidate_utilities=utilities,
        candidate_a3_ranks=np.asarray([1, 2, 3], dtype=np.int64),
        candidate_boundary_gaps=np.asarray([0.1, 0.2, 0.3], dtype=np.float32),
        target_action=1 if positive else 0,
        targets=np.asarray([7], dtype=np.int64),
        base_top20=np.arange(20, dtype=np.int64),
        a3_top20=np.arange(20, 40, dtype=np.int64),
        static_top20=np.arange(40, 60, dtype=np.int64),
    )


def test_independent_router_has_disjoint_gate_and_rank_encoders():
    model = IndependentFrozenRACRRouter(
        input_dim=len(V12_FEATURE_NAMES), hidden_dim=16, embedding_dim=8, dropout=0.0
    )
    rank_ids = {id(p) for p in model.rank_parameters()}
    gate_ids = {id(p) for p in model.gate_parameters()}
    assert rank_ids
    assert gate_ids
    assert rank_ids.isdisjoint(gate_ids)

    features = torch.randn(2, 3, len(V12_FEATURE_NAMES))
    mask = torch.tensor([[True, True, False], [True, True, True]])
    output = model(features, mask)
    assert output["gate_logits"].shape == (2,)
    assert output["rank_logits"].shape == (2, 3)
    assert torch.isneginf(output["rank_logits"][0, 2])


def test_trainability_helpers_freeze_exact_branch():
    model = IndependentFrozenRACRRouter(
        input_dim=len(V12_FEATURE_NAMES), hidden_dim=16, embedding_dim=8, dropout=0.0
    )
    set_rank_trainable(model, False)
    set_gate_branch_trainable(model, True)
    assert not any(p.requires_grad for p in model.rank_parameters())
    assert all(p.requires_grad for p in model.gate_parameters())

    set_rank_trainable(model, True)
    set_gate_branch_trainable(model, False)
    assert all(p.requires_grad for p in model.rank_parameters())
    assert not any(p.requires_grad for p in model.gate_parameters())


def test_two_stage_training_preserves_selected_rank_weights(tmp_path: Path):
    records = [make_record(i, i % 2 == 0) for i in range(20)]
    checkpoint = tmp_path / "racr_v13f.pt"
    model, mean, std, meta = train_independent_frozen_router(
        records,
        records,
        seed=17,
        hidden_dim=16,
        embedding_dim=8,
        dropout=0.0,
        lr=0.01,
        weight_decay=0.0,
        warmup_epochs=2,
        gate_epochs=2,
        batch_size=10,
        patience=3,
        margin=0.2,
        hard_loss_weight=0.2,
        gradient_clip=5.0,
        device=torch.device("cpu"),
        checkpoint_path=checkpoint,
        quiet=True,
    )
    assert checkpoint.exists()
    assert meta["architecture"] == "independent_encoders_frozen_rank"
    assert meta["rank_frozen_during_gate_training"] is True
    assert meta["rank_state_unchanged_after_gate_training"] is True
    assert meta["best_rank_checkpoint_row"]["stage"] == "rank_warmup"
    assert meta["best_gate_checkpoint_row"]["stage"] == "gate_only"
    assert np.isfinite(mean).all() and np.isfinite(std).all()
    assert isinstance(model, IndependentFrozenRACRRouter)
