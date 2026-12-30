import torch

from pcaef_v1_losses import (
    build_confidence_weights,
    group_weighted_anchor_loss,
    a0_protection_loss,
    weighted_preference_loss,
)


def test_confidence_weights_increase_with_rank_disagreement():
    features = torch.zeros(3, 17)
    features[:, 6] = torch.tensor([0.10, 0.10, 0.10])
    features[:, 7] = torch.tensor([0.10, 0.15, 0.30])
    weights = build_confidence_weights(features, rank_conf_scale=0.10)
    assert weights[0] < weights[1] < weights[2]
    assert torch.all(weights >= 0.25)
    assert torch.all(weights <= 1.0)


def test_head_and_consensus_receive_stronger_anchor():
    alpha = torch.tensor([0.6, 0.6, 0.6], requires_grad=True)
    features = torch.zeros(3, 17)
    features[0, 14] = 1.0  # tail
    features[1, 16] = 1.0  # head
    features[2, 16] = 1.0  # head
    features[2, 11] = 1.0  # both-top consensus
    loss, stats = group_weighted_anchor_loss(
        alpha,
        features,
        head_anchor_boost=4.0,
        consensus_anchor_boost=2.0,
    )
    assert torch.isfinite(loss)
    assert stats["mean_weight"] > 1.0
    # The weighted mean must exceed the unweighted mean square deviation.
    assert loss > ((alpha - 0.5) ** 2).mean()


def test_a0_protection_pushes_alpha_down_only_when_a0_ranks_better():
    alpha = torch.tensor([0.7, 0.7], requires_grad=True)
    features = torch.zeros(2, 17)
    features[:, 6] = torch.tensor([0.10, 0.30])  # A0 ranks
    features[:, 7] = torch.tensor([0.30, 0.10])  # A3 ranks
    loss, stats = a0_protection_loss(alpha, features, rank_margin=0.0)
    loss.backward()
    assert stats["protected_count"] == 1
    assert alpha.grad[0] > 0  # gradient descent lowers alpha
    assert alpha.grad[1] == 0


def test_preference_loss_downweights_head_and_low_confidence():
    alpha = torch.tensor([0.7, 0.7], requires_grad=True)
    target = torch.tensor([0.3, 0.3])
    features = torch.zeros(2, 17)
    features[0, 14] = 1.0  # tail
    features[1, 16] = 1.0  # head
    features[:, 6] = torch.tensor([0.10, 0.10])
    features[:, 7] = torch.tensor([0.30, 0.11])
    loss, stats = weighted_preference_loss(
        alpha,
        target,
        features,
        rank_conf_scale=0.10,
        head_preference_weight=0.25,
    )
    assert torch.isfinite(loss)
    assert stats["head_mean_weight"] < stats["tail_mid_mean_weight"]


def test_empty_a0_protection_returns_differentiable_zero():
    alpha = torch.tensor([0.4, 0.6], requires_grad=True)
    features = torch.zeros(2, 17)
    features[:, 6] = torch.tensor([0.30, 0.30])
    features[:, 7] = torch.tensor([0.10, 0.10])
    loss, stats = a0_protection_loss(alpha, features)
    loss.backward()
    assert float(loss.detach()) == 0.0
    assert stats["protected_count"] == 0
    assert torch.all(alpha.grad == 0)


def test_pcaef_training_wrapper_runs_with_v4_compatible_fake_base():
    import types
    import numpy as np
    import torch.nn as nn
    from formal_pcaef_v1 import train_residual_gate_pcaef

    class Gate(nn.Module):
        def __init__(self, input_dim, hidden_dim, dropout, alpha_scale):
            super().__init__()
            self.alpha_scale = alpha_scale
            self.net = nn.Linear(input_dim, 1)
        def forward(self, x):
            return 0.5 + self.alpha_scale * torch.tanh(self.net(x).squeeze(-1))

    fake = types.SimpleNamespace()
    fake.ResidualDynamicGate = Gate
    fake.set_seed = lambda seed: torch.manual_seed(seed)
    fake.fused_score_from_features = lambda x, a: (1-a)*x[:,0] + a*x[:,1]
    train_residual_gate_pcaef.base_module = fake

    rng = np.random.default_rng(7)
    xp = rng.normal(size=(16, 17)).astype(np.float32)
    xn = rng.normal(size=(16, 17)).astype(np.float32)
    xp[:, 14:17] = 0
    xn[:, 14:17] = 0
    xp[:, 14] = 1
    xn[:, 16] = 1
    xp[:, 6:8] = rng.random((16, 2))
    xn[:, 6:8] = rng.random((16, 2))
    yp = np.full(16, 0.6, dtype=np.float32)
    yn = np.full(16, 0.4, dtype=np.float32)
    model, meta = train_residual_gate_pcaef(
        xp, xn, yp, yn, xp[:8], xn[:8], yp[:8], yn[:8],
        42, 8, 0.0, 0.2, 1e-3, 0.0, 2, 8, 2,
        0.05, 0.25, 0.25, torch.device("cpu")
    )
    assert isinstance(model, Gate)
    assert meta["architecture_is_v4_compatible"] is True
    assert meta["best_dev_diagnostics"] is not None
