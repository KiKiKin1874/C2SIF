import pytest
import torch

from v4c_losses import balanced_direction_loss


def test_balanced_direction_loss_matches_expected_margin_penalty():
    alpha = torch.tensor([0.45, 0.35, 0.55, 0.65], requires_grad=True)
    targets = torch.tensor([0.30, 0.30, 0.70, 0.70])

    loss, stats = balanced_direction_loss(
        alpha,
        targets,
        margin_a0=0.40,
        margin_a3=0.60,
        weight_a0=0.50,
        weight_a3=0.50,
    )

    assert loss.item() == pytest.approx(0.025, abs=1e-7)
    assert stats["a0_count"] == 2
    assert stats["a3_count"] == 2
    assert stats["a0_loss"].item() == pytest.approx(0.025, abs=1e-7)
    assert stats["a3_loss"].item() == pytest.approx(0.025, abs=1e-7)


def test_direction_loss_gradient_pushes_a0_down_and_a3_up():
    alpha = torch.tensor([0.45, 0.55], requires_grad=True)
    targets = torch.tensor([0.30, 0.70])

    loss, _ = balanced_direction_loss(alpha, targets)
    loss.backward()

    assert alpha.grad is not None
    assert alpha.grad[0].item() > 0.0  # gradient descent lowers A3 weight on A0-side sample
    assert alpha.grad[1].item() < 0.0  # gradient descent raises A3 weight on A3-side sample


def test_neutral_targets_are_ignored_and_missing_group_is_safe():
    alpha = torch.tensor([0.55, 0.65, 0.90], requires_grad=True)
    targets = torch.tensor([0.70, 0.70, 0.50])

    loss, stats = balanced_direction_loss(alpha, targets)
    loss.backward()

    assert torch.isfinite(loss)
    assert stats["a0_count"] == 0
    assert stats["a3_count"] == 2
    assert stats["neutral_count"] == 1
    assert alpha.grad[2].item() == pytest.approx(0.0, abs=1e-12)


def test_invalid_margins_raise_clear_error():
    alpha = torch.tensor([0.5])
    targets = torch.tensor([0.7])

    with pytest.raises(ValueError, match="margin_a0"):
        balanced_direction_loss(alpha, targets, margin_a0=0.7, margin_a3=0.6)
