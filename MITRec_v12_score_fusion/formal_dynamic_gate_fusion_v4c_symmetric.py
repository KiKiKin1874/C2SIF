#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""CAGate-V4C: symmetric complementary supervision for the existing V4B pipeline.

This file intentionally reuses the user's existing V4B data construction,
feature computation, validation split, gamma calibration, evaluation, and
checkpoint format. It only replaces ``train_residual_gate`` with a version that
adds an explicit two-sided directional margin loss:

- A0-side positive sample: alpha (A3 weight) should be <= 0.40.
- A3-side positive sample: alpha should be >= 0.60.
- A0 and A3 losses are averaged separately and then weighted, so one side cannot
  dominate simply because it has more samples.

The default base module is ``formal_dynamic_gate_fusion_v4_complementary.py``.
Set ``V4B_BASE_MODULE`` or pass ``--base_module`` when your local filename is
different. Pass the module name without the .py suffix.
"""

from __future__ import print_function

import argparse
import importlib
import os
import sys
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from v4c_losses import balanced_direction_loss


@dataclass
class V4CConfig:
    direction_beta: float = 0.10
    margin_a0: float = 0.40
    margin_a3: float = 0.60
    weight_a0: float = 0.50
    weight_a3: float = 0.50


CONFIG = V4CConfig()


def _parse_v4c_args(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--base_module", default=os.environ.get("V4B_BASE_MODULE"))
    parser.add_argument("--direction_beta", type=float, default=0.10)
    parser.add_argument("--direction_margin_a0", type=float, default=0.40)
    parser.add_argument("--direction_margin_a3", type=float, default=0.60)
    parser.add_argument("--direction_a0_weight", type=float, default=0.50)
    parser.add_argument("--direction_a3_weight", type=float, default=0.50)
    custom, remaining = parser.parse_known_args(argv)

    if custom.direction_beta < 0.0:
        raise ValueError("--direction_beta must be non-negative")
    if not (0.0 <= custom.direction_margin_a0 < custom.direction_margin_a3 <= 1.0):
        raise ValueError(
            "Expected 0 <= direction_margin_a0 < direction_margin_a3 <= 1"
        )
    if (
        custom.direction_a0_weight < 0.0
        or custom.direction_a3_weight < 0.0
        or custom.direction_a0_weight + custom.direction_a3_weight <= 0.0
    ):
        raise ValueError("direction side weights must be non-negative and not both zero")

    global CONFIG
    CONFIG = V4CConfig(
        direction_beta=float(custom.direction_beta),
        margin_a0=float(custom.direction_margin_a0),
        margin_a3=float(custom.direction_margin_a3),
        weight_a0=float(custom.direction_a0_weight),
        weight_a3=float(custom.direction_a3_weight),
    )
    return custom.base_module, remaining


def _load_base_module(explicit_name=None):
    candidates = []
    if explicit_name:
        candidates.append(explicit_name)
    candidates.extend(
        [
            "formal_dynamic_gate_fusion_v4_complementary",
            "formal_dynamic_gate_fusion_v4b_complementary",
            "formal_dynamic_gate_fusion_v4b",
        ]
    )

    tried = []
    for name in candidates:
        if not name or name in tried:
            continue
        tried.append(name)
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as exc:
            # Only continue when the candidate itself is missing. If a dependency
            # inside the candidate is missing, surface that real error.
            if exc.name != name:
                raise

    raise ModuleNotFoundError(
        "Cannot find the V4B base module. Put this script beside "
        "formal_dynamic_gate_fusion_v4_complementary.py, or run with "
        "--base_module YOUR_FILENAME_WITHOUT_PY. Tried: {}".format(", ".join(tried))
    )


def _tensor_float(value):
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu())
    return float(value)


def train_residual_gate_v4c(
    x_pos_train,
    x_neg_train,
    y_pos_train,
    y_neg_train,
    x_pos_dev,
    x_neg_dev,
    y_pos_dev,
    y_neg_dev,
    seed,
    hidden_dim,
    dropout,
    alpha_scale,
    lr,
    weight_decay,
    epochs,
    batch_size,
    patience,
    alpha_reg,
    preference_beta,
    negative_preference_weight,
    device,
):
    """Drop-in replacement for V4B's ``train_residual_gate``."""
    base = train_residual_gate_v4c.base_module
    base.set_seed(seed)

    input_dim = int(x_pos_train.shape[1])
    model = base.ResidualDynamicGate(input_dim, hidden_dim, dropout, alpha_scale).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    xp_train = torch.from_numpy(x_pos_train).to(device)
    xn_train = torch.from_numpy(x_neg_train).to(device)
    yp_train = torch.from_numpy(y_pos_train).to(device)
    yn_train = torch.from_numpy(y_neg_train).to(device)
    xp_dev = torch.from_numpy(x_pos_dev).to(device)
    xn_dev = torch.from_numpy(x_neg_dev).to(device)
    yp_dev = torch.from_numpy(y_pos_dev).to(device)
    yn_dev = torch.from_numpy(y_neg_dev).to(device)

    n = int(x_pos_train.shape[0])
    if n <= 0:
        raise RuntimeError("V4C received an empty pairwise training set")
    if int(epochs) <= 0:
        raise ValueError("epochs must be positive")

    indices = np.arange(n)
    best_state = None
    best_dev_loss = float("inf")
    best_dev_direction = None
    bad_epochs = 0
    epoch = 0

    print("Pairwise train pairs = {}".format(n), flush=True)
    print("Pairwise dev pairs = {}".format(x_pos_dev.shape[0]), flush=True)
    print(
        "V4C direction config: beta={:.4f}, A0<= {:.3f} (w={:.3f}), "
        "A3>= {:.3f} (w={:.3f})".format(
            CONFIG.direction_beta,
            CONFIG.margin_a0,
            CONFIG.weight_a0,
            CONFIG.margin_a3,
            CONFIG.weight_a3,
        ),
        flush=True,
    )

    for epoch in range(1, int(epochs) + 1):
        model.train()
        np.random.shuffle(indices)
        total_loss = 0.0
        total_seen = 0

        for start in range(0, n, int(batch_size)):
            idx = indices[start : start + int(batch_size)]
            xp = xp_train[idx]
            xn = xn_train[idx]
            yp = yp_train[idx]
            yn = yn_train[idx]

            optimizer.zero_grad()
            ap = model(xp)
            an = model(xn)
            sp = base.fused_score_from_features(xp, ap)
            sn = base.fused_score_from_features(xn, an)

            rank_loss = F.softplus(-(sp - sn)).mean()
            anchor_loss = ((ap - 0.5) ** 2).mean() + ((an - 0.5) ** 2).mean()
            pref_pos_loss = F.mse_loss(ap, yp)
            pref_neg_loss = F.mse_loss(an, yn)
            pref_loss = pref_pos_loss + float(negative_preference_weight) * pref_neg_loss
            direction_loss, _ = balanced_direction_loss(
                ap,
                yp,
                margin_a0=CONFIG.margin_a0,
                margin_a3=CONFIG.margin_a3,
                weight_a0=CONFIG.weight_a0,
                weight_a3=CONFIG.weight_a3,
            )

            loss = (
                rank_loss
                + float(alpha_reg) * anchor_loss
                + float(preference_beta) * pref_loss
                + CONFIG.direction_beta * direction_loss
            )
            loss.backward()
            optimizer.step()

            total_loss += _tensor_float(loss) * len(idx)
            total_seen += len(idx)

        train_loss = total_loss / max(total_seen, 1)

        model.eval()
        with torch.no_grad():
            ap = model(xp_dev)
            an = model(xn_dev)
            sp = base.fused_score_from_features(xp_dev, ap)
            sn = base.fused_score_from_features(xn_dev, an)

            dev_rank_loss = F.softplus(-(sp - sn)).mean()
            dev_anchor_loss = ((ap - 0.5) ** 2).mean() + ((an - 0.5) ** 2).mean()
            dev_pref_pos_loss = F.mse_loss(ap, yp_dev)
            dev_pref_neg_loss = F.mse_loss(an, yn_dev)
            dev_pref_loss = dev_pref_pos_loss + float(negative_preference_weight) * dev_pref_neg_loss
            dev_direction_loss, direction_stats = balanced_direction_loss(
                ap,
                yp_dev,
                margin_a0=CONFIG.margin_a0,
                margin_a3=CONFIG.margin_a3,
                weight_a0=CONFIG.weight_a0,
                weight_a3=CONFIG.weight_a3,
            )
            dev_loss_tensor = (
                dev_rank_loss
                + float(alpha_reg) * dev_anchor_loss
                + float(preference_beta) * dev_pref_loss
                + CONFIG.direction_beta * dev_direction_loss
            )
            dev_loss = _tensor_float(dev_loss_tensor)
            alpha_all = torch.cat([ap, an])
            alpha_mean = _tensor_float(alpha_all.mean())
            alpha_std = _tensor_float(alpha_all.std(unbiased=False))

        a0_acc = _tensor_float(direction_stats["a0_direction_accuracy"])
        a3_acc = _tensor_float(direction_stats["a3_direction_accuracy"])
        a0_margin_rate = _tensor_float(direction_stats["a0_margin_satisfied"])
        a3_margin_rate = _tensor_float(direction_stats["a3_margin_satisfied"])

        print(
            "Epoch {:03d} | train {:.6f} | dev {:.6f} | rank {:.6f} | pref+ {:.6f} | "
            "pref- {:.6f} | dir {:.6f} | A0dir {:.3f} | A3dir {:.3f} | "
            "A0margin {:.3f} | A3margin {:.3f} | alpha {:.4f}+-{:.4f}".format(
                epoch,
                train_loss,
                dev_loss,
                _tensor_float(dev_rank_loss),
                _tensor_float(dev_pref_pos_loss),
                _tensor_float(dev_pref_neg_loss),
                _tensor_float(dev_direction_loss),
                a0_acc,
                a3_acc,
                a0_margin_rate,
                a3_margin_rate,
                alpha_mean,
                alpha_std,
            ),
            flush=True,
        )

        if dev_loss < best_dev_loss - 1e-6:
            best_dev_loss = dev_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            best_dev_direction = {
                "a0_count": int(direction_stats["a0_count"]),
                "a3_count": int(direction_stats["a3_count"]),
                "neutral_count": int(direction_stats["neutral_count"]),
                "a0_direction_accuracy": a0_acc,
                "a3_direction_accuracy": a3_acc,
                "a0_margin_satisfied": a0_margin_rate,
                "a3_margin_satisfied": a3_margin_rate,
                "direction_loss": _tensor_float(dev_direction_loss),
            }
            bad_epochs = 0
        else:
            bad_epochs += 1

        if bad_epochs >= int(patience):
            print("Early stop at epoch {}".format(epoch), flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    return model, {
        "best_dev_loss": float(best_dev_loss),
        "input_dim": input_dim,
        "hidden_dim": int(hidden_dim),
        "dropout": float(dropout),
        "alpha_scale": float(alpha_scale),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "epochs_ran": int(epoch),
        "alpha_reg": float(alpha_reg),
        "preference_beta": float(preference_beta),
        "negative_preference_weight": float(negative_preference_weight),
        "v4c_symmetric_direction": {
            "direction_beta": CONFIG.direction_beta,
            "margin_a0": CONFIG.margin_a0,
            "margin_a3": CONFIG.margin_a3,
            "weight_a0": CONFIG.weight_a0,
            "weight_a3": CONFIG.weight_a3,
            "alpha_is_A3_weight": True,
        },
        "best_dev_direction_diagnostics": best_dev_direction,
    }


def main():
    base_module_name, remaining = _parse_v4c_args(sys.argv[1:])
    base = _load_base_module(base_module_name)
    train_residual_gate_v4c.base_module = base
    base.train_residual_gate = train_residual_gate_v4c

    sys.argv = [sys.argv[0]] + remaining
    print("=" * 120)
    print("CAGATE-V4C SYMMETRIC DIRECTIONAL GATE")
    print("Base module = {}".format(base.__name__))
    print("Only the gate training loss is replaced; data/evaluation protocol remains V4B-compatible.")
    print("=" * 120)
    base.main()


if __name__ == "__main__":
    main()
