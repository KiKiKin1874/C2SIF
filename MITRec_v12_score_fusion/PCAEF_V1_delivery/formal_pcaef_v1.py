#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PCAEF-V1: popularity/confidence-aware asymmetric safe fusion.

This wrapper reuses the existing CAGate-V4B data construction, validation
split, gamma calibration, test evaluation, and standard ResidualDynamicGate
architecture. It changes only the training objective:

1. pairwise ranking remains the task loss;
2. Head and expert-consensus samples receive stronger static-fusion anchoring;
3. preference supervision is confidence weighted and downweighted on Head;
4. when A0 clearly ranks a positive item better, increasing A3 weight is
   explicitly penalized.

Because the underlying model architecture is unchanged, the existing
``gate_closed_loop_analysis.py`` can load the saved checkpoint.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pcaef_v1_losses import (
    a0_protection_loss,
    group_weighted_anchor_loss,
    weighted_preference_loss,
)


@dataclass
class PCAEFConfig:
    head_anchor_boost: float = 4.0
    consensus_anchor_boost: float = 2.0
    head_preference_weight: float = 0.25
    rank_conf_scale: float = 0.10
    confidence_floor: float = 0.25
    a0_protect_beta: float = 0.20


CONFIG = PCAEFConfig()


def _parse_custom_args(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--base_module", default=os.environ.get("V4B_BASE_MODULE"))
    parser.add_argument("--head_anchor_boost", type=float, default=4.0)
    parser.add_argument("--consensus_anchor_boost", type=float, default=2.0)
    parser.add_argument("--head_preference_weight", type=float, default=0.25)
    parser.add_argument("--rank_conf_scale", type=float, default=0.10)
    parser.add_argument("--confidence_floor", type=float, default=0.25)
    parser.add_argument("--a0_protect_beta", type=float, default=0.20)
    custom, remaining = parser.parse_known_args(argv)

    if custom.head_anchor_boost < 0 or custom.consensus_anchor_boost < 0:
        raise ValueError("anchor boosts must be non-negative")
    if not 0.0 <= custom.head_preference_weight <= 1.0:
        raise ValueError("head_preference_weight must be in [0, 1]")
    if custom.rank_conf_scale <= 0:
        raise ValueError("rank_conf_scale must be positive")
    if not 0.0 <= custom.confidence_floor <= 1.0:
        raise ValueError("confidence_floor must be in [0, 1]")
    if custom.a0_protect_beta < 0:
        raise ValueError("a0_protect_beta must be non-negative")

    global CONFIG
    CONFIG = PCAEFConfig(
        head_anchor_boost=float(custom.head_anchor_boost),
        consensus_anchor_boost=float(custom.consensus_anchor_boost),
        head_preference_weight=float(custom.head_preference_weight),
        rank_conf_scale=float(custom.rank_conf_scale),
        confidence_floor=float(custom.confidence_floor),
        a0_protect_beta=float(custom.a0_protect_beta),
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
            if exc.name != name:
                raise
    raise ModuleNotFoundError(
        "Cannot find the V4B base module. Put this file beside "
        "formal_dynamic_gate_fusion_v4_complementary.py or pass "
        "--base_module FILENAME_WITHOUT_PY. Tried: {}".format(", ".join(tried))
    )


def _tf(value):
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu())
    return float(value)


def _group_alpha_means(alpha, features):
    out = {}
    for name, index in (("tail", 14), ("mid", 15), ("head", 16)):
        mask = features[:, index] > 0.5
        out[name] = _tf(alpha[mask].mean()) if bool(mask.any()) else None
    return out


def _objective(base, xp, xn, yp, yn, ap, an, *, alpha_reg, preference_beta,
               negative_preference_weight, rank_margin):
    sp = base.fused_score_from_features(xp, ap)
    sn = base.fused_score_from_features(xn, an)
    rank_loss = F.softplus(-(sp - sn)).mean()

    anchor_pos, anchor_pos_stats = group_weighted_anchor_loss(
        ap,
        xp,
        head_anchor_boost=CONFIG.head_anchor_boost,
        consensus_anchor_boost=CONFIG.consensus_anchor_boost,
    )
    anchor_neg, anchor_neg_stats = group_weighted_anchor_loss(
        an,
        xn,
        head_anchor_boost=CONFIG.head_anchor_boost,
        consensus_anchor_boost=CONFIG.consensus_anchor_boost,
    )
    anchor_loss = anchor_pos + anchor_neg

    pref_pos, pref_pos_stats = weighted_preference_loss(
        ap,
        yp,
        xp,
        rank_conf_scale=CONFIG.rank_conf_scale,
        head_preference_weight=CONFIG.head_preference_weight,
        confidence_floor=CONFIG.confidence_floor,
    )
    pref_neg, pref_neg_stats = weighted_preference_loss(
        an,
        yn,
        xn,
        rank_conf_scale=CONFIG.rank_conf_scale,
        head_preference_weight=CONFIG.head_preference_weight,
        confidence_floor=CONFIG.confidence_floor,
    )
    pref_loss = pref_pos + float(negative_preference_weight) * pref_neg

    protect_loss, protect_stats = a0_protection_loss(
        ap,
        xp,
        rank_margin=float(rank_margin),
        rank_conf_scale=CONFIG.rank_conf_scale,
        confidence_floor=CONFIG.confidence_floor,
    )

    total = (
        rank_loss
        + float(alpha_reg) * anchor_loss
        + float(preference_beta) * pref_loss
        + CONFIG.a0_protect_beta * protect_loss
    )
    return {
        "total": total,
        "rank": rank_loss,
        "anchor": anchor_loss,
        "pref_pos": pref_pos,
        "pref_neg": pref_neg,
        "protect": protect_loss,
        "protect_stats": protect_stats,
        "anchor_pos_stats": anchor_pos_stats,
        "anchor_neg_stats": anchor_neg_stats,
        "pref_pos_stats": pref_pos_stats,
        "pref_neg_stats": pref_neg_stats,
    }


def train_residual_gate_pcaef(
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
    base = train_residual_gate_pcaef.base_module
    base.set_seed(seed)
    input_dim = int(x_pos_train.shape[1])
    model = base.ResidualDynamicGate(input_dim, hidden_dim, dropout, alpha_scale).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    tensors = [
        torch.from_numpy(array).to(device)
        for array in (
            x_pos_train,
            x_neg_train,
            y_pos_train,
            y_neg_train,
            x_pos_dev,
            x_neg_dev,
            y_pos_dev,
            y_neg_dev,
        )
    ]
    xp_train, xn_train, yp_train, yn_train, xp_dev, xn_dev, yp_dev, yn_dev = tensors

    n = int(x_pos_train.shape[0])
    if n <= 0:
        raise RuntimeError("PCAEF-V1 received an empty pairwise training set")
    indices = np.arange(n)
    best_state = None
    best_dev_loss = float("inf")
    best_diag = None
    bad_epochs = 0
    epoch = 0

    print("PCAEF_V1_CONFIG = {}".format(asdict(CONFIG)), flush=True)
    print("PCAEF_V1_PAIRWISE_TRAIN = {}".format(n), flush=True)
    print("PCAEF_V1_PAIRWISE_DEV = {}".format(len(x_pos_dev)), flush=True)

    for epoch in range(1, int(epochs) + 1):
        model.train()
        np.random.shuffle(indices)
        train_total = 0.0
        seen = 0
        for start in range(0, n, int(batch_size)):
            idx = indices[start:start + int(batch_size)]
            xp, xn, yp, yn = xp_train[idx], xn_train[idx], yp_train[idx], yn_train[idx]
            optimizer.zero_grad(set_to_none=True)
            ap, an = model(xp), model(xn)
            losses = _objective(
                base,
                xp,
                xn,
                yp,
                yn,
                ap,
                an,
                alpha_reg=alpha_reg,
                preference_beta=preference_beta,
                negative_preference_weight=negative_preference_weight,
                rank_margin=0.0,
            )
            if not bool(torch.isfinite(losses["total"])):
                raise FloatingPointError("Non-finite PCAEF-V1 training loss")
            losses["total"].backward()
            optimizer.step()
            train_total += _tf(losses["total"]) * len(idx)
            seen += len(idx)
        train_loss = train_total / max(seen, 1)

        model.eval()
        with torch.no_grad():
            ap, an = model(xp_dev), model(xn_dev)
            dev = _objective(
                base,
                xp_dev,
                xn_dev,
                yp_dev,
                yn_dev,
                ap,
                an,
                alpha_reg=alpha_reg,
                preference_beta=preference_beta,
                negative_preference_weight=negative_preference_weight,
                rank_margin=0.0,
            )
            if not bool(torch.isfinite(dev["total"])):
                raise FloatingPointError("Non-finite PCAEF-V1 dev loss")
            dev_loss = _tf(dev["total"])
            pos_group_means = _group_alpha_means(ap, xp_dev)
            neg_group_means = _group_alpha_means(an, xn_dev)
            alpha_all = torch.cat([ap, an])

        row = {
            "epoch": int(epoch),
            "train_loss": float(train_loss),
            "dev_total": dev_loss,
            "dev_rank": _tf(dev["rank"]),
            "dev_anchor": _tf(dev["anchor"]),
            "dev_pref_pos": _tf(dev["pref_pos"]),
            "dev_pref_neg": _tf(dev["pref_neg"]),
            "dev_a0_protect": _tf(dev["protect"]),
            "a0_protected_count": int(dev["protect_stats"]["protected_count"]),
            "a0_violation_rate": float(dev["protect_stats"]["violation_rate"]),
            "alpha_mean": _tf(alpha_all.mean()),
            "alpha_std": _tf(alpha_all.std(unbiased=False)),
            "positive_group_alpha": pos_group_means,
            "negative_group_alpha": neg_group_means,
        }
        print("PCAEF_V1_EPOCH = {}".format(row), flush=True)

        if dev_loss < best_dev_loss - 1e-6:
            best_dev_loss = dev_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            best_diag = row
            bad_epochs = 0
        else:
            bad_epochs += 1
        if bad_epochs >= int(patience):
            print("PCAEF_V1_EARLY_STOP = {}".format(epoch), flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    meta = {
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
        "pcaef_v1": asdict(CONFIG),
        "best_dev_diagnostics": best_diag,
        "alpha_is_A3_weight": True,
        "architecture_is_v4_compatible": True,
    }
    print("PCAEF_V1_BEST_DEV = {}".format(best_diag), flush=True)
    return model, meta


def _get_arg(argv, name, default=None):
    flag = "--" + name
    for index, value in enumerate(argv):
        if value == flag and index + 1 < len(argv):
            return argv[index + 1]
        if value.startswith(flag + "="):
            return value.split("=", 1)[1]
    return default


def _postprocess_outputs(argv):
    dataset = _get_arg(argv, "dataset")
    seed = _get_arg(argv, "seed")
    output_dir = _get_arg(argv, "output_dir", "formal_pcaef_v1_results")
    if dataset is None or seed is None:
        return
    run_dir = Path(output_dir) / dataset / "seed{}".format(seed)
    old_result = run_dir / "cagate_v4_results.json"
    old_model = run_dir / "cagate_v4_model.pt"
    if not old_result.exists() or not old_model.exists():
        return
    result = json.loads(old_result.read_text(encoding="utf-8"))
    result["method"] = (
        "PCAEF-V1 popularity- and confidence-aware asymmetric residual "
        "expert fusion"
    )
    result["pcaef_v1"] = asdict(CONFIG)
    if "CAGateV4" in result.get("test_results", {}):
        result["test_results"]["PCAEF_V1"] = dict(result["test_results"]["CAGateV4"])
    new_result = run_dir / "pcaef_v1_results.json"
    new_model = run_dir / "pcaef_v1_model.pt"
    new_result.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.copy2(old_model, new_model)
    print("PCAEF_V1_RESULT_SAVED = {}".format(new_result), flush=True)
    print("PCAEF_V1_MODEL_SAVED = {}".format(new_model), flush=True)


def main():
    base_name, remaining = _parse_custom_args(sys.argv[1:])
    base = _load_base_module(base_name)
    train_residual_gate_pcaef.base_module = base
    base.train_residual_gate = train_residual_gate_pcaef

    sys.argv = [sys.argv[0]] + remaining
    print("=" * 120)
    print("PCAEF-V1 POPULARITY/CONFIDENCE-AWARE ASYMMETRIC SAFE FUSION")
    print("Base module = {}".format(base.__name__))
    print("The V4B data, model architecture, gamma calibration, and evaluation protocol are retained.")
    print("=" * 120)
    base.main()
    _postprocess_outputs(remaining)


if __name__ == "__main__":
    main()
