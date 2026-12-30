#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Diagnose RACR-V1.1 label balance, router discrimination, and dev/test gap.

Run from the MITRec project root. This script does not train or modify models.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from MITRec.load_data import load_data
from formal_racr_v11 import evaluate_selected_config
from racr_v11_core import (
    FEATURE_NAMES,
    METRIC_KEYS,
    TwoHeadUtilityRouter,
    apply_feature_standardization,
    as_int_set,
    balanced_metric_score,
    build_group_info,
    load_embeddings,
)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def summarize_labels(name: str, data: dict[str, np.ndarray]) -> None:
    benefit = np.asarray(data["benefit_labels"], dtype=np.float64)
    harm = np.asarray(data["harm_labels"], dtype=np.float64)
    utility = np.asarray(data["utility"], dtype=np.float64)
    promote_k = np.asarray(data["promote_k"], dtype=np.int64)

    print(f"\n========== LABELS: {name} ==========")
    print("rows =", len(benefit))
    print("unique_users =", len(np.unique(data["user_ids"])))
    print("benefit =", int(np.sum(benefit > 0.5)),
          f"({np.mean(benefit > 0.5) * 100:.6f}%)")
    print("harm =", int(np.sum(harm > 0.5)),
          f"({np.mean(harm > 0.5) * 100:.6f}%)")
    neutral = (benefit < 0.5) & (harm < 0.5)
    print("neutral =", int(np.sum(neutral)),
          f"({np.mean(neutral) * 100:.6f}%)")
    print("utility_mean =", float(np.mean(utility)))
    print("utility_abs_mean =", float(np.mean(np.abs(utility))))

    for k in sorted(np.unique(promote_k).tolist()):
        mask = promote_k == k
        print(
            f"K={k}: rows={int(mask.sum())}, "
            f"benefit={np.mean(benefit[mask] > 0.5) * 100:.6f}%, "
            f"harm={np.mean(harm[mask] > 0.5) * 100:.6f}%, "
            f"neutral={np.mean(neutral[mask]) * 100:.6f}%, "
            f"utility_mean={float(np.mean(utility[mask])):.10f}"
        )


def average_ranks(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=np.float64)

    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        average_rank = (start + 1 + end) / 2.0
        ranks[order[start:end]] = average_rank
        start = end
    return ranks


def roc_auc_binary(labels: np.ndarray, scores: np.ndarray) -> float | None:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    positive = labels == 1
    negative = labels == 0
    n_pos = int(np.sum(positive))
    n_neg = int(np.sum(negative))
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = average_ranks(scores)
    rank_sum_pos = float(np.sum(ranks[positive]))
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def average_precision_binary(labels: np.ndarray, scores: np.ndarray) -> float | None:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(labels == 1))
    if n_pos == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    y = labels[order]
    tp = np.cumsum(y == 1)
    positions = np.arange(1, len(y) + 1)
    precision = tp / positions
    return float(np.sum(precision[y == 1]) / n_pos)


def predict_probabilities(
    model: TwoHeadUtilityRouter,
    features: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
    batch_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    x = apply_feature_standardization(features, mean, std)
    benefit_parts: list[np.ndarray] = []
    harm_parts: list[np.ndarray] = []

    model.eval()
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[start:start + batch_size]).to(device)
            benefit_logit, harm_logit = model(batch)
            benefit_parts.append(torch.sigmoid(benefit_logit).cpu().numpy())
            harm_parts.append(torch.sigmoid(harm_logit).cpu().numpy())

    return (
        np.concatenate(benefit_parts).astype(np.float32),
        np.concatenate(harm_parts).astype(np.float32),
    )


def report_head(
    name: str,
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    positive = labels == 1
    negative = labels == 0

    auc = roc_auc_binary(labels, probabilities)
    ap = average_precision_binary(labels, probabilities)
    prediction = probabilities >= 0.5
    accuracy = float(np.mean(prediction == positive))
    recall = (
        float(np.mean(prediction[positive]))
        if np.any(positive)
        else None
    )
    specificity = (
        float(np.mean(~prediction[negative]))
        if np.any(negative)
        else None
    )

    print(f"\n========== ROUTER HEAD: {name} ==========")
    print("positive_rate =", float(np.mean(positive)))
    print("probability_mean =", float(np.mean(probabilities)))
    print("probability_mean_positive =",
          float(np.mean(probabilities[positive])) if np.any(positive) else None)
    print("probability_mean_negative =",
          float(np.mean(probabilities[negative])) if np.any(negative) else None)
    print("roc_auc =", auc)
    print("average_precision =", ap)
    print("accuracy_at_0.5 =", accuracy)
    print("recall_at_0.5 =", recall)
    print("specificity_at_0.5 =", specificity)


def load_model(
    model_path: Path,
    device: torch.device,
) -> tuple[TwoHeadUtilityRouter, np.ndarray, np.ndarray, dict]:
    if not model_path.exists():
        raise FileNotFoundError(model_path)

    checkpoint = torch.load(model_path, map_location=device)
    meta = dict(checkpoint["model_meta"])
    model = TwoHeadUtilityRouter(
        input_dim=len(checkpoint.get("feature_names", FEATURE_NAMES)),
        hidden_dim=int(meta["hidden_dim"]),
        dropout=float(meta["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return (
        model,
        np.asarray(checkpoint["feature_mean"], dtype=np.float32),
        np.asarray(checkpoint["feature_std"], dtype=np.float32),
        checkpoint,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="sports",
                        choices=["sports", "clothing", "baby"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--a0_path",
        default="formal_results/sports/seed42/A0/best_embeddings.npz",
    )
    parser.add_argument(
        "--a3_path",
        default="formal_results/sports/seed42/A3/best_embeddings.npz",
    )
    parser.add_argument(
        "--data_dir",
        default="formal_racr_v11_data",
    )
    parser.add_argument(
        "--result_json",
        default="formal_racr_v11_results/sports/seed42/racr_v11_results.json",
    )
    parser.add_argument(
        "--model_path",
        default="formal_racr_v11_results/sports/seed42/racr_v11_model.pt",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
    )
    args = parser.parse_args()

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )

    base = Path(args.data_dir) / args.dataset / f"seed{args.seed}"
    train_data = load_npz(base / "route_train_counterfactual.npz")
    dev_data = load_npz(base / "route_dev_counterfactual.npz")
    metadata = json.loads(
        (base / "counterfactual_metadata.json").read_text(encoding="utf-8")
    )
    result = json.loads(
        Path(args.result_json).read_text(encoding="utf-8")
    )

    print("========== METADATA ==========")
    print("train_summary =", metadata["train_summary"])
    print("dev_summary =", metadata["dev_summary"])
    print("route_train_users =", len(metadata["route_train_users"]))
    print("route_dev_users =", len(metadata["route_dev_users"]))

    summarize_labels("route_train", train_data)
    summarize_labels("route_dev", dev_data)

    model, feature_mean, feature_std, _checkpoint = load_model(
        Path(args.model_path), device
    )
    p_benefit, p_harm = predict_probabilities(
        model,
        np.asarray(dev_data["features"], dtype=np.float32),
        feature_mean,
        feature_std,
        device,
    )
    report_head(
        "benefit",
        np.asarray(dev_data["benefit_labels"], dtype=np.int64),
        p_benefit,
    )
    report_head(
        "harm",
        np.asarray(dev_data["harm_labels"], dtype=np.int64),
        p_harm,
    )

    (
        train_edges,
        _valid_edges,
        _test_edges,
        _train_user_items,
        _train_mask,
        valid_user_items,
        valid_mask,
        _test_user_items,
        _test_mask,
        num_users,
        num_items,
        _v_feat,
        _t_feat,
    ) = load_data(args.dataset)

    user_a0, item_a0 = load_embeddings(args.a0_path)
    user_a3, item_a3 = load_embeddings(args.a3_path)
    group_info = build_group_info(train_edges, num_users, num_items)
    selected_config = result["selected_config"]

    dev_results, dev_behavior = evaluate_selected_config(
        user_ids=metadata["route_dev_users"],
        target_dict=valid_user_items,
        mask_dict=valid_mask,
        user_a0=user_a0,
        item_a0=item_a0,
        user_a3=user_a3,
        item_a3=item_a3,
        group_info=group_info,
        model=model,
        feature_mean=feature_mean,
        feature_std=feature_std,
        candidate_k=100,
        protected_topk=20,
        config=selected_config,
        device=device,
    )

    print("\n========== ROUTE-DEV BASELINES ==========")
    for method, metrics in dev_results.items():
        print(
            method,
            metrics,
            "balanced_score =",
            balanced_metric_score(metrics),
        )
    print("dev_routing_behavior =", dev_behavior)

    print("\n========== TEST BALANCED SCORES ==========")
    for method, metrics in result["test_results"].items():
        print(
            method,
            "balanced_score =",
            balanced_metric_score(metrics),
        )

    print("\n========== SELECTED CONFIG ==========")
    print({
        key: selected_config[key]
        for key in [
            "promote_k",
            "budget",
            "threshold",
            "harm_lambda",
            "balanced_score",
            "avg_promotions",
        ]
    })


if __name__ == "__main__":
    main()
