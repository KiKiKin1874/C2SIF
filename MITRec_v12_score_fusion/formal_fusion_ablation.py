#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Formal ablation for MITRec dual-expert fusion.

Compares:
1. A0
2. A3
3. Fixed 0.5 fusion
4. Validation-selected global single-alpha fusion
5. Existing popularity-aware group-wise fusion
"""

import argparse
import json
from pathlib import Path

import numpy as np

from MITRec.load_data import load_data
from MITRec.evaluation.ranking import evaluate_mean_global_metrics


METRIC_KEYS = (
    "recall@10",
    "recall@20",
    "ndcg@10",
    "ndcg@20",
)


def balanced_score(results):
    values = np.asarray(
        [max(float(results[key]), 1e-12) for key in METRIC_KEYS],
        dtype=np.float64,
    )
    return float(np.exp(np.mean(np.log(values))))


def relative_changes(baseline, current):
    changes = {
        key: (
            float(current[key]) / float(baseline[key]) - 1.0
        ) * 100.0
        for key in METRIC_KEYS
    }
    values = np.asarray(list(changes.values()), dtype=np.float64)

    return {
        "changes_percent": changes,
        "average_percent": float(values.mean()),
        "worst_percent": float(values.min()),
        "positive_count": int((values > 0.0).sum()),
    }


def build_global_fused_embeddings(
    user_a0,
    item_a0,
    user_a3,
    item_a3,
    alpha,
):
    alpha = float(alpha)

    fused_user = np.concatenate(
        [user_a0, user_a3],
        axis=1,
    ).astype(np.float32, copy=False)

    fused_item = np.concatenate(
        [
            (1.0 - alpha) * item_a0,
            alpha * item_a3,
        ],
        axis=1,
    ).astype(np.float32, copy=False)

    return fused_user, fused_item


def evaluate_global_fusion(
    truth_dict,
    mask_dict,
    user_a0,
    item_a0,
    user_a3,
    item_a3,
    alpha,
):
    fused_user, fused_item = build_global_fused_embeddings(
        user_a0,
        item_a0,
        user_a3,
        item_a3,
        alpha,
    )

    return evaluate_mean_global_metrics(
        truth_dict,
        mask_dict,
        fused_user,
        fused_item,
        k_list=[10, 20],
        metrics=[
            "precision",
            "recall",
            "ndcg",
        ],
    )


def load_embeddings(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    with np.load(path) as data:
        user_h = data["user_h"].astype(
            np.float32,
            copy=False,
        )
        item_h = data["item_h"].astype(
            np.float32,
            copy=False,
        )

    return user_h, item_h


def load_meta(embedding_path):
    meta_path = Path(embedding_path).parent / "best_embeddings_meta.json"

    if not meta_path.exists():
        raise FileNotFoundError(meta_path)

    data = json.loads(meta_path.read_text(encoding="utf-8"))

    if data.get("test_evaluation_count") != 1:
        raise RuntimeError(
            "Metadata does not confirm one formal test evaluation: "
            + str(meta_path)
        )

    return data


def select_global_alpha(
    valid_truth,
    valid_mask,
    user_a0,
    item_a0,
    user_a3,
    item_a3,
    coarse_step,
    fine_step,
    fine_radius,
):
    history = []

    coarse_values = np.round(
        np.arange(
            0.0,
            1.0 + coarse_step / 2.0,
            coarse_step,
        ),
        10,
    )

    best_alpha = None
    best_results = None
    best_key = None

    for alpha in coarse_values:
        results = evaluate_global_fusion(
            valid_truth,
            valid_mask,
            user_a0,
            item_a0,
            user_a3,
            item_a3,
            float(alpha),
        )

        key = (
            balanced_score(results),
            float(results["recall@20"]),
            float(results["ndcg@20"]),
        )

        history.append(
            {
                "stage": "coarse",
                "alpha": float(alpha),
                "valid_results": results,
                "balanced_score": balanced_score(results),
            }
        )

        if best_key is None or key > best_key:
            best_key = key
            best_alpha = float(alpha)
            best_results = results

    lower = max(0.0, best_alpha - fine_radius)
    upper = min(1.0, best_alpha + fine_radius)

    fine_values = np.round(
        np.arange(
            lower,
            upper + fine_step / 2.0,
            fine_step,
        ),
        10,
    )

    for alpha in fine_values:
        results = evaluate_global_fusion(
            valid_truth,
            valid_mask,
            user_a0,
            item_a0,
            user_a3,
            item_a3,
            float(alpha),
        )

        key = (
            balanced_score(results),
            float(results["recall@20"]),
            float(results["ndcg@20"]),
        )

        history.append(
            {
                "stage": "fine",
                "alpha": float(alpha),
                "valid_results": results,
                "balanced_score": balanced_score(results),
            }
        )

        if key > best_key:
            best_key = key
            best_alpha = float(alpha)
            best_results = results

    return best_alpha, best_results, history


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        choices=("sports", "clothing", "baby"),
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--a0_path", required=True)
    parser.add_argument("--a3_path", required=True)
    parser.add_argument("--groupwise_json", required=True)
    parser.add_argument(
        "--output_dir",
        default="formal_ablation_results",
    )
    parser.add_argument(
        "--coarse_step",
        type=float,
        default=0.10,
    )
    parser.add_argument(
        "--fine_step",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--fine_radius",
        type=float,
        default=0.10,
    )

    args = parser.parse_args()

    user_a0, item_a0 = load_embeddings(args.a0_path)
    user_a3, item_a3 = load_embeddings(args.a3_path)

    if user_a0.shape != user_a3.shape:
        raise RuntimeError(
            "User embedding shapes differ: {} vs {}"
            .format(user_a0.shape, user_a3.shape)
        )

    if item_a0.shape != item_a3.shape:
        raise RuntimeError(
            "Item embedding shapes differ: {} vs {}"
            .format(item_a0.shape, item_a3.shape)
        )

    a0_meta = load_meta(args.a0_path)
    a3_meta = load_meta(args.a3_path)

    groupwise_path = Path(args.groupwise_json)
    if not groupwise_path.exists():
        raise FileNotFoundError(groupwise_path)

    groupwise_data = json.loads(
        groupwise_path.read_text(encoding="utf-8")
    )

    (
        _train_edges,
        _valid_edges,
        _test_edges,
        _train_user_items_dict,
        _train_mask_user_items_dict,
        valid_user_items_dict,
        valid_mask_user_items_dict,
        test_user_items_dict,
        test_mask_user_items_dict,
        _num_users,
        _num_items,
        _v_feat,
        _t_feat,
    ) = load_data(args.dataset)

    valid_a0 = a0_meta["valid_results"]
    valid_a3 = a3_meta["valid_results"]
    test_a0 = a0_meta["test_results"]
    test_a3 = a3_meta["test_results"]

    fixed_alpha = 0.50

    fixed_valid = evaluate_global_fusion(
        valid_user_items_dict,
        valid_mask_user_items_dict,
        user_a0,
        item_a0,
        user_a3,
        item_a3,
        fixed_alpha,
    )

    selected_global_alpha, global_valid, search_history = (
        select_global_alpha(
            valid_user_items_dict,
            valid_mask_user_items_dict,
            user_a0,
            item_a0,
            user_a3,
            item_a3,
            args.coarse_step,
            args.fine_step,
            args.fine_radius,
        )
    )

    fixed_test = evaluate_global_fusion(
        test_user_items_dict,
        test_mask_user_items_dict,
        user_a0,
        item_a0,
        user_a3,
        item_a3,
        fixed_alpha,
    )

    global_test = evaluate_global_fusion(
        test_user_items_dict,
        test_mask_user_items_dict,
        user_a0,
        item_a0,
        user_a3,
        item_a3,
        selected_global_alpha,
    )

    groupwise_valid = groupwise_data["validation"]["selected"]
    groupwise_test = groupwise_data["test"]["selected"]
    groupwise_alphas = groupwise_data[
        "selected_alphas_tail_mid_head"
    ]

    results = {
        "dataset": args.dataset,
        "seed": int(args.seed),
        "protocol": (
            "validation_only_global_alpha_selection_"
            "test_once_per_new_ablation"
        ),
        "methods": {
            "A0": {
                "valid": valid_a0,
                "test": test_a0,
                "test_vs_a0": relative_changes(
                    test_a0,
                    test_a0,
                ),
            },
            "A3": {
                "valid": valid_a3,
                "test": test_a3,
                "test_vs_a0": relative_changes(
                    test_a0,
                    test_a3,
                ),
            },
            "Fixed_0.5": {
                "alpha": fixed_alpha,
                "valid": fixed_valid,
                "test": fixed_test,
                "test_vs_a0": relative_changes(
                    test_a0,
                    fixed_test,
                ),
                "test_evaluation_count": 1,
            },
            "Global_alpha": {
                "selected_alpha": selected_global_alpha,
                "valid": global_valid,
                "test": global_test,
                "test_vs_a0": relative_changes(
                    test_a0,
                    global_test,
                ),
                "test_evaluation_count": 1,
            },
            "Groupwise": {
                "selected_alphas_tail_mid_head": groupwise_alphas,
                "valid": groupwise_valid,
                "test": groupwise_test,
                "test_vs_a0": relative_changes(
                    test_a0,
                    groupwise_test,
                ),
                "test_evaluation_count": (
                    groupwise_data.get(
                        "test_evaluation_count_selected_fusion",
                        1,
                    )
                ),
            },
        },
        "global_alpha_search_history": search_history,
    }

    print("=" * 100)
    print("FORMAL ABLATION")
    print("=" * 100)
    print("dataset =", args.dataset)
    print("seed =", args.seed)
    print("GLOBAL_SELECTED_ALPHA =", selected_global_alpha)
    print("GROUPWISE_SELECTED_ALPHAS =", groupwise_alphas)

    for method_name in (
        "A0",
        "A3",
        "Fixed_0.5",
        "Global_alpha",
        "Groupwise",
    ):
        method = results["methods"][method_name]
        print(method_name, "TEST =", method["test"])
        print(
            method_name,
            "VS_A0 =",
            method["test_vs_a0"],
        )

    output_dir = (
        Path(args.output_dir)
        / args.dataset
        / "seed{}".format(args.seed)
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "ablation.json"
    output_path.write_text(
        json.dumps(
            results,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("RESULT_SAVED =", output_path)


if __name__ == "__main__":
    main()
