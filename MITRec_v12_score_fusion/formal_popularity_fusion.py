#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Formal validation-only popularity-aware fusion for one dataset/seed.

Protocol:
1. Load frozen A0 and A3 embeddings selected by validation.
2. Build tail/mid/head groups from TRAIN item degrees only.
3. Search three item-group fusion weights on VALIDATION only.
4. Freeze the selected weights.
5. Evaluate TEST exactly once.
6. Save all settings and results to JSON.

Score for item i:
    s(u, i) = (1 - alpha_group(i)) * <u_A0, i_A0>
              + alpha_group(i) * <u_A3, i_A3>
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


def build_alpha_vector(item_groups, alphas):
    alpha_vector = np.empty(len(item_groups), dtype=np.float32)
    alpha_vector[item_groups == 0] = float(alphas[0])
    alpha_vector[item_groups == 1] = float(alphas[1])
    alpha_vector[item_groups == 2] = float(alphas[2])
    return alpha_vector


def build_fused_embeddings(
    user_a0,
    item_a0,
    user_a3,
    item_a3,
    item_groups,
    alphas,
):
    alpha = build_alpha_vector(item_groups, alphas)[:, None]

    # The resulting inner product is exactly:
    # (1-alpha_i) * score_A0 + alpha_i * score_A3.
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


def evaluate_fusion(
    truth_dict,
    mask_dict,
    user_a0,
    item_a0,
    user_a3,
    item_a3,
    item_groups,
    alphas,
):
    fused_user, fused_item = build_fused_embeddings(
        user_a0,
        item_a0,
        user_a3,
        item_a3,
        item_groups,
        alphas,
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


def candidate_key(results, baseline_a0):
    summary = relative_changes(baseline_a0, results)

    # Primary: balanced validation score.
    # Tie-breakers: average relative change, then worst metric.
    return (
        balanced_score(results),
        summary["average_percent"],
        summary["worst_percent"],
    )


def coordinate_search(
    initial_alphas,
    values,
    rounds,
    valid_truth,
    valid_mask,
    user_a0,
    item_a0,
    user_a3,
    item_a3,
    item_groups,
    baseline_a0,
    history,
    stage,
):
    current = list(initial_alphas)

    current_results = evaluate_fusion(
        valid_truth,
        valid_mask,
        user_a0,
        item_a0,
        user_a3,
        item_a3,
        item_groups,
        tuple(current),
    )

    for round_index in range(int(rounds)):
        changed = False

        for coordinate in range(3):
            best_alphas = tuple(current)
            best_results = current_results
            best_key = candidate_key(
                best_results,
                baseline_a0,
            )

            for value in values:
                candidate = list(current)
                candidate[coordinate] = float(value)
                candidate = tuple(candidate)

                candidate_results = evaluate_fusion(
                    valid_truth,
                    valid_mask,
                    user_a0,
                    item_a0,
                    user_a3,
                    item_a3,
                    item_groups,
                    candidate,
                )

                summary = relative_changes(
                    baseline_a0,
                    candidate_results,
                )

                history.append(
                    {
                        "stage": stage,
                        "round": round_index + 1,
                        "coordinate": coordinate,
                        "alphas": list(candidate),
                        "valid_results": candidate_results,
                        "balanced_score": balanced_score(
                            candidate_results
                        ),
                        "summary_vs_a0": summary,
                    }
                )

                print(
                    "SEARCH",
                    "stage=",
                    stage,
                    "round=",
                    round_index + 1,
                    "coordinate=",
                    coordinate,
                    "alphas=",
                    candidate,
                    "balanced=",
                    "{:.8f}".format(
                        balanced_score(candidate_results)
                    ),
                    "avg_vs_a0=",
                    "{:+.3f}%".format(
                        summary["average_percent"]
                    ),
                    flush=True,
                )

                key = candidate_key(
                    candidate_results,
                    baseline_a0,
                )

                if key > best_key:
                    best_alphas = candidate
                    best_results = candidate_results
                    best_key = key

            if best_alphas != tuple(current):
                changed = True

            current = list(best_alphas)
            current_results = best_results

            print(
                "SELECTED_AFTER_COORDINATE =",
                tuple(current),
                flush=True,
            )

        if not changed:
            break

    return tuple(current), current_results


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
    parser.add_argument(
        "--output_dir",
        default="formal_fusion_results",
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
    parser.add_argument(
        "--coarse_rounds",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--fine_rounds",
        type=int,
        default=1,
    )

    args = parser.parse_args()

    a0_path = Path(args.a0_path)
    a3_path = Path(args.a3_path)

    if not a0_path.exists():
        raise FileNotFoundError(
            "Missing A0 embeddings: {}".format(a0_path)
        )

    if not a3_path.exists():
        raise FileNotFoundError(
            "Missing A3 embeddings: {}".format(a3_path)
        )

    with np.load(a0_path) as data:
        user_a0 = data["user_h"].astype(
            np.float32,
            copy=False,
        )
        item_a0 = data["item_h"].astype(
            np.float32,
            copy=False,
        )

    with np.load(a3_path) as data:
        user_a3 = data["user_h"].astype(
            np.float32,
            copy=False,
        )
        item_a3 = data["item_h"].astype(
            np.float32,
            copy=False,
        )

    if user_a0.shape != user_a3.shape:
        raise RuntimeError(
            "A0/A3 user embedding shapes differ: {} vs {}"
            .format(user_a0.shape, user_a3.shape)
        )

    if item_a0.shape != item_a3.shape:
        raise RuntimeError(
            "A0/A3 item embedding shapes differ: {} vs {}"
            .format(item_a0.shape, item_a3.shape)
        )

    (
        train_edges,
        _valid_edges,
        _test_edges,
        _train_user_items_dict,
        _train_mask_user_items_dict,
        valid_user_items_dict,
        valid_mask_user_items_dict,
        test_user_items_dict,
        test_mask_user_items_dict,
        _num_users,
        num_items,
        _v_feat,
        _t_feat,
    ) = load_data(args.dataset)

    train_edges = np.asarray(train_edges, dtype=np.int64)

    item_degree = np.bincount(
        train_edges[:, 1],
        minlength=num_items,
    )
    active_degree = item_degree[item_degree > 0]

    if active_degree.size == 0:
        raise RuntimeError("No active training items.")

    median_degree = float(np.median(active_degree))
    p90_degree = float(np.percentile(active_degree, 90))

    # 0: tail, 1: mid, 2: head.
    item_groups = np.zeros(num_items, dtype=np.int64)
    item_groups[item_degree > median_degree] = 1
    item_groups[item_degree > p90_degree] = 2

    valid_a0 = evaluate_mean_global_metrics(
        valid_user_items_dict,
        valid_mask_user_items_dict,
        user_a0,
        item_a0,
        k_list=[10, 20],
        metrics=["precision", "recall", "ndcg"],
    )

    valid_a3 = evaluate_mean_global_metrics(
        valid_user_items_dict,
        valid_mask_user_items_dict,
        user_a3,
        item_a3,
        k_list=[10, 20],
        metrics=["precision", "recall", "ndcg"],
    )

    print("=" * 100)
    print("FORMAL POPULARITY-AWARE FUSION")
    print("=" * 100)
    print("dataset =", args.dataset)
    print("seed =", args.seed)
    print("degree_median =", median_degree)
    print("degree_p90 =", p90_degree)
    print("VALID_A0 =", valid_a0)
    print("VALID_A3 =", valid_a3)

    history = []

    coarse_values = np.round(
        np.arange(
            0.0,
            1.0 + args.coarse_step / 2.0,
            args.coarse_step,
        ),
        10,
    ).tolist()

    coarse_alphas, coarse_results = coordinate_search(
        initial_alphas=(0.50, 0.50, 0.50),
        values=coarse_values,
        rounds=args.coarse_rounds,
        valid_truth=valid_user_items_dict,
        valid_mask=valid_mask_user_items_dict,
        user_a0=user_a0,
        item_a0=item_a0,
        user_a3=user_a3,
        item_a3=item_a3,
        item_groups=item_groups,
        baseline_a0=valid_a0,
        history=history,
        stage="coarse",
    )

    fine_value_sets = []

    for alpha in coarse_alphas:
        lower = max(0.0, alpha - args.fine_radius)
        upper = min(1.0, alpha + args.fine_radius)

        fine_value_sets.append(
            np.round(
                np.arange(
                    lower,
                    upper + args.fine_step / 2.0,
                    args.fine_step,
                ),
                10,
            ).tolist()
        )

    # Fine search uses coordinate-specific local grids.
    current_alphas = list(coarse_alphas)
    current_results = coarse_results

    for round_index in range(args.fine_rounds):
        changed = False

        for coordinate in range(3):
            best_alphas = tuple(current_alphas)
            best_results = current_results
            best_key = candidate_key(
                best_results,
                valid_a0,
            )

            for value in fine_value_sets[coordinate]:
                candidate = list(current_alphas)
                candidate[coordinate] = float(value)
                candidate = tuple(candidate)

                candidate_results = evaluate_fusion(
                    valid_user_items_dict,
                    valid_mask_user_items_dict,
                    user_a0,
                    item_a0,
                    user_a3,
                    item_a3,
                    item_groups,
                    candidate,
                )

                summary = relative_changes(
                    valid_a0,
                    candidate_results,
                )

                history.append(
                    {
                        "stage": "fine",
                        "round": round_index + 1,
                        "coordinate": coordinate,
                        "alphas": list(candidate),
                        "valid_results": candidate_results,
                        "balanced_score": balanced_score(
                            candidate_results
                        ),
                        "summary_vs_a0": summary,
                    }
                )

                key = candidate_key(
                    candidate_results,
                    valid_a0,
                )

                if key > best_key:
                    best_alphas = candidate
                    best_results = candidate_results
                    best_key = key

            if best_alphas != tuple(current_alphas):
                changed = True

            current_alphas = list(best_alphas)
            current_results = best_results

        if not changed:
            break

    selected_alphas = tuple(current_alphas)
    selected_valid = current_results

    print("FINAL_SELECTED_ALPHAS =", selected_alphas)
    print("FINAL_VALID_A0 =", valid_a0)
    print("FINAL_VALID_A3 =", valid_a3)
    print("FINAL_VALID_SELECTED =", selected_valid)

    # A0 and A3 were already evaluated once by main_formal.py.
    # Reuse their saved formal test results instead of touching test again.
    a0_meta_path = a0_path.parent / "best_embeddings_meta.json"
    a3_meta_path = a3_path.parent / "best_embeddings_meta.json"

    if not a0_meta_path.exists():
        raise FileNotFoundError(
            "Missing A0 metadata: {}".format(a0_meta_path)
        )

    if not a3_meta_path.exists():
        raise FileNotFoundError(
            "Missing A3 metadata: {}".format(a3_meta_path)
        )

    with a0_meta_path.open("r", encoding="utf-8") as meta_file:
        a0_meta = json.load(meta_file)

    with a3_meta_path.open("r", encoding="utf-8") as meta_file:
        a3_meta = json.load(meta_file)

    if a0_meta.get("test_evaluation_count") != 1:
        raise RuntimeError(
            "A0 metadata does not confirm one test evaluation."
        )

    if a3_meta.get("test_evaluation_count") != 1:
        raise RuntimeError(
            "A3 metadata does not confirm one test evaluation."
        )

    test_a0 = a0_meta["test_results"]
    test_a3 = a3_meta["test_results"]

    # The selected fusion touches the test set exactly once here,
    # after all alphas have been frozen on validation.
    test_selected = evaluate_fusion(
        test_user_items_dict,
        test_mask_user_items_dict,
        user_a0,
        item_a0,
        user_a3,
        item_a3,
        item_groups,
        selected_alphas,
    )

    summary_vs_a0 = relative_changes(
        test_a0,
        test_selected,
    )
    summary_vs_a3 = relative_changes(
        test_a3,
        test_selected,
    )

    print("FINAL_TEST_A0 =", test_a0)
    print("FINAL_TEST_A3 =", test_a3)
    print("FINAL_TEST_SELECTED =", test_selected)
    print(
        "FINAL_TEST_SELECTED_VS_A0 =",
        summary_vs_a0,
    )
    print(
        "FINAL_TEST_SELECTED_VS_A3 =",
        summary_vs_a3,
    )

    output_dir = (
        Path(args.output_dir)
        / args.dataset
        / "seed{}".format(args.seed)
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "popularity_fusion.json"

    output = {
        "dataset": args.dataset,
        "seed": int(args.seed),
        "protocol": (
            "validation_only_alpha_selection_"
            "test_once_after_freeze"
        ),
        "test_evaluation_count_selected_fusion": 1,
        "a0_path": str(a0_path),
        "a3_path": str(a3_path),
        "degree_thresholds_from_train": {
            "median": median_degree,
            "p90": p90_degree,
        },
        "selected_alphas_tail_mid_head": list(
            selected_alphas
        ),
        "validation": {
            "a0": valid_a0,
            "a3": valid_a3,
            "selected": selected_valid,
            "selected_vs_a0": relative_changes(
                valid_a0,
                selected_valid,
            ),
        },
        "test": {
            "a0": test_a0,
            "a3": test_a3,
            "selected": test_selected,
            "selected_vs_a0": summary_vs_a0,
            "selected_vs_a3": summary_vs_a3,
        },
        "search_history": history,
    }

    output_path.write_text(
        json.dumps(
            output,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("RESULT_SAVED =", output_path)


if __name__ == "__main__":
    main()
