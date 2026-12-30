#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Validation-only residual fusion search for A0/A3/A4 on Sports.

Base score:
    s_base = (1 - alpha_g) * s_A0 + alpha_g * s_A3

Residual A4 fusion:
    s_final = (1 - beta_g) * s_base + beta_g * s_A4

where g is the train-popularity group:
    tail, mid, head

The script searches beta_tail, beta_mid, beta_head on VALIDATION only.
It never reads or evaluates the test set.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from MITRec.load_data import load_data


METRICS = ("recall@10", "recall@20", "ndcg@10", "ndcg@20")

CONFIG = {
    "a0": Path("results_fusion/A0/best_embeddings.npz"),
    "a3": Path("results_fusion/A3/best_embeddings.npz"),
    "a4": Path(
        "results_tail/sports/A4_gamma05_w3/best_embeddings.npz"
    ),
    # Current validation-selected A0/A3 popularity-aware weights:
    # tail, mid, head
    "base_alphas": (0.75, 0.50, 0.45),
}


def get_items(mapping, user_id):
    if isinstance(mapping, dict):
        value = mapping.get(user_id, mapping.get(str(user_id), []))
    else:
        value = mapping[user_id] if 0 <= user_id < len(mapping) else []

    if value is None:
        return np.empty(0, dtype=np.int64)

    return np.asarray(list(value), dtype=np.int64)


def get_users(mapping):
    if isinstance(mapping, dict):
        users = [
            int(user_id)
            for user_id, items in mapping.items()
            if items is not None and len(items) > 0
        ]
    else:
        users = [
            user_id
            for user_id, items in enumerate(mapping)
            if items is not None and len(items) > 0
        ]

    return np.asarray(sorted(users), dtype=np.int64)


def mask_seen(scores, users, mask_dict):
    item_count = scores.shape[1]

    for row, user_id in enumerate(users):
        items = get_items(mask_dict, int(user_id))

        if items.size == 0:
            continue

        items = items[(items >= 0) & (items < item_count)]
        scores[row, items] = -np.inf


def topk_indices(scores, k):
    indices = np.argpartition(scores, -k, axis=1)[:, -k:]
    values = np.take_along_axis(scores, indices, axis=1)
    order = np.argsort(-values, axis=1)
    return np.take_along_axis(indices, order, axis=1)


def per_user_metrics(top20, users, truth_dict):
    output = np.zeros((len(users), 4), dtype=np.float64)
    discount10 = 1.0 / np.log2(np.arange(2, 12))
    discount20 = 1.0 / np.log2(np.arange(2, 22))

    for row, user_id in enumerate(users):
        truth = get_items(truth_dict, int(user_id))

        if truth.size == 0:
            continue

        truth_set = set(map(int, truth))
        hit20 = np.asarray(
            [int(item) in truth_set for item in top20[row]],
            dtype=np.float64,
        )
        hit10 = hit20[:10]

        recall10 = float(hit10.sum()) / float(len(truth_set))
        recall20 = float(hit20.sum()) / float(len(truth_set))

        idcg10 = float(discount10[: min(len(truth_set), 10)].sum())
        idcg20 = float(discount20[: min(len(truth_set), 20)].sum())

        ndcg10 = (
            float((hit10 * discount10).sum()) / idcg10
            if idcg10 > 0
            else 0.0
        )
        ndcg20 = (
            float((hit20 * discount20).sum()) / idcg20
            if idcg20 > 0
            else 0.0
        )

        output[row] = (recall10, recall20, ndcg10, ndcg20)

    return output


def aggregate(parts):
    values = np.concatenate(parts, axis=0)
    means = values.mean(axis=0)

    return {
        name: float(value)
        for name, value in zip(METRICS, means)
    }


def balanced_score(results):
    values = np.asarray(
        [max(float(results[name]), 1e-12) for name in METRICS],
        dtype=np.float64,
    )
    return float(np.exp(np.mean(np.log(values))))


def relative_summary(baseline, current):
    changes = {
        name: (float(current[name]) / float(baseline[name]) - 1.0) * 100.0
        for name in METRICS
    }
    values = np.asarray(list(changes.values()), dtype=np.float64)

    return {
        "changes_percent": changes,
        "average_percent": float(values.mean()),
        "worst_percent": float(values.min()),
        "positive_count": int((values > 0).sum()),
    }


def print_comparison(title, baseline, current):
    summary = relative_summary(baseline, current)

    print("\n" + title)
    print("-" * 100)

    for name in METRICS:
        print(
            f"{name:10s}: "
            f"Baseline={baseline[name]:.8f}  "
            f"Current={current[name]:.8f}  "
            f"Change={summary['changes_percent'][name]:+.3f}%"
        )

    print(f"平均相对提升：{summary['average_percent']:+.3f}%")
    print(f"最差单项变化：{summary['worst_percent']:+.3f}%")
    print(f"提升指标数量：{summary['positive_count']}/4")

    return summary


def make_group_vector(item_groups, values):
    vector = np.empty(len(item_groups), dtype=np.float32)
    vector[item_groups == 0] = float(values[0])
    vector[item_groups == 1] = float(values[1])
    vector[item_groups == 2] = float(values[2])
    return vector


def evaluate(
    users,
    truth_dict,
    mask_dict,
    user0,
    item0,
    user3,
    item3,
    user4,
    item4,
    item_groups,
    base_alphas,
    betas,
    batch_size,
    device,
):
    alpha_vector = torch.from_numpy(
        make_group_vector(item_groups, base_alphas)
    ).to(device)

    beta_vector = torch.from_numpy(
        make_group_vector(item_groups, betas)
    ).to(device)

    metric_parts = []

    with torch.no_grad():
        for start in range(0, len(users), batch_size):
            end = min(start + batch_size, len(users))
            batch_users_np = users[start:end]
            batch_users = torch.from_numpy(batch_users_np).to(device)

            score0 = user0[batch_users] @ item0.T
            score3 = user3[batch_users] @ item3.T
            score4 = user4[batch_users] @ item4.T

            base_score = (
                score0
                + alpha_vector.unsqueeze(0) * (score3 - score0)
            )

            final_score = (
                base_score
                + beta_vector.unsqueeze(0) * (score4 - base_score)
            )

            final_np = final_score.cpu().numpy()
            mask_seen(final_np, batch_users_np, mask_dict)

            top20 = topk_indices(final_np, 20)
            metric_parts.append(
                per_user_metrics(
                    top20,
                    batch_users_np,
                    truth_dict,
                )
            )

    return aggregate(metric_parts)


def candidate_better(candidate, incumbent, baseline):
    candidate_summary = relative_summary(
        baseline,
        candidate["results"],
    )
    incumbent_summary = relative_summary(
        baseline,
        incumbent["results"],
    )

    candidate_feasible = candidate_summary["worst_percent"] >= -0.20
    incumbent_feasible = incumbent_summary["worst_percent"] >= -0.20

    if candidate_feasible != incumbent_feasible:
        return candidate_feasible

    candidate_key = (
        balanced_score(candidate["results"]),
        candidate_summary["average_percent"],
        candidate_summary["worst_percent"],
    )
    incumbent_key = (
        balanced_score(incumbent["results"]),
        incumbent_summary["average_percent"],
        incumbent_summary["worst_percent"],
    )

    return candidate_key > incumbent_key


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--beta_max", type=float, default=0.30)
    parser.add_argument("--beta_step", type=float, default=0.05)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results_a4_residual_validation",
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    for key in ("a0", "a3", "a4"):
        if not CONFIG[key].exists():
            raise FileNotFoundError(
                f"Missing {key} embedding file: {CONFIG[key]}"
            )

    arrays = {}

    for key in ("a0", "a3", "a4"):
        with np.load(CONFIG[key]) as data:
            arrays[key] = {
                "user": data["user_h"].astype(np.float32, copy=False),
                "item": data["item_h"].astype(np.float32, copy=False),
            }

    (
        train_edges,
        _valid_edges,
        _test_edges,
        _train_user_items_dict,
        _train_mask_user_items_dict,
        valid_user_items_dict,
        valid_mask_user_items_dict,
        _test_user_items_dict,
        _test_mask_user_items_dict,
        _num_users,
        num_items,
        _v_feat,
        _t_feat,
    ) = load_data("sports")

    train_edges = np.asarray(train_edges, dtype=np.int64)
    item_degree = np.bincount(
        train_edges[:, 1],
        minlength=num_items,
    )
    active_degree = item_degree[item_degree > 0]

    median_degree = float(np.median(active_degree))
    p90_degree = float(np.percentile(active_degree, 90))

    item_groups = np.zeros(num_items, dtype=np.int64)
    item_groups[item_degree > median_degree] = 1
    item_groups[item_degree > p90_degree] = 2

    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)

    tensors = {}

    for key in ("a0", "a3", "a4"):
        tensors[key] = {
            "user": torch.from_numpy(arrays[key]["user"]).to(device),
            "item": torch.from_numpy(arrays[key]["item"]).to(device),
        }

    valid_users = get_users(valid_user_items_dict)
    base_alphas = tuple(float(x) for x in CONFIG["base_alphas"])

    baseline_betas = (0.0, 0.0, 0.0)

    print("=" * 100)
    print("A4 residual fusion: validation-only search")
    print("=" * 100)
    print("base alphas (tail, mid, head):", base_alphas)
    print("degree median:", median_degree)
    print("degree p90:", p90_degree)

    baseline_results = evaluate(
        valid_users,
        valid_user_items_dict,
        valid_mask_user_items_dict,
        tensors["a0"]["user"],
        tensors["a0"]["item"],
        tensors["a3"]["user"],
        tensors["a3"]["item"],
        tensors["a4"]["user"],
        tensors["a4"]["item"],
        item_groups,
        base_alphas,
        baseline_betas,
        args.batch_size,
        device,
    )

    print("\nVALID BASE A0/A3 =", baseline_results)

    beta_grid = np.round(
        np.arange(
            0.0,
            args.beta_max + args.beta_step / 2.0,
            args.beta_step,
        ),
        10,
    ).tolist()

    current_betas = list(baseline_betas)
    current_results = baseline_results
    history = []

    for round_index in range(args.rounds):
        changed = False
        print(f"\nSearch round {round_index + 1}")

        for coordinate in (0, 1, 2):
            incumbent = {
                "betas": tuple(current_betas),
                "results": current_results,
            }
            best = incumbent

            for value in beta_grid:
                candidate_betas = list(current_betas)
                candidate_betas[coordinate] = float(value)

                candidate_results = evaluate(
                    valid_users,
                    valid_user_items_dict,
                    valid_mask_user_items_dict,
                    tensors["a0"]["user"],
                    tensors["a0"]["item"],
                    tensors["a3"]["user"],
                    tensors["a3"]["item"],
                    tensors["a4"]["user"],
                    tensors["a4"]["item"],
                    item_groups,
                    base_alphas,
                    tuple(candidate_betas),
                    args.batch_size,
                    device,
                )

                summary = relative_summary(
                    baseline_results,
                    candidate_results,
                )

                record = {
                    "round": round_index + 1,
                    "coordinate": coordinate,
                    "betas": list(candidate_betas),
                    "results": candidate_results,
                    "summary_vs_base": summary,
                }
                history.append(record)

                print(
                    "coordinate=",
                    coordinate,
                    "betas=",
                    tuple(candidate_betas),
                    "avg_vs_base=",
                    f"{summary['average_percent']:+.3f}%",
                    "worst_vs_base=",
                    f"{summary['worst_percent']:+.3f}%",
                    "positive=",
                    f"{summary['positive_count']}/4",
                )

                candidate = {
                    "betas": tuple(candidate_betas),
                    "results": candidate_results,
                }

                if candidate_better(
                    candidate,
                    best,
                    baseline_results,
                ):
                    best = candidate

            if best["betas"] != tuple(current_betas):
                changed = True

            current_betas = list(best["betas"])
            current_results = best["results"]

            print(
                "selected after coordinate",
                coordinate,
                "=",
                tuple(current_betas),
            )

        if not changed:
            print("No coordinate changed; stop.")
            break

    final_betas = tuple(current_betas)
    final_results = current_results

    print("\n" + "=" * 100)
    print("FINAL VALIDATION RESULT")
    print("=" * 100)
    print("FINAL_SELECTED_BETAS =", final_betas)
    print("FINAL_VALID_BASE =", baseline_results)
    print("FINAL_VALID_SELECTED =", final_results)

    final_summary = print_comparison(
        "验证集：加入A4残差后相对当前A0/A3流行度融合",
        baseline_results,
        final_results,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "sports_a4_residual_validation.json"

    output = {
        "dataset": "sports",
        "validation_only": True,
        "base_alphas_tail_mid_head": list(base_alphas),
        "selected_betas_tail_mid_head": list(final_betas),
        "baseline_results": baseline_results,
        "selected_results": final_results,
        "summary_vs_base": final_summary,
        "history": history,
    }

    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("RESULT_SAVED =", output_path)


if __name__ == "__main__":
    main()
