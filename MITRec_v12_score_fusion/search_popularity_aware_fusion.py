#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Popularity-aware A0/A3 score fusion.

The item-specific fusion weight is piecewise constant:
- tail items: alpha_tail
- mid-popularity items: alpha_mid
- head items: alpha_head

All thresholds come from TRAINING item degrees.
All alpha selection is performed on VALIDATION only.
After the weights are frozen, TEST is evaluated once.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from MITRec.load_data import load_data


METRICS = ("recall@10", "recall@20", "ndcg@10", "ndcg@20")

CONFIGS = {
    "sports": {
        "a0": Path("results_fusion/A0/best_embeddings.npz"),
        "a3": Path("results_fusion/A3/best_embeddings.npz"),
        "base_alpha": 0.40,
    },
    "clothing": {
        "a0": Path("results_fusion/clothing/A0/best_embeddings.npz"),
        "a3": Path("results_fusion/clothing/A3/best_embeddings.npz"),
        "base_alpha": 0.45,
    },
    "baby": {
        "a0": Path("results_fusion/baby/A0/best_embeddings.npz"),
        "a3": Path("results_fusion/baby/A3/best_embeddings.npz"),
        "base_alpha": 0.55,
    },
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


def make_alpha_vector(item_groups, alphas):
    alpha_tail, alpha_mid, alpha_head = alphas

    alpha_vector = np.empty(len(item_groups), dtype=np.float32)
    alpha_vector[item_groups == 0] = alpha_tail
    alpha_vector[item_groups == 1] = alpha_mid
    alpha_vector[item_groups == 2] = alpha_head

    return alpha_vector


def evaluate_alphas(
    users,
    truth_dict,
    mask_dict,
    user0,
    item0,
    user3,
    item3,
    item_groups,
    alphas,
    batch_size,
    device,
):
    alpha_vector = torch.from_numpy(
        make_alpha_vector(item_groups, alphas)
    ).to(device)

    metric_parts = []

    with torch.no_grad():
        for start in range(0, len(users), batch_size):
            end = min(start + batch_size, len(users))
            batch_users_np = users[start:end]
            batch_users = torch.from_numpy(batch_users_np).to(device)

            score0 = user0[batch_users] @ item0.T
            score3 = user3[batch_users] @ item3.T

            fused = score0 + alpha_vector.unsqueeze(0) * (score3 - score0)

            fused_np = fused.cpu().numpy()
            mask_seen(fused_np, batch_users_np, mask_dict)

            top20 = topk_indices(fused_np, 20)

            metric_parts.append(
                per_user_metrics(
                    top20,
                    batch_users_np,
                    truth_dict,
                )
            )

    return aggregate(metric_parts)


def evaluate_a0(
    users,
    truth_dict,
    mask_dict,
    user0,
    item0,
    batch_size,
    device,
):
    metric_parts = []

    with torch.no_grad():
        for start in range(0, len(users), batch_size):
            end = min(start + batch_size, len(users))
            batch_users_np = users[start:end]
            batch_users = torch.from_numpy(batch_users_np).to(device)

            scores = (user0[batch_users] @ item0.T).cpu().numpy()
            mask_seen(scores, batch_users_np, mask_dict)
            top20 = topk_indices(scores, 20)

            metric_parts.append(
                per_user_metrics(
                    top20,
                    batch_users_np,
                    truth_dict,
                )
            )

    return aggregate(metric_parts)


def better_candidate(candidate, incumbent, fixed_results):
    candidate_summary = relative_summary(
        fixed_results,
        candidate["results"],
    )
    incumbent_summary = relative_summary(
        fixed_results,
        incumbent["results"],
    )

    # Prefer solutions that do not materially damage any metric vs fixed.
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


def coordinate_search(
    valid_users,
    valid_truth,
    valid_mask,
    user0,
    item0,
    user3,
    item3,
    item_groups,
    start_alphas,
    grid,
    rounds,
    batch_size,
    device,
    fixed_results,
):
    current_alphas = list(start_alphas)
    current_results = evaluate_alphas(
        valid_users,
        valid_truth,
        valid_mask,
        user0,
        item0,
        user3,
        item3,
        item_groups,
        tuple(current_alphas),
        batch_size,
        device,
    )

    history = []

    for round_index in range(rounds):
        changed = False
        print(f"\nCoordinate-search round {round_index + 1}")

        # tail -> head -> mid is intentional:
        # diagnosis shows the largest specialization gap in tail/head.
        for coordinate in (0, 2, 1):
            incumbent = {
                "alphas": tuple(current_alphas),
                "results": current_results,
            }
            best = incumbent

            for value in grid:
                candidate_alphas = list(current_alphas)
                candidate_alphas[coordinate] = float(value)

                candidate_results = evaluate_alphas(
                    valid_users,
                    valid_truth,
                    valid_mask,
                    user0,
                    item0,
                    user3,
                    item3,
                    item_groups,
                    tuple(candidate_alphas),
                    batch_size,
                    device,
                )

                candidate = {
                    "alphas": tuple(candidate_alphas),
                    "results": candidate_results,
                }

                summary_vs_fixed = relative_summary(
                    fixed_results,
                    candidate_results,
                )

                print(
                    "coord=",
                    coordinate,
                    "alphas=",
                    tuple(round(value_, 3) for value_ in candidate_alphas),
                    "balanced=",
                    f"{balanced_score(candidate_results):.8f}",
                    "avg_vs_fixed=",
                    f"{summary_vs_fixed['average_percent']:+.3f}%",
                    "worst_vs_fixed=",
                    f"{summary_vs_fixed['worst_percent']:+.3f}%",
                )

                history.append(
                    {
                        "round": round_index + 1,
                        "coordinate": coordinate,
                        "alphas": list(candidate_alphas),
                        "results": candidate_results,
                        "summary_vs_fixed": summary_vs_fixed,
                    }
                )

                if better_candidate(candidate, best, fixed_results):
                    best = candidate

            if best["alphas"] != tuple(current_alphas):
                changed = True

            current_alphas = list(best["alphas"])
            current_results = best["results"]

            print(
                "selected coordinate result:",
                tuple(round(value, 3) for value in current_alphas),
            )

        if not changed:
            print("No coordinate changed; stop search.")
            break

    return {
        "alphas": tuple(current_alphas),
        "results": current_results,
        "history": history,
    }


def local_grid(center, radius, step):
    lower = max(0.0, center - radius)
    upper = min(1.0, center + radius)

    values = np.arange(
        lower,
        upper + step / 2.0,
        step,
    )

    return sorted(
        set(float(round(value, 10)) for value in values)
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        choices=("sports", "clothing", "baby"),
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--coarse_step", type=float, default=0.10)
    parser.add_argument("--fine_step", type=float, default=0.05)
    parser.add_argument("--fine_radius", type=float, default=0.10)
    parser.add_argument("--coarse_rounds", type=int, default=2)
    parser.add_argument("--fine_rounds", type=int, default=2)
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results_popularity_fusion",
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    config = CONFIGS[args.dataset]
    base_alpha = float(config["base_alpha"])

    for path in (config["a0"], config["a3"]):
        if not path.exists():
            raise FileNotFoundError(f"Missing embedding file: {path}")

    with np.load(config["a0"]) as data:
        user0_np = data["user_h"].astype(np.float32, copy=False)
        item0_np = data["item_h"].astype(np.float32, copy=False)

    with np.load(config["a3"]) as data:
        user3_np = data["user_h"].astype(np.float32, copy=False)
        item3_np = data["item_h"].astype(np.float32, copy=False)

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
        num_users,
        num_items,
        _v_feat,
        _t_feat,
    ) = load_data(args.dataset)

    train_edges = np.asarray(train_edges, dtype=np.int64)

    item_degree = np.bincount(
        train_edges[:, 1],
        minlength=num_items,
    )

    active_degrees = item_degree[item_degree > 0]

    if active_degrees.size == 0:
        raise RuntimeError("No active training items.")

    degree_median = float(np.median(active_degrees))
    degree_p90 = float(np.percentile(active_degrees, 90))

    item_groups = np.zeros(num_items, dtype=np.int64)
    item_groups[item_degree > degree_median] = 1
    item_groups[item_degree > degree_p90] = 2

    group_counts = {
        "tail": int(np.sum(item_groups == 0)),
        "mid": int(np.sum(item_groups == 1)),
        "head": int(np.sum(item_groups == 2)),
    }

    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)

    user0 = torch.from_numpy(user0_np).to(device)
    item0 = torch.from_numpy(item0_np).to(device)
    user3 = torch.from_numpy(user3_np).to(device)
    item3 = torch.from_numpy(item3_np).to(device)

    valid_users = get_users(valid_user_items_dict)
    test_users = get_users(test_user_items_dict)

    print("=" * 100)
    print("Popularity-aware A0/A3 fusion")
    print("=" * 100)
    print("dataset:", args.dataset)
    print("base alpha:", base_alpha)
    print("training degree median:", degree_median)
    print("training degree p90:", degree_p90)
    print("item-group counts:", group_counts)

    print("\n计算A0和固定融合验证基准……")

    valid_a0 = evaluate_a0(
        valid_users,
        valid_user_items_dict,
        valid_mask_user_items_dict,
        user0,
        item0,
        args.batch_size,
        device,
    )

    fixed_alphas = (base_alpha, base_alpha, base_alpha)

    valid_fixed = evaluate_alphas(
        valid_users,
        valid_user_items_dict,
        valid_mask_user_items_dict,
        user0,
        item0,
        user3,
        item3,
        item_groups,
        fixed_alphas,
        args.batch_size,
        device,
    )

    print_comparison(
        "验证集：固定融合相对A0",
        valid_a0,
        valid_fixed,
    )

    coarse_grid = np.round(
        np.arange(
            0.0,
            1.0 + args.coarse_step / 2.0,
            args.coarse_step,
        ),
        10,
    ).tolist()

    coarse = coordinate_search(
        valid_users=valid_users,
        valid_truth=valid_user_items_dict,
        valid_mask=valid_mask_user_items_dict,
        user0=user0,
        item0=item0,
        user3=user3,
        item3=item3,
        item_groups=item_groups,
        start_alphas=fixed_alphas,
        grid=coarse_grid,
        rounds=args.coarse_rounds,
        batch_size=args.batch_size,
        device=device,
        fixed_results=valid_fixed,
    )

    fine_values = sorted(
        set(
            local_grid(
                center=value,
                radius=args.fine_radius,
                step=args.fine_step,
            )[index]
            for value in coarse["alphas"]
            for index in range(
                len(
                    local_grid(
                        center=value,
                        radius=args.fine_radius,
                        step=args.fine_step,
                    )
                )
            )
        )
    )

    fine = coordinate_search(
        valid_users=valid_users,
        valid_truth=valid_user_items_dict,
        valid_mask=valid_mask_user_items_dict,
        user0=user0,
        item0=item0,
        user3=user3,
        item3=item3,
        item_groups=item_groups,
        start_alphas=coarse["alphas"],
        grid=fine_values,
        rounds=args.fine_rounds,
        batch_size=args.batch_size,
        device=device,
        fixed_results=valid_fixed,
    )

    selected_alphas = fine["alphas"]
    selected_valid = fine["results"]

    print("\n" + "=" * 100)
    print("验证集最终选择")
    print("=" * 100)
    print(
        "selected alphas (tail, mid, head) =",
        selected_alphas,
    )

    print_comparison(
        "验证集：流行度自适应融合相对A0",
        valid_a0,
        selected_valid,
    )
    print_comparison(
        "验证集：流行度自适应融合相对固定融合",
        valid_fixed,
        selected_valid,
    )

    print("\n冻结验证集选择的三个alpha，测试集只评价一次……")

    test_a0 = evaluate_a0(
        test_users,
        test_user_items_dict,
        test_mask_user_items_dict,
        user0,
        item0,
        args.batch_size,
        device,
    )

    test_fixed = evaluate_alphas(
        test_users,
        test_user_items_dict,
        test_mask_user_items_dict,
        user0,
        item0,
        user3,
        item3,
        item_groups,
        fixed_alphas,
        args.batch_size,
        device,
    )

    test_selected = evaluate_alphas(
        test_users,
        test_user_items_dict,
        test_mask_user_items_dict,
        user0,
        item0,
        user3,
        item3,
        item_groups,
        selected_alphas,
        args.batch_size,
        device,
    )

    fixed_summary = print_comparison(
        "测试集：固定融合相对A0",
        test_a0,
        test_fixed,
    )
    selected_summary = print_comparison(
        "测试集：流行度自适应融合相对A0",
        test_a0,
        test_selected,
    )
    selected_vs_fixed = print_comparison(
        "测试集：流行度自适应融合相对固定融合",
        test_fixed,
        test_selected,
    )

    output_dir = Path(args.output_dir) / args.dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "popularity_fusion.json"

    output = {
        "dataset": args.dataset,
        "degree_thresholds_from_train": {
            "median": degree_median,
            "p90": degree_p90,
        },
        "item_group_counts": group_counts,
        "base_alpha": base_alpha,
        "selected_alphas_tail_mid_head": list(selected_alphas),
        "validation": {
            "a0": valid_a0,
            "fixed": valid_fixed,
            "selected": selected_valid,
            "coarse_history": coarse["history"],
            "fine_history": fine["history"],
        },
        "test": {
            "a0": test_a0,
            "fixed": test_fixed,
            "selected": test_selected,
            "fixed_summary": fixed_summary,
            "selected_summary": selected_summary,
            "selected_vs_fixed_summary": selected_vs_fixed,
        },
    }

    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nFINAL_SELECTED_ALPHAS =", selected_alphas)
    print("FINAL_TEST_A0 =", test_a0)
    print("FINAL_TEST_FIXED =", test_fixed)
    print("FINAL_TEST_SELECTED =", test_selected)
    print("RESULT_SAVED =", output_path)


if __name__ == "__main__":
    main()
