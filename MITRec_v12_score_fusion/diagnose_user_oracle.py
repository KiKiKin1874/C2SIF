#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path

import numpy as np

from MITRec.load_data import load_data


METRICS = ("recall@10", "recall@20", "ndcg@10", "ndcg@20")

CONFIGS = {
    "sports": {
        "a0": Path("results_fusion/A0/best_embeddings.npz"),
        "a3": Path("results_fusion/A3/best_embeddings.npz"),
        "fixed_alpha": 0.40,
    },
    "clothing": {
        "a0": Path("results_fusion/clothing/A0/best_embeddings.npz"),
        "a3": Path("results_fusion/clothing/A3/best_embeddings.npz"),
        "fixed_alpha": 0.45,
    },
    "baby": {
        "a0": Path("results_fusion/baby/A0/best_embeddings.npz"),
        "a3": Path("results_fusion/baby/A3/best_embeddings.npz"),
        "fixed_alpha": 0.55,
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


def get_users(user_items):
    if isinstance(user_items, dict):
        users = [
            int(user_id)
            for user_id, items in user_items.items()
            if items is not None and len(items) > 0
        ]
    else:
        users = [
            user_id
            for user_id, items in enumerate(user_items)
            if items is not None and len(items) > 0
        ]
    return np.asarray(sorted(users), dtype=np.int64)


def mask_scores(scores, users, mask_dict):
    item_count = scores.shape[1]
    for row, user_id in enumerate(users):
        items = get_items(mask_dict, int(user_id))
        if items.size == 0:
            continue
        items = items[(items >= 0) & (items < item_count)]
        scores[row, items] = -np.inf


def topk_indices(scores, k=20):
    idx = np.argpartition(scores, -k, axis=1)[:, -k:]
    vals = np.take_along_axis(scores, idx, axis=1)
    order = np.argsort(-vals, axis=1)
    return np.take_along_axis(idx, order, axis=1)


def per_user_metrics(top20, users, ground_truth_dict):
    output = np.zeros((len(users), 4), dtype=np.float64)
    discount10 = 1.0 / np.log2(np.arange(2, 12))
    discount20 = 1.0 / np.log2(np.arange(2, 22))

    for row, user_id in enumerate(users):
        truth = get_items(ground_truth_dict, int(user_id))
        if truth.size == 0:
            continue

        truth_set = set(map(int, truth))
        hits20 = np.asarray(
            [int(item) in truth_set for item in top20[row]],
            dtype=np.float64,
        )
        hits10 = hits20[:10]

        recall10 = hits10.sum() / len(truth_set)
        recall20 = hits20.sum() / len(truth_set)

        idcg10 = discount10[: min(len(truth_set), 10)].sum()
        idcg20 = discount20[: min(len(truth_set), 20)].sum()

        ndcg10 = (hits10 * discount10).sum() / idcg10 if idcg10 > 0 else 0.0
        ndcg20 = (hits20 * discount20).sum() / idcg20 if idcg20 > 0 else 0.0

        output[row] = (recall10, recall20, ndcg10, ndcg20)

    return output


def aggregate(values):
    mean_values = values.mean(axis=0)
    return {name: float(value) for name, value in zip(METRICS, mean_values)}


def relative_summary(baseline, current):
    changes = {
        name: (current[name] / baseline[name] - 1.0) * 100.0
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
    print("-" * 96)
    for name in METRICS:
        print(
            f"{name:10s}: "
            f"A0={baseline[name]:.8f}  "
            f"Current={current[name]:.8f}  "
            f"Change={summary['changes_percent'][name]:+.3f}%"
        )
    print(f"平均相对提升：{summary['average_percent']:+.3f}%")
    print(f"最差单项变化：{summary['worst_percent']:+.3f}%")
    print(f"提升指标数量：{summary['positive_count']}/4")
    return summary


def evaluate_scores(
    users,
    ground_truth_dict,
    mask_dict,
    a0_user,
    a0_item,
    a3_user,
    a3_item,
    batch_size,
    alpha=None,
):
    a0_parts = []
    a3_parts = []
    fusion_parts = []

    for start in range(0, len(users), batch_size):
        end = min(start + batch_size, len(users))
        batch_users = users[start:end]

        score_a0 = a0_user[batch_users] @ a0_item.T
        score_a3 = a3_user[batch_users] @ a3_item.T

        mask_scores(score_a0, batch_users, mask_dict)
        mask_scores(score_a3, batch_users, mask_dict)

        top_a0 = topk_indices(score_a0, 20)
        top_a3 = topk_indices(score_a3, 20)

        a0_parts.append(per_user_metrics(top_a0, batch_users, ground_truth_dict))
        a3_parts.append(per_user_metrics(top_a3, batch_users, ground_truth_dict))

        if alpha is not None:
            fused_scores = (1.0 - alpha) * score_a0 + alpha * score_a3
            top_fused = topk_indices(fused_scores, 20)
            fusion_parts.append(
                per_user_metrics(top_fused, batch_users, ground_truth_dict)
            )

        print(f"已处理用户：{end}/{len(users)}", flush=True)

    result = {
        "a0": np.concatenate(a0_parts, axis=0),
        "a3": np.concatenate(a3_parts, axis=0),
    }

    if alpha is not None:
        result["fusion"] = np.concatenate(fusion_parts, axis=0)

    return result


def degree_analysis(users, mask_dict, choose_a3):
    degrees = np.asarray(
        [len(get_items(mask_dict, int(user_id))) for user_id in users],
        dtype=np.int64,
    )

    buckets = [
        ("degree<=3", degrees <= 3),
        ("degree=4-5", (degrees >= 4) & (degrees <= 5)),
        ("degree=6-10", (degrees >= 6) & (degrees <= 10)),
        ("degree>10", degrees > 10),
    ]

    print("\n不同用户活跃度下的 A3 选择比例")
    print("-" * 72)
    rows = []

    for name, mask in buckets:
        count = int(mask.sum())
        if count == 0:
            continue
        ratio = float(choose_a3[mask].mean() * 100.0)
        rows.append({"bucket": name, "users": count, "a3_percent": ratio})
        print(f"{name:12s}: users={count:6d}  choose_A3={ratio:6.2f}%")

    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        required=True,
        choices=("sports", "clothing", "baby"),
    )
    parser.add_argument("--batch_size", type=int, default=256)
    args = parser.parse_args()

    config = CONFIGS[args.dataset]

    for path in (config["a0"], config["a3"]):
        if not path.exists():
            raise FileNotFoundError(f"缺少文件：{path}")

    with np.load(config["a0"]) as data:
        a0_user = data["user_h"].astype(np.float32, copy=False)
        a0_item = data["item_h"].astype(np.float32, copy=False)

    with np.load(config["a3"]) as data:
        a3_user = data["user_h"].astype(np.float32, copy=False)
        a3_item = data["item_h"].astype(np.float32, copy=False)

    if a0_user.shape != a3_user.shape:
        raise RuntimeError("A0 与 A3 的用户表示形状不一致")
    if a0_item.shape != a3_item.shape:
        raise RuntimeError("A0 与 A3 的物品表示形状不一致")

    loaded = load_data(args.dataset)
    valid_truth = loaded[5]
    valid_mask = loaded[6]
    test_truth = loaded[7]
    test_mask = loaded[8]

    valid_users = get_users(valid_truth)
    test_users = get_users(test_truth)

    print("=" * 96)
    print(f"{args.dataset.upper()} 用户级双专家上界诊断")
    print("=" * 96)
    print("A0/A3 user_h:", a0_user.shape)
    print("A0/A3 item_h:", a0_item.shape)
    print("验证用户数:", len(valid_users))
    print("测试用户数:", len(test_users))
    print("固定融合 alpha:", config["fixed_alpha"])

    print("\n[1/2] 计算验证集逐用户指标")
    valid = evaluate_scores(
        valid_users,
        valid_truth,
        valid_mask,
        a0_user,
        a0_item,
        a3_user,
        a3_item,
        args.batch_size,
        alpha=config["fixed_alpha"],
    )

    valid_a0 = aggregate(valid["a0"])
    valid_a3 = aggregate(valid["a3"])
    valid_fusion = aggregate(valid["fusion"])

    # 逐用户比较四个指标平均值，作为“硬路由 Oracle”。
    valid_score_a0 = valid["a0"].mean(axis=1)
    valid_score_a3 = valid["a3"].mean(axis=1)
    choose_a3_valid = valid_score_a3 > valid_score_a0

    valid_oracle_values = np.where(
        choose_a3_valid[:, None],
        valid["a3"],
        valid["a0"],
    )
    valid_oracle = aggregate(valid_oracle_values)

    print_comparison("验证集：固定融合相对 A0", valid_a0, valid_fusion)
    valid_oracle_summary = print_comparison(
        "验证集：用户级 Oracle 相对 A0",
        valid_a0,
        valid_oracle,
    )

    print(f"\n验证集中选择 A3 的用户比例：{choose_a3_valid.mean() * 100:.2f}%")
    degree_rows = degree_analysis(valid_users, valid_mask, choose_a3_valid)

    # 将验证集学到的逐用户路由固定后迁移到测试集。
    route_to_a3 = np.zeros(a0_user.shape[0], dtype=bool)
    route_to_a3[valid_users] = choose_a3_valid

    print("\n[2/2] 计算测试集逐用户指标")
    test = evaluate_scores(
        test_users,
        test_truth,
        test_mask,
        a0_user,
        a0_item,
        a3_user,
        a3_item,
        args.batch_size,
        alpha=config["fixed_alpha"],
    )

    test_a0 = aggregate(test["a0"])
    test_fusion = aggregate(test["fusion"])

    # 验证路由迁移到测试集。
    test_choose_a3 = route_to_a3[test_users]
    test_routed_values = np.where(
        test_choose_a3[:, None],
        test["a3"],
        test["a0"],
    )
    test_routed = aggregate(test_routed_values)

    # 仅作为理论上界：测试集 Oracle 使用测试标签，不可作为正式结果。
    test_score_a0 = test["a0"].mean(axis=1)
    test_score_a3 = test["a3"].mean(axis=1)
    choose_a3_test_oracle = test_score_a3 > test_score_a0
    test_oracle_values = np.where(
        choose_a3_test_oracle[:, None],
        test["a3"],
        test["a0"],
    )
    test_oracle = aggregate(test_oracle_values)

    fixed_test_summary = print_comparison(
        "测试集：固定融合相对 A0",
        test_a0,
        test_fusion,
    )
    routed_test_summary = print_comparison(
        "测试集：验证路由迁移相对 A0",
        test_a0,
        test_routed,
    )
    test_oracle_summary = print_comparison(
        "测试集：理论 Oracle 相对 A0（仅诊断，不可作正式结果）",
        test_a0,
        test_oracle,
    )

    output = {
        "dataset": args.dataset,
        "fixed_alpha": float(config["fixed_alpha"]),
        "valid_a3_route_percent": float(choose_a3_valid.mean() * 100.0),
        "degree_analysis": degree_rows,
        "valid": {
            "a0": valid_a0,
            "a3": valid_a3,
            "fixed_fusion": valid_fusion,
            "oracle": valid_oracle,
            "oracle_summary": valid_oracle_summary,
        },
        "test": {
            "a0": test_a0,
            "fixed_fusion": test_fusion,
            "validation_routed": test_routed,
            "oracle_upper_bound": test_oracle,
            "fixed_fusion_summary": fixed_test_summary,
            "validation_routed_summary": routed_test_summary,
            "oracle_upper_bound_summary": test_oracle_summary,
        },
    }

    output_path = Path(
        f"results_fusion/{args.dataset}_user_oracle_summary.json"
    )
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    route_path = Path(
        f"results_fusion/{args.dataset}_valid_user_route.npz"
    )
    np.savez_compressed(
        route_path,
        route_to_a3=route_to_a3,
        valid_users=valid_users,
    )

    print("\n结果已保存：")
    print(output_path)
    print(route_path)


if __name__ == "__main__":
    main()
