#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Validation-only search for rank-calibrated A0/A3 fusion.

The script compares two stable, non-trainable fusion families:
1. Local z-score fusion over the union of A0/A3 top-N candidates.
2. Reciprocal-rank fusion (RRF) over the same candidate union.

All method/parameter selection is performed on validation data.
After selection, the test set is evaluated once.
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


def get_users(user_items_dict):
    if isinstance(user_items_dict, dict):
        users = [
            int(user_id)
            for user_id, items in user_items_dict.items()
            if items is not None and len(items) > 0
        ]
    else:
        users = [
            user_id
            for user_id, items in enumerate(user_items_dict)
            if items is not None and len(items) > 0
        ]

    return np.asarray(sorted(users), dtype=np.int64)


def mask_seen_items(scores, users, mask_dict):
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


def make_candidate_union(top0, top3):
    batch_size = top0.shape[0]
    max_candidates = top0.shape[1] + top3.shape[1]

    candidates = np.full(
        (batch_size, max_candidates),
        -1,
        dtype=np.int64,
    )
    valid_mask = np.zeros(
        (batch_size, max_candidates),
        dtype=bool,
    )
    rank0 = np.full(
        (batch_size, max_candidates),
        np.inf,
        dtype=np.float32,
    )
    rank3 = np.full(
        (batch_size, max_candidates),
        np.inf,
        dtype=np.float32,
    )

    for row in range(batch_size):
        ordered_union = []
        seen = set()

        for item in top0[row]:
            item = int(item)
            if item not in seen:
                seen.add(item)
                ordered_union.append(item)

        for item in top3[row]:
            item = int(item)
            if item not in seen:
                seen.add(item)
                ordered_union.append(item)

        length = len(ordered_union)
        candidates[row, :length] = ordered_union
        valid_mask[row, :length] = True

        position = {
            int(item): column
            for column, item in enumerate(ordered_union)
        }

        for rank, item in enumerate(top0[row], start=1):
            rank0[row, position[int(item)]] = float(rank)

        for rank, item in enumerate(top3[row], start=1):
            rank3[row, position[int(item)]] = float(rank)

    return candidates, valid_mask, rank0, rank3


def top20_from_candidate_scores(
    candidates,
    valid_mask,
    candidate_scores,
):
    scores = candidate_scores.copy()
    scores[~valid_mask] = -np.inf

    top_columns = np.argpartition(
        scores,
        -20,
        axis=1,
    )[:, -20:]

    top_values = np.take_along_axis(
        scores,
        top_columns,
        axis=1,
    )
    order = np.argsort(-top_values, axis=1)
    top_columns = np.take_along_axis(
        top_columns,
        order,
        axis=1,
    )

    return np.take_along_axis(
        candidates,
        top_columns,
        axis=1,
    )


def prepare_batch(
    batch_users,
    mask_dict,
    user0,
    item0,
    user3,
    item3,
    candidate_topn,
):
    if torch.is_tensor(user0):
        batch_users_tensor = torch.from_numpy(
            batch_users
        ).to(user0.device)

        with torch.no_grad():
            score0 = (
                user0[batch_users_tensor]
                @ item0.T
            ).cpu().numpy()

            score3 = (
                user3[batch_users_tensor]
                @ item3.T
            ).cpu().numpy()
    else:
        score0 = user0[batch_users] @ item0.T
        score3 = user3[batch_users] @ item3.T

    mask_seen_items(score0, batch_users, mask_dict)
    mask_seen_items(score3, batch_users, mask_dict)

    top20_a0 = topk_indices(score0, 20)
    topn0 = topk_indices(score0, candidate_topn)
    topn3 = topk_indices(score3, candidate_topn)

    candidates, valid_mask, rank0, rank3 = make_candidate_union(
        topn0,
        topn3,
    )

    safe_candidates = candidates.copy()
    safe_candidates[~valid_mask] = 0

    candidate_score0 = np.take_along_axis(
        score0,
        safe_candidates,
        axis=1,
    )
    candidate_score3 = np.take_along_axis(
        score3,
        safe_candidates,
        axis=1,
    )

    candidate_score0[~valid_mask] = np.nan
    candidate_score3[~valid_mask] = np.nan

    mean0 = np.nanmean(candidate_score0, axis=1, keepdims=True)
    std0 = np.nanstd(candidate_score0, axis=1, keepdims=True) + 1e-6
    mean3 = np.nanmean(candidate_score3, axis=1, keepdims=True)
    std3 = np.nanstd(candidate_score3, axis=1, keepdims=True) + 1e-6

    z0 = (candidate_score0 - mean0) / std0
    z3 = (candidate_score3 - mean3) / std3

    return {
        "score0": score0,
        "score3": score3,
        "top20_a0": top20_a0,
        "candidates": candidates,
        "valid_mask": valid_mask,
        "rank0": rank0,
        "rank3": rank3,
        "z0": z0,
        "z3": z3,
    }


def search_validation(
    users,
    truth_dict,
    mask_dict,
    user0,
    item0,
    user3,
    item3,
    fixed_alpha,
    alpha_values,
    rrf_ks,
    candidate_topn,
    batch_size,
):
    metric_parts = {"a0": [], "fixed": []}

    search_keys = []

    for alpha in alpha_values:
        key = f"zscore|alpha={alpha:.2f}"
        search_keys.append(key)
        metric_parts[key] = []

    for rrf_k in rrf_ks:
        for alpha in alpha_values:
            key = f"rrf|k={rrf_k}|alpha={alpha:.2f}"
            search_keys.append(key)
            metric_parts[key] = []

    for start in range(0, len(users), batch_size):
        end = min(start + batch_size, len(users))
        batch_users = users[start:end]

        batch = prepare_batch(
            batch_users=batch_users,
            mask_dict=mask_dict,
            user0=user0,
            item0=item0,
            user3=user3,
            item3=item3,
            candidate_topn=candidate_topn,
        )

        metric_parts["a0"].append(
            per_user_metrics(
                batch["top20_a0"],
                batch_users,
                truth_dict,
            )
        )

        fixed_scores = (
            (1.0 - fixed_alpha) * batch["score0"]
            + fixed_alpha * batch["score3"]
        )
        fixed_top20 = topk_indices(fixed_scores, 20)

        metric_parts["fixed"].append(
            per_user_metrics(
                fixed_top20,
                batch_users,
                truth_dict,
            )
        )

        for alpha in alpha_values:
            z_scores = (
                (1.0 - alpha) * batch["z0"]
                + alpha * batch["z3"]
            )
            z_top20 = top20_from_candidate_scores(
                batch["candidates"],
                batch["valid_mask"],
                z_scores,
            )
            key = f"zscore|alpha={alpha:.2f}"
            metric_parts[key].append(
                per_user_metrics(
                    z_top20,
                    batch_users,
                    truth_dict,
                )
            )

        for rrf_k in rrf_ks:
            contribution0 = np.where(
                np.isfinite(batch["rank0"]),
                1.0 / (float(rrf_k) + batch["rank0"]),
                0.0,
            )
            contribution3 = np.where(
                np.isfinite(batch["rank3"]),
                1.0 / (float(rrf_k) + batch["rank3"]),
                0.0,
            )

            for alpha in alpha_values:
                rrf_scores = (
                    (1.0 - alpha) * contribution0
                    + alpha * contribution3
                )
                rrf_top20 = top20_from_candidate_scores(
                    batch["candidates"],
                    batch["valid_mask"],
                    rrf_scores,
                )
                key = f"rrf|k={rrf_k}|alpha={alpha:.2f}"
                metric_parts[key].append(
                    per_user_metrics(
                        rrf_top20,
                        batch_users,
                        truth_dict,
                    )
                )

        print(f"验证用户：{end}/{len(users)}", flush=True)

    aggregated = {
        key: aggregate(parts)
        for key, parts in metric_parts.items()
    }

    candidates = []

    for key in search_keys:
        results = aggregated[key]
        summary_vs_a0 = relative_summary(
            aggregated["a0"],
            results,
        )
        summary_vs_fixed = relative_summary(
            aggregated["fixed"],
            results,
        )

        record = {
            "key": key,
            "results": results,
            "balanced_score": balanced_score(results),
            "summary_vs_a0": summary_vs_a0,
            "summary_vs_fixed": summary_vs_fixed,
        }
        candidates.append(record)

    # Prefer a candidate that does not materially damage any metric vs fixed.
    feasible = [
        record
        for record in candidates
        if record["summary_vs_fixed"]["worst_percent"] >= -0.20
    ]

    selection_pool = feasible if feasible else candidates

    best = max(
        selection_pool,
        key=lambda record: (
            record["balanced_score"],
            record["summary_vs_fixed"]["average_percent"],
            record["summary_vs_fixed"]["worst_percent"],
        ),
    )

    return {
        "a0": aggregated["a0"],
        "fixed": aggregated["fixed"],
        "best": best,
        "all_candidates": candidates,
        "used_feasible_pool": bool(feasible),
    }


def parse_method_key(key):
    parts = key.split("|")
    method = parts[0]
    parameters = {}

    for part in parts[1:]:
        name, value = part.split("=", 1)
        parameters[name] = value

    return method, parameters


def evaluate_selected(
    users,
    truth_dict,
    mask_dict,
    user0,
    item0,
    user3,
    item3,
    fixed_alpha,
    selected_key,
    candidate_topn,
    batch_size,
):
    method, parameters = parse_method_key(selected_key)

    a0_parts = []
    fixed_parts = []
    selected_parts = []

    for start in range(0, len(users), batch_size):
        end = min(start + batch_size, len(users))
        batch_users = users[start:end]

        batch = prepare_batch(
            batch_users=batch_users,
            mask_dict=mask_dict,
            user0=user0,
            item0=item0,
            user3=user3,
            item3=item3,
            candidate_topn=candidate_topn,
        )

        a0_parts.append(
            per_user_metrics(
                batch["top20_a0"],
                batch_users,
                truth_dict,
            )
        )

        fixed_scores = (
            (1.0 - fixed_alpha) * batch["score0"]
            + fixed_alpha * batch["score3"]
        )
        fixed_top20 = topk_indices(fixed_scores, 20)
        fixed_parts.append(
            per_user_metrics(
                fixed_top20,
                batch_users,
                truth_dict,
            )
        )

        alpha = float(parameters["alpha"])

        if method == "zscore":
            selected_scores = (
                (1.0 - alpha) * batch["z0"]
                + alpha * batch["z3"]
            )

        elif method == "rrf":
            rrf_k = float(parameters["k"])
            contribution0 = np.where(
                np.isfinite(batch["rank0"]),
                1.0 / (rrf_k + batch["rank0"]),
                0.0,
            )
            contribution3 = np.where(
                np.isfinite(batch["rank3"]),
                1.0 / (rrf_k + batch["rank3"]),
                0.0,
            )
            selected_scores = (
                (1.0 - alpha) * contribution0
                + alpha * contribution3
            )

        else:
            raise ValueError(f"Unknown method: {method}")

        selected_top20 = top20_from_candidate_scores(
            batch["candidates"],
            batch["valid_mask"],
            selected_scores,
        )

        selected_parts.append(
            per_user_metrics(
                selected_top20,
                batch_users,
                truth_dict,
            )
        )

        print(f"测试用户：{end}/{len(users)}", flush=True)

    return {
        "a0": aggregate(a0_parts),
        "fixed": aggregate(fixed_parts),
        "selected": aggregate(selected_parts),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        choices=("sports", "clothing", "baby"),
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--candidate_topn", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--alpha_step", type=float, default=0.05)
    parser.add_argument("--rrf_ks", type=str, default="10,30,60")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results_rank_fusion",
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    config = CONFIGS[args.dataset]
    fixed_alpha = float(config["fixed_alpha"])

    for path in (config["a0"], config["a3"]):
        if not path.exists():
            raise FileNotFoundError(f"Missing embedding file: {path}")

    with np.load(config["a0"]) as data:
        user0_np = data["user_h"].astype(np.float32, copy=False)
        item0_np = data["item_h"].astype(np.float32, copy=False)

    with np.load(config["a3"]) as data:
        user3_np = data["user_h"].astype(np.float32, copy=False)
        item3_np = data["item_h"].astype(np.float32, copy=False)

    if user0_np.shape != user3_np.shape:
        raise RuntimeError("A0/A3 user shapes differ.")
    if item0_np.shape != item3_np.shape:
        raise RuntimeError("A0/A3 item shapes differ.")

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

    valid_users = get_users(valid_user_items_dict)
    test_users = get_users(test_user_items_dict)

    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)

    user0 = torch.from_numpy(user0_np).to(device)
    item0 = torch.from_numpy(item0_np).to(device)
    user3 = torch.from_numpy(user3_np).to(device)
    item3 = torch.from_numpy(item3_np).to(device)

    alpha_values = np.round(
        np.arange(
            0.0,
            1.0 + args.alpha_step / 2.0,
            args.alpha_step,
        ),
        10,
    ).tolist()

    rrf_ks = [
        int(value.strip())
        for value in args.rrf_ks.split(",")
        if value.strip()
    ]

    print("=" * 100)
    print("Rank-calibrated A0/A3 fusion search")
    print("=" * 100)
    print("dataset:", args.dataset)
    print("fixed alpha:", fixed_alpha)
    print("candidate topN:", args.candidate_topn)
    print("alpha values:", alpha_values)
    print("RRF k values:", rrf_ks)

    print("\n只在验证集搜索方法与参数……")

    valid_search = search_validation(
        users=valid_users,
        truth_dict=valid_user_items_dict,
        mask_dict=valid_mask_user_items_dict,
        user0=user0,
        item0=item0,
        user3=user3,
        item3=item3,
        fixed_alpha=fixed_alpha,
        alpha_values=alpha_values,
        rrf_ks=rrf_ks,
        candidate_topn=args.candidate_topn,
        batch_size=args.batch_size,
    )

    print("\n" + "=" * 100)
    print("验证集选择结果")
    print("=" * 100)
    print("selected method =", valid_search["best"]["key"])
    print("used feasible pool =", valid_search["used_feasible_pool"])
    print("selected validation results =", valid_search["best"]["results"])

    print_comparison(
        "验证集：固定原始分数融合相对A0",
        valid_search["a0"],
        valid_search["fixed"],
    )
    print_comparison(
        "验证集：选中方法相对A0",
        valid_search["a0"],
        valid_search["best"]["results"],
    )
    print_comparison(
        "验证集：选中方法相对固定融合",
        valid_search["fixed"],
        valid_search["best"]["results"],
    )

    print("\n冻结验证集选中的方法与参数，测试集只评价一次……")

    test_results = evaluate_selected(
        users=test_users,
        truth_dict=test_user_items_dict,
        mask_dict=test_mask_user_items_dict,
        user0=user0,
        item0=item0,
        user3=user3,
        item3=item3,
        fixed_alpha=fixed_alpha,
        selected_key=valid_search["best"]["key"],
        candidate_topn=args.candidate_topn,
        batch_size=args.batch_size,
    )

    fixed_test_summary = print_comparison(
        "测试集：固定原始分数融合相对A0",
        test_results["a0"],
        test_results["fixed"],
    )
    selected_test_summary = print_comparison(
        "测试集：选中方法相对A0",
        test_results["a0"],
        test_results["selected"],
    )
    selected_vs_fixed_summary = print_comparison(
        "测试集：选中方法相对固定融合",
        test_results["fixed"],
        test_results["selected"],
    )

    output_dir = Path(args.output_dir) / args.dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "rank_fusion_search.json"

    output = {
        "dataset": args.dataset,
        "fixed_alpha": fixed_alpha,
        "candidate_topn": args.candidate_topn,
        "alpha_values": alpha_values,
        "rrf_ks": rrf_ks,
        "selected_method": valid_search["best"],
        "validation": {
            "a0": valid_search["a0"],
            "fixed": valid_search["fixed"],
            "all_candidates": valid_search["all_candidates"],
        },
        "test": {
            "a0": test_results["a0"],
            "fixed": test_results["fixed"],
            "selected": test_results["selected"],
            "fixed_summary": fixed_test_summary,
            "selected_summary": selected_test_summary,
            "selected_vs_fixed_summary": selected_vs_fixed_summary,
        },
    }

    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nFINAL_SELECTED_METHOD =", valid_search["best"]["key"])
    print("FINAL_TEST_A0 =", test_results["a0"])
    print("FINAL_TEST_FIXED =", test_results["fixed"])
    print("FINAL_TEST_SELECTED =", test_results["selected"])
    print("RESULT_SAVED =", output_path)


if __name__ == "__main__":
    main()
