#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Validation-only failure-group diagnosis for A0, A3, and fixed fusion.

This script does NOT train a model and does NOT use the test set.
It analyzes:
1. User activity groups.
2. Target-item popularity groups.
3. A0/A3 complementary hits and common misses.

Use the output to decide what kind of third expert should be designed.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from MITRec.load_data import load_data


CONFIGS = {
    "sports": {
        "a0": Path("results_fusion/A0/best_embeddings.npz"),
        "a3": Path("results_fusion/A3/best_embeddings.npz"),
        "alpha": 0.40,
    },
    "clothing": {
        "a0": Path("results_fusion/clothing/A0/best_embeddings.npz"),
        "a3": Path("results_fusion/clothing/A3/best_embeddings.npz"),
        "alpha": 0.45,
    },
    "baby": {
        "a0": Path("results_fusion/baby/A0/best_embeddings.npz"),
        "a3": Path("results_fusion/baby/A3/best_embeddings.npz"),
        "alpha": 0.55,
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


def safe_percent(numerator, denominator):
    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator) * 100.0


def summarize_records(records):
    count = len(records)

    if count == 0:
        return {
            "targets": 0,
            "a0_hit10_percent": 0.0,
            "a0_hit20_percent": 0.0,
            "a3_hit10_percent": 0.0,
            "a3_hit20_percent": 0.0,
            "fixed_hit10_percent": 0.0,
            "fixed_hit20_percent": 0.0,
            "only_a0_hit20_percent": 0.0,
            "only_a3_hit20_percent": 0.0,
            "both_hit20_percent": 0.0,
            "neither_hit20_percent": 0.0,
        }

    a0_hit10 = sum(record["a0_hit10"] for record in records)
    a0_hit20 = sum(record["a0_hit20"] for record in records)
    a3_hit10 = sum(record["a3_hit10"] for record in records)
    a3_hit20 = sum(record["a3_hit20"] for record in records)
    fixed_hit10 = sum(record["fixed_hit10"] for record in records)
    fixed_hit20 = sum(record["fixed_hit20"] for record in records)

    only_a0 = sum(
        record["a0_hit20"] and not record["a3_hit20"]
        for record in records
    )
    only_a3 = sum(
        record["a3_hit20"] and not record["a0_hit20"]
        for record in records
    )
    both = sum(
        record["a0_hit20"] and record["a3_hit20"]
        for record in records
    )
    neither = sum(
        not record["a0_hit20"] and not record["a3_hit20"]
        for record in records
    )

    return {
        "targets": count,
        "a0_hit10_percent": safe_percent(a0_hit10, count),
        "a0_hit20_percent": safe_percent(a0_hit20, count),
        "a3_hit10_percent": safe_percent(a3_hit10, count),
        "a3_hit20_percent": safe_percent(a3_hit20, count),
        "fixed_hit10_percent": safe_percent(fixed_hit10, count),
        "fixed_hit20_percent": safe_percent(fixed_hit20, count),
        "only_a0_hit20_percent": safe_percent(only_a0, count),
        "only_a3_hit20_percent": safe_percent(only_a3, count),
        "both_hit20_percent": safe_percent(both, count),
        "neither_hit20_percent": safe_percent(neither, count),
    }


def print_group_table(title, grouped_summary):
    print("\n" + title)
    print("=" * 146)
    print(
        f"{'Group':18s}"
        f"{'Targets':>10s}"
        f"{'A0 H@20':>11s}"
        f"{'A3 H@20':>11s}"
        f"{'Fixed H@20':>14s}"
        f"{'Only A0':>11s}"
        f"{'Only A3':>11s}"
        f"{'Both':>10s}"
        f"{'Neither':>11s}"
    )
    print("-" * 146)

    for name, summary in grouped_summary.items():
        print(
            f"{name:18s}"
            f"{summary['targets']:10d}"
            f"{summary['a0_hit20_percent']:10.2f}%"
            f"{summary['a3_hit20_percent']:10.2f}%"
            f"{summary['fixed_hit20_percent']:13.2f}%"
            f"{summary['only_a0_hit20_percent']:10.2f}%"
            f"{summary['only_a3_hit20_percent']:10.2f}%"
            f"{summary['both_hit20_percent']:9.2f}%"
            f"{summary['neither_hit20_percent']:10.2f}%"
        )


def user_group(degree):
    if degree <= 3:
        return "degree<=3"
    if degree <= 5:
        return "degree=4-5"
    if degree <= 10:
        return "degree=6-10"
    return "degree>10"


def item_group(degree, median_degree, p90_degree):
    if degree <= median_degree:
        return "tail<=median"
    if degree <= p90_degree:
        return "mid"
    return "head>p90"


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        choices=("sports", "clothing", "baby"),
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results_failure_groups",
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    config = CONFIGS[args.dataset]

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
        train_user_items_dict,
        _train_mask_user_items_dict,
        valid_user_items_dict,
        valid_mask_user_items_dict,
        _test_user_items_dict,
        _test_mask_user_items_dict,
        num_users,
        num_items,
        _v_feat,
        _t_feat,
    ) = load_data(args.dataset)

    train_edges = np.asarray(train_edges, dtype=np.int64)

    user_degree = np.bincount(
        train_edges[:, 0],
        minlength=num_users,
    )
    item_degree = np.bincount(
        train_edges[:, 1],
        minlength=num_items,
    )

    valid_positive_items = []

    for user_id in get_users(valid_user_items_dict):
        valid_positive_items.extend(
            get_items(valid_user_items_dict, int(user_id)).tolist()
        )

    valid_positive_items = np.asarray(
        valid_positive_items,
        dtype=np.int64,
    )
    valid_positive_degrees = item_degree[valid_positive_items]

    median_degree = float(np.median(valid_positive_degrees))
    p90_degree = float(np.percentile(valid_positive_degrees, 90))

    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)

    user0 = torch.from_numpy(user0_np).to(device)
    item0 = torch.from_numpy(item0_np).to(device)
    user3 = torch.from_numpy(user3_np).to(device)
    item3 = torch.from_numpy(item3_np).to(device)

    valid_users = get_users(valid_user_items_dict)
    alpha = float(config["alpha"])

    records = []

    print("=" * 100)
    print("Validation-only failure-group diagnosis")
    print("=" * 100)
    print("dataset:", args.dataset)
    print("users:", len(valid_users))
    print("fixed alpha:", alpha)
    print("item-degree median:", median_degree)
    print("item-degree p90:", p90_degree)

    with torch.no_grad():
        for start in range(0, len(valid_users), args.batch_size):
            end = min(start + args.batch_size, len(valid_users))
            batch_users_np = valid_users[start:end]
            batch_users = torch.from_numpy(batch_users_np).to(device)

            score0 = (
                user0[batch_users]
                @ item0.T
            ).cpu().numpy()

            score3 = (
                user3[batch_users]
                @ item3.T
            ).cpu().numpy()

            mask_seen(
                score0,
                batch_users_np,
                valid_mask_user_items_dict,
            )
            mask_seen(
                score3,
                batch_users_np,
                valid_mask_user_items_dict,
            )

            fixed_scores = (
                (1.0 - alpha) * score0
                + alpha * score3
            )

            top10_a0 = topk_indices(score0, 10)
            top20_a0 = topk_indices(score0, 20)
            top10_a3 = topk_indices(score3, 10)
            top20_a3 = topk_indices(score3, 20)
            top10_fixed = topk_indices(fixed_scores, 10)
            top20_fixed = topk_indices(fixed_scores, 20)

            for row, user_id in enumerate(batch_users_np):
                truth_items = get_items(
                    valid_user_items_dict,
                    int(user_id),
                )

                set10_a0 = set(map(int, top10_a0[row]))
                set20_a0 = set(map(int, top20_a0[row]))
                set10_a3 = set(map(int, top10_a3[row]))
                set20_a3 = set(map(int, top20_a3[row]))
                set10_fixed = set(map(int, top10_fixed[row]))
                set20_fixed = set(map(int, top20_fixed[row]))

                user_deg = int(user_degree[int(user_id)])

                for item_id in truth_items:
                    item_id = int(item_id)
                    item_deg = int(item_degree[item_id])

                    records.append(
                        {
                            "user_id": int(user_id),
                            "item_id": item_id,
                            "user_degree": user_deg,
                            "item_degree": item_deg,
                            "user_group": user_group(user_deg),
                            "item_group": item_group(
                                item_deg,
                                median_degree,
                                p90_degree,
                            ),
                            "a0_hit10": item_id in set10_a0,
                            "a0_hit20": item_id in set20_a0,
                            "a3_hit10": item_id in set10_a3,
                            "a3_hit20": item_id in set20_a3,
                            "fixed_hit10": item_id in set10_fixed,
                            "fixed_hit20": item_id in set20_fixed,
                        }
                    )

            print(f"processed users: {end}/{len(valid_users)}", flush=True)

    overall = summarize_records(records)

    user_groups = {
        name: summarize_records(
            [record for record in records if record["user_group"] == name]
        )
        for name in ("degree<=3", "degree=4-5", "degree=6-10", "degree>10")
    }

    item_groups = {
        name: summarize_records(
            [record for record in records if record["item_group"] == name]
        )
        for name in ("tail<=median", "mid", "head>p90")
    }

    print_group_table("User activity groups", user_groups)
    print_group_table("Target-item popularity groups", item_groups)

    print("\nOverall complementarity")
    print("=" * 100)
    print(json.dumps(overall, ensure_ascii=False, indent=2))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{args.dataset}_failure_groups.json"

    output = {
        "dataset": args.dataset,
        "fixed_alpha": alpha,
        "item_degree_thresholds": {
            "median": median_degree,
            "p90": p90_degree,
        },
        "overall": overall,
        "user_groups": user_groups,
        "item_groups": item_groups,
    }

    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nRESULT_SAVED =", output_path)


if __name__ == "__main__":
    main()
