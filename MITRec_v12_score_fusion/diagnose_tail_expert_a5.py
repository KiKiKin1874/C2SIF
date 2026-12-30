#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Validation-only diagnosis of the A5 long-tail expert.

Compares:
- A0
- A3
- A5
- the existing fixed A0/A3 fusion

The script never evaluates the test set. It reports:
1. Overall Recall/NDCG.
2. Tail/mid/head target hit rates.
3. A5-only hits relative to the union of A0 and A3.
4. The validation-only union upper bound.

Use this diagnosis before deciding whether A5 should be fused,
weakened, or discarded.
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
        "a5": Path(
            "results_tail_prototype/sports/A5_k5_s010/best_embeddings.npz"
        ),
        "fixed_alpha": 0.40,
    },
    "clothing": {
        "a0": Path("results_fusion/clothing/A0/best_embeddings.npz"),
        "a3": Path("results_fusion/clothing/A3/best_embeddings.npz"),
        "a5": Path(
            "results_tail_prototype/clothing/A5_k5_s010/best_embeddings.npz"
        ),
        "fixed_alpha": 0.45,
    },
    "baby": {
        "a0": Path("results_fusion/baby/A0/best_embeddings.npz"),
        "a3": Path("results_fusion/baby/A3/best_embeddings.npz"),
        "a5": Path(
            "results_tail_prototype/baby/A5_k5_s010/best_embeddings.npz"
        ),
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


def summarize_group(records):
    count = len(records)

    if count == 0:
        return {
            "targets": 0,
            "a0_h20": 0.0,
            "a3_h20": 0.0,
            "a5_h20": 0.0,
            "fixed_h20": 0.0,
            "a5_only_vs_a0_a3": 0.0,
            "union_a0_a3_h20": 0.0,
            "union_a0_a3_a5_h20": 0.0,
            "all_three_miss": 0.0,
        }

    def pct(value):
        return float(value) / float(count) * 100.0

    a0 = sum(record["a0_hit20"] for record in records)
    a3 = sum(record["a3_hit20"] for record in records)
    a5 = sum(record["a5_hit20"] for record in records)
    fixed = sum(record["fixed_hit20"] for record in records)

    a5_only = sum(
        record["a5_hit20"]
        and not record["a0_hit20"]
        and not record["a3_hit20"]
        for record in records
    )

    union03 = sum(
        record["a0_hit20"] or record["a3_hit20"]
        for record in records
    )
    union034 = sum(
        record["a0_hit20"]
        or record["a3_hit20"]
        or record["a5_hit20"]
        for record in records
    )
    all_miss = count - union034

    return {
        "targets": count,
        "a0_h20": pct(a0),
        "a3_h20": pct(a3),
        "a5_h20": pct(a5),
        "fixed_h20": pct(fixed),
        "a5_only_vs_a0_a3": pct(a5_only),
        "union_a0_a3_h20": pct(union03),
        "union_a0_a3_a5_h20": pct(union034),
        "all_three_miss": pct(all_miss),
    }


def print_group_table(grouped):
    print("\nTarget-item popularity groups")
    print("=" * 150)
    print(
        f"{'Group':18s}"
        f"{'Targets':>10s}"
        f"{'A0 H@20':>11s}"
        f"{'A3 H@20':>11s}"
        f"{'A5 H@20':>11s}"
        f"{'Fixed':>11s}"
        f"{'A5 only':>11s}"
        f"{'Union03':>11s}"
        f"{'Union034':>11s}"
        f"{'All miss':>11s}"
    )
    print("-" * 150)

    for name, values in grouped.items():
        print(
            f"{name:18s}"
            f"{values['targets']:10d}"
            f"{values['a0_h20']:10.2f}%"
            f"{values['a3_h20']:10.2f}%"
            f"{values['a5_h20']:10.2f}%"
            f"{values['fixed_h20']:10.2f}%"
            f"{values['a5_only_vs_a0_a3']:10.2f}%"
            f"{values['union_a0_a3_h20']:10.2f}%"
            f"{values['union_a0_a3_a5_h20']:10.2f}%"
            f"{values['all_three_miss']:10.2f}%"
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
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results_tail_diagnosis",
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    config = CONFIGS[args.dataset]

    for key in ("a0", "a3", "a5"):
        path = config[key]

        if not path.exists():
            raise FileNotFoundError(
                "Missing {} embedding file: {}".format(key, path)
            )

    embeddings = {}

    for key in ("a0", "a3", "a5"):
        with np.load(config[key]) as data:
            embeddings[key] = {
                "user": data["user_h"].astype(np.float32, copy=False),
                "item": data["item_h"].astype(np.float32, copy=False),
            }

    user_shape = embeddings["a0"]["user"].shape
    item_shape = embeddings["a0"]["item"].shape

    for key in ("a3", "a5"):
        if embeddings[key]["user"].shape != user_shape:
            raise RuntimeError("{} user shape differs.".format(key))
        if embeddings[key]["item"].shape != item_shape:
            raise RuntimeError("{} item shape differs.".format(key))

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
    active_degree = item_degree[item_degree > 0]

    median_degree = float(np.median(active_degree))
    p90_degree = float(np.percentile(active_degree, 90))

    item_group = np.zeros(num_items, dtype=np.int64)
    item_group[item_degree > median_degree] = 1
    item_group[item_degree > p90_degree] = 2

    group_names = {
        0: "tail<=median",
        1: "mid",
        2: "head>p90",
    }

    device = torch.device("cuda:{}".format(args.gpu))
    torch.cuda.set_device(device)

    tensors = {}

    for key in ("a0", "a3", "a5"):
        tensors[key] = {
            "user": torch.from_numpy(
                embeddings[key]["user"]
            ).to(device),
            "item": torch.from_numpy(
                embeddings[key]["item"]
            ).to(device),
        }

    valid_users = get_users(valid_user_items_dict)
    fixed_alpha = float(config["fixed_alpha"])

    metric_parts = {
        "a0": [],
        "a3": [],
        "a5": [],
        "fixed": [],
    }
    target_records = []

    print("=" * 100)
    print("A5 validation-only diagnosis")
    print("=" * 100)
    print("dataset:", args.dataset)
    print("validation users:", len(valid_users))
    print("fixed alpha:", fixed_alpha)
    print("train item-degree median:", median_degree)
    print("train item-degree p90:", p90_degree)

    with torch.no_grad():
        for start in range(0, len(valid_users), args.batch_size):
            end = min(start + args.batch_size, len(valid_users))
            batch_users_np = valid_users[start:end]
            batch_users = torch.from_numpy(batch_users_np).to(device)

            scores = {}

            for key in ("a0", "a3", "a5"):
                scores[key] = (
                    tensors[key]["user"][batch_users]
                    @ tensors[key]["item"].T
                ).cpu().numpy()
                mask_seen(
                    scores[key],
                    batch_users_np,
                    valid_mask_user_items_dict,
                )

            fixed_scores = (
                (1.0 - fixed_alpha) * scores["a0"]
                + fixed_alpha * scores["a3"]
            )

            top20 = {
                "a0": topk_indices(scores["a0"], 20),
                "a3": topk_indices(scores["a3"], 20),
                "a5": topk_indices(scores["a5"], 20),
                "fixed": topk_indices(fixed_scores, 20),
            }

            for key in ("a0", "a3", "a5", "fixed"):
                metric_parts[key].append(
                    per_user_metrics(
                        top20[key],
                        batch_users_np,
                        valid_user_items_dict,
                    )
                )

            for row, user_id in enumerate(batch_users_np):
                truth_items = get_items(
                    valid_user_items_dict,
                    int(user_id),
                )

                top_sets = {
                    key: set(map(int, top20[key][row]))
                    for key in ("a0", "a3", "a5", "fixed")
                }

                for item_id in truth_items:
                    item_id = int(item_id)

                    target_records.append(
                        {
                            "group": group_names[
                                int(item_group[item_id])
                            ],
                            "a0_hit20": item_id in top_sets["a0"],
                            "a3_hit20": item_id in top_sets["a3"],
                            "a5_hit20": item_id in top_sets["a5"],
                            "fixed_hit20": item_id in top_sets["fixed"],
                        }
                    )

            print(
                "processed users: {}/{}".format(end, len(valid_users)),
                flush=True,
            )

    overall_metrics = {
        key: aggregate(parts)
        for key, parts in metric_parts.items()
    }

    group_order = ("tail<=median", "mid", "head>p90")
    grouped = {
        group_name: summarize_group(
            [
                record
                for record in target_records
                if record["group"] == group_name
            ]
        )
        for group_name in group_order
    }
    overall_group = summarize_group(target_records)

    print("\nOverall validation metrics")
    print("=" * 100)

    for key in ("a0", "a3", "a5", "fixed"):
        print("{} = {}".format(key.upper(), overall_metrics[key]))

    print("\nA5 relative to A0")
    print(
        json.dumps(
            relative_summary(
                overall_metrics["a0"],
                overall_metrics["a5"],
            ),
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\nA5 relative to fixed A0/A3 fusion")
    print(
        json.dumps(
            relative_summary(
                overall_metrics["fixed"],
                overall_metrics["a5"],
            ),
            ensure_ascii=False,
            indent=2,
        )
    )

    print_group_table(grouped)

    print("\nOverall target complementarity")
    print("=" * 100)
    print(json.dumps(overall_group, ensure_ascii=False, indent=2))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "{}_a5_diagnosis.json".format(
        args.dataset
    )

    output = {
        "dataset": args.dataset,
        "validation_only": True,
        "degree_thresholds_from_train": {
            "median": median_degree,
            "p90": p90_degree,
        },
        "overall_metrics": overall_metrics,
        "a5_vs_a0": relative_summary(
            overall_metrics["a0"],
            overall_metrics["a5"],
        ),
        "a5_vs_fixed": relative_summary(
            overall_metrics["fixed"],
            overall_metrics["a5"],
        ),
        "popularity_groups": grouped,
        "overall_target_complementarity": overall_group,
    }

    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nRESULT_SAVED =", output_path)


if __name__ == "__main__":
    main()
