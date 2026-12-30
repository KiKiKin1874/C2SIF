#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Analyze why A0 + A3 fusion works.

Outputs:
- A0/A3 Top-K overlap and Jaccard similarity
- Target-level hit complementarity:
  A0 only, A3 only, both, neither
- Oracle union hit rate
- Fixed 0.5 fusion hit rate
- Existing group-wise fusion hit rate
- The same statistics for tail / mid / head items

This script does not train a model and does not tune any parameter.
"""

import argparse
import json
from pathlib import Path

import faiss
import numpy as np

from MITRec.load_data import load_data


def load_embeddings(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    with np.load(path) as data:
        user_h = data["user_h"].astype(np.float32, copy=False)
        item_h = data["item_h"].astype(np.float32, copy=False)

    return user_h, item_h


def build_global_fusion(user_a0, item_a0, user_a3, item_a3, alpha):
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


def build_groupwise_fusion(
    user_a0,
    item_a0,
    user_a3,
    item_a3,
    item_groups,
    alphas,
):
    alpha_vector = np.empty(
        len(item_groups),
        dtype=np.float32,
    )

    alpha_vector[item_groups == 0] = float(alphas[0])
    alpha_vector[item_groups == 1] = float(alphas[1])
    alpha_vector[item_groups == 2] = float(alphas[2])

    alpha_vector = alpha_vector[:, None]

    fused_user = np.concatenate(
        [user_a0, user_a3],
        axis=1,
    ).astype(np.float32, copy=False)

    fused_item = np.concatenate(
        [
            (1.0 - alpha_vector) * item_a0,
            alpha_vector * item_a3,
        ],
        axis=1,
    ).astype(np.float32, copy=False)

    return fused_user, fused_item


def as_int_set(values):
    if values is None:
        return set()

    if isinstance(values, set):
        return {int(x) for x in values}

    if isinstance(values, np.ndarray):
        return {int(x) for x in values.tolist()}

    return {int(x) for x in list(values)}


def recommend_topk(
    user_h,
    item_h,
    user_ids,
    mask_dict,
    k,
    batch_size,
):
    index = faiss.IndexFlatIP(item_h.shape[1])
    index.add(np.ascontiguousarray(item_h))

    max_mask = 0
    for user_id in user_ids:
        max_mask = max(
            max_mask,
            len(as_int_set(mask_dict.get(user_id))),
        )

    search_k = min(
        item_h.shape[0],
        int(k + max_mask + 512),
    )

    recommendations = {}

    for start in range(0, len(user_ids), batch_size):
        batch_user_ids = user_ids[start:start + batch_size]
        batch_user_h = np.ascontiguousarray(
            user_h[np.asarray(batch_user_ids, dtype=np.int64)]
        )

        _, indices = index.search(batch_user_h, search_k)

        for row, user_id in enumerate(batch_user_ids):
            masked = as_int_set(mask_dict.get(user_id))
            selected = []

            for item_id in indices[row]:
                item_id = int(item_id)

                if item_id < 0:
                    continue

                if item_id in masked:
                    continue

                selected.append(item_id)

                if len(selected) == k:
                    break

            if len(selected) < k:
                # Rare fallback: exact full ranking for this user.
                scores = item_h @ user_h[int(user_id)]
                full_order = np.argsort(-scores)

                selected = []
                for item_id in full_order:
                    item_id = int(item_id)

                    if item_id in masked:
                        continue

                    selected.append(item_id)

                    if len(selected) == k:
                        break

            recommendations[int(user_id)] = selected

    return recommendations


def empty_counts():
    return {
        "targets": 0,
        "a0_hit": 0,
        "a3_hit": 0,
        "fixed_hit": 0,
        "groupwise_hit": 0,
        "both_a0_a3": 0,
        "a0_only": 0,
        "a3_only": 0,
        "neither_a0_a3": 0,
        "union_a0_a3": 0,
    }


def finalize_counts(counts):
    targets = max(int(counts["targets"]), 1)

    result = dict(counts)

    for key in (
        "a0_hit",
        "a3_hit",
        "fixed_hit",
        "groupwise_hit",
        "both_a0_a3",
        "a0_only",
        "a3_only",
        "neither_a0_a3",
        "union_a0_a3",
    ):
        result[key + "_percent"] = (
            float(counts[key]) / targets * 100.0
        )

    return result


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
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument(
        "--output_dir",
        default="formal_complementarity_results",
    )

    args = parser.parse_args()

    user_a0, item_a0 = load_embeddings(args.a0_path)
    user_a3, item_a3 = load_embeddings(args.a3_path)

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

    groupwise_path = Path(args.groupwise_json)
    if not groupwise_path.exists():
        raise FileNotFoundError(groupwise_path)

    groupwise_data = json.loads(
        groupwise_path.read_text(encoding="utf-8")
    )

    groupwise_alphas = groupwise_data[
        "selected_alphas_tail_mid_head"
    ]

    (
        train_edges,
        _valid_edges,
        _test_edges,
        _train_user_items_dict,
        _train_mask_user_items_dict,
        _valid_user_items_dict,
        _valid_mask_user_items_dict,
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

    # 0 = tail, 1 = mid, 2 = head.
    item_groups = np.zeros(num_items, dtype=np.int64)
    item_groups[item_degree > median_degree] = 1
    item_groups[item_degree > p90_degree] = 2

    fixed_user, fixed_item = build_global_fusion(
        user_a0,
        item_a0,
        user_a3,
        item_a3,
        alpha=0.5,
    )

    group_user, group_item = build_groupwise_fusion(
        user_a0,
        item_a0,
        user_a3,
        item_a3,
        item_groups,
        groupwise_alphas,
    )

    user_ids = sorted(
        int(user_id)
        for user_id in test_user_items_dict.keys()
    )

    print("Generating A0 recommendations...", flush=True)
    rec_a0 = recommend_topk(
        user_a0,
        item_a0,
        user_ids,
        test_mask_user_items_dict,
        args.k,
        args.batch_size,
    )

    print("Generating A3 recommendations...", flush=True)
    rec_a3 = recommend_topk(
        user_a3,
        item_a3,
        user_ids,
        test_mask_user_items_dict,
        args.k,
        args.batch_size,
    )

    print("Generating fixed-0.5 recommendations...", flush=True)
    rec_fixed = recommend_topk(
        fixed_user,
        fixed_item,
        user_ids,
        test_mask_user_items_dict,
        args.k,
        args.batch_size,
    )

    print("Generating group-wise recommendations...", flush=True)
    rec_group = recommend_topk(
        group_user,
        group_item,
        user_ids,
        test_mask_user_items_dict,
        args.k,
        args.batch_size,
    )

    overlap_values = []
    jaccard_values = []

    overall = empty_counts()
    by_group = {
        "tail": empty_counts(),
        "mid": empty_counts(),
        "head": empty_counts(),
    }

    group_names = {
        0: "tail",
        1: "mid",
        2: "head",
    }

    for user_id in user_ids:
        a0_set = set(rec_a0[user_id])
        a3_set = set(rec_a3[user_id])
        fixed_set = set(rec_fixed[user_id])
        group_set = set(rec_group[user_id])

        intersection = len(a0_set & a3_set)
        union = len(a0_set | a3_set)

        overlap_values.append(
            intersection / float(args.k)
        )
        jaccard_values.append(
            intersection / float(max(union, 1))
        )

        targets = as_int_set(
            test_user_items_dict.get(user_id)
        )

        for item_id in targets:
            group_name = group_names[
                int(item_groups[item_id])
            ]

            for bucket in (overall, by_group[group_name]):
                bucket["targets"] += 1

                hit_a0 = item_id in a0_set
                hit_a3 = item_id in a3_set
                hit_fixed = item_id in fixed_set
                hit_group = item_id in group_set

                bucket["a0_hit"] += int(hit_a0)
                bucket["a3_hit"] += int(hit_a3)
                bucket["fixed_hit"] += int(hit_fixed)
                bucket["groupwise_hit"] += int(hit_group)

                bucket["both_a0_a3"] += int(
                    hit_a0 and hit_a3
                )
                bucket["a0_only"] += int(
                    hit_a0 and not hit_a3
                )
                bucket["a3_only"] += int(
                    hit_a3 and not hit_a0
                )
                bucket["neither_a0_a3"] += int(
                    not hit_a0 and not hit_a3
                )
                bucket["union_a0_a3"] += int(
                    hit_a0 or hit_a3
                )

    result = {
        "dataset": args.dataset,
        "seed": int(args.seed),
        "k": int(args.k),
        "degree_thresholds_from_train": {
            "median": median_degree,
            "p90": p90_degree,
        },
        "groupwise_alphas_tail_mid_head": groupwise_alphas,
        "topk_list_similarity": {
            "mean_overlap_at_k_percent": (
                float(np.mean(overlap_values)) * 100.0
            ),
            "mean_jaccard_percent": (
                float(np.mean(jaccard_values)) * 100.0
            ),
        },
        "overall": finalize_counts(overall),
        "by_group": {
            name: finalize_counts(counts)
            for name, counts in by_group.items()
        },
    }

    print("=" * 110)
    print("EXPERT COMPLEMENTARITY ANALYSIS")
    print("=" * 110)
    print("dataset =", args.dataset)
    print("seed =", args.seed)
    print("k =", args.k)
    print(
        "GROUPWISE_ALPHAS =",
        groupwise_alphas,
    )
    print(
        "TOPK_OVERLAP_PERCENT =",
        result["topk_list_similarity"][
            "mean_overlap_at_k_percent"
        ],
    )
    print(
        "TOPK_JACCARD_PERCENT =",
        result["topk_list_similarity"][
            "mean_jaccard_percent"
        ],
    )

    print("\nOVERALL")
    print(json.dumps(
        result["overall"],
        ensure_ascii=False,
        indent=2,
    ))

    print("\nBY_POPULARITY_GROUP")
    for group_name in ("tail", "mid", "head"):
        print("\nGROUP =", group_name)
        print(json.dumps(
            result["by_group"][group_name],
            ensure_ascii=False,
            indent=2,
        ))

    output_dir = (
        Path(args.output_dir)
        / args.dataset
        / "seed{}".format(args.seed)
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "complementarity.json"
    output_path.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nRESULT_SAVED =", output_path)


if __name__ == "__main__":
    main()
