#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Paired user-level bootstrap for Sports validation.

Compare:
1. M2:
   0.60 A0 + 0.40 A3

2. M3-A4 w=0.35:
   0.39 A0 + 0.26 A3 + 0.35 A4

3. M3-A4 w=0.37:
   0.378 A0 + 0.252 A3 + 0.37 A4

Validation only. Test set is never used.

IMPORTANT:
This is a stability diagnostic on the same validation set used
for weight selection. It is NOT a substitute for independent
test evaluation or multi-seed experiments.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from MITRec.load_data import load_data


METRIC_NAMES = (
    "recall@10",
    "recall@20",
    "ndcg@10",
    "ndcg@20",
)

PATHS = {
    "a0": Path("results_fusion/A0/best_embeddings.npz"),
    "a3": Path("results_fusion/A3/best_embeddings.npz"),
    "a4": Path(
        "results_tail/sports/A4_gamma05_w3/best_embeddings.npz"
    ),
}

WEIGHTS = {
    "m2": {
        "a0": 0.60,
        "a3": 0.40,
        "a4": 0.00,
    },
    "m3_w035": {
        "a0": 0.39,
        "a3": 0.26,
        "a4": 0.35,
    },
    "m3_w037": {
        "a0": 0.378,
        "a3": 0.252,
        "a4": 0.37,
    },
}


def get_items(mapping, user_id):
    if isinstance(mapping, dict):
        value = mapping.get(
            user_id,
            mapping.get(str(user_id), []),
        )
    else:
        value = (
            mapping[user_id]
            if 0 <= user_id < len(mapping)
            else []
        )

    if value is None:
        return np.empty(0, dtype=np.int64)

    return np.asarray(list(value), dtype=np.int64)


def get_users(mapping):
    if isinstance(mapping, dict):
        users = [
            int(uid)
            for uid, items in mapping.items()
            if items is not None and len(items) > 0
        ]
    else:
        users = [
            uid
            for uid, items in enumerate(mapping)
            if items is not None and len(items) > 0
        ]

    return np.asarray(sorted(users), dtype=np.int64)


def mask_seen(scores, users, mask_dict):
    item_count = scores.shape[1]

    for row, user_id in enumerate(users):
        items = get_items(mask_dict, int(user_id))

        if items.size == 0:
            continue

        items = items[
            (items >= 0) & (items < item_count)
        ]

        scores[row, items] = -np.inf


def topk_indices(scores, k):
    indices = np.argpartition(
        scores,
        -k,
        axis=1,
    )[:, -k:]

    values = np.take_along_axis(
        scores,
        indices,
        axis=1,
    )

    order = np.argsort(
        -values,
        axis=1,
    )

    return np.take_along_axis(
        indices,
        order,
        axis=1,
    )


def per_user_metrics(top20, users, truth_dict):
    out = np.zeros(
        (len(users), 4),
        dtype=np.float64,
    )

    discount10 = (
        1.0 / np.log2(np.arange(2, 12))
    )
    discount20 = (
        1.0 / np.log2(np.arange(2, 22))
    )

    for row, user_id in enumerate(users):
        truth = get_items(
            truth_dict,
            int(user_id),
        )

        if truth.size == 0:
            continue

        truth_set = set(map(int, truth))

        hit20 = np.asarray(
            [
                int(item) in truth_set
                for item in top20[row]
            ],
            dtype=np.float64,
        )

        hit10 = hit20[:10]

        recall10 = (
            float(hit10.sum())
            / float(len(truth_set))
        )

        recall20 = (
            float(hit20.sum())
            / float(len(truth_set))
        )

        idcg10 = float(
            discount10[
                : min(len(truth_set), 10)
            ].sum()
        )

        idcg20 = float(
            discount20[
                : min(len(truth_set), 20)
            ].sum()
        )

        ndcg10 = (
            float(
                (hit10 * discount10).sum()
            ) / idcg10
            if idcg10 > 0
            else 0.0
        )

        ndcg20 = (
            float(
                (hit20 * discount20).sum()
            ) / idcg20
            if idcg20 > 0
            else 0.0
        )

        out[row] = (
            recall10,
            recall20,
            ndcg10,
            ndcg20,
        )

    return out


def bootstrap_mean_diff(
    diff,
    repeats,
    rng,
    chunk_size=250,
):
    n = len(diff)

    boot_means = np.empty(
        repeats,
        dtype=np.float64,
    )

    offset = 0

    while offset < repeats:
        b = min(
            chunk_size,
            repeats - offset,
        )

        indices = rng.integers(
            0,
            n,
            size=(b, n),
        )

        boot_means[
            offset:offset + b
        ] = diff[indices].mean(axis=1)

        offset += b

    return boot_means


def summarize_pair(
    baseline,
    current,
    repeats,
    rng,
):
    output = {}

    diff = current - baseline

    for j, name in enumerate(METRIC_NAMES):
        d = diff[:, j]

        boot = bootstrap_mean_diff(
            d,
            repeats,
            rng,
        )

        mean_delta = float(d.mean())

        lo, hi = np.percentile(
            boot,
            [2.5, 97.5],
        )

        baseline_mean = float(
            baseline[:, j].mean()
        )

        current_mean = float(
            current[:, j].mean()
        )

        relative_percent = (
            current_mean / baseline_mean - 1.0
        ) * 100.0

        output[name] = {
            "baseline_mean":
                baseline_mean,
            "current_mean":
                current_mean,
            "absolute_delta":
                mean_delta,
            "relative_delta_percent":
                float(relative_percent),
            "bootstrap_95ci_absolute": [
                float(lo),
                float(hi),
            ],
            "bootstrap_probability_delta_gt_0":
                float((boot > 0.0).mean()),
            "users_with_positive_delta_percent":
                float((d > 0.0).mean() * 100.0),
            "users_with_negative_delta_percent":
                float((d < 0.0).mean() * 100.0),
            "users_with_equal_delta_percent":
                float((d == 0.0).mean() * 100.0),
        }

    return output


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--gpu",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--bootstrap_repeats",
        type=int,
        default=5000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=20260919,
    )

    parser.add_argument(
        "--output",
        default=(
            "results_m3_screening/"
            "sports_a4_bootstrap_validation.json"
        ),
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available."
        )

    for name, path in PATHS.items():
        if not path.exists():
            raise FileNotFoundError(
                "{} missing: {}".format(
                    name,
                    path,
                )
            )

    embeddings = {}

    for name, path in PATHS.items():
        with np.load(path) as data:
            embeddings[name] = {
                "user": data["user_h"].astype(
                    np.float32,
                    copy=False,
                ),
                "item": data["item_h"].astype(
                    np.float32,
                    copy=False,
                ),
            }

    user_shape = embeddings["a0"]["user"].shape
    item_shape = embeddings["a0"]["item"].shape

    for name in ("a3", "a4"):
        if embeddings[name]["user"].shape != user_shape:
            raise RuntimeError(
                "{} user shape mismatch".format(name)
            )

        if embeddings[name]["item"].shape != item_shape:
            raise RuntimeError(
                "{} item shape mismatch".format(name)
            )

    (
        _train_edges,
        _valid_edges,
        _test_edges,
        _train_user_items_dict,
        _train_mask_user_items_dict,
        valid_user_items_dict,
        valid_mask_user_items_dict,
        _test_user_items_dict,
        _test_mask_user_items_dict,
        _num_users,
        _num_items,
        _v_feat,
        _t_feat,
    ) = load_data("sports")

    valid_users = get_users(
        valid_user_items_dict
    )

    device = torch.device(
        "cuda:{}".format(args.gpu)
    )

    torch.cuda.set_device(device)

    tensors = {}

    for name in ("a0", "a3", "a4"):
        tensors[name] = {
            "user": torch.from_numpy(
                embeddings[name]["user"]
            ).to(device),
            "item": torch.from_numpy(
                embeddings[name]["item"]
            ).to(device),
        }

    metric_parts = {
        name: []
        for name in WEIGHTS
    }

    print("=" * 100)
    print("Sports A4 paired bootstrap preparation")
    print("=" * 100)
    print("validation users :", len(valid_users))
    print("bootstrap repeats:", args.bootstrap_repeats)
    print("test set         : NEVER USED")
    print("weights:")
    print(json.dumps(
        WEIGHTS,
        indent=2,
    ))

    with torch.no_grad():
        for start in range(
            0,
            len(valid_users),
            args.batch_size,
        ):
            end = min(
                start + args.batch_size,
                len(valid_users),
            )

            batch_users_np = (
                valid_users[start:end]
            )

            batch_users = torch.from_numpy(
                batch_users_np
            ).to(device)

            scores = {}

            for name in ("a0", "a3", "a4"):
                scores[name] = (
                    tensors[name]["user"][
                        batch_users
                    ]
                    @ tensors[name]["item"].T
                ).cpu().numpy()

                mask_seen(
                    scores[name],
                    batch_users_np,
                    valid_mask_user_items_dict,
                )

            for config_name, weights in WEIGHTS.items():
                # Sum only positive-weight teachers.
                # Important: masked entries are -inf, and
                # 0.0 * (-inf) would produce NaN.
                fused = (
                    weights["a0"] * scores["a0"]
                    + weights["a3"] * scores["a3"]
                )

                if weights["a4"] > 0.0:
                    fused = (
                        fused
                        + weights["a4"] * scores["a4"]
                    )

                top20 = topk_indices(
                    fused,
                    20,
                )

                metrics = per_user_metrics(
                    top20,
                    batch_users_np,
                    valid_user_items_dict,
                )

                metric_parts[
                    config_name
                ].append(metrics)

            print(
                "processed users: {}/{}".format(
                    end,
                    len(valid_users),
                ),
                flush=True,
            )

    per_user = {
        name: np.concatenate(
            parts,
            axis=0,
        )
        for name, parts
        in metric_parts.items()
    }

    print("\nMeans")
    print("=" * 100)

    for name, values in per_user.items():
        means = values.mean(axis=0)

        print(
            "{}: {}".format(
                name,
                {
                    metric_name: float(value)
                    for metric_name, value
                    in zip(
                        METRIC_NAMES,
                        means,
                    )
                },
            )
        )

    rng = np.random.default_rng(args.seed)

    output = {
        "dataset": "sports",
        "validation_only": True,
        "test_used": False,
        "weight_selection_note": (
            "Weights were selected on this validation set; "
            "bootstrap is a stability diagnostic, not an "
            "independent significance test."
        ),
        "validation_users":
            int(len(valid_users)),
        "bootstrap_repeats":
            int(args.bootstrap_repeats),
        "bootstrap_seed":
            int(args.seed),
        "weights":
            WEIGHTS,
    }

    output["m3_w035_vs_m2"] = summarize_pair(
        per_user["m2"],
        per_user["m3_w035"],
        args.bootstrap_repeats,
        rng,
    )

    output["m3_w037_vs_m2"] = summarize_pair(
        per_user["m2"],
        per_user["m3_w037"],
        args.bootstrap_repeats,
        rng,
    )

    output["m3_w037_vs_m3_w035"] = summarize_pair(
        per_user["m3_w035"],
        per_user["m3_w037"],
        args.bootstrap_repeats,
        rng,
    )

    print("\nBootstrap results")
    print("=" * 100)

    print(json.dumps(
        output,
        ensure_ascii=False,
        indent=2,
    ))

    output_path = Path(args.output)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            output,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nRESULT_SAVED =", output_path)


if __name__ == "__main__":
    main()
