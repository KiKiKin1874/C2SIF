#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Formal validation-only M=2 vs M=3 comparison on Sports.

M2:
    0.60 * A0 + 0.40 * A3

M3:
    0.39 * A0 + 0.26 * A3 + 0.35 * A4

Seeds:
    42, 999, 2024

Important:
- Validation set only.
- Test set is never evaluated.
- Fusion is performed BEFORE seen-item masking.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from MITRec.load_data import load_data


SEEDS = (42, 999, 2024)

METRICS = (
    "recall@10",
    "recall@20",
    "ndcg@10",
    "ndcg@20",
)

M2_WEIGHTS = {
    "a0": 0.60,
    "a3": 0.40,
}

M3_WEIGHTS = {
    "a0": 0.39,
    "a3": 0.26,
    "a4": 0.35,
}


def embedding_paths(seed):
    return {
        "a0": Path(
            f"formal_results/sports/seed{seed}/A0/"
            "best_embeddings.npz"
        ),
        "a3": Path(
            f"formal_results/sports/seed{seed}/A3/"
            "best_embeddings.npz"
        ),
        "a4": Path(
            f"formal_m3_teachers/sports/seed{seed}/A4/"
            "best_embeddings.npz"
        ),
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

    return np.asarray(
        list(value),
        dtype=np.int64,
    )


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

    return np.asarray(
        sorted(users),
        dtype=np.int64,
    )


def mask_seen(scores, users, mask_dict):
    item_count = scores.shape[1]

    for row, user_id in enumerate(users):
        items = get_items(
            mask_dict,
            int(user_id),
        )

        if items.size == 0:
            continue

        items = items[
            (items >= 0)
            & (items < item_count)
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


def per_user_metrics(
    top20,
    users,
    truth_dict,
):
    output = np.zeros(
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

        truth_set = set(
            map(int, truth)
        )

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
                :min(len(truth_set), 10)
            ].sum()
        )

        idcg20 = float(
            discount20[
                :min(len(truth_set), 20)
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

        output[row] = (
            recall10,
            recall20,
            ndcg10,
            ndcg20,
        )

    return output


def mean_metrics(parts):
    values = np.concatenate(
        parts,
        axis=0,
    )

    means = values.mean(axis=0)

    return {
        name: float(value)
        for name, value
        in zip(METRICS, means)
    }


def load_embeddings(paths):
    result = {}

    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(
                f"{name}: {path}"
            )

        with np.load(path) as z:
            result[name] = {
                "user": z["user_h"].astype(
                    np.float32,
                    copy=False,
                ),
                "item": z["item_h"].astype(
                    np.float32,
                    copy=False,
                ),
            }

    ref_user = result["a0"]["user"].shape
    ref_item = result["a0"]["item"].shape

    for name in ("a3", "a4"):
        if (
            result[name]["user"].shape
            != ref_user
        ):
            raise RuntimeError(
                f"{name} user shape mismatch: "
                f"{result[name]['user'].shape} "
                f"vs {ref_user}"
            )

        if (
            result[name]["item"].shape
            != ref_item
        ):
            raise RuntimeError(
                f"{name} item shape mismatch: "
                f"{result[name]['item'].shape} "
                f"vs {ref_item}"
            )

    return result


def evaluate_seed(
    seed,
    valid_users,
    valid_truth,
    valid_mask,
    device,
    batch_size,
):
    print("\n" + "=" * 100)
    print(f"SEED {seed}")
    print("=" * 100)

    paths = embedding_paths(seed)

    for name, path in paths.items():
        print(
            f"{name.upper()} = {path}"
        )

    embeddings = load_embeddings(paths)

    print(
        "user shape =",
        embeddings["a0"]["user"].shape,
    )
    print(
        "item shape =",
        embeddings["a0"]["item"].shape,
    )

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

    m2_parts = []
    m3_parts = []

    with torch.no_grad():
        for start in range(
            0,
            len(valid_users),
            batch_size,
        ):
            end = min(
                start + batch_size,
                len(valid_users),
            )

            users_np = (
                valid_users[start:end]
            )

            users_t = torch.from_numpy(
                users_np
            ).to(device)

            raw = {}

            for name in ("a0", "a3", "a4"):
                raw[name] = (
                    tensors[name]["user"][
                        users_t
                    ]
                    @ tensors[name]["item"].T
                ).cpu().numpy()

            # Fuse BEFORE masking.
            m2_scores = (
                M2_WEIGHTS["a0"]
                * raw["a0"]
                + M2_WEIGHTS["a3"]
                * raw["a3"]
            )

            m3_scores = (
                M3_WEIGHTS["a0"]
                * raw["a0"]
                + M3_WEIGHTS["a3"]
                * raw["a3"]
                + M3_WEIGHTS["a4"]
                * raw["a4"]
            )

            mask_seen(
                m2_scores,
                users_np,
                valid_mask,
            )

            mask_seen(
                m3_scores,
                users_np,
                valid_mask,
            )

            top20_m2 = topk_indices(
                m2_scores,
                20,
            )

            top20_m3 = topk_indices(
                m3_scores,
                20,
            )

            m2_parts.append(
                per_user_metrics(
                    top20_m2,
                    users_np,
                    valid_truth,
                )
            )

            m3_parts.append(
                per_user_metrics(
                    top20_m3,
                    users_np,
                    valid_truth,
                )
            )

            print(
                f"processed {end}/"
                f"{len(valid_users)}",
                flush=True,
            )

    m2 = mean_metrics(m2_parts)
    m3 = mean_metrics(m3_parts)

    delta_abs = {
        metric:
            m3[metric] - m2[metric]
        for metric in METRICS
    }

    delta_pct = {
        metric:
            (
                m3[metric]
                / m2[metric]
                - 1.0
            ) * 100.0
        for metric in METRICS
    }

    mean_relative_pct = float(
        np.mean(
            list(
                delta_pct.values()
            )
        )
    )

    worst_relative_pct = float(
        np.min(
            list(
                delta_pct.values()
            )
        )
    )

    positive_count = int(
        sum(
            value > 0
            for value
            in delta_pct.values()
        )
    )

    result = {
        "seed": int(seed),
        "m2": m2,
        "m3": m3,
        "delta_absolute": delta_abs,
        "delta_percent": delta_pct,
        "mean_relative_percent":
            mean_relative_pct,
        "worst_relative_percent":
            worst_relative_pct,
        "positive_metric_count":
            positive_count,
    }

    print("\nM2")
    print(json.dumps(
        m2,
        indent=2,
    ))

    print("\nM3")
    print(json.dumps(
        m3,
        indent=2,
    ))

    print("\nM3 - M2 (%)")
    print(json.dumps(
        delta_pct,
        indent=2,
    ))

    print(
        "mean_relative_percent =",
        mean_relative_pct,
    )
    print(
        "worst_relative_percent =",
        worst_relative_pct,
    )
    print(
        "positive_metric_count =",
        positive_count,
    )

    return result


def summarize(results):
    summary = {}

    for method in ("m2", "m3"):
        summary[method] = {}

        for metric in METRICS:
            values = np.asarray(
                [
                    r[method][metric]
                    for r in results
                ],
                dtype=np.float64,
            )

            summary[method][metric] = {
                "mean":
                    float(values.mean()),
                "std_population":
                    float(values.std(ddof=0)),
                "std_sample":
                    float(values.std(ddof=1)),
                "values":
                    [
                        float(x)
                        for x in values
                    ],
            }

    summary["delta"] = {}

    for metric in METRICS:
        abs_values = np.asarray(
            [
                r["delta_absolute"][metric]
                for r in results
            ],
            dtype=np.float64,
        )

        pct_values = np.asarray(
            [
                r["delta_percent"][metric]
                for r in results
            ],
            dtype=np.float64,
        )

        summary["delta"][metric] = {
            "mean_absolute":
                float(abs_values.mean()),
            "mean_relative_percent":
                float(pct_values.mean()),
            "positive_seed_count":
                int(
                    (abs_values > 0).sum()
                ),
            "negative_seed_count":
                int(
                    (abs_values < 0).sum()
                ),
            "per_seed_absolute":
                [
                    float(x)
                    for x in abs_values
                ],
            "per_seed_relative_percent":
                [
                    float(x)
                    for x in pct_values
                ],
        }

    seed_mean_changes = np.asarray(
        [
            r["mean_relative_percent"]
            for r in results
        ],
        dtype=np.float64,
    )

    summary["overall"] = {
        "mean_of_seed_mean_relative_percent":
            float(
                seed_mean_changes.mean()
            ),
        "positive_seed_count":
            int(
                (
                    seed_mean_changes > 0
                ).sum()
            ),
        "negative_seed_count":
            int(
                (
                    seed_mean_changes < 0
                ).sum()
            ),
        "all_four_positive_seed_count":
            int(
                sum(
                    r[
                        "positive_metric_count"
                    ] == 4
                    for r in results
                )
            ),
    }

    return summary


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
        "--output_dir",
        default="formal_m3_eval/sports",
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable."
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
        f"cuda:{args.gpu}"
    )

    torch.cuda.set_device(device)

    print("=" * 100)
    print(
        "FORMAL SPORTS M=2 vs M=3 "
        "VALIDATION EVALUATION"
    )
    print("=" * 100)

    print(
        "validation users =",
        len(valid_users),
    )

    print(
        "M2 weights =",
        M2_WEIGHTS,
    )

    print(
        "M3 weights =",
        M3_WEIGHTS,
    )

    print(
        "test set = NEVER USED"
    )

    results = []

    for seed in SEEDS:
        results.append(
            evaluate_seed(
                seed=seed,
                valid_users=valid_users,
                valid_truth=
                    valid_user_items_dict,
                valid_mask=
                    valid_mask_user_items_dict,
                device=device,
                batch_size=args.batch_size,
            )
        )

    summary = summarize(results)

    print("\n" + "=" * 100)
    print("THREE-SEED SUMMARY")
    print("=" * 100)

    for metric in METRICS:
        m2 = summary["m2"][metric]
        m3 = summary["m3"][metric]
        delta = summary[
            "delta"
        ][metric]

        print(
            f"\n{metric}"
        )

        print(
            "  M2 = "
            f"{m2['mean']:.8f} "
            f"± {m2['std_sample']:.8f}"
        )

        print(
            "  M3 = "
            f"{m3['mean']:.8f} "
            f"± {m3['std_sample']:.8f}"
        )

        print(
            "  mean Δ abs = "
            f"{delta['mean_absolute']:+.8f}"
        )

        print(
            "  mean Δ % = "
            f"{delta['mean_relative_percent']:+.4f}%"
        )

        print(
            "  positive seeds = "
            f"{delta['positive_seed_count']}/3"
        )

    print("\nOverall")
    print(
        json.dumps(
            summary["overall"],
            indent=2,
        )
    )

    output_dir = Path(
        args.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    json_path = (
        output_dir
        / "sports_m2_vs_m3_three_seeds.json"
    )

    csv_path = (
        output_dir
        / "sports_m2_vs_m3_three_seeds.csv"
    )

    output = {
        "dataset": "sports",
        "validation_only": True,
        "test_used": False,
        "seeds": list(SEEDS),
        "m2_weights": M2_WEIGHTS,
        "m3_weights": M3_WEIGHTS,
        "per_seed": results,
        "summary": summary,
    }

    json_path.write_text(
        json.dumps(
            output,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    rows = []

    for r in results:
        row = {
            "seed": r["seed"],
        }

        for metric in METRICS:
            row[
                f"m2_{metric}"
            ] = r["m2"][metric]

            row[
                f"m3_{metric}"
            ] = r["m3"][metric]

            row[
                f"delta_{metric}"
            ] = (
                r[
                    "delta_absolute"
                ][metric]
            )

            row[
                f"delta_{metric}_percent"
            ] = (
                r[
                    "delta_percent"
                ][metric]
            )

        row[
            "mean_relative_percent"
        ] = r[
            "mean_relative_percent"
        ]

        row[
            "worst_relative_percent"
        ] = r[
            "worst_relative_percent"
        ]

        row[
            "positive_metric_count"
        ] = r[
            "positive_metric_count"
        ]

        rows.append(row)

    fieldnames = list(
        rows[0].keys()
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nSAVED:")
    print(json_path)
    print(csv_path)


if __name__ == "__main__":
    main()
