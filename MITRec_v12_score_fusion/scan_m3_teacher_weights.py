#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Validation-only scan for a third teacher on Sports.

Baseline:
    M=2 = 0.60 * A0 + 0.40 * A3

M=3:
    third teacher weight = w
    A0 = 0.60 * (1-w)
    A3 = 0.40 * (1-w)
    A4/A5 = w

IMPORTANT:
- Validation set only.
- Never evaluates the test set.
- Uses the same seen-item masking and Recall/NDCG definitions
  as diagnose_tail_expert_a4.py.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from MITRec.load_data import load_data


METRICS = ("recall@10", "recall@20", "ndcg@10", "ndcg@20")

PATHS = {
    "a0": Path("results_fusion/A0/best_embeddings.npz"),
    "a3": Path("results_fusion/A3/best_embeddings.npz"),
    "a4": Path("results_tail/sports/A4_gamma05_w3/best_embeddings.npz"),
    "a5": Path(
        "results_tail_prototype/sports/A5_k5_s010/best_embeddings.npz"
    ),
}

BASE_A0 = 0.60
BASE_A3 = 0.40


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

        idcg10 = float(
            discount10[: min(len(truth_set), 10)].sum()
        )
        idcg20 = float(
            discount20[: min(len(truth_set), 20)].sum()
        )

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

        output[row] = (
            recall10,
            recall20,
            ndcg10,
            ndcg20,
        )

    return output


def aggregate(parts):
    values = np.concatenate(parts, axis=0)
    means = values.mean(axis=0)

    return {
        name: float(value)
        for name, value in zip(METRICS, means)
    }


def compare_to_baseline(baseline, current):
    changes = {
        name: (
            float(current[name]) / float(baseline[name]) - 1.0
        ) * 100.0
        for name in METRICS
    }

    vals = np.asarray(list(changes.values()), dtype=np.float64)

    return {
        "changes_percent": changes,
        "mean_relative_percent": float(vals.mean()),
        "worst_relative_percent": float(vals.min()),
        "best_relative_percent": float(vals.max()),
        "positive_count": int((vals > 0).sum()),
        "nonnegative_count": int((vals >= 0).sum()),
    }


def weight_grid():
    # 0.000 -- 0.250: fine scan every 0.025
    # 0.300 -- 0.400: coarse tail
    values = [
        0.000,
        0.025,
        0.050,
        0.075,
        0.100,
        0.125,
        0.150,
        0.175,
        0.200,
        0.225,
        0.250,
        0.300,
        0.350,
        0.400,
    ]
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument(
        "--output_dir",
        default="results_m3_screening",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    for name, path in PATHS.items():
        if not path.exists():
            raise FileNotFoundError(
                "{} embedding does not exist: {}".format(name, path)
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

    ref_user_shape = embeddings["a0"]["user"].shape
    ref_item_shape = embeddings["a0"]["item"].shape

    print("=" * 100)
    print("Embedding shapes")
    print("=" * 100)

    for name in ("a0", "a3", "a4", "a5"):
        u_shape = embeddings[name]["user"].shape
        i_shape = embeddings[name]["item"].shape

        print(
            "{:>3s}: user={} item={}".format(
                name.upper(),
                u_shape,
                i_shape,
            )
        )

        if u_shape != ref_user_shape:
            raise RuntimeError(
                "{} user shape differs from A0".format(name)
            )

        if i_shape != ref_item_shape:
            raise RuntimeError(
                "{} item shape differs from A0".format(name)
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

    valid_users = get_users(valid_user_items_dict)

    device = torch.device("cuda:{}".format(args.gpu))
    torch.cuda.set_device(device)

    tensors = {}

    for name in ("a0", "a3", "a4", "a5"):
        tensors[name] = {
            "user": torch.from_numpy(
                embeddings[name]["user"]
            ).to(device),
            "item": torch.from_numpy(
                embeddings[name]["item"]
            ).to(device),
        }

    weights = weight_grid()

    # Each entry stores a list of per-user metric matrices.
    metric_parts = {
        "m2": [],
    }

    for expert in ("a4", "a5"):
        for w in weights:
            metric_parts[(expert, w)] = []

    print("\n" + "=" * 100)
    print("M=3 validation-only weight scan")
    print("=" * 100)
    print("dataset       = sports")
    print("valid users   =", len(valid_users))
    print("M2 weights    = A0 0.60, A3 0.40")
    print("third weights =", weights)
    print("test set      = NEVER USED")
    print("=" * 100)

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

            batch_users_np = valid_users[start:end]
            batch_users = torch.from_numpy(
                batch_users_np
            ).to(device)

            scores = {}

            for name in ("a0", "a3", "a4", "a5"):
                scores[name] = (
                    tensors[name]["user"][batch_users]
                    @ tensors[name]["item"].T
                ).cpu().numpy()

                mask_seen(
                    scores[name],
                    batch_users_np,
                    valid_mask_user_items_dict,
                )

            # Existing M=2 baseline.
            m2_scores = (
                BASE_A0 * scores["a0"]
                + BASE_A3 * scores["a3"]
            )

            m2_top20 = topk_indices(m2_scores, 20)

            metric_parts["m2"].append(
                per_user_metrics(
                    m2_top20,
                    batch_users_np,
                    valid_user_items_dict,
                )
            )

            # M=3 scans.
            for expert in ("a4", "a5"):
                third_scores = scores[expert]

                for w in weights:
                    if w == 0.0:
                        # exactly same scores as M2
                        mixed_scores = m2_scores
                    else:
                        remain = 1.0 - w

                        w0 = BASE_A0 * remain
                        w3 = BASE_A3 * remain

                        mixed_scores = (
                            w0 * scores["a0"]
                            + w3 * scores["a3"]
                            + w * third_scores
                        )

                    top20 = topk_indices(
                        mixed_scores,
                        20,
                    )

                    metric_parts[(expert, w)].append(
                        per_user_metrics(
                            top20,
                            batch_users_np,
                            valid_user_items_dict,
                        )
                    )

            print(
                "processed users: {}/{}".format(
                    end,
                    len(valid_users),
                ),
                flush=True,
            )

    baseline = aggregate(metric_parts["m2"])

    rows = []

    for expert in ("a4", "a5"):
        for w in weights:
            metrics = aggregate(
                metric_parts[(expert, w)]
            )

            comparison = compare_to_baseline(
                baseline,
                metrics,
            )

            remain = 1.0 - w
            w0 = BASE_A0 * remain
            w3 = BASE_A3 * remain

            row = {
                "expert": expert.upper(),
                "third_weight": float(w),
                "a0_weight": float(w0),
                "a3_weight": float(w3),
                **metrics,
                **comparison["changes_percent"],
                "mean_relative_percent":
                    comparison["mean_relative_percent"],
                "worst_relative_percent":
                    comparison["worst_relative_percent"],
                "best_relative_percent":
                    comparison["best_relative_percent"],
                "positive_count":
                    comparison["positive_count"],
                "nonnegative_count":
                    comparison["nonnegative_count"],
            }

            # Rename relative-change keys so CSV is unambiguous.
            for metric_name in METRICS:
                row[
                    "delta_" + metric_name + "_percent"
                ] = row.pop(metric_name)

            # Restore raw metrics separately.
            for metric_name in METRICS:
                row[metric_name] = metrics[metric_name]

            rows.append(row)

    # Sort only non-zero third-teacher candidates.
    candidates = [
        r for r in rows
        if r["third_weight"] > 0.0
    ]

    ranked = sorted(
        candidates,
        key=lambda r: (
            r["mean_relative_percent"],
            r["worst_relative_percent"],
        ),
        reverse=True,
    )

    print("\n" + "=" * 100)
    print("M=2 baseline")
    print("=" * 100)
    print(json.dumps(
        baseline,
        indent=2,
        ensure_ascii=False,
    ))

    print("\n" + "=" * 130)
    print("Top candidates ranked by mean relative change")
    print("=" * 130)

    header = (
        f"{'Exp':>4s} {'w3rd':>6s} "
        f"{'wA0':>6s} {'wA3':>6s} "
        f"{'R@10':>10s} {'R@20':>10s} "
        f"{'N@10':>10s} {'N@20':>10s} "
        f"{'MeanΔ%':>9s} {'WorstΔ%':>9s} "
        f"{'Pos':>4s}"
    )
    print(header)
    print("-" * len(header))

    for row in ranked[:20]:
        print(
            f"{row['expert']:>4s} "
            f"{row['third_weight']:6.3f} "
            f"{row['a0_weight']:6.3f} "
            f"{row['a3_weight']:6.3f} "
            f"{row['recall@10']:10.6f} "
            f"{row['recall@20']:10.6f} "
            f"{row['ndcg@10']:10.6f} "
            f"{row['ndcg@20']:10.6f} "
            f"{row['mean_relative_percent']:9.4f} "
            f"{row['worst_relative_percent']:9.4f} "
            f"{row['positive_count']:4d}"
        )

    print("\n" + "=" * 100)
    print("Best per expert")
    print("=" * 100)

    best_by_expert = {}

    for expert in ("A4", "A5"):
        subset = [
            r for r in candidates
            if r["expert"] == expert
        ]

        best = max(
            subset,
            key=lambda r: (
                r["mean_relative_percent"],
                r["worst_relative_percent"],
            ),
        )

        best_by_expert[expert] = best

        print("\n{}".format(expert))
        print(json.dumps(
            best,
            indent=2,
            ensure_ascii=False,
        ))

        strict = [
            r for r in subset
            if r["nonnegative_count"] == 4
        ]

        if strict:
            strict_best = max(
                strict,
                key=lambda r: (
                    r["mean_relative_percent"],
                    r["worst_relative_percent"],
                ),
            )

            print("best_nonnegative_all_four:")
            print(json.dumps(
                strict_best,
                indent=2,
                ensure_ascii=False,
            ))
        else:
            print(
                "best_nonnegative_all_four: NONE"
            )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = output_dir / "sports_m3_weight_scan.csv"
    json_path = output_dir / "sports_m3_weight_scan.json"

    fieldnames = [
        "expert",
        "third_weight",
        "a0_weight",
        "a3_weight",
        "recall@10",
        "recall@20",
        "ndcg@10",
        "ndcg@20",
        "delta_recall@10_percent",
        "delta_recall@20_percent",
        "delta_ndcg@10_percent",
        "delta_ndcg@20_percent",
        "mean_relative_percent",
        "worst_relative_percent",
        "best_relative_percent",
        "positive_count",
        "nonnegative_count",
    ]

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

        for row in rows:
            writer.writerow({
                key: row[key]
                for key in fieldnames
            })

    output = {
        "dataset": "sports",
        "validation_only": True,
        "test_used": False,
        "baseline_weights": {
            "A0": BASE_A0,
            "A3": BASE_A3,
        },
        "baseline_metrics": baseline,
        "weight_grid": weights,
        "best_by_expert": best_by_expert,
        "all_results": rows,
    }

    json_path.write_text(
        json.dumps(
            output,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 100)
    print("Saved")
    print("=" * 100)
    print("CSV :", csv_path)
    print("JSON:", json_path)


if __name__ == "__main__":
    main()
