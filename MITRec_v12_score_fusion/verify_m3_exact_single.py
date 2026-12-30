#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from MITRec.load_data import load_data


SEEDS = (42, 999, 2024)

WEIGHTS = {
    "sports": {
        "a0": 0.39,
        "a3": 0.26,
        "a4": 0.35,
    },
    "baby": {
        "a0": 0.2925,
        "a3": 0.3575,
        "a4": 0.35,
    },
    "clothing": {
        "a0": 0.3575,
        "a3": 0.2925,
        "a4": 0.35,
    },
}

METRICS = (
    "recall@10",
    "recall@20",
    "ndcg@10",
    "ndcg@20",
)


def get_paths(dataset, seed):
    return {
        "a0": Path(
            f"formal_results/{dataset}/seed{seed}/A0/"
            f"best_embeddings.npz"
        ),
        "a3": Path(
            f"formal_results/{dataset}/seed{seed}/A3/"
            f"best_embeddings.npz"
        ),
        "a4": Path(
            f"formal_m3_teachers/{dataset}/seed{seed}/A4/"
            f"best_embeddings.npz"
        ),
    }


def get_items(mapping, uid):
    if isinstance(mapping, dict):
        value = mapping.get(
            uid,
            mapping.get(str(uid), []),
        )
    else:
        value = (
            mapping[uid]
            if 0 <= uid < len(mapping)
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
    n_items = scores.shape[1]

    for row, uid in enumerate(users):
        items = get_items(mask_dict, int(uid))

        if items.size == 0:
            continue

        items = items[
            (items >= 0)
            & (items < n_items)
        ]

        scores[row, items] = -np.inf


def top20(scores):
    idx = np.argpartition(
        scores,
        -20,
        axis=1,
    )[:, -20:]

    vals = np.take_along_axis(
        scores,
        idx,
        axis=1,
    )

    order = np.argsort(
        -vals,
        axis=1,
    )

    return np.take_along_axis(
        idx,
        order,
        axis=1,
    )


def per_user_metrics(topk, users, truth_dict):
    out = np.zeros(
        (len(users), 4),
        dtype=np.float64,
    )

    d10 = 1.0 / np.log2(
        np.arange(2, 12)
    )

    d20 = 1.0 / np.log2(
        np.arange(2, 22)
    )

    for row, uid in enumerate(users):
        truth = get_items(
            truth_dict,
            int(uid),
        )

        if truth.size == 0:
            continue

        truth_set = set(
            map(int, truth)
        )

        hits20 = np.asarray(
            [
                int(x) in truth_set
                for x in topk[row]
            ],
            dtype=np.float64,
        )

        hits10 = hits20[:10]

        r10 = (
            hits10.sum()
            / len(truth_set)
        )

        r20 = (
            hits20.sum()
            / len(truth_set)
        )

        idcg10 = d10[
            :min(len(truth_set), 10)
        ].sum()

        idcg20 = d20[
            :min(len(truth_set), 20)
        ].sum()

        n10 = (
            (hits10 * d10).sum()
            / idcg10
        )

        n20 = (
            (hits20 * d20).sum()
            / idcg20
        )

        out[row] = (
            r10,
            r20,
            n10,
            n20,
        )

    return out


def load_embeddings(dataset, seed):
    result = {}

    for name, path in get_paths(
        dataset,
        seed,
    ).items():

        if not path.exists():
            raise FileNotFoundError(
                str(path)
            )

        with np.load(path) as z:
            result[name] = {
                "user": z[
                    "user_h"
                ].astype(
                    np.float32,
                    copy=False,
                ),
                "item": z[
                    "item_h"
                ].astype(
                    np.float32,
                    copy=False,
                ),
            }

    u_shape = result[
        "a0"
    ]["user"].shape

    i_shape = result[
        "a0"
    ]["item"].shape

    for name in ("a3", "a4"):
        assert (
            result[name]["user"].shape
            == u_shape
        )

        assert (
            result[name]["item"].shape
            == i_shape
        )

    return result


def evaluate_one(
    dataset,
    seed,
    valid_users,
    valid_truth,
    valid_mask,
    device,
    batch_size,
):
    print("\n" + "=" * 110)
    print(
        f"{dataset.upper()} seed={seed}"
    )
    print("=" * 110)

    emb = load_embeddings(
        dataset,
        seed,
    )

    weights = WEIGHTS[dataset]

    teacher = {}

    for name in (
        "a0",
        "a3",
        "a4",
    ):
        teacher[name] = {
            "user": torch.from_numpy(
                emb[name]["user"]
            ).to(device),
            "item": torch.from_numpy(
                emb[name]["item"]
            ).to(device),
        }

    # ------------------------------------------------------
    # Construct exact 576-d single-index representation.
    # ------------------------------------------------------
    exact_user = torch.cat(
        [
            np.sqrt(weights[name])
            * teacher[name]["user"]
            for name in (
                "a0",
                "a3",
                "a4",
            )
        ],
        dim=1,
    )

    exact_item = torch.cat(
        [
            np.sqrt(weights[name])
            * teacher[name]["item"]
            for name in (
                "a0",
                "a3",
                "a4",
            )
        ],
        dim=1,
    )

    print(
        "exact_user shape =",
        tuple(exact_user.shape),
    )

    print(
        "exact_item shape =",
        tuple(exact_item.shape),
    )

    teacher_dim = int(
        emb["a0"]["user"].shape[1]
    )

    expected_exact_dim = (
        3 * teacher_dim
    )

    if exact_user.shape[1] != expected_exact_dim:
        raise RuntimeError(
            f"Expected exact dimension "
            f"{expected_exact_dim}, "
            f"got {exact_user.shape[1]}"
        )

    direct_metric_parts = []
    single_metric_parts = []

    total_abs_error = 0.0
    total_score_count = 0
    max_abs_error = 0.0

    overlap_sum = 0.0
    exact_match_count = 0
    user_count = 0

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

            users_np = valid_users[
                start:end
            ]

            users_t = torch.from_numpy(
                users_np
            ).to(device)

            # ----------------------------------------------
            # Direct three-teacher fusion.
            # ----------------------------------------------
            direct_scores = None

            for name in (
                "a0",
                "a3",
                "a4",
            ):
                part = (
                    teacher[name]["user"][
                        users_t
                    ]
                    @ teacher[name]["item"].T
                )

                part = (
                    weights[name]
                    * part
                )

                if direct_scores is None:
                    direct_scores = part
                else:
                    direct_scores = (
                        direct_scores
                        + part
                    )

            # ----------------------------------------------
            # Exact-Single 576-d inner product.
            # ----------------------------------------------
            single_scores = (
                exact_user[users_t]
                @ exact_item.T
            )

            diff = torch.abs(
                direct_scores
                - single_scores
            )

            batch_max = float(
                diff.max().item()
            )

            max_abs_error = max(
                max_abs_error,
                batch_max,
            )

            total_abs_error += float(
                diff.sum().item()
            )

            total_score_count += (
                diff.numel()
            )

            direct_np = (
                direct_scores
                .cpu()
                .numpy()
            )

            single_np = (
                single_scores
                .cpu()
                .numpy()
            )

            # Important: mask only after scoring.
            mask_seen(
                direct_np,
                users_np,
                valid_mask,
            )

            mask_seen(
                single_np,
                users_np,
                valid_mask,
            )

            direct_top = top20(
                direct_np
            )

            single_top = top20(
                single_np
            )

            for row in range(
                len(users_np)
            ):
                a = set(
                    map(
                        int,
                        direct_top[row],
                    )
                )

                b = set(
                    map(
                        int,
                        single_top[row],
                    )
                )

                overlap_sum += (
                    len(a & b) / 20.0
                )

                if a == b:
                    exact_match_count += 1

                user_count += 1

            direct_metric_parts.append(
                per_user_metrics(
                    direct_top,
                    users_np,
                    valid_truth,
                )
            )

            single_metric_parts.append(
                per_user_metrics(
                    single_top,
                    users_np,
                    valid_truth,
                )
            )

            print(
                f"processed "
                f"{end}/{len(valid_users)}",
                flush=True,
            )

    direct_metrics_array = (
        np.concatenate(
            direct_metric_parts,
            axis=0,
        )
    )

    single_metrics_array = (
        np.concatenate(
            single_metric_parts,
            axis=0,
        )
    )

    direct_mean = (
        direct_metrics_array.mean(
            axis=0
        )
    )

    single_mean = (
        single_metrics_array.mean(
            axis=0
        )
    )

    metric_result = {}

    for i, metric in enumerate(
        METRICS
    ):
        metric_result[metric] = {
            "direct_fusion":
                float(direct_mean[i]),
            "exact_single":
                float(single_mean[i]),
            "absolute_delta":
                float(
                    single_mean[i]
                    - direct_mean[i]
                ),
        }

    result = {
        "dataset": dataset,
        "seed": seed,
        "weights": weights,
        "teacher_dim":
            int(teacher_dim),
        "teacher_count": 3,
        "exact_dim":
            int(exact_user.shape[1]),
        "max_abs_score_error":
            float(max_abs_error),
        "mean_abs_score_error":
            float(
                total_abs_error
                / total_score_count
            ),
        "top20_mean_set_overlap":
            float(
                overlap_sum
                / user_count
            ),
        "top20_exact_set_match_rate":
            float(
                exact_match_count
                / user_count
            ),
        "metrics": metric_result,
    }

    print(
        "\nmax_abs_score_error =",
        result[
            "max_abs_score_error"
        ],
    )

    print(
        "mean_abs_score_error =",
        result[
            "mean_abs_score_error"
        ],
    )

    print(
        "top20_mean_set_overlap =",
        result[
            "top20_mean_set_overlap"
        ],
    )

    print(
        "top20_exact_set_match_rate =",
        result[
            "top20_exact_set_match_rate"
        ],
    )

    print("\nMetrics")

    for metric in METRICS:
        x = result[
            "metrics"
        ][metric]

        print(
            f"{metric:10s} "
            f"Direct={x['direct_fusion']:.10f} "
            f"Single={x['exact_single']:.10f} "
            f"Delta={x['absolute_delta']:+.3e}"
        )

    return result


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
        "--output",
        default=(
            "formal_m3_eval/"
            "m3_exact_single_verification.json"
        ),
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA not available"
        )

    device = torch.device(
        f"cuda:{args.gpu}"
    )

    torch.cuda.set_device(
        device
    )

    all_results = []

    for dataset in (
        "sports",
        "baby",
        "clothing",
    ):
        (
            _train_edges,
            _valid_edges,
            _test_edges,
            _train_user_items_dict,
            _train_mask_user_items_dict,
            valid_truth,
            valid_mask,
            _test_user_items_dict,
            _test_mask_user_items_dict,
            _num_users,
            _num_items,
            _v_feat,
            _t_feat,
        ) = load_data(dataset)

        valid_users = get_users(
            valid_truth
        )

        for seed in SEEDS:
            all_results.append(
                evaluate_one(
                    dataset=dataset,
                    seed=seed,
                    valid_users=valid_users,
                    valid_truth=valid_truth,
                    valid_mask=valid_mask,
                    device=device,
                    batch_size=args.batch_size,
                )
            )

    output_path = Path(
        args.output
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            {
                "validation_only": True,
                "test_used": False,
                "construction": (
                    "concat("
                    "sqrt(w_m)*U_m"
                    "), concat("
                    "sqrt(w_m)*V_m"
                    ")"
                ),
                "results":
                    all_results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 110)
    print("SAVED")
    print(output_path)


if __name__ == "__main__":
    main()
