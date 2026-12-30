#!/usr/bin/env python3
# -*- coding: utf-8 -*-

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

CONFIGS = {
    "sports": {
        "m2": {"a0": 0.60, "a3": 0.40},
        "m3": {"a0": 0.39, "a3": 0.26, "a4": 0.35},
    },
    "baby": {
        "m2": {"a0": 0.45, "a3": 0.55},
        "m3": {"a0": 0.2925, "a3": 0.3575, "a4": 0.35},
    },
    "clothing": {
        "m2": {"a0": 0.55, "a3": 0.45},
        "m3": {"a0": 0.3575, "a3": 0.2925, "a4": 0.35},
    },
}


def paths(dataset, seed):
    return {
        "a0": Path(
            f"formal_results/{dataset}/seed{seed}/A0/best_embeddings.npz"
        ),
        "a3": Path(
            f"formal_results/{dataset}/seed{seed}/A3/best_embeddings.npz"
        ),
        "a4": Path(
            f"formal_m3_teachers/{dataset}/seed{seed}/A4/best_embeddings.npz"
        ),
    }


def get_items(mapping, uid):
    if isinstance(mapping, dict):
        value = mapping.get(uid, mapping.get(str(uid), []))
    else:
        value = mapping[uid] if 0 <= uid < len(mapping) else []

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
    n_items = scores.shape[1]

    for row, uid in enumerate(users):
        items = get_items(mask_dict, int(uid))

        if items.size == 0:
            continue

        items = items[(items >= 0) & (items < n_items)]
        scores[row, items] = -np.inf


def topk_indices(scores, k=20):
    idx = np.argpartition(scores, -k, axis=1)[:, -k:]
    vals = np.take_along_axis(scores, idx, axis=1)
    order = np.argsort(-vals, axis=1)
    return np.take_along_axis(idx, order, axis=1)


def per_user_metrics(top20, users, truth_dict):
    out = np.zeros((len(users), 4), dtype=np.float64)

    discount10 = 1.0 / np.log2(np.arange(2, 12))
    discount20 = 1.0 / np.log2(np.arange(2, 22))

    for row, uid in enumerate(users):
        truth = get_items(truth_dict, int(uid))

        if truth.size == 0:
            continue

        truth_set = set(map(int, truth))

        hit20 = np.asarray(
            [int(x) in truth_set for x in top20[row]],
            dtype=np.float64,
        )
        hit10 = hit20[:10]

        r10 = hit10.sum() / len(truth_set)
        r20 = hit20.sum() / len(truth_set)

        idcg10 = discount10[:min(len(truth_set), 10)].sum()
        idcg20 = discount20[:min(len(truth_set), 20)].sum()

        n10 = (hit10 * discount10).sum() / idcg10
        n20 = (hit20 * discount20).sum() / idcg20

        out[row] = (r10, r20, n10, n20)

    return out


def load_embeds(dataset, seed):
    p = paths(dataset, seed)
    result = {}

    for key, path in p.items():
        if not path.exists():
            raise FileNotFoundError(str(path))

        with np.load(path) as z:
            result[key] = {
                "user": z["user_h"].astype(np.float32, copy=False),
                "item": z["item_h"].astype(np.float32, copy=False),
            }

    u0 = result["a0"]["user"].shape
    i0 = result["a0"]["item"].shape

    for key in ("a3", "a4"):
        if result[key]["user"].shape != u0:
            raise RuntimeError(
                f"{dataset} seed{seed} {key} user shape mismatch"
            )

        if result[key]["item"].shape != i0:
            raise RuntimeError(
                f"{dataset} seed{seed} {key} item shape mismatch"
            )

    return result


def mean_metrics(parts):
    x = np.concatenate(parts, axis=0)
    means = x.mean(axis=0)

    return {
        key: float(value)
        for key, value in zip(METRICS, means)
    }


def eval_seed(
    dataset,
    seed,
    valid_users,
    valid_truth,
    valid_mask,
    device,
    batch_size,
):
    emb = load_embeds(dataset, seed)

    tensors = {}

    for key in ("a0", "a3", "a4"):
        tensors[key] = {
            "user": torch.from_numpy(emb[key]["user"]).to(device),
            "item": torch.from_numpy(emb[key]["item"]).to(device),
        }

    cfg = CONFIGS[dataset]
    m2_parts = []
    m3_parts = []

    with torch.no_grad():
        for start in range(0, len(valid_users), batch_size):
            end = min(start + batch_size, len(valid_users))

            users_np = valid_users[start:end]
            users_t = torch.from_numpy(users_np).to(device)

            raw = {}

            for key in ("a0", "a3", "a4"):
                raw[key] = (
                    tensors[key]["user"][users_t]
                    @ tensors[key]["item"].T
                ).cpu().numpy()

            # Fuse first, mask afterwards.
            m2 = (
                cfg["m2"]["a0"] * raw["a0"]
                + cfg["m2"]["a3"] * raw["a3"]
            )

            m3 = (
                cfg["m3"]["a0"] * raw["a0"]
                + cfg["m3"]["a3"] * raw["a3"]
                + cfg["m3"]["a4"] * raw["a4"]
            )

            mask_seen(m2, users_np, valid_mask)
            mask_seen(m3, users_np, valid_mask)

            m2_parts.append(
                per_user_metrics(
                    topk_indices(m2),
                    users_np,
                    valid_truth,
                )
            )

            m3_parts.append(
                per_user_metrics(
                    topk_indices(m3),
                    users_np,
                    valid_truth,
                )
            )

    m2 = mean_metrics(m2_parts)
    m3 = mean_metrics(m3_parts)

    delta_abs = {
        m: m3[m] - m2[m]
        for m in METRICS
    }

    delta_pct = {
        m: (m3[m] / m2[m] - 1.0) * 100.0
        for m in METRICS
    }

    return {
        "dataset": dataset,
        "seed": seed,
        "m2": m2,
        "m3": m3,
        "delta_absolute": delta_abs,
        "delta_percent": delta_pct,
        "mean_relative_percent": float(
            np.mean(list(delta_pct.values()))
        ),
        "worst_relative_percent": float(
            np.min(list(delta_pct.values()))
        ),
        "positive_metric_count": int(
            sum(v > 0 for v in delta_pct.values())
        ),
    }


def summarize_dataset(rows):
    summary = {}

    for method in ("m2", "m3"):
        summary[method] = {}

        for metric in METRICS:
            values = np.asarray(
                [r[method][metric] for r in rows],
                dtype=np.float64,
            )

            summary[method][metric] = {
                "mean": float(values.mean()),
                "std_sample": float(values.std(ddof=1)),
            }

    summary["delta"] = {}

    for metric in METRICS:
        abs_values = np.asarray(
            [r["delta_absolute"][metric] for r in rows]
        )

        pct_values = np.asarray(
            [r["delta_percent"][metric] for r in rows]
        )

        summary["delta"][metric] = {
            "mean_absolute": float(abs_values.mean()),
            "mean_relative_percent": float(pct_values.mean()),
            "positive_seed_count": int((abs_values > 0).sum()),
        }

    seed_means = np.asarray(
        [r["mean_relative_percent"] for r in rows]
    )

    summary["overall"] = {
        "mean_of_seed_mean_relative_percent":
            float(seed_means.mean()),
        "positive_seed_count":
            int((seed_means > 0).sum()),
        "negative_seed_count":
            int((seed_means < 0).sum()),
        "all_four_positive_seed_count":
            int(sum(r["positive_metric_count"] == 4 for r in rows)),
    }

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument(
        "--output_dir",
        default="formal_m3_eval/all_datasets",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)

    all_rows = []
    summaries = {}

    print("=" * 110)
    print("FORMAL M=2 vs M=3 VALIDATION — THREE DATASETS × THREE SEEDS")
    print("TEST SET = NEVER USED")
    print("=" * 110)

    for dataset in ("sports", "baby", "clothing"):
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

        valid_users = get_users(valid_truth)

        print("\n" + "=" * 110)
        print(dataset.upper())
        print("M2 =", CONFIGS[dataset]["m2"])
        print("M3 =", CONFIGS[dataset]["m3"])
        print("valid users =", len(valid_users))
        print("=" * 110)

        dataset_rows = []

        for seed in SEEDS:
            r = eval_seed(
                dataset,
                seed,
                valid_users,
                valid_truth,
                valid_mask,
                device,
                args.batch_size,
            )

            dataset_rows.append(r)
            all_rows.append(r)

            print(
                f"\nseed={seed} "
                f"meanΔ={r['mean_relative_percent']:+.4f}% "
                f"worstΔ={r['worst_relative_percent']:+.4f}% "
                f"positive_metrics={r['positive_metric_count']}/4"
            )

            for metric in METRICS:
                print(
                    f"  {metric:10s} "
                    f"M2={r['m2'][metric]:.8f} "
                    f"M3={r['m3'][metric]:.8f} "
                    f"Δ={r['delta_percent'][metric]:+.4f}%"
                )

        summaries[dataset] = summarize_dataset(dataset_rows)

        print("\nTHREE-SEED SUMMARY")

        for metric in METRICS:
            a = summaries[dataset]["m2"][metric]
            b = summaries[dataset]["m3"][metric]
            d = summaries[dataset]["delta"][metric]

            print(
                f"{metric:10s} "
                f"M2={a['mean']:.8f}±{a['std_sample']:.8f}  "
                f"M3={b['mean']:.8f}±{b['std_sample']:.8f}  "
                f"Δ={d['mean_relative_percent']:+.4f}%  "
                f"positive={d['positive_seed_count']}/3"
            )

        print("overall =", summaries[dataset]["overall"])

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "m2_vs_m3_all_datasets.json"
    csv_path = output_dir / "m2_vs_m3_all_datasets.csv"

    json_path.write_text(
        json.dumps(
            {
                "validation_only": True,
                "test_used": False,
                "weights": CONFIGS,
                "per_seed": all_rows,
                "summaries": summaries,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    csv_rows = []

    for r in all_rows:
        row = {
            "dataset": r["dataset"],
            "seed": r["seed"],
        }

        for metric in METRICS:
            row[f"m2_{metric}"] = r["m2"][metric]
            row[f"m3_{metric}"] = r["m3"][metric]
            row[f"delta_{metric}_percent"] = r["delta_percent"][metric]

        row["mean_relative_percent"] = r["mean_relative_percent"]
        row["worst_relative_percent"] = r["worst_relative_percent"]
        row["positive_metric_count"] = r["positive_metric_count"]

        csv_rows.append(row)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(csv_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    print("\n" + "=" * 110)
    print("SAVED")
    print(json_path)
    print(csv_path)


if __name__ == "__main__":
    main()
