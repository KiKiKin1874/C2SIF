#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate leakage-free counterfactual utility labels for RACR-V1.1.

Only validation interactions are used as route supervision. Validation users
are split into route-train and route-dev before label generation. Test targets
are never accessed by this script.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from racr_v11_core import (
    FEATURE_NAMES,
    apply_mask,
    as_int_set,
    build_candidate_features,
    build_group_info,
    candidate_items_a3_minus_a0,
    classify_utility,
    compute_counterfactual_utility,
    get_mask_array,
    load_embeddings,
    normalize_vector,
    rank_percentiles,
    split_route_users,
    topk_indices_1d,
)


def _select_neutral_indices(
    neutral_indices: list[int],
    limit: int,
    rng: np.random.Generator,
) -> list[int]:
    """Keep hard early-A3 neutrals plus deterministic random neutrals."""
    if limit <= 0 or len(neutral_indices) <= limit:
        return list(neutral_indices)
    hard_count = max(1, limit // 2)
    hard = neutral_indices[:hard_count]
    remaining = neutral_indices[hard_count:]
    random_count = limit - len(hard)
    if random_count <= 0:
        return hard[:limit]
    sampled = rng.choice(np.asarray(remaining, dtype=np.int64), size=random_count, replace=False)
    return hard + [int(x) for x in sampled.tolist()]


def generate_split_dataset(
    *,
    user_ids: Sequence[int],
    target_dict: Mapping[int, Iterable[int]],
    mask_dict: Mapping[int, Iterable[int]],
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    user_a3: np.ndarray,
    item_a3: np.ndarray,
    group_info: Mapping,
    candidate_k: int,
    protected_topk: int,
    promotion_ks: Sequence[int],
    neutral_per_user_per_k: int,
    utility_epsilon: float,
    batch_size: int,
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    features_all: list[np.ndarray] = []
    benefit_all: list[float] = []
    harm_all: list[float] = []
    utility_all: list[float] = []
    user_all: list[int] = []
    item_all: list[int] = []
    promote_k_all: list[int] = []

    user_ids = [int(u) for u in user_ids]
    for start in range(0, len(user_ids), int(batch_size)):
        batch_users = user_ids[start : start + int(batch_size)]
        scores0_batch = user_a0[np.asarray(batch_users, dtype=np.int64)] @ item_a0.T
        scores3_batch = user_a3[np.asarray(batch_users, dtype=np.int64)] @ item_a3.T

        for row, user_id in enumerate(batch_users):
            targets = as_int_set(target_dict.get(user_id))
            if not targets:
                continue
            scores0 = scores0_batch[row].astype(np.float32, copy=True)
            scores3 = scores3_batch[row].astype(np.float32, copy=True)
            mask_items = get_mask_array(mask_dict, user_id)
            apply_mask(scores0, mask_items)
            apply_mask(scores3, mask_items)

            z0 = normalize_vector(scores0)
            z3 = normalize_vector(scores3)
            rank0 = rank_percentiles(z0)
            rank3 = rank_percentiles(z3)
            base_top20 = topk_indices_1d(z0, 20)
            top0_100 = set(topk_indices_1d(z0, candidate_k).tolist())
            candidates = candidate_items_a3_minus_a0(
                z0,
                z3,
                candidate_k=candidate_k,
                protected_topk=protected_topk,
            )
            if candidates.size == 0:
                continue

            for promote_k in promotion_ks:
                feature_rows = build_candidate_features(
                    items=candidates,
                    promote_k=int(promote_k),
                    z0=z0,
                    z3=z3,
                    rank0_pct=rank0,
                    rank3_pct=rank3,
                    top0_100=top0_100,
                    item_pop_norm=np.asarray(group_info["item_pop_norm"], dtype=np.float32),
                    user_activity_norm=float(group_info["user_act_norm"][user_id]),
                    item_group=np.asarray(group_info["item_group"], dtype=np.int64),
                )

                rows = []
                neutral_indices = []
                for index, candidate in enumerate(candidates):
                    utility = compute_counterfactual_utility(
                        base_top20,
                        candidate=int(candidate),
                        target_items=targets,
                        promote_k=int(promote_k),
                    )
                    benefit, harm = classify_utility(utility, epsilon=utility_epsilon)
                    rows.append((index, utility, benefit, harm))
                    if benefit == 0.0 and harm == 0.0:
                        neutral_indices.append(index)

                selected_neutral = set(
                    _select_neutral_indices(
                        neutral_indices,
                        neutral_per_user_per_k,
                        rng,
                    )
                )
                for index, utility, benefit, harm in rows:
                    if benefit == 0.0 and harm == 0.0 and index not in selected_neutral:
                        continue
                    features_all.append(feature_rows[index])
                    benefit_all.append(float(benefit))
                    harm_all.append(float(harm))
                    utility_all.append(float(utility))
                    user_all.append(user_id)
                    item_all.append(int(candidates[index]))
                    promote_k_all.append(int(promote_k))

        print(
            f"Generated labels for users {min(start + batch_size, len(user_ids))}/{len(user_ids)}",
            flush=True,
        )

    if not features_all:
        raise RuntimeError("No counterfactual examples were generated")

    return {
        "features": np.asarray(features_all, dtype=np.float32),
        "benefit_labels": np.asarray(benefit_all, dtype=np.float32),
        "harm_labels": np.asarray(harm_all, dtype=np.float32),
        "utility": np.asarray(utility_all, dtype=np.float32),
        "user_ids": np.asarray(user_all, dtype=np.int64),
        "item_ids": np.asarray(item_all, dtype=np.int64),
        "promote_k": np.asarray(promote_k_all, dtype=np.int64),
    }


def _dataset_summary(data: Mapping[str, np.ndarray]) -> dict:
    benefit = data["benefit_labels"]
    harm = data["harm_labels"]
    neutral = (benefit == 0) & (harm == 0)
    return {
        "rows": int(len(benefit)),
        "benefit_rows": int(np.sum(benefit > 0)),
        "harm_rows": int(np.sum(harm > 0)),
        "neutral_rows": int(np.sum(neutral)),
        "unique_users": int(len(np.unique(data["user_ids"]))),
        "utility_mean": float(np.mean(data["utility"])),
        "utility_abs_mean": float(np.mean(np.abs(data["utility"]))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["sports", "clothing", "baby"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--a0_path", required=True)
    parser.add_argument("--a3_path", required=True)
    parser.add_argument("--output_dir", default="formal_racr_v11_data")
    parser.add_argument("--candidate_k", type=int, default=100)
    parser.add_argument("--protected_topk", type=int, default=20)
    parser.add_argument("--promotion_ks", type=int, nargs="+", default=[10, 20])
    parser.add_argument("--neutral_per_user_per_k", type=int, default=10)
    parser.add_argument("--utility_epsilon", type=float, default=1e-12)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    from MITRec.load_data import load_data

    user_a0, item_a0 = load_embeddings(args.a0_path)
    user_a3, item_a3 = load_embeddings(args.a3_path)
    if user_a0.shape != user_a3.shape or item_a0.shape != item_a3.shape:
        raise ValueError("A0 and A3 embedding shapes must match")

    (
        train_edges,
        _valid_edges,
        _test_edges,
        _train_user_items,
        _train_mask,
        valid_user_items,
        valid_mask,
        _test_user_items,
        _test_mask,
        num_users,
        num_items,
        _v_feat,
        _t_feat,
    ) = load_data(args.dataset)

    group_info = build_group_info(train_edges, num_users, num_items)
    valid_users = sorted(int(u) for u, items in valid_user_items.items() if len(as_int_set(items)) > 0)
    route_train_users, route_dev_users = split_route_users(valid_users, seed=args.seed, train_fraction=0.8)

    train_data = generate_split_dataset(
        user_ids=route_train_users,
        target_dict=valid_user_items,
        mask_dict=valid_mask,
        user_a0=user_a0,
        item_a0=item_a0,
        user_a3=user_a3,
        item_a3=item_a3,
        group_info=group_info,
        candidate_k=args.candidate_k,
        protected_topk=args.protected_topk,
        promotion_ks=args.promotion_ks,
        neutral_per_user_per_k=args.neutral_per_user_per_k,
        utility_epsilon=args.utility_epsilon,
        batch_size=args.batch_size,
        seed=args.seed + 101,
    )
    dev_data = generate_split_dataset(
        user_ids=route_dev_users,
        target_dict=valid_user_items,
        mask_dict=valid_mask,
        user_a0=user_a0,
        item_a0=item_a0,
        user_a3=user_a3,
        item_a3=item_a3,
        group_info=group_info,
        candidate_k=args.candidate_k,
        protected_topk=args.protected_topk,
        promotion_ks=args.promotion_ks,
        neutral_per_user_per_k=args.neutral_per_user_per_k,
        utility_epsilon=args.utility_epsilon,
        batch_size=args.batch_size,
        seed=args.seed + 202,
    )

    out_dir = Path(args.output_dir) / args.dataset / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "route_train_counterfactual.npz"
    dev_path = out_dir / "route_dev_counterfactual.npz"
    metadata_path = out_dir / "counterfactual_metadata.json"
    np.savez_compressed(train_path, **train_data)
    np.savez_compressed(dev_path, **dev_data)

    metadata = {
        "dataset": args.dataset,
        "seed": int(args.seed),
        "protocol": "validation users split 80/20 before counterfactual label generation; test targets never accessed",
        "feature_names": FEATURE_NAMES,
        "candidate_definition": f"Top{args.candidate_k}(A3) minus Top{args.protected_topk}(A0)",
        "promotion_ks": [int(x) for x in args.promotion_ks],
        "route_train_users": route_train_users,
        "route_dev_users": route_dev_users,
        "train_summary": _dataset_summary(train_data),
        "dev_summary": _dataset_summary(dev_data),
        "degree_thresholds_from_train": {
            "median": float(group_info["median_degree"]),
            "p90": float(group_info["p90_degree"]),
        },
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print("TRAIN_SUMMARY =", metadata["train_summary"])
    print("DEV_SUMMARY =", metadata["dev_summary"])
    print("TRAIN_SAVED =", train_path)
    print("DEV_SAVED =", dev_path)
    print("METADATA_SAVED =", metadata_path)


if __name__ == "__main__":
    main()
