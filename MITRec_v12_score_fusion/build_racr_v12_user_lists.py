#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build route-train and route-dev user-list datasets for RACR-V1.2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from racr_v12_core import (
    CANDIDATE_K,
    PROTECTED_TOPK,
    PROMOTE_K,
    ListRecord,
    as_int_set,
    build_group_info,
    generate_user_record,
    load_embeddings,
    save_user_list_dataset,
    set_seed,
    split_route_users,
)


def summarize_records(records: Sequence[ListRecord]) -> dict:
    candidates = np.asarray([len(record.candidate_ids) for record in records], dtype=np.int64)
    interventions = np.asarray(
        [record.target_action != 0 for record in records], dtype=bool
    )
    positive_utilities = int(
        sum(np.sum(record.candidate_utilities > 1e-12) for record in records)
    )
    total_candidates = int(np.sum(candidates))
    return {
        "users": int(len(records)),
        "noop_users": int(np.sum(~interventions)),
        "intervention_users": int(np.sum(interventions)),
        "intervention_user_rate": (
            0.0 if len(records) == 0 else float(np.mean(interventions))
        ),
        "candidate_rows": total_candidates,
        "mean_candidates_per_user": (
            0.0 if len(records) == 0 else float(np.mean(candidates))
        ),
        "max_candidates_per_user": (
            0 if len(records) == 0 else int(np.max(candidates))
        ),
        "positive_utility_candidates": positive_utilities,
        "positive_candidate_rate": (
            0.0 if total_candidates == 0 else positive_utilities / total_candidates
        ),
    }


def generate_records(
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
) -> list[ListRecord]:
    records: list[ListRecord] = []
    for count, user_id in enumerate(user_ids, 1):
        targets = as_int_set(target_dict.get(int(user_id)))
        if not targets:
            continue
        records.append(
            generate_user_record(
                user_id=int(user_id),
                targets=targets,
                mask_dict=mask_dict,
                user_a0=user_a0,
                item_a0=item_a0,
                user_a3=user_a3,
                item_a3=item_a3,
                group_info=group_info,
                candidate_k=candidate_k,
                protected_topk=protected_topk,
                promote_k=PROMOTE_K,
            )
        )
        if count % 250 == 0:
            print(f"User lists generated: {count}/{len(user_ids)}", flush=True)
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["sports", "clothing", "baby"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--a0_path", required=True)
    parser.add_argument("--a3_path", required=True)
    parser.add_argument("--output_dir", default="formal_racr_v12_data")
    parser.add_argument("--candidate_k", type=int, default=CANDIDATE_K)
    parser.add_argument("--protected_topk", type=int, default=PROTECTED_TOPK)
    parser.add_argument("--route_train_fraction", type=float, default=0.8)
    args = parser.parse_args()

    if args.candidate_k != CANDIDATE_K:
        raise ValueError(f"RACR-V1.2 fixes candidate_k={CANDIDATE_K}")
    if args.protected_topk != PROTECTED_TOPK:
        raise ValueError(f"RACR-V1.2 fixes protected_topk={PROTECTED_TOPK}")

    set_seed(args.seed)
    from MITRec.load_data import load_data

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
    user_a0, item_a0 = load_embeddings(args.a0_path)
    user_a3, item_a3 = load_embeddings(args.a3_path)
    if user_a0.shape[0] != num_users or user_a3.shape[0] != num_users:
        raise ValueError("Embedding user count does not match loaded dataset")
    if item_a0.shape[0] != num_items or item_a3.shape[0] != num_items:
        raise ValueError("Embedding item count does not match loaded dataset")

    valid_users = sorted(
        int(user_id)
        for user_id, targets in valid_user_items.items()
        if as_int_set(targets)
    )
    route_train_users, route_dev_users = split_route_users(
        valid_users,
        seed=args.seed,
        train_fraction=args.route_train_fraction,
    )
    if set(route_train_users).intersection(route_dev_users):
        raise RuntimeError("route-train and route-dev users overlap")

    group_info = build_group_info(train_edges, num_users, num_items)
    print("Generating route-train user lists...", flush=True)
    train_records = generate_records(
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
    )
    print("Generating route-dev user lists...", flush=True)
    dev_records = generate_records(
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
    )

    output = Path(args.output_dir) / args.dataset / f"seed{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    train_path = output / "route_train_user_lists.npz"
    dev_path = output / "route_dev_user_lists.npz"
    metadata_path = output / "racr_v12_metadata.json"
    save_user_list_dataset(train_path, train_records)
    save_user_list_dataset(dev_path, dev_records)

    metadata = {
        "dataset": args.dataset,
        "seed": int(args.seed),
        "candidate_definition": f"Top{CANDIDATE_K}(A3) minus Top{PROTECTED_TOPK}(A0)",
        "fixed_configuration": {
            "candidate_k": CANDIDATE_K,
            "protected_topk": PROTECTED_TOPK,
            "promote_k": PROMOTE_K,
            "budget": 1,
        },
        "split_protocol": {
            "source": "validation users only",
            "route_train_fraction": float(args.route_train_fraction),
            "route_train_users": route_train_users,
            "route_dev_users": route_dev_users,
            "disjoint": True,
            "test_labels_generated": False,
        },
        "label_generation": {
            "route_train": "validation targets for route-train users",
            "route_dev": "validation targets for route-dev users",
            "test": "not generated or serialized",
        },
        "train_summary": summarize_records(train_records),
        "dev_summary": summarize_records(dev_records),
        "degree_thresholds_from_train": {
            "median": float(group_info["median_degree"]),
            "p90": float(group_info["p90_degree"]),
        },
        "paths": {
            "route_train": str(train_path),
            "route_dev": str(dev_path),
        },
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("TRAIN_SUMMARY =", metadata["train_summary"])
    print("DEV_SUMMARY =", metadata["dev_summary"])
    print("ROUTE_TRAIN_SAVED =", train_path)
    print("ROUTE_DEV_SAVED =", dev_path)
    print("METADATA_SAVED =", metadata_path)


if __name__ == "__main__":
    main()
