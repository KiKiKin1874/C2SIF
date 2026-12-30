#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Closed-loop behavior analysis for a saved RACR-V1 model."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from formal_racr_v1 import (
    RACR_FEATURE_NAMES,
    RiskAwareRouter,
    _make_user_state,
    _racr_recommendation,
    _route_for_state,
    _score_batch,
    as_int_set,
    build_group_info,
    load_embeddings,
    normalize_rows,
    positive_residual,
    topk_indices_1d,
)


GROUP_NAMES = {0: "tail", 1: "mid", 2: "head"}


def classify_hit_type(a0_hit: bool, a3_hit: bool) -> str:
    if a0_hit and a3_hit:
        return "both_hit"
    if a0_hit:
        return "a0_only_hit"
    if a3_hit:
        return "a3_only_hit"
    return "neither_hit"


class ClosedLoopBox:
    def __init__(self) -> None:
        self.count = 0
        self.route_sum = 0.0
        self.route_sq_sum = 0.0
        self.correction_sum = 0.0
        self.correction_sq_sum = 0.0
        self.static_hits = 0
        self.racr_hits = 0

    def add(
        self,
        *,
        route: float,
        correction: float,
        static_hit20: bool,
        racr_hit20: bool,
    ) -> None:
        route = float(route)
        correction = float(correction)
        self.count += 1
        self.route_sum += route
        self.route_sq_sum += route * route
        self.correction_sum += correction
        self.correction_sq_sum += correction * correction
        self.static_hits += int(static_hit20)
        self.racr_hits += int(racr_hit20)

    @staticmethod
    def _std(total: float, sq_total: float, count: int) -> float | None:
        if count == 0:
            return None
        mean = total / count
        return math.sqrt(max(sq_total / count - mean * mean, 0.0))

    def to_dict(self) -> Dict[str, float | int | None]:
        if self.count == 0:
            return {
                "target_count": 0,
                "route_mean": None,
                "route_std": None,
                "correction_mean": None,
                "correction_std": None,
                "Static_Hit@20_percent": None,
                "RACR_Hit@20_percent": None,
                "RACR_minus_Static_Hit@20_pp": None,
            }
        route_mean = self.route_sum / self.count
        correction_mean = self.correction_sum / self.count
        static_pct = 100.0 * self.static_hits / self.count
        racr_pct = 100.0 * self.racr_hits / self.count
        return {
            "target_count": int(self.count),
            "route_mean": route_mean,
            "route_std": self._std(self.route_sum, self.route_sq_sum, self.count),
            "correction_mean": correction_mean,
            "correction_std": self._std(
                self.correction_sum, self.correction_sq_sum, self.count
            ),
            "Static_Hit@20_percent": static_pct,
            "RACR_Hit@20_percent": racr_pct,
            "RACR_minus_Static_Hit@20_pp": racr_pct - static_pct,
        }


def _torch_load_compatible(path: str | Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def load_saved_router(
    model_path: str | Path, result_path: str | Path, device: torch.device
):
    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    checkpoint = _torch_load_compatible(model_path, device)
    meta = checkpoint["gate_meta"]
    router = RiskAwareRouter(
        input_dim=int(meta.get("input_dim", len(RACR_FEATURE_NAMES))),
        hidden_dim=int(meta["hidden_dim"]),
        dropout=float(meta["dropout"]),
        initial_route_prob=float(meta.get("initial_route_prob", 0.10)),
    ).to(device)
    router.load_state_dict(checkpoint["model_state_dict"])
    router.eval()
    gamma = float(result["selected_gamma"])
    tau = float(result["selected_tau"])
    candidate_k = int(result.get("args", {}).get("candidate_k", 100))
    return router, gamma, tau, candidate_k, result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("sports", "clothing", "baby"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--a0_path", required=True)
    parser.add_argument("--a3_path", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--result_json", required=True)
    parser.add_argument("--output_dir", default="formal_racr_v1_closed_loop_results")
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    user_a0, item_a0 = load_embeddings(args.a0_path)
    user_a3, item_a3 = load_embeddings(args.a3_path)
    router, gamma, tau, candidate_k, previous_result = load_saved_router(
        args.model_path, args.result_json, device
    )

    from MITRec.load_data import load_data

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
        num_users,
        num_items,
        _v_feat,
        _t_feat,
    ) = load_data(args.dataset)
    group_info = build_group_info(train_edges, num_users, num_items)
    test_users = sorted(
        int(user_id)
        for user_id, items in test_user_items_dict.items()
        if as_int_set(items)
    )

    boxes = defaultdict(ClosedLoopBox)
    router.eval()

    for start in range(0, len(test_users), args.eval_batch_size):
        batch_users = test_users[start : start + args.eval_batch_size]
        scores0, scores3 = _score_batch(
            batch_users,
            test_mask_user_items_dict,
            user_a0,
            item_a0,
            user_a3,
            item_a3,
        )
        z0_batch = normalize_rows(scores0)
        z3_batch = normalize_rows(scores3)

        for row, user_id in enumerate(batch_users):
            state = _make_user_state(
                user_id, scores0[row], scores3[row], group_info, candidate_k
            )
            state["z0"] = z0_batch[row]
            state["z3"] = z3_batch[row]
            union_items, route = _route_for_state(router, state, device)
            racr_rec, _, _ = _racr_recommendation(
                state,
                union_items,
                route,
                gamma=gamma,
                tau=tau,
                max_k=20,
            )
            static_rec = topk_indices_1d(
                0.5 * state["z0"] + 0.5 * state["z3"], 20
            )
            a0_rec = topk_indices_1d(state["z0"], 20)
            a3_rec = topk_indices_1d(state["z3"], 20)
            a0_set = set(int(x) for x in a0_rec.tolist())
            a3_set = set(int(x) for x in a3_rec.tolist())
            static_set = set(int(x) for x in static_rec.tolist())
            racr_set = set(int(x) for x in racr_rec.tolist())
            route_by_item = {
                int(item): float(route[idx]) for idx, item in enumerate(union_items)
            }

            for target in as_int_set(test_user_items_dict.get(user_id)):
                if target < 0 or target >= num_items:
                    continue
                route_value = route_by_item.get(int(target), 0.0)
                residual = float(
                    positive_residual(
                        np.asarray([state["z0"][target]], dtype=np.float32),
                        np.asarray([state["z3"][target]], dtype=np.float32),
                        tau,
                    )[0]
                )
                correction = gamma * route_value * residual
                hit_type = classify_hit_type(target in a0_set, target in a3_set)
                group_name = GROUP_NAMES[int(group_info["item_group"][target])]
                keys = [
                    "all_targets",
                    f"group_{group_name}",
                    f"hittype_{hit_type}",
                    f"group_{group_name}__hittype_{hit_type}",
                ]
                for key in keys:
                    boxes[key].add(
                        route=route_value,
                        correction=correction,
                        static_hit20=target in static_set,
                        racr_hit20=target in racr_set,
                    )

        print(
            f"Analyzed users {min(start + args.eval_batch_size, len(test_users))}/{len(test_users)}",
            flush=True,
        )

    summary = {key: box.to_dict() for key, box in sorted(boxes.items())}
    output = {
        "dataset": args.dataset,
        "seed": int(args.seed),
        "selected_gamma": gamma,
        "selected_tau": tau,
        "candidate_k": candidate_k,
        "degree_thresholds_from_train": {
            "median": float(group_info["median_degree"]),
            "p90": float(group_info["p90_degree"]),
        },
        "analysis": summary,
        "previous_test_results": previous_result.get("test_results", {}),
        "note": "Route and correction are measured on test targets. Popularity groups use training interactions only; test labels are used only for post-hoc analysis.",
    }
    out_dir = Path(args.output_dir) / args.dataset / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "racr_v1_closed_loop.json"
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nRACR CLOSED-LOOP SUMMARY")
    for key in [
        "group_tail",
        "group_mid",
        "group_head",
        "hittype_a0_only_hit",
        "hittype_a3_only_hit",
    ]:
        print(key, "=", summary.get(key))
    print("RESULT_SAVED =", out_path)


if __name__ == "__main__":
    main()
