#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Closed-loop behavior analysis for RACR-V1.1."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from racr_v11_core import (
    FEATURE_NAMES,
    TwoHeadUtilityRouter,
    as_int_set,
    build_group_info,
    load_embeddings,
    promote_candidates_at_boundary,
    select_candidates_by_net_utility,
)
from formal_racr_v11 import prepare_user_state, predict_state_for_k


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
        self.target_count = 0
        self.candidate_target_count = 0
        self.promoted_target_count = 0
        self.p_benefit_sum = 0.0
        self.p_harm_sum = 0.0
        self.net_utility_sum = 0.0
        self.static_hits = 0
        self.racr_hits = 0

    def add(
        self,
        *,
        candidate: bool,
        promoted: bool,
        p_benefit: float | None,
        p_harm: float | None,
        net_utility: float | None,
        static_hit20: bool,
        racr_hit20: bool,
    ) -> None:
        self.target_count += 1
        self.static_hits += int(static_hit20)
        self.racr_hits += int(racr_hit20)
        if candidate:
            self.candidate_target_count += 1
            self.promoted_target_count += int(promoted)
            self.p_benefit_sum += float(p_benefit)
            self.p_harm_sum += float(p_harm)
            self.net_utility_sum += float(net_utility)

    def to_dict(self) -> dict:
        n = max(self.target_count, 1)
        cn = max(self.candidate_target_count, 1)
        static_pct = 100.0 * self.static_hits / n
        racr_pct = 100.0 * self.racr_hits / n
        return {
            "target_count": int(self.target_count),
            "candidate_target_count": int(self.candidate_target_count),
            "promoted_target_count": int(self.promoted_target_count),
            "candidate_target_promotion_rate_percent": 100.0 * self.promoted_target_count / cn if self.candidate_target_count else None,
            "candidate_p_benefit_mean": self.p_benefit_sum / cn if self.candidate_target_count else None,
            "candidate_p_harm_mean": self.p_harm_sum / cn if self.candidate_target_count else None,
            "candidate_net_utility_mean": self.net_utility_sum / cn if self.candidate_target_count else None,
            "Static_Hit@20_percent": static_pct,
            "RACR_Hit@20_percent": racr_pct,
            "RACR_minus_Static_Hit@20_pp": racr_pct - static_pct,
        }


def load_router(model_path: str | Path, device: torch.device):
    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(model_path, map_location=device)
    meta = checkpoint["model_meta"]
    model = TwoHeadUtilityRouter(
        len(checkpoint.get("feature_names", FEATURE_NAMES)),
        hidden_dim=int(meta["hidden_dim"]),
        dropout=float(meta["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return (
        model,
        np.asarray(checkpoint["feature_mean"], dtype=np.float32),
        np.asarray(checkpoint["feature_std"], dtype=np.float32),
        dict(checkpoint["selected_config"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["sports", "clothing", "baby"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--a0_path", required=True)
    parser.add_argument("--a3_path", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--result_json", required=True)
    parser.add_argument("--output_dir", default="formal_racr_v11_closed_loop_results")
    parser.add_argument("--candidate_k", type=int, default=100)
    parser.add_argument("--protected_topk", type=int, default=20)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    model, feature_mean, feature_std, config = load_router(args.model_path, device)
    result = json.loads(Path(args.result_json).read_text(encoding="utf-8"))

    from MITRec.load_data import load_data

    user_a0, item_a0 = load_embeddings(args.a0_path)
    user_a3, item_a3 = load_embeddings(args.a3_path)
    (
        train_edges,
        _valid_edges,
        _test_edges,
        _train_user_items,
        _train_mask,
        _valid_user_items,
        _valid_mask,
        test_user_items,
        test_mask,
        num_users,
        num_items,
        _v_feat,
        _t_feat,
    ) = load_data(args.dataset)
    group_info = build_group_info(train_edges, num_users, num_items)
    test_users = sorted(int(u) for u, items in test_user_items.items() if len(as_int_set(items)) > 0)

    group_names = {0: "tail", 1: "mid", 2: "head"}
    boxes: dict[str, ClosedLoopBox] = defaultdict(ClosedLoopBox)

    for count, user_id in enumerate(test_users, 1):
        state = prepare_user_state(
            user_id=user_id,
            target_dict=test_user_items,
            mask_dict=test_mask,
            user_a0=user_a0,
            item_a0=item_a0,
            user_a3=user_a3,
            item_a3=item_a3,
            group_info=group_info,
            candidate_k=args.candidate_k,
            protected_topk=args.protected_topk,
        )
        prediction = predict_state_for_k(
            state,
            int(config["promote_k"]),
            model,
            feature_mean,
            feature_std,
            device,
        )
        selected, selected_q = select_candidates_by_net_utility(
            prediction["items"],
            prediction["p_benefit"],
            prediction["p_harm"],
            harm_lambda=float(config["harm_lambda"]),
            threshold=float(config["threshold"]),
            budget=int(config["budget"]),
        )
        racr_top20 = promote_candidates_at_boundary(
            state["base_top20"],
            selected,
            promote_k=int(config["promote_k"]),
            max_k=20,
        )
        a0_set = set(state["base_top20"].tolist())
        a3_set = set(state["a3_top20"].tolist())
        static_set = set(state["static_top20"].tolist())
        racr_set = set(racr_top20.tolist())
        selected_set = set(selected.tolist())
        candidate_to_idx = {int(item): idx for idx, item in enumerate(prediction["items"].tolist())}

        for target in state["targets"]:
            target = int(target)
            group_name = group_names[int(group_info["item_group"][target])]
            hit_type = classify_hit_type(target in a0_set, target in a3_set)
            idx = candidate_to_idx.get(target)
            if idx is None:
                candidate = False
                p_benefit = p_harm = net_utility = None
            else:
                candidate = True
                p_benefit = float(prediction["p_benefit"][idx])
                p_harm = float(prediction["p_harm"][idx])
                net_utility = p_benefit - float(config["harm_lambda"]) * p_harm
            for key in [
                "all_targets",
                f"group_{group_name}",
                f"hittype_{hit_type}",
                f"group_{group_name}__hittype_{hit_type}",
            ]:
                boxes[key].add(
                    candidate=candidate,
                    promoted=target in selected_set,
                    p_benefit=p_benefit,
                    p_harm=p_harm,
                    net_utility=net_utility,
                    static_hit20=target in static_set,
                    racr_hit20=target in racr_set,
                )

        if count % 500 == 0:
            print(f"Analyzed users {count}/{len(test_users)}", flush=True)

    summary = {key: box.to_dict() for key, box in sorted(boxes.items())}
    output = {
        "dataset": args.dataset,
        "seed": int(args.seed),
        "selected_config": config,
        "analysis": summary,
        "previous_test_results": result.get("test_results", {}),
        "note": "Test targets are used only for post-hoc closed-loop analysis; routing and configuration were fixed before test evaluation.",
    }
    out_dir = Path(args.output_dir) / args.dataset / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "racr_v11_closed_loop.json"
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    print("RACR-V1.1 CLOSED-LOOP SUMMARY")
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
