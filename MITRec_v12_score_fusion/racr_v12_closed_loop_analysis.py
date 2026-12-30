#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Closed-loop group analysis for RACR-V1.2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch

from formal_racr_v12 import _predict_live_action, load_v12_model
from racr_v12_core import (
    CANDIDATE_K,
    NO_OP_ACTION,
    PROTECTED_TOPK,
    PROMOTE_K,
    apply_action_to_ranking,
    as_int_set,
    build_group_info,
    load_embeddings,
    prepare_user_state,
)


class ClosedLoopBox:
    def __init__(self) -> None:
        self.target_count = 0
        self.static_hits = 0
        self.racr_hits = 0
        self.intervention_user_count = 0
        self.selected_target_count = 0
        self.users = 0

    def add(
        self,
        *,
        targets: Iterable[int],
        static_ranking: Sequence[int],
        racr_ranking: Sequence[int],
        intervened: bool,
        selected_item: int | None,
    ) -> None:
        target_set = as_int_set(targets)
        if not target_set:
            return
        static_set = {int(x) for x in list(static_ranking)[:20]}
        racr_set = {int(x) for x in list(racr_ranking)[:20]}
        self.users += 1
        self.target_count += len(target_set)
        self.static_hits += sum(int(item in static_set) for item in target_set)
        self.racr_hits += sum(int(item in racr_set) for item in target_set)
        self.intervention_user_count += int(bool(intervened))
        if selected_item is not None and int(selected_item) in target_set:
            self.selected_target_count += 1

    def result(self) -> dict:
        static_percent = (
            None
            if self.target_count == 0
            else 100.0 * self.static_hits / self.target_count
        )
        racr_percent = (
            None
            if self.target_count == 0
            else 100.0 * self.racr_hits / self.target_count
        )
        delta = (
            None
            if static_percent is None or racr_percent is None
            else racr_percent - static_percent
        )
        return {
            "users": int(self.users),
            "target_count": int(self.target_count),
            "intervention_user_count": int(self.intervention_user_count),
            "selected_target_count": int(self.selected_target_count),
            "Static_Hit@20_percent": static_percent,
            "RACR_Hit@20_percent": racr_percent,
            "RACR_minus_Static_Hit@20_pp": delta,
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["sports", "clothing", "baby"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--a0_path", required=True)
    parser.add_argument("--a3_path", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--result_json", required=True)
    parser.add_argument("--output_dir", default="formal_racr_v12_closed_loop_results")
    parser.add_argument("--candidate_k", type=int, default=CANDIDATE_K)
    parser.add_argument("--protected_topk", type=int, default=PROTECTED_TOPK)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    if args.candidate_k != CANDIDATE_K:
        raise ValueError(f"RACR-V1.2 fixes candidate_k={CANDIDATE_K}")
    if args.protected_topk != PROTECTED_TOPK:
        raise ValueError(f"RACR-V1.2 fixes protected_topk={PROTECTED_TOPK}")

    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    payload = json.loads(Path(args.result_json).read_text(encoding="utf-8"))
    no_op_bias = float(payload["selected_no_op_bias"])
    model, feature_mean, feature_std, _ = load_v12_model(args.model_path, device)
    user_a0, item_a0 = load_embeddings(args.a0_path)
    user_a3, item_a3 = load_embeddings(args.a3_path)

    from MITRec.load_data import load_data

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
    item_group = np.asarray(group_info["item_group"], dtype=np.int64)

    boxes = {
        "tail": ClosedLoopBox(),
        "mid": ClosedLoopBox(),
        "head": ClosedLoopBox(),
        "a0_only_hit": ClosedLoopBox(),
        "a3_only_hit": ClosedLoopBox(),
    }
    user_ids = sorted(
        int(user_id)
        for user_id, targets in test_user_items.items()
        if as_int_set(targets)
    )
    for count, user_id in enumerate(user_ids, 1):
        targets = as_int_set(test_user_items.get(user_id))
        state = prepare_user_state(
            user_id=user_id,
            mask_dict=test_mask,
            user_a0=user_a0,
            item_a0=item_a0,
            user_a3=user_a3,
            item_a3=item_a3,
            group_info=group_info,
            candidate_k=args.candidate_k,
            protected_topk=args.protected_topk,
        )
        action = _predict_live_action(
            model,
            state["features"],
            feature_mean,
            feature_std,
            no_op_bias,
            device,
        )
        selected_item = (
            None
            if action == NO_OP_ACTION
            else int(state["candidates"][action - 1])
        )
        racr = apply_action_to_ranking(
            state["base_top20"], state["candidates"], action, PROMOTE_K
        )
        a0_set = set(state["base_top20"].tolist())
        a3_set = set(state["a3_top20"].tolist())
        grouped = {
            "tail": {item for item in targets if item_group[item] == 0},
            "mid": {item for item in targets if item_group[item] == 1},
            "head": {item for item in targets if item_group[item] == 2},
            "a0_only_hit": {item for item in targets if item in a0_set and item not in a3_set},
            "a3_only_hit": {item for item in targets if item in a3_set and item not in a0_set},
        }
        for name, group_targets in grouped.items():
            boxes[name].add(
                targets=group_targets,
                static_ranking=state["static_top20"],
                racr_ranking=racr,
                intervened=action != NO_OP_ACTION,
                selected_item=selected_item,
            )
        if count % 500 == 0:
            print(f"Closed-loop users: {count}/{len(user_ids)}", flush=True)

    result = {name: box.result() for name, box in boxes.items()}
    out_dir = Path(args.output_dir) / args.dataset / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "racr_v12_closed_loop.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("group_tail =", result["tail"])
    print("group_mid =", result["mid"])
    print("group_head =", result["head"])
    print("hittype_a0_only_hit =", result["a0_only_hit"])
    print("hittype_a3_only_hit =", result["a3_only_hit"])
    print("RESULT_SAVED =", out_path)


if __name__ == "__main__":
    main()
