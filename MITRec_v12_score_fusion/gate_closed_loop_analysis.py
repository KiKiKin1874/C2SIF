#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Gate closed-loop analysis for CAGate V3.

Purpose:
1) Check whether CAGate alpha responds to A0/A3 complementarity.
2) Report alpha by Tail/Mid/Head target groups.
3) Report alpha on A0-only / A3-only / both-hit / neither-hit target items.
4) Report target-level Hit@10/Hit@20 for A0, A3, Static Fusion, and CAGate.

This script does NOT train or tune anything. It only reloads the saved CAGate model
and analyzes the already-fixed test set once.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from MITRec.load_data import load_data
from formal_dynamic_gate_fusion_v3_calibrated import (
    ResidualDynamicGate,
    apply_mask,
    as_int_set,
    build_group_info,
    compute_batch_features,
    get_mask_array,
    load_embeddings,
    rank_percent_batch,
    topk_indices,
    fused_score_from_features,
)


GROUP_NAMES = {0: "tail", 1: "mid", 2: "head"}
HIT_TYPES = ["both_hit", "a0_only_hit", "a3_only_hit", "neither_hit"]


class StatBox:
    def __init__(self):
        self.n = 0
        self.s = 0.0
        self.ss = 0.0

    def add(self, x):
        x = float(x)
        if not math.isfinite(x):
            return
        self.n += 1
        self.s += x
        self.ss += x * x

    def mean(self):
        return self.s / self.n if self.n else None

    def std(self):
        if self.n <= 1:
            return 0.0 if self.n == 1 else None
        m = self.mean()
        v = max(self.ss / self.n - m * m, 0.0)
        return math.sqrt(v)

    def to_dict(self):
        return {
            "count": int(self.n),
            "mean": self.mean(),
            "std": self.std(),
        }


class HitBox:
    def __init__(self):
        self.n = 0
        self.a0_10 = 0
        self.a3_10 = 0
        self.static_10 = 0
        self.gate_10 = 0
        self.a0_20 = 0
        self.a3_20 = 0
        self.static_20 = 0
        self.gate_20 = 0

    def add(self, a0_hit10, a3_hit10, static_hit10, gate_hit10,
            a0_hit20, a3_hit20, static_hit20, gate_hit20):
        self.n += 1
        self.a0_10 += int(a0_hit10)
        self.a3_10 += int(a3_hit10)
        self.static_10 += int(static_hit10)
        self.gate_10 += int(gate_hit10)
        self.a0_20 += int(a0_hit20)
        self.a3_20 += int(a3_hit20)
        self.static_20 += int(static_hit20)
        self.gate_20 += int(gate_hit20)

    def pct(self, x):
        return 100.0 * x / self.n if self.n else None

    def to_dict(self):
        out = {
            "target_count": int(self.n),
            "A0_Hit@10_percent": self.pct(self.a0_10),
            "A3_Hit@10_percent": self.pct(self.a3_10),
            "Static_Hit@10_percent": self.pct(self.static_10),
            "CAGate_Hit@10_percent": self.pct(self.gate_10),
            "A0_Hit@20_percent": self.pct(self.a0_20),
            "A3_Hit@20_percent": self.pct(self.a3_20),
            "Static_Hit@20_percent": self.pct(self.static_20),
            "CAGate_Hit@20_percent": self.pct(self.gate_20),
        }
        if self.n:
            out["CAGate_minus_Static_Hit@10_pp"] = out["CAGate_Hit@10_percent"] - out["Static_Hit@10_percent"]
            out["CAGate_minus_Static_Hit@20_pp"] = out["CAGate_Hit@20_percent"] - out["Static_Hit@20_percent"]
        else:
            out["CAGate_minus_Static_Hit@10_pp"] = None
            out["CAGate_minus_Static_Hit@20_pp"] = None
        return out


def load_gate_model(model_path, result_path, device):
    model_path = Path(model_path)
    result_path = Path(result_path)

    if not model_path.exists():
        raise FileNotFoundError(f"Missing model: {model_path}")
    if not result_path.exists():
        raise FileNotFoundError(f"Missing result json: {result_path}")

    result = json.loads(result_path.read_text(encoding="utf-8"))
    ckpt = torch.load(model_path, map_location=device)

    gate_meta = ckpt["gate_meta"]
    input_dim = int(gate_meta.get("input_dim", 17))
    hidden_dim = int(gate_meta["hidden_dim"])
    dropout = float(gate_meta["dropout"])
    alpha_scale = float(gate_meta["alpha_scale"])

    model = ResidualDynamicGate(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
        alpha_scale=alpha_scale,
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    selected_gamma = float(result.get("selected_gamma", 1.0))
    return model, selected_gamma, result


def hit_type(a0_hit, a3_hit):
    if a0_hit and a3_hit:
        return "both_hit"
    if a0_hit and not a3_hit:
        return "a0_only_hit"
    if a3_hit and not a0_hit:
        return "a3_only_hit"
    return "neither_hit"


def add_alpha_to_boxes(alpha_boxes, keys, alpha_value):
    for key in keys:
        alpha_boxes[key].add(alpha_value)


def add_hits_to_boxes(hit_boxes, keys,
                      a0_hit10, a3_hit10, static_hit10, gate_hit10,
                      a0_hit20, a3_hit20, static_hit20, gate_hit20):
    for key in keys:
        hit_boxes[key].add(
            a0_hit10, a3_hit10, static_hit10, gate_hit10,
            a0_hit20, a3_hit20, static_hit20, gate_hit20,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["sports", "clothing", "baby"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--a0_path", required=True)
    parser.add_argument("--a3_path", required=True)
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--result_json", default=None)
    parser.add_argument("--output_dir", default="formal_gate_closed_loop_results")
    parser.add_argument("--candidate_k", type=int, default=100)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--gate_chunk_size", type=int, default=200000)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if args.model_path is None:
        args.model_path = (
            f"formal_dynamic_gate_v3_results/"
            f"{args.dataset}/seed{args.seed}/calibrated_gate_v3_model.pt"
        )

    if args.result_json is None:
        args.result_json = (
            f"formal_dynamic_gate_v3_results/"
            f"{args.dataset}/seed{args.seed}/calibrated_gate_v3_results.json"
        )

    print("=" * 120)
    print("CAGate Closed-Loop Analysis")
    print("=" * 120)
    print("dataset =", args.dataset)
    print("seed =", args.seed)
    print("device =", device)
    print("a0_path =", args.a0_path)
    print("a3_path =", args.a3_path)
    print("model_path =", args.model_path)
    print("result_json =", args.result_json)
    print("candidate_k =", args.candidate_k)

    user_a0, item_a0 = load_embeddings(args.a0_path)
    user_a3, item_a3 = load_embeddings(args.a3_path)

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
    gate_model, selected_gamma, previous_result = load_gate_model(
        args.model_path,
        args.result_json,
        device,
    )

    test_user_ids = sorted(
        int(u) for u, items in test_user_items_dict.items()
        if len(as_int_set(items)) > 0
    )

    alpha_boxes = defaultdict(StatBox)
    hit_boxes = defaultdict(HitBox)

    # Extra alpha distributions for CAGate top-20 recommended items.
    rec_alpha_boxes = defaultdict(StatBox)

    gate_model.eval()
    num_items = item_a0.shape[0]

    for start in range(0, len(test_user_ids), args.eval_batch_size):
        batch_user_ids = [int(x) for x in test_user_ids[start:start + args.eval_batch_size]]
        ua0 = user_a0[np.asarray(batch_user_ids, dtype=np.int64)]
        ua3 = user_a3[np.asarray(batch_user_ids, dtype=np.int64)]

        scores0 = ua0 @ item_a0.T
        scores3 = ua3 @ item_a3.T

        for row, user_id in enumerate(batch_user_ids):
            mask_items = get_mask_array(test_mask_user_items_dict, user_id)
            apply_mask(scores0[row], mask_items)
            apply_mask(scores3[row], mask_items)

        rank0_pct = rank_percent_batch(scores0)
        rank3_pct = rank_percent_batch(scores3)

        features = compute_batch_features(
            batch_user_ids,
            scores0,
            scores3,
            rank0_pct,
            rank3_pct,
            group_info,
            args.candidate_k,
        )

        fixed_scores = 0.5 * features[:, :, 0] + 0.5 * features[:, :, 1]

        flat = features.reshape(-1, features.shape[-1])
        gate_scores_flat = np.empty(flat.shape[0], dtype=np.float32)
        alpha_flat = np.empty(flat.shape[0], dtype=np.float32)

        with torch.no_grad():
            for cstart in range(0, flat.shape[0], args.gate_chunk_size):
                chunk = flat[cstart:cstart + args.gate_chunk_size]
                x = torch.from_numpy(chunk).to(device)
                alpha = gate_model(x)
                alpha = 0.5 + selected_gamma * (alpha - 0.5)
                score = fused_score_from_features(x, alpha)

                alpha_np = alpha.detach().cpu().numpy().astype(np.float32)
                score_np = score.detach().cpu().numpy().astype(np.float32)
                alpha_flat[cstart:cstart + len(chunk)] = alpha_np
                gate_scores_flat[cstart:cstart + len(chunk)] = score_np

        alpha_matrix = alpha_flat.reshape(len(batch_user_ids), num_items)
        gate_scores = gate_scores_flat.reshape(len(batch_user_ids), num_items)

        for row, user_id in enumerate(batch_user_ids):
            mask_items = get_mask_array(test_mask_user_items_dict, user_id)
            apply_mask(fixed_scores[row], mask_items)
            apply_mask(gate_scores[row], mask_items)

        rec0 = topk_indices(scores0, 20)
        rec3 = topk_indices(scores3, 20)
        rec_static = topk_indices(fixed_scores, 20)
        rec_gate = topk_indices(gate_scores, 20)

        for row, user_id in enumerate(batch_user_ids):
            targets = sorted(as_int_set(test_user_items_dict.get(user_id)))
            if not targets:
                continue

            r0_20 = set(int(x) for x in rec0[row, :20].tolist())
            r3_20 = set(int(x) for x in rec3[row, :20].tolist())
            rs_20 = set(int(x) for x in rec_static[row, :20].tolist())
            rg_20 = set(int(x) for x in rec_gate[row, :20].tolist())

            r0_10 = set(int(x) for x in rec0[row, :10].tolist())
            r3_10 = set(int(x) for x in rec3[row, :10].tolist())
            rs_10 = set(int(x) for x in rec_static[row, :10].tolist())
            rg_10 = set(int(x) for x in rec_gate[row, :10].tolist())

            # Alpha of items recommended by CAGate.
            for item in rec_gate[row, :20].tolist():
                item = int(item)
                gname = GROUP_NAMES[int(group_info["item_group"][item])]
                aval = float(alpha_matrix[row, item])
                rec_alpha_boxes["gate_rec_top20_all"].add(aval)
                rec_alpha_boxes[f"gate_rec_top20_{gname}"].add(aval)

            for item in targets:
                if item < 0 or item >= num_items:
                    continue

                item = int(item)
                g = int(group_info["item_group"][item])
                gname = GROUP_NAMES[g]

                a0_hit20 = item in r0_20
                a3_hit20 = item in r3_20
                static_hit20 = item in rs_20
                gate_hit20 = item in rg_20

                a0_hit10 = item in r0_10
                a3_hit10 = item in r3_10
                static_hit10 = item in rs_10
                gate_hit10 = item in rg_10

                htype = hit_type(a0_hit20, a3_hit20)
                alpha_value = float(alpha_matrix[row, item])

                alpha_keys = [
                    "all_targets",
                    f"group_{gname}",
                    f"hittype_{htype}",
                    f"group_{gname}__hittype_{htype}",
                ]
                add_alpha_to_boxes(alpha_boxes, alpha_keys, alpha_value)

                hit_keys = [
                    "all_targets",
                    f"group_{gname}",
                    f"hittype_{htype}",
                    f"group_{gname}__hittype_{htype}",
                ]
                add_hits_to_boxes(
                    hit_boxes,
                    hit_keys,
                    a0_hit10, a3_hit10, static_hit10, gate_hit10,
                    a0_hit20, a3_hit20, static_hit20, gate_hit20,
                )

        print("Analyzed users {}/{}".format(min(start + args.eval_batch_size, len(test_user_ids)), len(test_user_ids)), flush=True)

    alpha_summary = {k: v.to_dict() for k, v in sorted(alpha_boxes.items())}
    hit_summary = {k: v.to_dict() for k, v in sorted(hit_boxes.items())}
    rec_alpha_summary = {k: v.to_dict() for k, v in sorted(rec_alpha_boxes.items())}

    result = {
        "dataset": args.dataset,
        "seed": int(args.seed),
        "selected_gamma": selected_gamma,
        "degree_thresholds_from_train": {
            "median": float(group_info["median_degree"]),
            "p90": float(group_info["p90_degree"]),
        },
        "note": (
            "Target-level closed-loop analysis. Hit types are defined by whether the "
            "test target appears in A0/A3 top-20 recommendations. Alpha values are "
            "CAGate weights for the corresponding test target items. All popularity "
            "groups are computed only from training interactions."
        ),
        "alpha_by_target_group_and_hit_type": alpha_summary,
        "target_level_hit_by_group_and_hit_type": hit_summary,
        "alpha_by_cagate_recommended_item_group": rec_alpha_summary,
        "previous_overall_comparisons": previous_result.get("comparisons", {}),
    }

    out_dir = Path(args.output_dir) / args.dataset / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "closed_loop_analysis.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 120)
    print("CLOSED LOOP SUMMARY")
    print("=" * 120)

    print("\n[Alpha by target group]")
    for key in ["group_tail", "group_mid", "group_head"]:
        print(key, "=", alpha_summary.get(key))

    print("\n[Alpha by A0/A3 hit type]")
    for key in [f"hittype_{x}" for x in HIT_TYPES]:
        print(key, "=", alpha_summary.get(key))

    print("\n[Target-level Hit@20 by target group]")
    for key in ["group_tail", "group_mid", "group_head"]:
        row = hit_summary.get(key)
        if row:
            print(key, "=", {
                "target_count": row["target_count"],
                "Static_Hit@20_percent": row["Static_Hit@20_percent"],
                "CAGate_Hit@20_percent": row["CAGate_Hit@20_percent"],
                "CAGate_minus_Static_Hit@20_pp": row["CAGate_minus_Static_Hit@20_pp"],
            })

    print("\n[Target-level Hit@20 by A0/A3 hit type]")
    for key in [f"hittype_{x}" for x in HIT_TYPES]:
        row = hit_summary.get(key)
        if row:
            print(key, "=", {
                "target_count": row["target_count"],
                "Static_Hit@20_percent": row["Static_Hit@20_percent"],
                "CAGate_Hit@20_percent": row["CAGate_Hit@20_percent"],
                "CAGate_minus_Static_Hit@20_pp": row["CAGate_minus_Static_Hit@20_pp"],
            })

    print("\n[Alpha of CAGate top-20 recommended items]")
    for key in ["gate_rec_top20_all", "gate_rec_top20_tail", "gate_rec_top20_mid", "gate_rec_top20_head"]:
        print(key, "=", rec_alpha_summary.get(key))

    print("\nRESULT_SAVED =", out_path)


if __name__ == "__main__":
    main()
