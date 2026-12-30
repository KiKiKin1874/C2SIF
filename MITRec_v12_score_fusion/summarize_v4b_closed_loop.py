#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import csv
from pathlib import Path

datasets = ["sports", "clothing", "baby"]
seeds = [42, 2024, 999]

rows = []

def safe_get(d, key, field):
    if key not in d:
        return None
    return d[key].get(field)

for dataset in datasets:
    for seed in seeds:
        path = Path(f"formal_gate_closed_loop_v4b_results/{dataset}/seed{seed}/closed_loop_analysis.json")
        if not path.exists():
            print("MISSING:", path)
            continue

        data = json.loads(path.read_text(encoding="utf-8"))

        alpha = data["alpha_by_target_group_and_hit_type"]
        hit = data["target_level_hit_by_group_and_hit_type"]

        row = {
            "dataset": dataset,
            "seed": seed,

            "alpha_tail": safe_get(alpha, "group_tail", "mean"),
            "alpha_mid": safe_get(alpha, "group_mid", "mean"),
            "alpha_head": safe_get(alpha, "group_head", "mean"),

            "alpha_a0_only": safe_get(alpha, "hittype_a0_only_hit", "mean"),
            "alpha_a3_only": safe_get(alpha, "hittype_a3_only_hit", "mean"),

            "tail_hit20_delta_pp": safe_get(hit, "group_tail", "CAGate_minus_Static_Hit@20_pp"),
            "mid_hit20_delta_pp": safe_get(hit, "group_mid", "CAGate_minus_Static_Hit@20_pp"),
            "head_hit20_delta_pp": safe_get(hit, "group_head", "CAGate_minus_Static_Hit@20_pp"),

            "a0_only_hit20_delta_pp": safe_get(hit, "hittype_a0_only_hit", "CAGate_minus_Static_Hit@20_pp"),
            "a3_only_hit20_delta_pp": safe_get(hit, "hittype_a3_only_hit", "CAGate_minus_Static_Hit@20_pp"),
        }

        row["a0_only_direction_correct"] = row["alpha_a0_only"] is not None and row["alpha_a0_only"] < 0.5
        row["a3_only_direction_correct"] = row["alpha_a3_only"] is not None and row["alpha_a3_only"] > 0.5

        rows.append(row)

csv_path = Path("v4b_closed_loop_summary.csv")
with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

def mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None

def count_pos(vals):
    return sum(1 for v in vals if v is not None and v > 0)

def count_neg(vals):
    return sum(1 for v in vals if v is not None and v < 0)

def count_zero(vals):
    return sum(1 for v in vals if v is not None and abs(v) < 1e-12)

summary = []

summary.append("# V4B Closed-loop Summary\n")
summary.append("## Direction correctness\n")
summary.append(f"- A0-only alpha < 0.5: {sum(r['a0_only_direction_correct'] for r in rows)}/9")
summary.append(f"- A3-only alpha > 0.5: {sum(r['a3_only_direction_correct'] for r in rows)}/9")

summary.append("\n## Mean alpha\n")
summary.append(f"- Mean alpha on A0-only samples: {mean([r['alpha_a0_only'] for r in rows]):.6f}")
summary.append(f"- Mean alpha on A3-only samples: {mean([r['alpha_a3_only'] for r in rows]):.6f}")
summary.append(f"- Mean alpha on Tail targets: {mean([r['alpha_tail'] for r in rows]):.6f}")
summary.append(f"- Mean alpha on Mid targets: {mean([r['alpha_mid'] for r in rows]):.6f}")
summary.append(f"- Mean alpha on Head targets: {mean([r['alpha_head'] for r in rows]):.6f}")

summary.append("\n## Hit@20 delta vs Static Fusion, percentage points\n")
for key, name in [
    ("tail_hit20_delta_pp", "Tail"),
    ("mid_hit20_delta_pp", "Mid"),
    ("head_hit20_delta_pp", "Head"),
    ("a0_only_hit20_delta_pp", "A0-only"),
    ("a3_only_hit20_delta_pp", "A3-only"),
]:
    vals = [r[key] for r in rows]
    summary.append(
        f"- {name}: mean={mean(vals):.6f} pp, "
        f"positive={count_pos(vals)}/9, zero={count_zero(vals)}/9, negative={count_neg(vals)}/9"
    )

summary.append("\n## Paper-safe conclusion\n")
summary.append(
    "CAGate-V4B consistently assigns larger A3 weights on A3-only samples, "
    "showing that the complementary supervision helps the gate capture part of the A3-side complementary signal. "
    "However, the gate does not consistently assign smaller A3 weights on A0-only samples, "
    "and A0-only Hit@20 often decreases. Therefore, V4B should be described as a dynamic correction mechanism "
    "that is more effective for A3-side complementary candidates and Tail/Mid groups, rather than a fully symmetric expert selector."
)

md_path = Path("v4b_closed_loop_summary.md")
md_path.write_text("\n".join(summary), encoding="utf-8")

print("Saved:", csv_path)
print("Saved:", md_path)
print()
print(md_path.read_text(encoding="utf-8"))
