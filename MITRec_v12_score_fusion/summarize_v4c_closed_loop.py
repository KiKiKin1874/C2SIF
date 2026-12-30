#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Aggregate the 3 datasets x 3 seeds CAGate-V4C closed-loop results."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


DATASETS = ("sports", "clothing", "baby")
SEEDS = (42, 2024, 999)
GROUP_KEYS = ("tail", "mid", "head")
HIT_KEYS = ("a0_only_hit", "a3_only_hit")


def safe_get(mapping, *keys):
    cur = mapping
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def load_rows(root):
    root = Path(root)
    rows = []
    missing = []
    for dataset in DATASETS:
        for seed in SEEDS:
            path = root / dataset / "seed{}".format(seed) / "closed_loop_analysis.json"
            if not path.exists():
                missing.append(str(path))
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            alpha = data.get("alpha_by_target_group_and_hit_type", {})
            hits = data.get("target_level_hit_by_group_and_hit_type", {})
            row = {
                "dataset": dataset,
                "seed": seed,
                "selected_gamma": data.get("selected_gamma"),
            }
            for name in GROUP_KEYS:
                row["alpha_{}".format(name)] = safe_get(alpha, "group_{}".format(name), "mean")
                row["delta_{}_pp".format(name)] = safe_get(
                    hits, "group_{}".format(name), "CAGate_minus_Static_Hit@20_pp"
                )
            for name in HIT_KEYS:
                row["alpha_{}".format(name)] = safe_get(alpha, "hittype_{}".format(name), "mean")
                row["delta_{}_pp".format(name)] = safe_get(
                    hits, "hittype_{}".format(name), "CAGate_minus_Static_Hit@20_pp"
                )
            rows.append(row)
    return rows, missing


def mean_present(rows, key):
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return float(np.mean(values)) if values else None


def sign_counts(rows, key):
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return {
        "positive": sum(v > 1e-12 for v in values),
        "zero": sum(abs(v) <= 1e-12 for v in values),
        "negative": sum(v < -1e-12 for v in values),
        "total": len(values),
    }


def write_csv(rows, path):
    fieldnames = [
        "dataset",
        "seed",
        "selected_gamma",
        "alpha_a0_only_hit",
        "alpha_a3_only_hit",
        "alpha_tail",
        "alpha_mid",
        "alpha_head",
        "delta_a0_only_hit_pp",
        "delta_a3_only_hit_pp",
        "delta_tail_pp",
        "delta_mid_pp",
        "delta_head_pp",
    ]
    with Path(path).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def format_float(value):
    return "N/A" if value is None else "{:.6f}".format(value)


def build_markdown(rows, compare_rows=None):
    n = len(rows)
    a0_correct = sum(
        row.get("alpha_a0_only_hit") is not None and float(row["alpha_a0_only_hit"]) < 0.5
        for row in rows
    )
    a3_correct = sum(
        row.get("alpha_a3_only_hit") is not None and float(row["alpha_a3_only_hit"]) > 0.5
        for row in rows
    )

    lines = [
        "# V4C Closed-loop Summary",
        "",
        "## Direction correctness",
        "",
        "- A0-only alpha < 0.5: {}/{}".format(a0_correct, n),
        "- A3-only alpha > 0.5: {}/{}".format(a3_correct, n),
        "",
        "## Mean alpha",
        "",
        "- Mean alpha on A0-only samples: {}".format(format_float(mean_present(rows, "alpha_a0_only_hit"))),
        "- Mean alpha on A3-only samples: {}".format(format_float(mean_present(rows, "alpha_a3_only_hit"))),
        "- Mean alpha on Tail targets: {}".format(format_float(mean_present(rows, "alpha_tail"))),
        "- Mean alpha on Mid targets: {}".format(format_float(mean_present(rows, "alpha_mid"))),
        "- Mean alpha on Head targets: {}".format(format_float(mean_present(rows, "alpha_head"))),
        "",
        "## Hit@20 delta vs Static Fusion, percentage points",
        "",
    ]

    for label, key in (
        ("Tail", "delta_tail_pp"),
        ("Mid", "delta_mid_pp"),
        ("Head", "delta_head_pp"),
        ("A0-only", "delta_a0_only_hit_pp"),
        ("A3-only", "delta_a3_only_hit_pp"),
    ):
        counts = sign_counts(rows, key)
        lines.append(
            "- {}: mean={} pp, positive={}/{}, zero={}/{}, negative={}/{}".format(
                label,
                format_float(mean_present(rows, key)),
                counts["positive"],
                counts["total"],
                counts["zero"],
                counts["total"],
                counts["negative"],
                counts["total"],
            )
        )

    if compare_rows:
        lines.extend(["", "## Mean change from V4B to V4C", ""])
        old = {(row["dataset"], int(row["seed"])): row for row in compare_rows}
        paired = [(row, old[(row["dataset"], int(row["seed"]))]) for row in rows if (row["dataset"], int(row["seed"])) in old]
        for label, key in (
            ("A0-only alpha", "alpha_a0_only_hit"),
            ("A3-only alpha", "alpha_a3_only_hit"),
            ("A0-only Hit@20 delta", "delta_a0_only_hit_pp"),
            ("A3-only Hit@20 delta", "delta_a3_only_hit_pp"),
            ("Head Hit@20 delta", "delta_head_pp"),
        ):
            diffs = [
                float(new[key]) - float(previous[key])
                for new, previous in paired
                if new.get(key) is not None and previous.get(key) is not None
            ]
            mean_diff = float(np.mean(diffs)) if diffs else None
            lines.append("- {}: {}".format(label, format_float(mean_diff)))

    a0_delta = mean_present(rows, "delta_a0_only_hit_pp")
    a3_delta = mean_present(rows, "delta_a3_only_hit_pp")
    lines.extend(["", "## Decision", ""])
    if n == 9 and a0_correct >= 6 and a3_correct >= 8 and a0_delta is not None and a0_delta >= -1.0:
        lines.append(
            "V4C meets the first-stage symmetric-routing target: A0-side direction is substantially repaired, "
            "A3-side direction is retained, and A0-only degradation is controlled. Continue with a small "
            "sensitivity analysis of direction_beta before selecting the paper model."
        )
    elif a0_correct > 3 and a3_correct >= 8:
        lines.append(
            "V4C improves A0-side routing while retaining A3-side routing, but it has not yet met all acceptance "
            "criteria. Keep the architecture fixed and tune only direction_beta (0.05, 0.10, 0.20) or the A0/A3 "
            "side weights."
        )
    else:
        lines.append(
            "V4C does not yet repair the asymmetric routing reliably. Do not change multiple components at once; "
            "first inspect per-epoch A0dir/A3dir diagnostics, then increase direction_beta or A0-side weight."
        )

    if a0_delta is not None and a3_delta is not None:
        lines.append(
            "Current mean A0-only delta is {} pp and A3-only delta is {} pp.".format(
                format_float(a0_delta), format_float(a3_delta)
            )
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="formal_gate_closed_loop_v4c_results")
    parser.add_argument("--compare_root", default="formal_gate_closed_loop_v4b_results")
    parser.add_argument("--csv", default="v4c_closed_loop_summary.csv")
    parser.add_argument("--md", default="v4c_closed_loop_summary.md")
    parser.add_argument("--allow_partial", action="store_true")
    args = parser.parse_args()

    rows, missing = load_rows(args.root)
    if missing and not args.allow_partial:
        raise FileNotFoundError(
            "Missing {} closed-loop result files. Run formal experiments first, or use --allow_partial.\n{}".format(
                len(missing), "\n".join(missing)
            )
        )
    if not rows:
        raise RuntimeError("No V4C closed-loop results found under {}".format(args.root))

    compare_rows = None
    if args.compare_root and Path(args.compare_root).exists():
        compare_rows, _ = load_rows(args.compare_root)

    write_csv(rows, args.csv)
    markdown = build_markdown(rows, compare_rows)
    Path(args.md).write_text(markdown, encoding="utf-8")
    print("Saved: {}".format(args.csv))
    print("Saved: {}".format(args.md))
    print("\n" + markdown)


if __name__ == "__main__":
    main()
