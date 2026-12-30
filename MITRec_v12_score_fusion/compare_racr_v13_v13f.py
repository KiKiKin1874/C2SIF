#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Print a compact Sports/seed comparison between RACR-V1.3 and V1.3F."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: str):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def delta(new, old):
    if new is None or old is None:
        return None
    return float(new) - float(old)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--v13_result",
        default="formal_racr_v13_results/sports/seed42/racr_v13_results.json",
    )
    parser.add_argument(
        "--v13_diagnosis",
        default="formal_racr_v13_results/sports/seed42/racr_v13_diagnosis.json",
    )
    parser.add_argument(
        "--v13f_result",
        default="formal_racr_v13f_results/sports/seed42/racr_v13f_results.json",
    )
    parser.add_argument(
        "--v13f_diagnosis",
        default="formal_racr_v13f_results/sports/seed42/racr_v13f_diagnosis.json",
    )
    args = parser.parse_args()

    v13 = load(args.v13_result)
    v13d = load(args.v13_diagnosis)
    v13f = load(args.v13f_result)
    v13fd = load(args.v13f_diagnosis)

    old_rank = v13d["candidate_ranking_diagnostics"]
    new_rank = v13fd["candidate_ranking_diagnostics"]
    old_gate = v13d["gate_diagnostics"]
    new_gate = v13fd["gate_diagnostics"]
    old_test = v13["test_results"]["RACR_V13"]
    new_test = v13f["test_results"]["RACR_V13F"]

    summary = {
        "rank": {
            key: {"v13": old_rank.get(key), "v13f": new_rank.get(key), "delta": delta(new_rank.get(key), old_rank.get(key))}
            for key in ["top1_accuracy", "top5_accuracy", "top10_accuracy", "mrr", "mean_rank"]
        },
        "gate": {
            key: {"v13": old_gate.get(key), "v13f": new_gate.get(key), "delta": delta(new_gate.get(key), old_gate.get(key))}
            for key in ["roc_auc", "average_precision"]
        },
        "test": {
            key: {"v13": old_test.get(key), "v13f": new_test.get(key), "delta": delta(new_test.get(key), old_test.get(key))}
            for key in ["recall@10", "recall@20", "ndcg@10", "ndcg@20"]
        },
        "routing": {
            "v13_intervention_rate": v13["routing_behavior"]["intervention_user_rate"],
            "v13f_intervention_rate": v13f["routing_behavior"]["intervention_user_rate"],
            "v13_target_rate": v13["selected_threshold_row"]["target_intervention_rate"],
            "v13f_target_rate": v13f["selected_threshold_row"]["target_intervention_rate"],
        },
        "freeze": v13fd.get("rank_freeze_verification", {}),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
