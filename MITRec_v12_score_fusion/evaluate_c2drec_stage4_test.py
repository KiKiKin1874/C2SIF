#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluate a validation-selected C²DRec Stage-4 checkpoint once on the untouched test split.

This script:
1. loads the Stage-4 result JSON and saved checkpoint;
2. reconstructs the fusion-equivalent student;
3. evaluates A0, A3, Fixed-0.5 and Stage-4 on the test split;
4. saves a standalone JSON report.

It does not train, tune, or select any checkpoint on test data.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))


METRICS = ("recall@10", "recall@20", "ndcg@10", "ndcg@20")


def metric_delta(method: Mapping[str, float], baseline: Mapping[str, float]) -> dict[str, float]:
    return {
        key: float(method[key] - baseline[key])
        for key in (*METRICS, "balanced_score")
    }


def relative_percent(delta: Mapping[str, float], baseline: Mapping[str, float]) -> dict[str, float]:
    result: dict[str, float] = {}
    for key in (*METRICS, "balanced_score"):
        base = float(baseline[key])
        result[key] = float(delta[key] / base * 100.0) if abs(base) > 1e-15 else float("nan")
    return result


def trusted_torch_load(path: Path, map_location: str | torch.device) -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def resolve_existing_path(raw: str, project_root: Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = project_root / path
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def run_selftest() -> None:
    baseline = {
        "recall@10": 0.10,
        "recall@20": 0.20,
        "ndcg@10": 0.05,
        "ndcg@20": 0.08,
        "balanced_score": 0.10,
    }
    method = {
        "recall@10": 0.11,
        "recall@20": 0.19,
        "ndcg@10": 0.055,
        "ndcg@20": 0.084,
        "balanced_score": 0.102,
    }
    delta = metric_delta(method, baseline)
    assert math.isclose(delta["recall@10"], 0.01, abs_tol=1e-12)
    assert math.isclose(delta["recall@20"], -0.01, abs_tol=1e-12)
    percent = relative_percent(delta, baseline)
    assert math.isclose(percent["recall@10"], 10.0, abs_tol=1e-9)
    assert math.isclose(percent["balanced_score"], 2.0, abs_tol=1e-9)
    print("C2DREC_STAGE4_TEST_SELFTEST = PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("selftest", "test"), default="test")
    parser.add_argument("--project_root", default=".")
    parser.add_argument(
        "--stage4_result",
        default=(
            "formal_c2drec_stage4_results/rank16/"
            "sports/seed42/c2drec_stage4_smoke.json"
        ),
    )
    parser.add_argument(
        "--stage4_model",
        default=(
            "formal_c2drec_stage4_results/rank16/"
            "sports/seed42/c2drec_stage4_smoke_student.pt"
        ),
    )
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument(
        "--output",
        default=(
            "formal_c2drec_stage4_results/rank16/"
            "sports/seed42/c2drec_stage4_test_evaluation.json"
        ),
    )
    args = parser.parse_args()

    if args.mode == "selftest":
        run_selftest()
        return

    project_root = Path(args.project_root).resolve()
    result_path = resolve_existing_path(args.stage4_result, project_root)
    model_path = resolve_existing_path(args.stage4_model, project_root)

    with result_path.open("r", encoding="utf-8") as handle:
        stage4_result = json.load(handle)

    dataset_name = str(stage4_result["dataset"])
    seed = int(stage4_result["seed"])
    rank = int(stage4_result["config"]["rank"])
    a0_path = resolve_existing_path(str(stage4_result["a0_path"]), project_root)
    a3_path = resolve_existing_path(str(stage4_result["a3_path"]), project_root)

    # Deferred project imports keep --mode selftest independent of DGL/data files.
    import train_c2drec_stage2 as s2
    import train_c2drec_stage4 as s4
    from MITRec.load_data import load_data
    from formal_dynamic_gate_fusion_v4_complementary import load_embeddings

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 100)
    print("C²DRec Stage-4 Untouched Test Evaluation")
    print("=" * 100)
    print("dataset =", dataset_name)
    print("seed =", seed)
    print("validation_selected_best_epoch =", stage4_result["stage4"]["best_epoch"])
    print("stage4_result =", result_path)
    print("stage4_model =", model_path)
    print("a0_path =", a0_path)
    print("a3_path =", a3_path)
    print("device =", device)
    print("TEST TARGETS ARE USED ONLY FOR THIS FINAL EVALUATION.", flush=True)

    user_a0, item_a0 = load_embeddings(str(a0_path))
    user_a3, item_a3 = load_embeddings(str(a3_path))
    user_a0 = np.asarray(user_a0, dtype=np.float32)
    item_a0 = np.asarray(item_a0, dtype=np.float32)
    user_a3 = np.asarray(user_a3, dtype=np.float32)
    item_a3 = np.asarray(item_a3, dtype=np.float32)

    loaded = load_data(dataset_name)
    test_user_items_dict = loaded[7]
    test_mask_user_items_dict = loaded[8]
    num_users = int(loaded[9])
    num_items = int(loaded[10])

    if user_a0.shape != user_a3.shape:
        raise ValueError("A0/A3 user embedding shapes differ")
    if item_a0.shape != item_a3.shape:
        raise ValueError("A0/A3 item embedding shapes differ")
    if user_a0.shape[0] != num_users:
        raise ValueError("User embedding count does not match dataset")
    if item_a0.shape[0] != num_items:
        raise ValueError("Item embedding count does not match dataset")

    checkpoint = trusted_torch_load(model_path, map_location="cpu")
    model = s4.FusionEquivalentStudent(
        user_a0=user_a0,
        item_a0=item_a0,
        user_a3=user_a3,
        item_a3=item_a3,
        rank=rank,
        seed=seed,
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model = model.to(device)
    model.eval()

    a0_metrics = s2.evaluate_embeddings(
        torch.as_tensor(user_a0, dtype=torch.float32),
        torch.as_tensor(item_a0, dtype=torch.float32),
        test_user_items_dict,
        test_mask_user_items_dict,
        device,
        args.eval_batch_size,
    )
    a3_metrics = s2.evaluate_embeddings(
        torch.as_tensor(user_a3, dtype=torch.float32),
        torch.as_tensor(item_a3, dtype=torch.float32),
        test_user_items_dict,
        test_mask_user_items_dict,
        device,
        args.eval_batch_size,
    )

    fixed_user, fixed_item = s4.fusion_equivalent_embeddings(
        user_a0, item_a0, user_a3, item_a3
    )
    fixed_metrics = s2.evaluate_embeddings(
        torch.as_tensor(fixed_user, dtype=torch.float32),
        torch.as_tensor(fixed_item, dtype=torch.float32),
        test_user_items_dict,
        test_mask_user_items_dict,
        device,
        args.eval_batch_size,
    )

    with torch.no_grad():
        stage4_user, stage4_item = model.full_embeddings()
        stage4_metrics = s2.evaluate_embeddings(
            stage4_user,
            stage4_item,
            test_user_items_dict,
            test_mask_user_items_dict,
            device,
            args.eval_batch_size,
        )

    delta_fixed = metric_delta(stage4_metrics, fixed_metrics)
    percent_fixed = relative_percent(delta_fixed, fixed_metrics)
    metric_wins = sum(delta_fixed[key] >= -1e-12 for key in METRICS)

    checks = {
        "balanced_above_fixed_0.5_on_test":
            delta_fixed["balanced_score"] > 1e-12,
        "at_least_three_metrics_not_below_fixed_on_test":
            metric_wins >= 3,
        "validation_checkpoint_was_after_epoch_zero":
            int(stage4_result["stage4"]["best_epoch"]) > 0,
    }

    decision = {
        "checks": checks,
        "passed_all": bool(all(checks.values())),
        "metric_wins_vs_fixed": int(metric_wins),
        "interpretation": (
            "The validation-selected Stage-4 checkpoint exceeds Fixed-0.5 on the untouched test split."
            if all(checks.values())
            else "Stage-4 did not yet establish a sufficiently broad improvement over Fixed-0.5 on the untouched test split."
        ),
    }

    report = {
        "dataset": dataset_name,
        "seed": seed,
        "protocol": {
            "checkpoint_selection": "validation balanced_score",
            "test_usage": "single final evaluation only",
            "validation_best_epoch": int(stage4_result["stage4"]["best_epoch"]),
        },
        "paths": {
            "stage4_result": str(result_path),
            "stage4_model": str(model_path),
            "a0_path": str(a0_path),
            "a3_path": str(a3_path),
        },
        "test_metrics": {
            "a0": a0_metrics,
            "a3": a3_metrics,
            "fixed_0.5": fixed_metrics,
            "stage4": stage4_metrics,
        },
        "stage4_minus_fixed_0.5": delta_fixed,
        "stage4_relative_percent_vs_fixed_0.5": percent_fixed,
        "decision": decision,
    }

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = project_root / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("A0_TEST =", json.dumps(a0_metrics, ensure_ascii=False), flush=True)
    print("A3_TEST =", json.dumps(a3_metrics, ensure_ascii=False), flush=True)
    print("FIXED_0.5_TEST =", json.dumps(fixed_metrics, ensure_ascii=False), flush=True)
    print("STAGE4_TEST =", json.dumps(stage4_metrics, ensure_ascii=False), flush=True)
    print("STAGE4_MINUS_FIXED_0.5_TEST =", json.dumps(delta_fixed, ensure_ascii=False), flush=True)
    print("STAGE4_RELATIVE_PERCENT_VS_FIXED_0.5_TEST =", json.dumps(percent_fixed, ensure_ascii=False), flush=True)
    print("C2DREC_STAGE4_TEST_DECISION =", json.dumps(decision, ensure_ascii=False), flush=True)
    print("RESULT_SAVED =", str(output_path), flush=True)


if __name__ == "__main__":
    main()
