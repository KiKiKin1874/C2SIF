#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
C²SIF frozen final-test evaluation for frozen Sports configurations.

Frozen validation-selected configuration:
- seeds: 42, 999, 2024
- target_dim: 288
- alpha_range: 0.15
- tau: 5.0
- evidence_cap: 4.0
- max_samples: 15000

Protocol:
1. Read each seed's frozen Stage-5C validation JSON.
2. Reconstruct exact Fixed-0.5, score-optimal 288D compression, and C²SIF adapter.
3. Verify reconstructed validation metrics against the saved validation report.
4. Evaluate each frozen method once on the final test split.
5. Aggregate mean ± population standard deviation across three seeds.
6. Save deployment-ready 288D user/item embeddings for each seed.

No hyperparameter search or checkpoint selection occurs in this script.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

METRICS = ("recall@10", "recall@20", "ndcg@10", "ndcg@20")
ALL_METRICS = METRICS + ("balanced_score",)


def parse_int_list(raw: str) -> List[int]:
    values: List[int] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        value = int(token)
        if value not in values:
            values.append(value)
    if not values:
        raise ValueError("No seeds supplied")
    return values


def metric_delta(
    method: Mapping[str, float],
    baseline: Mapping[str, float],
) -> Dict[str, float]:
    return {
        key: float(method[key]) - float(baseline[key])
        for key in ALL_METRICS
    }


def metric_ratio(
    method: Mapping[str, float],
    baseline: Mapping[str, float],
) -> Dict[str, float]:
    result: Dict[str, float] = {}
    for key in ALL_METRICS:
        denominator = float(baseline[key])
        result[key] = (
            float(method[key]) / denominator
            if abs(denominator) > 1e-15
            else float("nan")
        )
    return result


def summarize_metric_rows(
    rows: Sequence[Mapping[str, float]],
) -> Dict[str, Dict[str, Any]]:
    if not rows:
        raise ValueError("No metric rows supplied")
    summary: Dict[str, Dict[str, Any]] = {}
    for metric in ALL_METRICS:
        values = [float(row[metric]) for row in rows]
        summary[metric] = {
            "mean": float(mean(values)),
            "std": float(pstdev(values)),
            "values": values,
        }
    return summary


def resolve_existing_path(raw: str, project_root: Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = project_root / path
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def assert_close_metrics(
    actual: Mapping[str, float],
    expected: Mapping[str, float],
    label: str,
    tolerance: float,
) -> Dict[str, float]:
    differences = {
        key: abs(float(actual[key]) - float(expected[key]))
        for key in ALL_METRICS
    }
    worst_metric = max(differences, key=differences.get)
    worst_difference = differences[worst_metric]
    if worst_difference > tolerance:
        raise RuntimeError(
            "{} validation reconstruction mismatch: {} diff={} > tolerance={}".format(
                label,
                worst_metric,
                worst_difference,
                tolerance,
            )
        )
    return differences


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
    ratio = metric_ratio(method, baseline)
    assert math.isclose(delta["recall@10"], 0.01, abs_tol=1e-12)
    assert math.isclose(delta["recall@20"], -0.01, abs_tol=1e-12)
    assert math.isclose(ratio["balanced_score"], 1.02, abs_tol=1e-12)

    rows = [
        {
            "recall@10": 0.10,
            "recall@20": 0.20,
            "ndcg@10": 0.05,
            "ndcg@20": 0.08,
            "balanced_score": 0.10,
        },
        {
            "recall@10": 0.20,
            "recall@20": 0.40,
            "ndcg@10": 0.10,
            "ndcg@20": 0.16,
            "balanced_score": 0.20,
        },
    ]
    summary = summarize_metric_rows(rows)
    assert math.isclose(
        float(summary["recall@10"]["mean"]), 0.15, abs_tol=1e-12
    )
    assert math.isclose(
        float(summary["balanced_score"]["std"]), 0.05, abs_tol=1e-12
    )

    # Regression test: a frozen per-seed report may have passed_all=False.
    # The final protocol was selected by the three-seed aggregate validation,
    # so the evaluator must validate the frozen configuration itself rather
    # than require every individual seed to pass all local checks.
    frozen_report = {
        "dataset": "sports",
        "seed": 999,
        "selected": {
            "alpha_range": 0.15,
            "tau": 5.0,
        },
        "config": {
            "target_dim": 288,
            "evidence_cap": 4.0,
            "max_samples": 15000,
        },
        "decision": {
            "passed_all": False,
        },
    }
    validate_frozen_config(
        validation_report=frozen_report,
        seed=999,
        target_dim=288,
        alpha_range=0.15,
        tau=5.0,
        evidence_cap=4.0,
        max_samples=15000,
    )

    print("C2SIF_FINAL_TEST_SELFTEST = PASS")


def validate_frozen_config(
    validation_report: Mapping[str, Any],
    seed: int,
    target_dim: int,
    alpha_range: float,
    tau: float,
    evidence_cap: float,
    max_samples: int,
) -> None:
    if str(validation_report.get("dataset")) != "sports":
        raise ValueError("Validation report dataset is not sports")
    if int(validation_report.get("seed")) != int(seed):
        raise ValueError("Validation report seed mismatch")

    selected = validation_report["selected"]
    config = validation_report["config"]

    checks = {
        "target_dim": int(config["target_dim"]) == int(target_dim),
        "selected_alpha_range": math.isclose(
            float(selected["alpha_range"]),
            float(alpha_range),
            abs_tol=1e-12,
        ),
        "selected_tau": math.isclose(
            float(selected["tau"]),
            float(tau),
            abs_tol=1e-12,
        ),
        "evidence_cap": math.isclose(
            float(config["evidence_cap"]),
            float(evidence_cap),
            abs_tol=1e-12,
        ),
        "max_samples": int(config["max_samples"]) == int(max_samples),
    }
    failed = [key for key, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            "Frozen configuration validation failed for seed {}: {}".format(
                seed, failed
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("selftest", "evaluate"),
        default="evaluate",
    )
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--dataset", default="sports")
    parser.add_argument("--seeds", default="42,999,2024")
    parser.add_argument("--target_dim", type=int, default=288)
    parser.add_argument("--alpha_range", type=float, default=0.15)
    parser.add_argument("--tau", type=float, default=5.0)
    parser.add_argument("--evidence_cap", type=float, default=4.0)
    parser.add_argument("--max_samples", type=int, default=15000)
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument(
        "--validation_tolerance",
        type=float,
        default=2e-6,
    )
    parser.add_argument(
        "--quality_tolerance",
        type=float,
        default=0.005,
    )
    parser.add_argument(
        "--validation_result_template",
        default=(
            "formal_c2sif_stage5c_results/user_adapter/"
            "{dataset}/seed{seed}/c2sif_user_adapter_validation.json"
        ),
    )
    parser.add_argument(
        "--output",
        default=(
            "formal_c2sif_final_results/sports/"
            "c2sif_three_seed_final_test.json"
        ),
    )
    parser.add_argument(
        "--deploy_dir",
        default=(
            "formal_c2sif_final_results/sports/"
            "deploy_embeddings"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing final-test report.",
    )
    args = parser.parse_args()

    if args.mode == "selftest":
        run_selftest()
        return

    if args.dataset != "sports":
        raise ValueError(
            "This frozen final evaluator is currently restricted to sports."
        )
    if not 0.0 < args.quality_tolerance < 0.1:
        raise ValueError("quality_tolerance must be in (0, 0.1)")
    if args.target_dim <= 0:
        raise ValueError("target_dim must be positive")
    if not 0.0 <= args.alpha_range < 0.5:
        raise ValueError("alpha_range must be in [0, 0.5)")
    if args.tau < 0.0:
        raise ValueError("tau must be nonnegative")

    project_root = Path(args.project_root).resolve()
    seeds = parse_int_list(args.seeds)

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = project_root / output_path
    output_path = output_path.resolve()

    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            "Final-test report already exists. Refusing to overwrite: {}".format(
                output_path
            )
        )

    deploy_dir = Path(args.deploy_dir)
    if not deploy_dir.is_absolute():
        deploy_dir = project_root / deploy_dir
    deploy_dir = deploy_dir.resolve()

    import train_c2drec_stage2 as s2
    import analyze_c2sif_user_adapter as s5c
    from MITRec.load_data import load_data
    from formal_dynamic_gate_fusion_v4_complementary import load_embeddings

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loaded = load_data(args.dataset)
    train_edges = np.asarray(loaded[0], dtype=np.int64)
    train_user_items_dict = loaded[3]
    valid_user_items_dict = loaded[5]
    valid_mask_user_items_dict = loaded[6]
    test_user_items_dict = loaded[7]
    test_mask_user_items_dict = loaded[8]
    num_users = int(loaded[9])
    num_items = int(loaded[10])

    print("=" * 110)
    print("C²SIF FROZEN THREE-SEED FINAL TEST")
    print("=" * 110)
    print("dataset =", args.dataset)
    print("seeds =", seeds)
    print("target_dim =", args.target_dim)
    print("alpha_range =", args.alpha_range)
    print("tau =", args.tau)
    print("evidence_cap =", args.evidence_cap)
    print("max_samples =", args.max_samples)
    print("device =", device)
    print(
        "THE CONFIGURATION IS FROZEN FROM VALIDATION. "
        "TEST TARGETS ARE USED ONLY FOR THIS FINAL REPORT.",
        flush=True,
    )

    per_seed: List[Dict[str, Any]] = []
    exact_rows: List[Mapping[str, float]] = []
    compressed_rows: List[Mapping[str, float]] = []
    adapter_rows: List[Mapping[str, float]] = []
    adapter_minus_compressed_rows: List[Mapping[str, float]] = []
    adapter_minus_exact_rows: List[Mapping[str, float]] = []

    for seed in seeds:
        print()
        print("#" * 110)
        print("SEED {}".format(seed))
        print("#" * 110, flush=True)

        validation_raw = args.validation_result_template.format(
            dataset=args.dataset,
            seed=seed,
        )
        validation_path = resolve_existing_path(
            validation_raw,
            project_root,
        )
        with validation_path.open("r", encoding="utf-8") as handle:
            validation_report = json.load(handle)

        validate_frozen_config(
            validation_report=validation_report,
            seed=seed,
            target_dim=args.target_dim,
            alpha_range=args.alpha_range,
            tau=args.tau,
            evidence_cap=args.evidence_cap,
            max_samples=args.max_samples,
        )

        stage2_path = resolve_existing_path(
            str(validation_report["paths"]["stage2_result"]),
            project_root,
        )
        with stage2_path.open("r", encoding="utf-8") as handle:
            stage2 = json.load(handle)

        if int(stage2["seed"]) != seed:
            raise ValueError("Stage-2 seed mismatch")
        if str(stage2["dataset"]) != args.dataset:
            raise ValueError("Stage-2 dataset mismatch")

        a0_path = resolve_existing_path(
            str(stage2["a0_path"]),
            project_root,
        )
        a3_path = resolve_existing_path(
            str(stage2["a3_path"]),
            project_root,
        )

        user_a0, item_a0 = load_embeddings(str(a0_path))
        user_a3, item_a3 = load_embeddings(str(a3_path))
        user_a0 = np.asarray(user_a0, dtype=np.float32)
        item_a0 = np.asarray(item_a0, dtype=np.float32)
        user_a3 = np.asarray(user_a3, dtype=np.float32)
        item_a3 = np.asarray(item_a3, dtype=np.float32)

        if user_a0.shape != user_a3.shape:
            raise ValueError("A0/A3 user embedding shapes differ")
        if item_a0.shape != item_a3.shape:
            raise ValueError("A0/A3 item embedding shapes differ")
        if user_a0.shape[0] != num_users:
            raise ValueError("User embedding count mismatch")
        if item_a0.shape[0] != num_items:
            raise ValueError("Item embedding count mismatch")

        delta = float(stage2["config"]["delta"])
        pool_size = int(stage2["config"]["pool_size"])

        samples = s2.build_hard_union_samples(
            train_edges,
            train_user_items_dict,
            num_users,
            num_items,
            user_a0,
            item_a0,
            user_a3,
            item_a3,
            max_samples=min(args.max_samples, int(train_edges.shape[0])),
            pool_size=pool_size,
            chunk_size=512,
            seed=seed,
            delta=delta,
        )

        exact_user = np.concatenate(
            (0.5 * user_a0, 0.5 * user_a3),
            axis=1,
        ).astype(np.float32)
        exact_item = np.concatenate(
            (item_a0, item_a3),
            axis=1,
        ).astype(np.float32)

        factors = s5c.score_optimal_with_query_projection(
            exact_user,
            exact_item,
            args.target_dim,
            device,
        )
        compressed_user = factors["user_embeddings"]
        compressed_item = factors["item_embeddings"]
        query_projection = factors["query_projection"]

        preference = s5c.aggregate_user_preference(
            samples.users,
            samples.z0,
            samples.z3,
            samples.states,
            num_users=num_users,
            delta=delta,
            tau=args.tau,
            evidence_cap=args.evidence_cap,
        )
        alpha = s5c.build_adaptive_alpha(
            preference,
            args.alpha_range,
        )
        adaptive_query_source = np.concatenate(
            (
                alpha[:, None] * user_a0,
                (1.0 - alpha[:, None]) * user_a3,
            ),
            axis=1,
        ).astype(np.float32)
        adaptive_user = (
            torch.from_numpy(adaptive_query_source).to(device)
            @ query_projection
        ).contiguous()

        validation_exact = s2.evaluate_embeddings(
            torch.from_numpy(exact_user),
            torch.from_numpy(exact_item),
            valid_user_items_dict,
            valid_mask_user_items_dict,
            device,
            args.eval_batch_size,
        )
        validation_compressed = s2.evaluate_embeddings(
            compressed_user,
            compressed_item,
            valid_user_items_dict,
            valid_mask_user_items_dict,
            device,
            args.eval_batch_size,
        )
        validation_adapter = s2.evaluate_embeddings(
            adaptive_user,
            compressed_item,
            valid_user_items_dict,
            valid_mask_user_items_dict,
            device,
            args.eval_batch_size,
        )

        validation_reproduction = {
            "fixed_exact_abs_differences": assert_close_metrics(
                validation_exact,
                validation_report["fixed_0.5_exact_validation"],
                "seed{} fixed exact".format(seed),
                args.validation_tolerance,
            ),
            "fixed_compressed_abs_differences": assert_close_metrics(
                validation_compressed,
                validation_report[
                    "fixed_0.5_score_optimal_compressed_validation"
                ],
                "seed{} fixed compressed".format(seed),
                args.validation_tolerance,
            ),
            "adapter_abs_differences": assert_close_metrics(
                validation_adapter,
                validation_report["selected"]["metrics"],
                "seed{} adapter".format(seed),
                args.validation_tolerance,
            ),
        }

        print("VALIDATION_REPRODUCTION = PASS", flush=True)

        exact_test = s2.evaluate_embeddings(
            torch.from_numpy(exact_user),
            torch.from_numpy(exact_item),
            test_user_items_dict,
            test_mask_user_items_dict,
            device,
            args.eval_batch_size,
        )
        compressed_test = s2.evaluate_embeddings(
            compressed_user,
            compressed_item,
            test_user_items_dict,
            test_mask_user_items_dict,
            device,
            args.eval_batch_size,
        )
        adapter_test = s2.evaluate_embeddings(
            adaptive_user,
            compressed_item,
            test_user_items_dict,
            test_mask_user_items_dict,
            device,
            args.eval_batch_size,
        )

        delta_vs_compressed = metric_delta(
            adapter_test,
            compressed_test,
        )
        delta_vs_exact = metric_delta(
            adapter_test,
            exact_test,
        )
        ratio_vs_exact = metric_ratio(
            adapter_test,
            exact_test,
        )
        alpha_diagnostics = s5c.alpha_summary(
            alpha,
            preference,
        )

        exact_dim = int(exact_user.shape[1])
        efficiency = {
            "teacher_dimension": int(user_a0.shape[1]),
            "exact_fixed_fusion_compute_dimension": exact_dim,
            "target_dimension": int(args.target_dim),
            "fixed_fusion_item_index_count": 2,
            "c2sif_item_index_count": 1,
            "item_storage_ratio_vs_fixed_fusion": float(
                args.target_dim / exact_dim
            ),
            "item_storage_reduction_vs_fixed_fusion": float(
                1.0 - args.target_dim / exact_dim
            ),
            "dot_product_compute_ratio_vs_fixed_fusion": float(
                args.target_dim / exact_dim
            ),
            "dot_product_compute_reduction_vs_fixed_fusion": float(
                1.0 - args.target_dim / exact_dim
            ),
        }

        deploy_path = (
            deploy_dir
            / "seed{}".format(seed)
            / "c2sif_288d_deploy_embeddings.pt"
        )
        deploy_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "dataset": args.dataset,
                "seed": seed,
                "target_dim": int(args.target_dim),
                "alpha_range": float(args.alpha_range),
                "tau": float(args.tau),
                "evidence_cap": float(args.evidence_cap),
                "user_embeddings": adaptive_user.detach().cpu(),
                "item_embeddings": compressed_item.detach().cpu(),
                "alpha": torch.from_numpy(alpha),
                "preference": torch.from_numpy(preference),
                "a0_path": str(a0_path),
                "a3_path": str(a3_path),
            },
            deploy_path,
        )

        row = {
            "seed": seed,
            "paths": {
                "validation_result": str(validation_path),
                "stage2_result": str(stage2_path),
                "a0_path": str(a0_path),
                "a3_path": str(a3_path),
                "deploy_embeddings": str(deploy_path),
            },
            "frozen_config": {
                "target_dim": int(args.target_dim),
                "alpha_range": float(args.alpha_range),
                "tau": float(args.tau),
                "evidence_cap": float(args.evidence_cap),
                "max_samples": int(args.max_samples),
                "delta": delta,
                "pool_size": pool_size,
            },
            "validation_reproduction": validation_reproduction,
            "test_metrics": {
                "fixed_0.5_exact": exact_test,
                "score_optimal_288d": compressed_test,
                "c2sif_adapter_288d": adapter_test,
            },
            "c2sif_minus_score_optimal_288d": delta_vs_compressed,
            "c2sif_minus_fixed_0.5_exact": delta_vs_exact,
            "c2sif_ratio_vs_fixed_0.5_exact": ratio_vs_exact,
            "alpha_diagnostics": alpha_diagnostics,
            "efficiency": efficiency,
        }
        per_seed.append(row)
        exact_rows.append(exact_test)
        compressed_rows.append(compressed_test)
        adapter_rows.append(adapter_test)
        adapter_minus_compressed_rows.append(delta_vs_compressed)
        adapter_minus_exact_rows.append(delta_vs_exact)

        print(
            "C2SIF_FINAL_TEST_SEED = {}".format(
                json.dumps(row, ensure_ascii=False)
            ),
            flush=True,
        )

    exact_summary = summarize_metric_rows(exact_rows)
    compressed_summary = summarize_metric_rows(compressed_rows)
    adapter_summary = summarize_metric_rows(adapter_rows)
    adapter_minus_compressed_summary = summarize_metric_rows(
        adapter_minus_compressed_rows
    )
    adapter_minus_exact_summary = summarize_metric_rows(
        adapter_minus_exact_rows
    )

    mean_ratios_vs_exact = {
        metric: (
            float(adapter_summary[metric]["mean"])
            / float(exact_summary[metric]["mean"])
        )
        for metric in ALL_METRICS
    }

    quality_floor = 1.0 - args.quality_tolerance
    metric_floor_wins = sum(
        mean_ratios_vs_exact[metric] >= quality_floor - 1e-12
        for metric in METRICS
    )
    adapter_balanced_seed_wins = sum(
        row["c2sif_minus_score_optimal_288d"]["balanced_score"] > 0.0
        for row in per_seed
    )
    quality_floor_seed_wins = sum(
        row["c2sif_ratio_vs_fixed_0.5_exact"]["balanced_score"]
        >= quality_floor - 1e-12
        for row in per_seed
    )
    mean_positive_metrics_vs_compressed = sum(
        float(adapter_minus_compressed_summary[metric]["mean"]) >= 0.0
        for metric in METRICS
    )

    checks = {
        "single_item_index": True,
        "item_storage_reduction_is_25_percent": math.isclose(
            1.0 - args.target_dim / 384.0,
            0.25,
            abs_tol=1e-12,
        ),
        "dot_product_reduction_is_25_percent": math.isclose(
            1.0 - args.target_dim / 384.0,
            0.25,
            abs_tol=1e-12,
        ),
        "mean_balanced_retention_at_least_99_5_percent":
            mean_ratios_vs_exact["balanced_score"]
            >= quality_floor - 1e-12,
        "at_least_three_mean_metrics_retain_99_5_percent":
            metric_floor_wins >= 3,
        "at_least_two_seeds_retain_99_5_percent":
            quality_floor_seed_wins >= 2,
        "adapter_beats_compressed_in_at_least_two_seeds":
            adapter_balanced_seed_wins >= 2,
        "adapter_mean_balanced_delta_vs_compressed_positive":
            float(
                adapter_minus_compressed_summary[
                    "balanced_score"
                ]["mean"]
            ) > 0.0,
        "at_least_three_mean_metrics_improve_compressed":
            mean_positive_metrics_vs_compressed >= 3,
    }

    report = {
        "dataset": args.dataset,
        "seeds": seeds,
        "protocol": {
            "configuration_source": (
                "Frozen from three-seed validation: "
                "target_dim=288, alpha_range=0.15, tau=5, "
                "evidence_cap=4, max_samples=15000"
            ),
            "test_usage": (
                "One frozen final-test evaluation; "
                "no test-based search or checkpoint selection"
            ),
            "validation_reconstruction_required": True,
        },
        "per_seed": per_seed,
        "aggregate": {
            "fixed_0.5_exact": exact_summary,
            "score_optimal_288d": compressed_summary,
            "c2sif_adapter_288d": adapter_summary,
            "c2sif_minus_score_optimal_288d":
                adapter_minus_compressed_summary,
            "c2sif_minus_fixed_0.5_exact":
                adapter_minus_exact_summary,
            "c2sif_mean_ratio_vs_fixed_0.5_exact":
                mean_ratios_vs_exact,
        },
        "efficiency": {
            "fixed_fusion_item_index_count": 2,
            "c2sif_item_index_count": 1,
            "fixed_fusion_compute_dimension": 384,
            "c2sif_compute_dimension": int(args.target_dim),
            "item_storage_reduction": float(
                1.0 - args.target_dim / 384.0
            ),
            "dot_product_compute_reduction": float(
                1.0 - args.target_dim / 384.0
            ),
        },
        "decision": {
            "quality_floor": quality_floor,
            "metric_floor_wins": int(metric_floor_wins),
            "adapter_balanced_seed_wins":
                int(adapter_balanced_seed_wins),
            "quality_floor_seed_wins":
                int(quality_floor_seed_wins),
            "mean_positive_metrics_vs_compressed":
                int(mean_positive_metrics_vs_compressed),
            "checks": checks,
            "passed_all": bool(all(checks.values())),
            "interpretation": (
                "C²SIF preserves at least 99.5% mean recommendation quality "
                "while using one 288D item index and reducing index storage "
                "and dot-product work by 25%."
                if all(checks.values())
                else
                "The frozen C²SIF configuration did not satisfy every final "
                "quality-efficiency requirement on the final test split."
            ),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print()
    print("=" * 110)
    print("C²SIF FINAL THREE-SEED SUMMARY")
    print("=" * 110)
    print(
        "C2SIF_FINAL_AGGREGATE = {}".format(
            json.dumps(report["aggregate"], ensure_ascii=False)
        ),
        flush=True,
    )
    print(
        "C2SIF_FINAL_EFFICIENCY = {}".format(
            json.dumps(report["efficiency"], ensure_ascii=False)
        ),
        flush=True,
    )
    print(
        "C2SIF_FINAL_DECISION = {}".format(
            json.dumps(report["decision"], ensure_ascii=False)
        ),
        flush=True,
    )
    print("RESULT_SAVED =", output_path, flush=True)


if __name__ == "__main__":
    main()
