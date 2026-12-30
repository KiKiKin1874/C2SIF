#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Freeze validation-selected dimensions and run untouched Baby/Clothing test.

Modes:
  selftest: validate local helper functions.
  freeze: read validation-only Pareto JSON files and write a frozen manifest.
  test: evaluate only frozen Baby/Clothing dimensions on test data.

No test-set dimension scan, training, adapter, or hyperparameter search is used.
Python 3.8 compatible.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import torch

METRICS = (
    "recall@10",
    "recall@20",
    "ndcg@10",
    "ndcg@20",
    "balanced_score",
)


def parse_int_list(raw: str) -> List[int]:
    result: List[int] = []
    for token in raw.split(","):
        token = token.strip()
        if token:
            value = int(token)
            if value not in result:
                result.append(value)
    if not result:
        raise ValueError("No integer values supplied")
    return result


def parse_str_list(raw: str) -> List[str]:
    result: List[str] = []
    for token in raw.split(","):
        token = token.strip().lower()
        if token and token not in result:
            result.append(token)
    if not result:
        raise ValueError("No values supplied")
    return result


def parse_dataset_path_pairs(values: Sequence[str]) -> Dict[str, str]:
    result: Dict[str, str] = {}
    for raw in values:
        if "=" not in raw:
            raise ValueError("Expected DATASET=PATH, got {!r}".format(raw))
        dataset, path = raw.split("=", 1)
        dataset = dataset.strip().lower()
        path = path.strip()
        if not dataset or not path:
            raise ValueError("Invalid DATASET=PATH value {!r}".format(raw))
        if dataset in result:
            raise ValueError("Duplicate dataset {}".format(dataset))
        result[dataset] = path
    return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def resolve_path(raw: str, project_root: Path, must_exist: bool = True) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = project_root / path
    path = path.resolve()
    if must_exist and not path.exists():
        raise FileNotFoundError(path)
    return path


def validate_frozen_entry(dataset: str, validation_path: Path) -> Dict[str, Any]:
    with validation_path.open("r", encoding="utf-8") as handle:
        row = json.load(handle)

    if str(row.get("dataset")).lower() != dataset:
        raise ValueError("{} dataset mismatch".format(dataset))

    protocol = row.get("protocol", {})
    selection = row.get("selection", {})
    split = str(protocol.get("split", "validation")).lower()
    if split != "validation":
        raise ValueError("{} selection was not made on validation".format(dataset))
    if bool(protocol.get("test_targets_used", False)):
        raise ValueError("{} validation result used test targets".format(dataset))

    exact_dimension = protocol.get("exact_dimension")
    if exact_dimension is None:
        dimensions = protocol.get("dimensions", [])
        if dimensions:
            exact_dimension = max(int(value) for value in dimensions)
    if exact_dimension is None:
        raise ValueError("{} exact dimension missing".format(dataset))

    selected_dimension = selection.get("selected_dimension")
    selected_retention = selection.get("selected_retention")
    quality_floor = selection.get(
        "quality_floor", protocol.get("quality_floor", 0.995)
    )
    if selected_dimension is None or selected_retention is None:
        raise ValueError("{} selection is incomplete".format(dataset))
    if not bool(selection.get("passed", False)):
        raise ValueError("{} validation selection did not pass".format(dataset))
    if float(selected_retention) < float(quality_floor) - 1e-12:
        raise ValueError("{} selected retention is below floor".format(dataset))
    if int(selected_dimension) > int(exact_dimension):
        raise ValueError("{} selected dimension exceeds exact".format(dataset))

    return {
        "dataset": dataset,
        "validation_result_path": str(validation_path.resolve()),
        "validation_result_sha256": sha256_file(validation_path),
        "exact_dimension": int(exact_dimension),
        "selected_dimension": int(selected_dimension),
        "selected_retention": float(selected_retention),
        "quality_floor": float(quality_floor),
        "selection_split": "validation",
        "test_targets_used_for_selection": False,
    }


def to_pair_array(values: Any) -> np.ndarray:
    pairs = np.asarray(values)
    if pairs.ndim != 2 or pairs.shape[1] < 2:
        raise ValueError("Interaction array must have shape [N, >=2], got {}".format(pairs.shape))
    return np.ascontiguousarray(pairs[:, :2], dtype=np.int64)


def build_user_item_dict(pairs: Any, num_users: int, num_items: int) -> Dict[int, List[int]]:
    pair_array = to_pair_array(pairs)
    result = {user: set() for user in range(int(num_users))}
    for user_raw, item_raw in pair_array:
        user = int(user_raw)
        item = int(item_raw)
        if not 0 <= user < int(num_users):
            raise ValueError("User ID outside range")
        if not 0 <= item < int(num_items):
            raise ValueError("Item ID outside range")
        result[user].add(item)
    return {user: sorted(items) for user, items in result.items()}


def build_mask_dict(pair_groups: Sequence[Any], num_users: int, num_items: int) -> Dict[int, List[int]]:
    result = {user: set() for user in range(int(num_users))}
    for pairs in pair_groups:
        for user_raw, item_raw in to_pair_array(pairs):
            user = int(user_raw)
            item = int(item_raw)
            if not 0 <= user < int(num_users):
                raise ValueError("User ID outside range")
            if not 0 <= item < int(num_items):
                raise ValueError("Item ID outside range")
            result[user].add(item)
    return {user: sorted(items) for user, items in result.items()}


def count_dictionary_interactions(values: Mapping[int, Sequence[int]]) -> int:
    return int(sum(len(items) for items in values.values()))


def assert_target_mask_disjoint(
    targets: Mapping[int, Sequence[int]],
    masks: Mapping[int, Sequence[int]],
) -> None:
    overlap_count = 0
    for user, target_items in targets.items():
        overlap_count += len(set(target_items).intersection(masks.get(user, [])))
    if overlap_count:
        raise ValueError("Test targets overlap with train/validation mask")


def summarize_metric_rows(rows: Sequence[Mapping[str, float]]) -> Dict[str, Dict[str, Any]]:
    if not rows:
        raise ValueError("rows must not be empty")
    result: Dict[str, Dict[str, Any]] = {}
    for metric in METRICS:
        values = [float(row[metric]) for row in rows]
        result[metric] = {
            "mean": float(mean(values)),
            "std": float(pstdev(values)),
            "values": values,
        }
    return result


def metric_retentions(compressed: Mapping[str, Any], exact: Mapping[str, Any]) -> Dict[str, float]:
    result: Dict[str, float] = {}
    for metric in METRICS:
        denominator = float(exact[metric]["mean"])
        result[metric] = float(compressed[metric]["mean"] / denominator)
    return result


def sampled_equivalence_diagnostic(
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    user_a3: np.ndarray,
    item_a3: np.ndarray,
    exact_user: np.ndarray,
    exact_item: np.ndarray,
    seed: int,
) -> Dict[str, float]:
    rng = np.random.default_rng(800000 + int(seed))
    user_ids = np.sort(rng.choice(user_a0.shape[0], size=min(128, user_a0.shape[0]), replace=False))
    item_ids = np.sort(rng.choice(item_a0.shape[0], size=min(1024, item_a0.shape[0]), replace=False))
    ua0 = user_a0[user_ids].astype(np.float64, copy=False)
    ia0 = item_a0[item_ids].astype(np.float64, copy=False)
    ua3 = user_a3[user_ids].astype(np.float64, copy=False)
    ia3 = item_a3[item_ids].astype(np.float64, copy=False)
    eu = exact_user[user_ids].astype(np.float64, copy=False)
    ei = exact_item[item_ids].astype(np.float64, copy=False)
    dual = 0.5 * (ua0 @ ia0.T) + 0.5 * (ua3 @ ia3.T)
    single = eu @ ei.T
    difference = np.abs(dual - single)
    denominator = max(float(np.max(np.abs(dual))), 1e-12)
    return {
        "fp64_max_abs_error": float(np.max(difference)),
        "fp64_relative_max_error": float(np.max(difference) / denominator),
        "sample_users": int(len(user_ids)),
        "sample_items": int(len(item_ids)),
    }


def run_selftest() -> None:
    pairs = np.asarray([[1, 5], [0, 3], [1, 2], [1, 5]])
    result = build_user_item_dict(pairs, 3, 8)
    assert result[0] == [3]
    assert result[1] == [2, 5]
    assert result[2] == []
    mask = build_mask_dict(
        [np.asarray([[0, 1], [1, 4]]), np.asarray([[0, 2], [1, 5]])],
        2,
        7,
    )
    assert mask[0] == [1, 2]
    assert mask[1] == [4, 5]
    parsed = parse_dataset_path_pairs(["sports=a.json", "baby=b.json"])
    assert parsed == {"sports": "a.json", "baby": "b.json"}
    summary = summarize_metric_rows([
        {"recall@10": 0.1, "recall@20": 0.2, "ndcg@10": 0.3, "ndcg@20": 0.4, "balanced_score": 0.25},
        {"recall@10": 0.2, "recall@20": 0.3, "ndcg@10": 0.4, "ndcg@20": 0.5, "balanced_score": 0.35},
    ])
    assert abs(summary["balanced_score"]["mean"] - 0.3) < 1e-12
    print("C2SIF_CROSS_DATASET_FINAL_TEST_SELFTEST = PASS")


def create_freeze_manifest(args: argparse.Namespace) -> None:
    project_root = Path(args.project_root).resolve()
    validation_paths = parse_dataset_path_pairs(args.validation_result)
    required = {"sports", "baby", "clothing"}
    missing = sorted(required.difference(validation_paths))
    if missing:
        raise ValueError("Missing validation results for {}".format(missing))

    entries: Dict[str, Any] = {}
    for dataset in sorted(required):
        path = resolve_path(validation_paths[dataset], project_root, True)
        entries[dataset] = validate_frozen_entry(dataset, path)

    expected = {
        "sports": (384, 288),
        "baby": (512, 320),
        "clothing": (512, 384),
    }
    for dataset, (exact_dim, selected_dim) in expected.items():
        entry = entries[dataset]
        if entry["exact_dimension"] != exact_dim:
            raise ValueError("{} exact dimension mismatch".format(dataset))
        if entry["selected_dimension"] != selected_dim:
            raise ValueError("{} frozen dimension mismatch".format(dataset))

    manifest = {
        "artifact_type": "c2sif_cross_dataset_dimension_freeze",
        "created_before_baby_clothing_test": True,
        "selection_source": "validation_only",
        "quality_floor_policy": 0.995,
        "selection_rule": (
            "Choose the smallest candidate dimension whose three-seed mean "
            "validation Balanced-score retention reaches 99.5%."
        ),
        "frozen_datasets": entries,
        "test_execution_policy": {
            "sports_test_already_evaluated": True,
            "sports_must_not_be_re_evaluated": True,
            "baby_test_evaluations_allowed": 1,
            "clothing_test_evaluations_allowed": 1,
            "no_post_test_dimension_tuning": True,
            "no_user_adapter": True,
        },
    }

    output_path = resolve_path(args.freeze_manifest, project_root, False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError("Freeze manifest already exists")
    output_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=" * 116)
    print("C²SIF CROSS-DATASET DIMENSION FREEZE")
    print("=" * 116)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print("FREEZE_MANIFEST_SHA256 =", sha256_file(output_path))
    print("FREEZE_MANIFEST_SAVED =", output_path)


def run_final_test(args: argparse.Namespace) -> None:
    project_root = Path(args.project_root).resolve()
    freeze_path = resolve_path(args.freeze_manifest, project_root, True)
    freeze_digest_before = sha256_file(freeze_path)
    with freeze_path.open("r", encoding="utf-8") as handle:
        frozen = json.load(handle)

    datasets = parse_str_list(args.datasets)
    if "sports" in datasets:
        raise ValueError("Sports final test is blocked because it was already evaluated")
    if set(datasets).difference({"baby", "clothing"}):
        raise ValueError("Only baby and clothing are allowed")
    seeds = parse_int_list(args.seeds)
    if seeds != [42, 999, 2024]:
        raise ValueError("Formal protocol requires seeds 42,999,2024")

    from MITRec.load_data import load_data
    import train_c2drec_stage2 as stage2_utils
    from formal_dynamic_gate_fusion_v4_complementary import load_embeddings
    from analyze_c2sif_dimension_pareto_v2 import (
        embeddings_from_factorization,
        prepare_score_optimal_factorization,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_path = resolve_path(args.output, project_root, False)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            "Final-test result already exists; do not silently re-run it"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 116)
    print("C²SIF FROZEN BABY/CLOTHING FINAL TEST")
    print("=" * 116)
    print("datasets =", datasets)
    print("seeds =", seeds)
    print("device =", device)
    print("freeze_sha256 =", freeze_digest_before)
    print("NO DIMENSION SCAN, TRAINING, ADAPTER, OR HYPERPARAMETER SEARCH.", flush=True)

    dataset_reports: Dict[str, Any] = {}

    for dataset in datasets:
        frozen_entry = frozen["frozen_datasets"][dataset]
        selected_dim = int(frozen_entry["selected_dimension"])
        exact_dim = int(frozen_entry["exact_dimension"])

        loaded = load_data(dataset)
        train_pairs = to_pair_array(loaded[0])
        valid_pairs = to_pair_array(loaded[1])
        test_pairs = to_pair_array(loaded[2])
        num_users = int(loaded[9])
        num_items = int(loaded[10])

        test_targets = build_user_item_dict(test_pairs, num_users, num_items)
        test_masks = build_mask_dict([train_pairs, valid_pairs], num_users, num_items)
        assert_target_mask_disjoint(test_targets, test_masks)
        test_target_count = count_dictionary_interactions(test_targets)
        unique_test_pair_count = len({(int(u), int(i)) for u, i in test_pairs.tolist()})
        if test_target_count != unique_test_pair_count:
            raise ValueError("{} test target count mismatch".format(dataset))

        method_rows: Dict[str, List[Mapping[str, float]]] = {
            "a0": [],
            "a3": [],
            "exact_single": [],
            "score_optimal": [],
        }
        per_seed: List[Dict[str, Any]] = []

        for seed in seeds:
            manifest_path = (
                project_root / "formal_c2drec_stage2b_results" / "kd02" /
                dataset / "seed{}".format(seed) / "c2drec_stage2_smoke.json"
            ).resolve()
            if not manifest_path.exists():
                raise FileNotFoundError(manifest_path)
            with manifest_path.open("r", encoding="utf-8") as handle:
                manifest = json.load(handle)

            a0_path = resolve_path(str(manifest["a0_path"]), project_root, True)
            a3_path = resolve_path(str(manifest["a3_path"]), project_root, True)
            user_a0, item_a0 = load_embeddings(str(a0_path))
            user_a3, item_a3 = load_embeddings(str(a3_path))
            user_a0 = np.ascontiguousarray(np.asarray(user_a0, dtype=np.float32))
            item_a0 = np.ascontiguousarray(np.asarray(item_a0, dtype=np.float32))
            user_a3 = np.ascontiguousarray(np.asarray(user_a3, dtype=np.float32))
            item_a3 = np.ascontiguousarray(np.asarray(item_a3, dtype=np.float32))

            if user_a0.shape != user_a3.shape or item_a0.shape != item_a3.shape:
                raise ValueError("A0/A3 shape mismatch")
            if user_a0.shape[0] != num_users or item_a0.shape[0] != num_items:
                raise ValueError("Embedding count mismatch")

            exact_user_np = np.ascontiguousarray(
                np.concatenate((0.5 * user_a0, 0.5 * user_a3), axis=1),
                dtype=np.float32,
            )
            exact_item_np = np.ascontiguousarray(
                np.concatenate((item_a0, item_a3), axis=1),
                dtype=np.float32,
            )
            if exact_user_np.shape[1] != exact_dim:
                raise ValueError("Exact dimension mismatch")

            equivalence = sampled_equivalence_diagnostic(
                user_a0, item_a0, user_a3, item_a3,
                exact_user_np, exact_item_np, seed,
            )
            if equivalence["fp64_max_abs_error"] > 1e-10:
                raise ValueError("Exact fusion equivalence failed")

            factor_start = time.perf_counter()
            factors = prepare_score_optimal_factorization(
                exact_user_np, exact_item_np, device
            )
            compressed_user, compressed_item = embeddings_from_factorization(
                factors, selected_dim
            )
            factor_seconds = time.perf_counter() - factor_start

            tensors = {
                "a0": (
                    torch.from_numpy(user_a0).to(device),
                    torch.from_numpy(item_a0).to(device),
                ),
                "a3": (
                    torch.from_numpy(user_a3).to(device),
                    torch.from_numpy(item_a3).to(device),
                ),
                "exact_single": (
                    torch.from_numpy(exact_user_np).to(device),
                    torch.from_numpy(exact_item_np).to(device),
                ),
                "score_optimal": (compressed_user, compressed_item),
            }

            seed_metrics: Dict[str, Any] = {}
            for method, (user_embeddings, item_embeddings) in tensors.items():
                metrics = stage2_utils.evaluate_embeddings(
                    user_embeddings,
                    item_embeddings,
                    test_targets,
                    test_masks,
                    device,
                    int(args.eval_batch_size),
                )
                seed_metrics[method] = metrics
                method_rows[method].append(metrics)
                print(
                    "dataset={} seed={} method={} balanced={:.10f}".format(
                        dataset, seed, method, float(metrics["balanced_score"])
                    ),
                    flush=True,
                )

            per_seed.append({
                "seed": int(seed),
                "paths": {
                    "embedding_manifest": str(manifest_path),
                    "a0_path": str(a0_path),
                    "a3_path": str(a3_path),
                },
                "dimensions": {
                    "teacher_dimension": int(user_a0.shape[1]),
                    "exact_dimension": exact_dim,
                    "selected_dimension": selected_dim,
                },
                "factorization_seconds": float(factor_seconds),
                "exact_equivalence": equivalence,
                "metrics": seed_metrics,
            })

            del factors, compressed_user, compressed_item, tensors
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        aggregate_methods = {
            method: summarize_metric_rows(rows)
            for method, rows in method_rows.items()
        }
        retentions = metric_retentions(
            aggregate_methods["score_optimal"],
            aggregate_methods["exact_single"],
        )
        storage_ratio = float(selected_dim / exact_dim)

        dataset_reports[dataset] = {
            "frozen_validation_selection": frozen_entry,
            "test_data_audit": {
                "num_users": num_users,
                "num_items": num_items,
                "raw_train_rows": int(len(train_pairs)),
                "raw_validation_rows": int(len(valid_pairs)),
                "raw_test_rows": int(len(test_pairs)),
                "unique_test_targets": int(test_target_count),
                "test_mask_interactions": int(count_dictionary_interactions(test_masks)),
                "target_mask_overlap": 0,
            },
            "per_seed": per_seed,
            "aggregate": {
                "methods": aggregate_methods,
                "score_optimal_retention_vs_exact": retentions,
                "storage_ratio": storage_ratio,
                "storage_reduction": float(1.0 - storage_ratio),
            },
            "final_decision": {
                "balanced_retention": float(retentions["balanced_score"]),
                "validation_quality_floor": float(frozen_entry["quality_floor"]),
                "balanced_floor_retained_on_test": bool(
                    retentions["balanced_score"] >= float(frozen_entry["quality_floor"]) - 1e-12
                ),
                "post_test_tuning_permitted": False,
            },
        }

    freeze_digest_after = sha256_file(freeze_path)
    if freeze_digest_after != freeze_digest_before:
        raise RuntimeError("Freeze manifest changed during test execution")

    report = {
        "artifact_type": "c2sif_frozen_cross_dataset_final_test",
        "datasets": datasets,
        "seeds": seeds,
        "protocol": {
            "split": "test",
            "selection_source": "validation_only",
            "freeze_manifest_path": str(freeze_path),
            "freeze_manifest_sha256": freeze_digest_before,
            "dimension_scan_on_test": False,
            "training_on_test": False,
            "adapter_used": False,
            "hyperparameter_search_on_test": False,
            "sports_re_evaluated": False,
            "test_target_source": "loaded[2]",
            "test_mask_source": "union of loaded[0] and loaded[1]",
            "eval_batch_size": int(args.eval_batch_size),
        },
        "environment": {
            "python": sys.version,
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "results": dataset_reports,
    }
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n" + "=" * 116)
    print("C²SIF CROSS-DATASET FINAL TEST SUMMARY")
    print("=" * 116)
    for dataset in datasets:
        row = dataset_reports[dataset]
        aggregate = row["aggregate"]
        print(
            "{} selected={}D exact={}D balanced_exact={:.10f} "
            "balanced_compressed={:.10f} retention={:.4f}% "
            "storage_saving={:.2f}% floor_pass={}".format(
                dataset,
                row["frozen_validation_selection"]["selected_dimension"],
                row["frozen_validation_selection"]["exact_dimension"],
                aggregate["methods"]["exact_single"]["balanced_score"]["mean"],
                aggregate["methods"]["score_optimal"]["balanced_score"]["mean"],
                aggregate["score_optimal_retention_vs_exact"]["balanced_score"] * 100.0,
                aggregate["storage_reduction"] * 100.0,
                row["final_decision"]["balanced_floor_retained_on_test"],
            ),
            flush=True,
        )
    print("FREEZE_MANIFEST_UNCHANGED = True", flush=True)
    print("RESULT_SAVED =", output_path, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("selftest", "freeze", "test"), default="selftest")
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--validation_result", action="append", default=[])
    parser.add_argument(
        "--freeze_manifest",
        default=(
            "formal_c2sif_cross_dataset_results/"
            "frozen_dimensions_before_final_test.json"
        ),
    )
    parser.add_argument("--datasets", default="baby,clothing")
    parser.add_argument("--seeds", default="42,999,2024")
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument(
        "--output",
        default=(
            "formal_c2sif_cross_dataset_results/"
            "baby_clothing_frozen_final_test.json"
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.mode == "selftest":
        run_selftest()
    elif args.mode == "freeze":
        create_freeze_manifest(args)
    else:
        run_final_test(args)


if __name__ == "__main__":
    main()
