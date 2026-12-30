#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Post-hoc Sports test diagnostic for locked OPQ-PQ candidates.

Purpose
-------
This script addresses a reporting concern after the SQ8 deployment study
has already been frozen and tested. It does not select a new deployment
configuration and must not be used to modify the SQ8 conclusions.

Locked candidates
-----------------
- Exact Single OPQ-PQ: 384D, subvector_dim=2, 192 B/item.
  This was the minimum-code OPQ-PQ candidate that passed the 99.5%
  validation retention floor on Exact.
- C²SIF OPQ-PQ: 288D, subvector_dim=1, 288 B/item.
  This was the highest-rate C²SIF OPQ-PQ candidate; its validation
  retention was 99.8273% versus C²SIF FP32 and 99.4932% versus Exact
  Fusion, 0.0068 percentage points below the end-to-end budget.

The script verifies four immutable source hashes, retrains the locked OPQ
codebooks with the original validation seeds, reproduces validation
Balanced scores within tolerance, and then reports the Sports test metrics.
No new hyperparameter grid is evaluated.

Python 3.8 compatible.
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from validate_c2sif_pq_baseline import (
    METRICS,
    assert_disjoint,
    build_exact_embeddings,
    build_mask_dict,
    build_user_item_dict,
    evaluate_embeddings,
    factorize_score_optimal,
    load_embedding_pair,
    load_seed_rows,
    resolve_path,
    sha256_file,
    to_pair_array,
)
from validate_c2sif_opq_pq_baseline import (
    train_opq_pq_and_decode,
)


EXPECTED_SEEDS = [42, 999, 2024]
EXPECTED_SOURCE_HASHES = {
    "opq_highrate":
        "3030918d8f12f0aa3ceb4ecbb53584712ef8856831ccbefd6f20fed2bd4386cb",
    "opq_ultrahighrate":
        "6394be5c42d7e2c7722cc29c87e5c80caae3f298c57b43b0a940cd9f68216fc7",
    "sq8_frozen_manifest":
        "9cef88932a846dc03a500b2ed0e259b43289527da6a3f6806f481e4e4b874dcc",
    "sq8_final_test":
        "f80e42cb9db87673af23b0c8f7f6eb47ef4b7c6cf92315856f8b182e9161561c",
}
FROZEN_DIMENSIONS = {
    "teacher_dim": 192,
    "exact_dim": 384,
    "c2sif_dim": 288,
}
VALIDATION_REPRODUCTION_TOLERANCE = 5e-7


def summarize(values: Sequence[float]) -> Dict[str, Any]:
    values = [float(value) for value in values]
    if not values:
        raise ValueError("values must not be empty")
    return {
        "count": int(len(values)),
        "mean": float(statistics.mean(values)),
        "std": float(statistics.pstdev(values)),
        "median": float(statistics.median(values)),
        "min": float(min(values)),
        "max": float(max(values)),
        "values": values,
    }


def load_and_verify_json(
    path: Path,
    expected_sha256: str,
) -> Tuple[Dict[str, Any], str]:
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(path)

    expected_sha256 = str(expected_sha256).strip().lower()
    if len(expected_sha256) != 64:
        raise ValueError("Expected SHA256 must have 64 characters")
    try:
        int(expected_sha256, 16)
    except ValueError as error:
        raise ValueError("Expected SHA256 is not hexadecimal") from error

    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            "SHA256 mismatch for {}: got {}, expected {}".format(
                path,
                actual_sha256,
                expected_sha256,
            )
        )

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data, actual_sha256


def build_locked_candidates() -> Dict[str, Dict[str, Any]]:
    return {
        "exact_opq_pq": {
            "parent_representation": "exact_fp32",
            "dimension": 384,
            "subvector_dim": 2,
            "subquantizers": 192,
            "nbits": 8,
            "code_bytes_per_item": 192,
            "opq_niter": 10,
            "pq_niter": 25,
            "faiss_seed_base": 20260728,
            "validation_parent_retention":
                0.9952088861210827,
            "validation_exact_retention":
                0.9952088861210827,
            "validation_source":
                "sports_opq_pq_validation_highrate.json",
            "validation_status":
                "passed_99.5_percent_end_to_end_floor",
        },
        "c2sif_opq_pq": {
            "parent_representation": "c2sif_fp32",
            "dimension": 288,
            "subvector_dim": 1,
            "subquantizers": 288,
            "nbits": 8,
            "code_bytes_per_item": 288,
            "opq_niter": 10,
            "pq_niter": 25,
            "faiss_seed_base": 20260728,
            "validation_parent_retention":
                0.998272923297858,
            "validation_exact_retention":
                0.9949324084956955,
            "validation_source":
                "sports_opq_pq_validation_ultrahighrate.json",
            "validation_status":
                "missed_99.5_percent_end_to_end_floor_by_0.0068_percentage_points",
        },
    }


def validate_locked_protocol(
    highrate: Mapping[str, Any],
    ultrahighrate: Mapping[str, Any],
) -> None:
    for name, artifact, subdims in (
        ("highrate", highrate, [2, 4]),
        ("ultrahighrate", ultrahighrate, [1]),
    ):
        if artifact.get("artifact_type") != (
            "c2sif_opq_pq_validation_selection"
        ):
            raise ValueError("{} artifact type mismatch".format(name))
        if artifact.get("datasets") != ["sports"]:
            raise ValueError("{} dataset mismatch".format(name))
        if artifact.get("seeds") != EXPECTED_SEEDS:
            raise ValueError("{} seed mismatch".format(name))

        protocol = artifact.get("protocol", {})
        expected = {
            "split": "validation",
            "test_targets_used": False,
            "labels_used_for_opq_training": False,
            "labels_used_for_pq_training": False,
            "quantizer": "Faiss OPQMatrix + IndexPQ",
            "metric": "inner_product",
            "nbits": 8,
            "candidate_subvector_dims": subdims,
            "opq_niter": 10,
            "pq_niter": 25,
            "post_validation_test_run": False,
        }
        for key, value in expected.items():
            if protocol.get(key) != value:
                raise ValueError(
                    "{} protocol mismatch for {}: got {}, expected {}".format(
                        name,
                        key,
                        protocol.get(key),
                        value,
                    )
                )

        dimensions = artifact["results"]["sports"][
            "frozen_dimensions"
        ]
        if dimensions != FROZEN_DIMENSIONS:
            raise ValueError(
                "{} frozen dimensions mismatch".format(name)
            )

    high_exact = highrate["results"]["sports"]["aggregate"][
        "exact"
    ]["candidates"]["2"]
    if int(high_exact["code_bytes"]) != 192:
        raise ValueError("Locked Exact OPQ code size mismatch")
    if float(
        high_exact["exact_fusion_balanced_retention"]["mean"]
    ) < 0.995:
        raise ValueError("Locked Exact OPQ candidate did not pass")

    ultra_c2sif = ultrahighrate["results"]["sports"][
        "aggregate"
    ]["c2sif"]["candidates"]["1"]
    exact_retention = float(
        ultra_c2sif[
            "exact_fusion_balanced_retention"
        ]["mean"]
    )
    if not 0.9948 < exact_retention < 0.995:
        raise ValueError(
            "Locked C²SIF OPQ boundary result changed"
        )


def candidate_validation_row(
    artifact: Mapping[str, Any],
    seed: int,
    representation: str,
    subvector_dim: int,
) -> Mapping[str, Any]:
    for seed_row in artifact["results"]["sports"]["per_seed"]:
        if int(seed_row["seed"]) != int(seed):
            continue
        for row in seed_row["opq_pq_candidates"][representation]:
            if int(row["subvector_dim"]) == int(subvector_dim):
                return row
    raise KeyError(
        "Validation row not found: seed={}, representation={}, subdim={}".format(
            seed,
            representation,
            subvector_dim,
        )
    )


def training_seed(
    model_seed: int,
    representation: str,
    subvector_dim: int,
    seed_base: int = 20260728,
) -> int:
    return (
        int(seed_base)
        + int(model_seed)
        + 1000 * int(subvector_dim)
        + (100000 if representation == "c2sif" else 0)
    )


def aggregate_metrics(
    per_seed: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    methods = (
        "exact_fp32",
        "c2sif_fp32",
        "exact_opq_pq",
        "c2sif_opq_pq",
    )
    output: Dict[str, Any] = {
        "metrics": {},
        "retention": {},
        "storage": {},
        "validation_reproduction": {},
    }

    for method in methods:
        output["metrics"][method] = {}
        for metric in METRICS:
            output["metrics"][method][metric] = summarize([
                float(row["test_metrics"][method][metric])
                for row in per_seed
            ])

    for key in (
        "c2sif_fp32_vs_exact_fp32",
        "exact_opq_pq_vs_exact_fp32",
        "c2sif_opq_pq_vs_c2sif_fp32",
        "c2sif_opq_pq_vs_exact_fp32",
    ):
        output["retention"][key] = summarize([
            float(row["retention"][key])
            for row in per_seed
        ])

    for method in ("exact_opq_pq", "c2sif_opq_pq"):
        output["storage"][method] = {}
        for key in (
            "code_bytes_per_item",
            "serialized_pq_index_bytes",
            "opq_matrix_bytes",
            "serialized_system_bytes",
        ):
            output["storage"][method][key] = summarize([
                float(row["storage"][method][key])
                for row in per_seed
            ])

        output["validation_reproduction"][method] = {
            "maximum_absolute_balanced_difference":
                float(max(
                    row["validation_reproduction"][method][
                        "absolute_balanced_difference"
                    ]
                    for row in per_seed
                )),
            "all_within_tolerance":
                bool(all(
                    row["validation_reproduction"][method][
                        "within_tolerance"
                    ]
                    for row in per_seed
                )),
        }

    return output


def run_selftest() -> None:
    candidates = build_locked_candidates()
    assert candidates["exact_opq_pq"]["subvector_dim"] == 2
    assert candidates["c2sif_opq_pq"]["subvector_dim"] == 1
    assert training_seed(42, "exact", 2) == 20262770
    assert training_seed(42, "c2sif", 1) == 20361770
    assert summarize([1.0, 2.0, 3.0])["mean"] == 2.0
    print("C2SIF_OPQ_POSTHOC_SELFTEST = PASS")


def run_diagnostic(args: argparse.Namespace) -> None:
    import faiss
    from MITRec.load_data import load_data
    import train_c2drec_stage2 as stage2_utils

    project_root = Path(args.project_root).resolve()
    output_path = resolve_path(
        args.output,
        project_root,
        must_exist=False,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            "{} already exists; post-hoc diagnostic results must not be "
            "silently overwritten".format(output_path)
        )

    source_paths = {
        "opq_highrate": resolve_path(
            args.opq_highrate_validation,
            project_root,
            must_exist=True,
        ),
        "opq_ultrahighrate": resolve_path(
            args.opq_ultrahighrate_validation,
            project_root,
            must_exist=True,
        ),
        "sq8_frozen_manifest": resolve_path(
            args.sq8_frozen_manifest,
            project_root,
            must_exist=True,
        ),
        "sq8_final_test": resolve_path(
            args.sq8_final_test,
            project_root,
            must_exist=True,
        ),
    }

    loaded_sources: Dict[str, Dict[str, Any]] = {}
    source_hashes: Dict[str, str] = {}
    for name, path in source_paths.items():
        data, actual_hash = load_and_verify_json(
            path,
            EXPECTED_SOURCE_HASHES[name],
        )
        loaded_sources[name] = data
        source_hashes[name] = actual_hash

    highrate = loaded_sources["opq_highrate"]
    ultrahighrate = loaded_sources["opq_ultrahighrate"]
    validate_locked_protocol(highrate, ultrahighrate)

    sq8_frozen = loaded_sources["sq8_frozen_manifest"]
    if sq8_frozen.get("status") != "FROZEN_BEFORE_FINAL_TEST":
        raise ValueError("SQ8 frozen manifest status changed")
    if sq8_frozen.get("test_execution", {}).get(
        "post_test_tuning_allowed"
    ) is not False:
        raise ValueError("SQ8 manifest allows post-test tuning")

    sq8_final = loaded_sources["sq8_final_test"]
    if sq8_final.get("status") != "FINAL_TEST_EXECUTED":
        raise ValueError("SQ8 final test status changed")
    if sq8_final.get("protocol", {}).get(
        "post_test_tuning_allowed"
    ) is not False:
        raise ValueError("SQ8 final result allows post-test tuning")

    faiss.omp_set_num_threads(int(args.faiss_threads))
    if args.eval_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA evaluation requested but unavailable")
        eval_device = torch.device("cuda")
    else:
        eval_device = torch.device("cpu")
        torch.set_num_threads(int(args.faiss_threads))

    loaded = load_data("sports")
    train_pairs = to_pair_array(loaded[0])
    validation_pairs = to_pair_array(loaded[1])
    test_pairs = to_pair_array(loaded[2])
    num_users = int(loaded[9])
    num_items = int(loaded[10])

    validation_targets = build_user_item_dict(
        validation_pairs,
        num_users,
        num_items,
    )
    validation_masks = build_mask_dict(
        [train_pairs],
        num_users,
        num_items,
    )
    assert_disjoint(validation_targets, validation_masks)

    test_targets = build_user_item_dict(
        test_pairs,
        num_users,
        num_items,
    )
    test_masks = build_mask_dict(
        [train_pairs, validation_pairs],
        num_users,
        num_items,
    )
    assert_disjoint(test_targets, test_masks)

    _, seed_rows = load_seed_rows(project_root, "sports")
    if [int(row["seed"]) for row in seed_rows] != EXPECTED_SEEDS:
        raise ValueError("Sports seed order changed")

    locked_candidates = build_locked_candidates()
    per_seed: List[Dict[str, Any]] = []

    print("=" * 132)
    print("C²SIF OPQ-PQ POST-HOC SPORTS TEST DIAGNOSTIC")
    print("=" * 132)
    print("POST_HOC_AFTER_SQ8_FINAL_TEST = True")
    print("CHANGES_TO_FROZEN_SQ8_ALLOWED = False")
    print("NEW_HYPERPARAMETER_SEARCH = False")
    print("dataset = sports")
    print("seeds =", EXPECTED_SEEDS)
    print("eval_device =", eval_device)
    print("faiss_threads =", args.faiss_threads)
    print("validation_reproduction_tolerance =", VALIDATION_REPRODUCTION_TOLERANCE)
    print(flush=True)

    for seed_row in seed_rows:
        seed = int(seed_row["seed"])
        print("DATASET=SPORTS SEED={}".format(seed), flush=True)
        a0_path = resolve_path(
            seed_row["a0_path"],
            project_root,
            must_exist=True,
        )
        a3_path = resolve_path(
            seed_row["a3_path"],
            project_root,
            must_exist=True,
        )
        user_a0, item_a0, user_a3, item_a3 = load_embedding_pair(
            a0_path,
            a3_path,
        )
        if int(user_a0.shape[1]) != FROZEN_DIMENSIONS["teacher_dim"]:
            raise ValueError("Sports teacher dimension changed")

        exact_users, exact_items = build_exact_embeddings(
            user_a0,
            item_a0,
            user_a3,
            item_a3,
        )
        if int(exact_users.shape[1]) != FROZEN_DIMENSIONS["exact_dim"]:
            raise ValueError("Sports Exact dimension changed")

        exact_users_t = torch.from_numpy(exact_users).to(eval_device)
        exact_items_t = torch.from_numpy(exact_items).to(eval_device)
        c2sif_users_t, c2sif_items_t = factorize_score_optimal(
            exact_users_t,
            exact_items_t,
            FROZEN_DIMENSIONS["c2sif_dim"],
        )
        c2sif_users = np.ascontiguousarray(
            c2sif_users_t.detach().cpu().numpy(),
            dtype=np.float32,
        )
        c2sif_items = np.ascontiguousarray(
            c2sif_items_t.detach().cpu().numpy(),
            dtype=np.float32,
        )
        del exact_users_t, exact_items_t, c2sif_users_t, c2sif_items_t
        if eval_device.type == "cuda":
            torch.cuda.empty_cache()

        exact_opq = train_opq_pq_and_decode(
            user_embeddings=exact_users,
            item_embeddings=exact_items,
            subvector_dim=2,
            nbits=8,
            training_seed=training_seed(seed, "exact", 2),
            opq_niter=10,
            pq_niter=25,
        )
        c2sif_opq = train_opq_pq_and_decode(
            user_embeddings=c2sif_users,
            item_embeddings=c2sif_items,
            subvector_dim=1,
            nbits=8,
            training_seed=training_seed(seed, "c2sif", 1),
            opq_niter=10,
            pq_niter=25,
        )

        if exact_opq["metadata"]["code_bytes_per_item"] != 192:
            raise RuntimeError("Exact OPQ code size changed")
        if c2sif_opq["metadata"]["code_bytes_per_item"] != 288:
            raise RuntimeError("C²SIF OPQ code size changed")

        representations = {
            "exact_fp32": (exact_users, exact_items),
            "c2sif_fp32": (c2sif_users, c2sif_items),
            "exact_opq_pq": (
                exact_opq["transformed_users"],
                exact_opq["reconstructed_items"],
            ),
            "c2sif_opq_pq": (
                c2sif_opq["transformed_users"],
                c2sif_opq["reconstructed_items"],
            ),
        }

        validation_metrics: Dict[str, Any] = {}
        for method in ("exact_opq_pq", "c2sif_opq_pq"):
            users_np, items_np = representations[method]
            validation_metrics[method] = evaluate_embeddings(
                stage2_utils.evaluate_embeddings,
                users_np,
                items_np,
                validation_targets,
                validation_masks,
                eval_device,
                args.eval_batch_size,
            )

        expected_exact_row = candidate_validation_row(
            highrate,
            seed,
            "exact",
            2,
        )
        expected_c2sif_row = candidate_validation_row(
            ultrahighrate,
            seed,
            "c2sif",
            1,
        )
        expected_balanced = {
            "exact_opq_pq": float(
                expected_exact_row["metrics"]["balanced_score"]
            ),
            "c2sif_opq_pq": float(
                expected_c2sif_row["metrics"]["balanced_score"]
            ),
        }
        validation_reproduction: Dict[str, Any] = {}
        for method in ("exact_opq_pq", "c2sif_opq_pq"):
            observed = float(
                validation_metrics[method]["balanced_score"]
            )
            difference = abs(observed - expected_balanced[method])
            validation_reproduction[method] = {
                "expected_balanced": expected_balanced[method],
                "observed_balanced": observed,
                "absolute_balanced_difference": difference,
                "tolerance": VALIDATION_REPRODUCTION_TOLERANCE,
                "within_tolerance": bool(
                    difference <= VALIDATION_REPRODUCTION_TOLERANCE
                ),
            }
            if difference > VALIDATION_REPRODUCTION_TOLERANCE:
                raise RuntimeError(
                    "{} validation reproduction failed for seed {}: {}".format(
                        method,
                        seed,
                        validation_reproduction[method],
                    )
                )

        test_metrics: Dict[str, Any] = {}
        for method, (users_np, items_np) in representations.items():
            test_metrics[method] = evaluate_embeddings(
                stage2_utils.evaluate_embeddings,
                users_np,
                items_np,
                test_targets,
                test_masks,
                eval_device,
                args.eval_batch_size,
            )
            print(
                "  {:14s} R@20={:.10f} N@20={:.10f} Balanced={:.10f}".format(
                    method,
                    test_metrics[method]["recall@20"],
                    test_metrics[method]["ndcg@20"],
                    test_metrics[method]["balanced_score"],
                ),
                flush=True,
            )

        exact_balanced = float(
            test_metrics["exact_fp32"]["balanced_score"]
        )
        c2sif_balanced = float(
            test_metrics["c2sif_fp32"]["balanced_score"]
        )
        exact_opq_balanced = float(
            test_metrics["exact_opq_pq"]["balanced_score"]
        )
        c2sif_opq_balanced = float(
            test_metrics["c2sif_opq_pq"]["balanced_score"]
        )
        retention = {
            "c2sif_fp32_vs_exact_fp32":
                c2sif_balanced / exact_balanced,
            "exact_opq_pq_vs_exact_fp32":
                exact_opq_balanced / exact_balanced,
            "c2sif_opq_pq_vs_c2sif_fp32":
                c2sif_opq_balanced / c2sif_balanced,
            "c2sif_opq_pq_vs_exact_fp32":
                c2sif_opq_balanced / exact_balanced,
        }

        per_seed.append({
            "seed": seed,
            "paths": {
                "a0_path": str(a0_path),
                "a3_path": str(a3_path),
            },
            "dimensions": {
                **FROZEN_DIMENSIONS,
                "num_users": num_users,
                "num_items": num_items,
            },
            "locked_training_seeds": {
                "exact_opq_pq": training_seed(seed, "exact", 2),
                "c2sif_opq_pq": training_seed(seed, "c2sif", 1),
            },
            "validation_reproduction": validation_reproduction,
            "test_metrics": test_metrics,
            "retention": retention,
            "storage": {
                "exact_opq_pq": exact_opq["metadata"],
                "c2sif_opq_pq": c2sif_opq["metadata"],
            },
        })

        del (
            user_a0,
            item_a0,
            user_a3,
            item_a3,
            exact_users,
            exact_items,
            c2sif_users,
            c2sif_items,
            exact_opq,
            c2sif_opq,
            representations,
        )
        gc.collect()
        if eval_device.type == "cuda":
            torch.cuda.empty_cache()

    aggregate = aggregate_metrics(per_seed)
    sq8_snapshot = sq8_final["results"]["sports"]["aggregate"]

    report = {
        "artifact_type": "c2sif_opq_pq_posthoc_test_diagnostic",
        "status": "POST_HOC_DIAGNOSTIC_EXECUTED",
        "dataset": "sports",
        "seeds": EXPECTED_SEEDS,
        "protocol": {
            "executed_after_sq8_final_test": True,
            "new_hyperparameter_search": False,
            "changes_to_frozen_sq8_allowed": False,
            "purpose": (
                "Report the test behavior of validation-locked OPQ-PQ "
                "candidates to address baseline-selection transparency."
            ),
            "test_mask": "train plus validation interactions",
            "test_targets": "test interactions",
            "evaluation_device": str(eval_device),
            "evaluation_batch_size": int(args.eval_batch_size),
            "faiss_threads": int(args.faiss_threads),
            "quantizer": "Faiss OPQMatrix + IndexPQ",
            "metric": "inner_product",
            "validation_reproduction_tolerance":
                VALIDATION_REPRODUCTION_TOLERANCE,
            "interpretation_constraint": (
                "These results are report-only and cannot replace, tune, "
                "or revise the previously frozen SQ8 deployment result."
            ),
        },
        "locked_candidates": locked_candidates,
        "source_files": {
            name: {
                "path": str(source_paths[name]),
                "sha256": source_hashes[name],
            }
            for name in source_paths
        },
        "data_audit": {
            "num_users": num_users,
            "num_items": num_items,
            "train_rows": int(len(train_pairs)),
            "validation_rows": int(len(validation_pairs)),
            "test_rows": int(len(test_pairs)),
            "validation_candidates_locked_before_test": True,
            "post_hoc_results_used_for_selection": False,
        },
        "per_seed": per_seed,
        "aggregate": aggregate,
        "locked_sq8_final_snapshot": {
            "source_sha256": source_hashes["sq8_final_test"],
            "sports_metrics": sq8_snapshot["metrics"],
            "sports_retention": sq8_snapshot["retention"],
            "sports_storage": sq8_snapshot["storage"],
        },
        "environment": {
            "python": sys.version,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "faiss": faiss.__version__,
            "faiss_compile_options": (
                faiss.get_compile_options()
                if hasattr(faiss, "get_compile_options")
                else None
            ),
            "faiss_gpu_count": (
                int(faiss.get_num_gpus())
                if hasattr(faiss, "get_num_gpus")
                else None
            ),
        },
    }

    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(output_path)
    output_hash = sha256_file(output_path)

    print("\n" + "=" * 132)
    print("OPQ-PQ POST-HOC TEST SUMMARY")
    print("=" * 132)
    for method in (
        "exact_fp32",
        "c2sif_fp32",
        "exact_opq_pq",
        "c2sif_opq_pq",
    ):
        row = aggregate["metrics"][method]
        print(
            "{:14s} R@10={:.10f} R@20={:.10f} N@10={:.10f} "
            "N@20={:.10f} Balanced={:.10f}".format(
                method,
                row["recall@10"]["mean"],
                row["recall@20"]["mean"],
                row["ndcg@10"]["mean"],
                row["ndcg@20"]["mean"],
                row["balanced_score"]["mean"],
            )
        )
    for key, row in aggregate["retention"].items():
        print("{} = {:.4f}% ± {:.4f}%".format(
            key,
            100.0 * row["mean"],
            100.0 * row["std"],
        ))
    print("RESULT_SAVED =", output_path)
    print("RESULT_SHA256 =", output_hash)
    print("CHANGES_TO_FROZEN_SQ8_ALLOWED = False")
    print("C2SIF_OPQ_POSTHOC_DIAGNOSTIC = PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("selftest", "diagnostic"),
        default="selftest",
    )
    parser.add_argument("--project_root", default=".")
    parser.add_argument(
        "--opq_highrate_validation",
        default=(
            "formal_c2sif_pq_results/"
            "sports_opq_pq_validation_highrate.json"
        ),
    )
    parser.add_argument(
        "--opq_ultrahighrate_validation",
        default=(
            "formal_c2sif_pq_results/"
            "sports_opq_pq_validation_ultrahighrate.json"
        ),
    )
    parser.add_argument(
        "--sq8_frozen_manifest",
        default=(
            "formal_c2sif_pq_results/"
            "frozen_scalar_quantization_before_final_test.json"
        ),
    )
    parser.add_argument(
        "--sq8_final_test",
        default=(
            "formal_c2sif_pq_results/"
            "c2sif_scalar_quantization_final_test.json"
        ),
    )
    parser.add_argument(
        "--eval_device",
        choices=("cpu", "cuda"),
        default="cuda",
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=128,
    )
    parser.add_argument(
        "--faiss_threads",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--output",
        default=(
            "formal_c2sif_pq_results/"
            "sports_opq_pq_posthoc_test_diagnostic.json"
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.mode == "selftest":
        run_selftest()
        return
    run_diagnostic(args)


if __name__ == "__main__":
    main()
