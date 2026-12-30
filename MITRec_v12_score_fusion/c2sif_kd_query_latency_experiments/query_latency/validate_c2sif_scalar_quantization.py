#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validation-only scalar quantization study for frozen C²SIF.

The script compares Faiss ScalarQuantizer QT_8bit and QT_fp16 on:
- Exact Single
- C²SIF

Both parent-retention and end-to-end retention against Exact Fusion are
reported. Test targets are never used during validation selection.

Python 3.8 compatible.
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from validate_c2sif_pq_baseline import (
    EXPECTED_SEEDS,
    METRICS,
    assert_disjoint,
    build_exact_embeddings,
    build_mask_dict,
    build_user_item_dict,
    evaluate_embeddings,
    factorize_score_optimal,
    load_embedding_pair,
    load_seed_rows,
    parse_int_list,
    parse_str_list,
    resolve_path,
    sha256_file,
    summarize,
    to_pair_array,
    validate_dataset_config,
)


SUPPORTED_QUANTIZERS = ("8bit", "fp16")


def parse_quantizers(raw: str) -> List[str]:
    values: List[str] = []
    for token in raw.split(","):
        token = token.strip().lower()
        if token:
            if token not in SUPPORTED_QUANTIZERS:
                raise ValueError(
                    "Unsupported scalar quantizer: {}".format(
                        token
                    )
                )
            if token not in values:
                values.append(token)
    if not values:
        raise ValueError("No quantizers supplied")
    return values


def quantizer_code_bytes(
    dimension: int,
    quantizer: str,
) -> int:
    dimension = int(dimension)
    quantizer = str(quantizer).lower()
    if dimension <= 0:
        raise ValueError("dimension must be positive")
    if quantizer == "8bit":
        return dimension
    if quantizer == "fp16":
        return 2 * dimension
    raise ValueError(
        "Unsupported scalar quantizer: {}".format(
            quantizer
        )
    )


def faiss_quantizer_type(
    faiss_module: Any,
    quantizer: str,
) -> int:
    quantizer = str(quantizer).lower()
    if quantizer == "8bit":
        return int(
            faiss_module.ScalarQuantizer.QT_8bit
        )
    if quantizer == "fp16":
        return int(
            faiss_module.ScalarQuantizer.QT_fp16
        )
    raise ValueError(
        "Unsupported scalar quantizer: {}".format(
            quantizer
        )
    )


def select_scalar_candidate(
    candidates: Sequence[Mapping[str, Any]],
    parent_floor: float,
    exact_floor: float,
) -> Dict[str, Any]:
    rows = [dict(row) for row in candidates]
    if not rows:
        raise ValueError("No scalar candidates")

    passing = [
        row
        for row in rows
        if (
            float(row["mean_parent_retention"])
            >= float(parent_floor)
            and float(row["mean_exact_retention"])
            >= float(exact_floor)
        )
    ]

    if passing:
        selected = sorted(
            passing,
            key=lambda row: (
                int(row["code_bytes"]),
                -float(row["mean_exact_retention"]),
                -float(row["mean_parent_retention"]),
            ),
        )[0]
        both_floors_met = True
    else:
        selected = sorted(
            rows,
            key=lambda row: (
                -float(row["mean_exact_retention"]),
                -float(row["mean_parent_retention"]),
                int(row["code_bytes"]),
            ),
        )[0]
        both_floors_met = False

    output = dict(selected)
    output["parent_floor"] = float(parent_floor)
    output["exact_floor"] = float(exact_floor)
    output["both_floors_met"] = bool(
        both_floors_met
    )
    output["selection_rule"] = (
        "Minimum code bytes among candidates satisfying both "
        "three-seed mean validation Balanced retention floors: "
        "parent >= {:.4f} and Exact Fusion >= {:.4f}; otherwise "
        "highest Exact-Fusion retention."
    ).format(
        float(parent_floor),
        float(exact_floor),
    )
    return output


def reconstruct_scalar_items(
    index: Any,
    original_items: np.ndarray,
) -> np.ndarray:
    original_items = np.ascontiguousarray(
        np.asarray(original_items, dtype=np.float32)
    )
    output = np.empty_like(original_items)
    try:
        index.reconstruct_n(
            0,
            int(index.ntotal),
            output,
        )
        return np.ascontiguousarray(output)
    except TypeError:
        reconstructed = index.reconstruct_n(
            0,
            int(index.ntotal),
        )
        return np.ascontiguousarray(
            np.asarray(reconstructed, dtype=np.float32)
        )


def train_scalar_quantizer_and_decode(
    item_embeddings: np.ndarray,
    quantizer: str,
) -> Dict[str, Any]:
    import faiss

    items = np.ascontiguousarray(
        np.asarray(item_embeddings, dtype=np.float32)
    )
    if items.ndim != 2:
        raise ValueError("Item embeddings must be 2D")

    dimension = int(items.shape[1])
    qtype = faiss_quantizer_type(
        faiss,
        quantizer,
    )
    index = faiss.IndexScalarQuantizer(
        dimension,
        qtype,
        faiss.METRIC_INNER_PRODUCT,
    )

    start = time.perf_counter()
    if not index.is_trained:
        index.train(items)
    train_seconds = float(
        time.perf_counter() - start
    )
    if not index.is_trained:
        raise RuntimeError(
            "Scalar quantizer training failed"
        )

    start = time.perf_counter()
    index.add(items)
    add_seconds = float(
        time.perf_counter() - start
    )
    if int(index.ntotal) != int(items.shape[0]):
        raise RuntimeError(
            "Scalar quantizer item count mismatch"
        )

    start = time.perf_counter()
    reconstructed_items = (
        reconstruct_scalar_items(
            index,
            items,
        )
    )
    decode_seconds = float(
        time.perf_counter() - start
    )

    serialized = faiss.serialize_index(index)
    serialized_bytes = int(
        np.asarray(serialized).nbytes
    )
    expected_code_bytes = quantizer_code_bytes(
        dimension,
        quantizer,
    )
    if int(index.code_size) != expected_code_bytes:
        raise RuntimeError(
            "Unexpected code size: got {}, expected {}".format(
                index.code_size,
                expected_code_bytes,
            )
        )

    metadata = {
        "quantizer": str(quantizer),
        "dimension": dimension,
        "code_bytes_per_item":
            int(index.code_size),
        "raw_codes_bytes": int(
            int(index.ntotal) * int(index.code_size)
        ),
        "serialized_index_bytes":
            serialized_bytes,
        "train_seconds": train_seconds,
        "add_seconds": add_seconds,
        "decode_seconds": decode_seconds,
    }
    return {
        "index": index,
        "reconstructed_items":
            reconstructed_items,
        "metadata": metadata,
    }


def run_selftest() -> None:
    import faiss

    rng = np.random.default_rng(20260729)
    items = rng.normal(
        size=(12000, 32)
    ).astype(np.float32)
    users = rng.normal(
        size=(12, 32)
    ).astype(np.float32)

    for quantizer in SUPPORTED_QUANTIZERS:
        result = (
            train_scalar_quantizer_and_decode(
                item_embeddings=items,
                quantizer=quantizer,
            )
        )
        index = result["index"]
        reconstructed = result[
            "reconstructed_items"
        ]
        _, adc_indices = index.search(users, 20)
        dense_scores = users @ reconstructed.T
        dense_indices = np.argsort(
            -dense_scores,
            axis=1,
        )[:, :20]

        overlap = float(np.mean([
            len(
                set(adc_indices[row].tolist()).intersection(
                    dense_indices[row].tolist()
                )
            ) / 20.0
            for row in range(len(users))
        ]))
        if overlap < 0.99:
            raise AssertionError(
                "{} ADC/decode overlap={}".format(
                    quantizer,
                    overlap,
                )
            )
        print(
            "{} code_bytes={} decoded_adc_top20_overlap={}".format(
                quantizer,
                result["metadata"][
                    "code_bytes_per_item"
                ],
                overlap,
            )
        )

    print("faiss_version =", faiss.__version__)
    print(
        "C2SIF_SCALAR_QUANTIZATION_SELFTEST = PASS"
    )


def run_validation(args: argparse.Namespace) -> None:
    import faiss
    from MITRec.load_data import load_data
    import train_c2drec_stage2 as stage2_utils

    project_root = Path(args.project_root).resolve()
    datasets = parse_str_list(args.datasets)
    seeds = parse_int_list(args.seeds)
    quantizers = parse_quantizers(
        args.quantizers
    )

    if seeds != EXPECTED_SEEDS:
        raise ValueError(
            "Formal protocol requires seeds 42,999,2024"
        )
    for dataset in datasets:
        validate_dataset_config(dataset)

    output_path = resolve_path(
        args.output,
        project_root,
        must_exist=False,
    )
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            "{} already exists; do not silently rerun "
            "validation selection".format(output_path)
        )

    faiss.omp_set_num_threads(
        int(args.faiss_threads)
    )
    if args.eval_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA evaluation requested but unavailable"
            )
        eval_device = torch.device("cuda")
    else:
        eval_device = torch.device("cpu")
        torch.set_num_threads(
            int(args.faiss_threads)
        )

    print("=" * 124)
    print(
        "C²SIF SCALAR QUANTIZATION VALIDATION-ONLY SELECTION"
    )
    print("=" * 124)
    print("datasets =", datasets)
    print("seeds =", seeds)
    print("quantizers =", quantizers)
    print(
        "parent_quality_floor =",
        args.parent_quality_floor,
    )
    print(
        "exact_quality_floor =",
        args.exact_quality_floor,
    )
    print("faiss_version =", faiss.__version__)
    print("faiss_threads =", args.faiss_threads)
    print("evaluation_device =", eval_device)
    print("TEST_TARGETS_USED = False", flush=True)

    results: Dict[str, Any] = {}

    for dataset in datasets:
        config = validate_dataset_config(dataset)
        manifest_path, seed_rows = load_seed_rows(
            project_root,
            dataset,
        )

        loaded = load_data(dataset)
        train_pairs = to_pair_array(loaded[0])
        validation_pairs = to_pair_array(loaded[1])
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
        assert_disjoint(
            validation_targets,
            validation_masks,
        )

        per_seed: List[Dict[str, Any]] = []
        collector: Dict[
            str,
            Dict[str, List[Dict[str, Any]]],
        ] = {
            "exact": {
                name: [] for name in quantizers
            },
            "c2sif": {
                name: [] for name in quantizers
            },
        }

        for seed_row in seed_rows:
            seed = int(seed_row["seed"])
            print(
                "\nDATASET={} SEED={}".format(
                    dataset,
                    seed,
                ),
                flush=True,
            )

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
            user_a0, item_a0, user_a3, item_a3 = (
                load_embedding_pair(
                    a0_path,
                    a3_path,
                )
            )
            if (
                user_a0.shape[0] != num_users
                or item_a0.shape[0] != num_items
            ):
                raise ValueError(
                    "Embedding count mismatch"
                )

            exact_users, exact_items = (
                build_exact_embeddings(
                    user_a0,
                    item_a0,
                    user_a3,
                    item_a3,
                )
            )
            exact_users_t = torch.from_numpy(
                exact_users
            ).to(eval_device)
            exact_items_t = torch.from_numpy(
                exact_items
            ).to(eval_device)
            c2sif_users_t, c2sif_items_t = (
                factorize_score_optimal(
                    exact_users_t,
                    exact_items_t,
                    int(config["c2sif_dim"]),
                )
            )
            c2sif_users = np.ascontiguousarray(
                c2sif_users_t.detach().cpu().numpy(),
                dtype=np.float32,
            )
            c2sif_items = np.ascontiguousarray(
                c2sif_items_t.detach().cpu().numpy(),
                dtype=np.float32,
            )
            del (
                exact_users_t,
                exact_items_t,
                c2sif_users_t,
                c2sif_items_t,
            )
            if eval_device.type == "cuda":
                torch.cuda.empty_cache()

            parent_metrics = {
                "exact": evaluate_embeddings(
                    stage2_utils.evaluate_embeddings,
                    exact_users,
                    exact_items,
                    validation_targets,
                    validation_masks,
                    eval_device,
                    args.eval_batch_size,
                ),
                "c2sif": evaluate_embeddings(
                    stage2_utils.evaluate_embeddings,
                    c2sif_users,
                    c2sif_items,
                    validation_targets,
                    validation_masks,
                    eval_device,
                    args.eval_batch_size,
                ),
            }
            exact_parent_balanced = float(
                parent_metrics["exact"][
                    "balanced_score"
                ]
            )

            representations = {
                "exact": (
                    exact_users,
                    exact_items,
                ),
                "c2sif": (
                    c2sif_users,
                    c2sif_items,
                ),
            }
            seed_candidates: Dict[str, Any] = {}

            for representation, (
                users_np,
                items_np,
            ) in representations.items():
                parent_balanced = float(
                    parent_metrics[representation][
                        "balanced_score"
                    ]
                )
                rep_rows: List[Dict[str, Any]] = []

                for quantizer in quantizers:
                    scalar = (
                        train_scalar_quantizer_and_decode(
                            item_embeddings=items_np,
                            quantizer=quantizer,
                        )
                    )
                    reconstructed = scalar[
                        "reconstructed_items"
                    ]
                    metadata = scalar["metadata"]

                    metrics = evaluate_embeddings(
                        stage2_utils.evaluate_embeddings,
                        users_np,
                        reconstructed,
                        validation_targets,
                        validation_masks,
                        eval_device,
                        args.eval_batch_size,
                    )
                    balanced = float(
                        metrics["balanced_score"]
                    )
                    parent_retention = float(
                        balanced / parent_balanced
                    )
                    exact_retention = float(
                        balanced
                        / exact_parent_balanced
                    )

                    parent_fp32_bytes = int(
                        items_np.size
                        * items_np.itemsize
                    )
                    exact_fp32_bytes = int(
                        exact_items.size
                        * exact_items.itemsize
                    )
                    row = {
                        "quantizer": quantizer,
                        "metrics": metrics,
                        "parent_fp32_metrics":
                            parent_metrics[
                                representation
                            ],
                        "parent_balanced_retention":
                            parent_retention,
                        "exact_fusion_balanced_retention":
                            exact_retention,
                        "storage": {
                            **metadata,
                            "parent_fp32_item_bytes":
                                parent_fp32_bytes,
                            "exact_fp32_item_bytes":
                                exact_fp32_bytes,
                            "serialized_reduction_vs_parent_fp32":
                                float(
                                    1.0
                                    - metadata[
                                        "serialized_index_bytes"
                                    ]
                                    / parent_fp32_bytes
                                ),
                            "serialized_reduction_vs_exact_fp32":
                                float(
                                    1.0
                                    - metadata[
                                        "serialized_index_bytes"
                                    ]
                                    / exact_fp32_bytes
                                ),
                        },
                    }
                    rep_rows.append(row)
                    collector[representation][
                        quantizer
                    ].append(row)

                    print(
                        "  rep={} quantizer={} code={}B "
                        "balanced={:.10f} parent_ret={:.4f}% "
                        "exact_ret={:.4f}%".format(
                            representation,
                            quantizer,
                            metadata[
                                "code_bytes_per_item"
                            ],
                            balanced,
                            100.0 * parent_retention,
                            100.0 * exact_retention,
                        ),
                        flush=True,
                    )
                    del scalar, reconstructed
                    gc.collect()

                seed_candidates[
                    representation
                ] = rep_rows

            per_seed.append({
                "seed": seed,
                "paths": {
                    "a0_path": str(a0_path),
                    "a3_path": str(a3_path),
                },
                "dimensions": {
                    "teacher_dim":
                        int(config["teacher_dim"]),
                    "exact_dim":
                        int(config["exact_dim"]),
                    "c2sif_dim":
                        int(config["c2sif_dim"]),
                    "num_users": num_users,
                    "num_items": num_items,
                },
                "validation_parent_fp32":
                    parent_metrics,
                "scalar_candidates":
                    seed_candidates,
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
            )
            gc.collect()

        aggregate: Dict[str, Any] = {}
        recommendations: Dict[str, Any] = {}

        for representation in (
            "exact",
            "c2sif",
        ):
            candidate_map: Dict[str, Any] = {}
            selection_rows: List[Dict[str, Any]] = []

            for quantizer in quantizers:
                rows = collector[representation][
                    quantizer
                ]
                balanced_values = [
                    float(
                        row["metrics"][
                            "balanced_score"
                        ]
                    )
                    for row in rows
                ]
                parent_retentions = [
                    float(
                        row[
                            "parent_balanced_retention"
                        ]
                    )
                    for row in rows
                ]
                exact_retentions = [
                    float(
                        row[
                            "exact_fusion_balanced_retention"
                        ]
                    )
                    for row in rows
                ]
                serialized_bytes = [
                    int(
                        row["storage"][
                            "serialized_index_bytes"
                        ]
                    )
                    for row in rows
                ]
                train_seconds = [
                    float(
                        row["storage"][
                            "train_seconds"
                        ]
                    )
                    for row in rows
                ]
                code_bytes = int(
                    rows[0]["storage"][
                        "code_bytes_per_item"
                    ]
                )

                candidate = {
                    "quantizer": quantizer,
                    "code_bytes": code_bytes,
                    "balanced_score":
                        summarize(balanced_values),
                    "parent_balanced_retention":
                        summarize(parent_retentions),
                    "exact_fusion_balanced_retention":
                        summarize(exact_retentions),
                    "serialized_index_bytes":
                        summarize(serialized_bytes),
                    "train_seconds":
                        summarize(train_seconds),
                    "parent_floor_pass":
                        bool(
                            statistics.mean(
                                parent_retentions
                            )
                            >= float(
                                args.parent_quality_floor
                            )
                        ),
                    "exact_floor_pass":
                        bool(
                            statistics.mean(
                                exact_retentions
                            )
                            >= float(
                                args.exact_quality_floor
                            )
                        ),
                }
                candidate[
                    "both_floors_pass"
                ] = bool(
                    candidate["parent_floor_pass"]
                    and candidate[
                        "exact_floor_pass"
                    ]
                )
                candidate_map[quantizer] = candidate
                selection_rows.append({
                    "quantizer": quantizer,
                    "code_bytes": code_bytes,
                    "mean_parent_retention":
                        float(
                            statistics.mean(
                                parent_retentions
                            )
                        ),
                    "mean_exact_retention":
                        float(
                            statistics.mean(
                                exact_retentions
                            )
                        ),
                })

            aggregate[representation] = {
                "candidates": candidate_map,
            }
            recommendations[representation] = (
                select_scalar_candidate(
                    selection_rows,
                    parent_floor=float(
                        args.parent_quality_floor
                    ),
                    exact_floor=float(
                        args.exact_quality_floor
                    ),
                )
            )

        results[dataset] = {
            "source_manifest": {
                "path": str(manifest_path),
                "sha256": sha256_file(
                    manifest_path
                ),
            },
            "data_audit": {
                "num_users": num_users,
                "num_items": num_items,
                "train_rows": int(
                    len(train_pairs)
                ),
                "validation_rows": int(
                    len(validation_pairs)
                ),
                "test_targets_used": False,
            },
            "frozen_dimensions": config,
            "per_seed": per_seed,
            "aggregate": aggregate,
            "recommendation": recommendations,
        }

    report = {
        "artifact_type":
            "c2sif_scalar_quantization_validation",
        "datasets": datasets,
        "seeds": seeds,
        "protocol": {
            "split": "validation",
            "test_targets_used": False,
            "labels_used_for_quantizer_training":
                False,
            "item_catalog_used_for_training":
                True,
            "quantizers": quantizers,
            "metric": "inner_product",
            "parent_quality_floor":
                float(args.parent_quality_floor),
            "exact_quality_floor":
                float(args.exact_quality_floor),
            "selection_rule":
                "minimum code bytes among candidates meeting "
                "both parent and Exact-Fusion validation Balanced "
                "retention floors; otherwise highest Exact-Fusion "
                "retention",
            "faiss_threads":
                int(args.faiss_threads),
            "eval_device":
                str(eval_device),
            "post_validation_test_run":
                False,
        },
        "environment": {
            "python": sys.version,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "faiss": faiss.__version__,
            "faiss_compile_options": (
                faiss.get_compile_options()
                if hasattr(
                    faiss,
                    "get_compile_options",
                )
                else None
            ),
            "faiss_gpu_count": (
                int(faiss.get_num_gpus())
                if hasattr(
                    faiss,
                    "get_num_gpus",
                )
                else None
            ),
        },
        "results": results,
    }

    output_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 124)
    print(
        "SCALAR QUANTIZATION VALIDATION SELECTION SUMMARY"
    )
    print("=" * 124)
    for dataset in datasets:
        for representation in (
            "exact",
            "c2sif",
        ):
            selected = results[dataset][
                "recommendation"
            ][representation]
            print(
                "{} {:5s}: quantizer={} code={}B "
                "parent_retention={:.4f}% "
                "exact_retention={:.4f}% both_floors_met={}".format(
                    dataset,
                    representation,
                    selected["quantizer"],
                    selected["code_bytes"],
                    100.0
                    * selected[
                        "mean_parent_retention"
                    ],
                    100.0
                    * selected[
                        "mean_exact_retention"
                    ],
                    selected[
                        "both_floors_met"
                    ],
                )
            )
    print("RESULT_SAVED =", output_path)
    print(
        "C2SIF_SCALAR_QUANTIZATION_VALIDATION = PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("selftest", "validation"),
        default="selftest",
    )
    parser.add_argument(
        "--project_root",
        default=".",
    )
    parser.add_argument(
        "--datasets",
        default="sports",
    )
    parser.add_argument(
        "--seeds",
        default="42,999,2024",
    )
    parser.add_argument(
        "--quantizers",
        default="8bit,fp16",
    )
    parser.add_argument(
        "--parent_quality_floor",
        type=float,
        default=0.995,
    )
    parser.add_argument(
        "--exact_quality_floor",
        type=float,
        default=0.995,
    )
    parser.add_argument(
        "--faiss_threads",
        type=int,
        default=16,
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
        "--output",
        default=(
            "formal_c2sif_pq_results/"
            "sports_scalar_quantization_validation.json"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )
    args = parser.parse_args()

    if args.mode == "selftest":
        run_selftest()
    else:
        run_validation(args)


if __name__ == "__main__":
    main()
