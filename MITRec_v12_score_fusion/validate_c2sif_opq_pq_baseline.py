#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validation-only OPQ + PQ study for frozen C²SIF representations.

This script changes one variable relative to the prior plain-PQ experiment:
an orthogonal OPQ rotation is learned from the item catalog before PQ.

Test targets are never loaded into the evaluator. PQ and OPQ use item
embeddings only and no recommendation labels.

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


def build_opq_candidate_dimensions(
    dimension: int,
    subvector_dim: int,
) -> Tuple[int, int]:
    dimension = int(dimension)
    subvector_dim = int(subvector_dim)
    if dimension <= 0 or subvector_dim <= 0:
        raise ValueError("Dimensions must be positive")
    if dimension % subvector_dim != 0:
        raise ValueError(
            "dimension {} is not divisible by subvector_dim {}".format(
                dimension,
                subvector_dim,
            )
        )
    return dimension // subvector_dim, subvector_dim


def select_opq_candidate(
    candidates: Sequence[Mapping[str, Any]],
    quality_floor: float,
) -> Dict[str, Any]:
    rows = [dict(row) for row in candidates]
    if not rows:
        raise ValueError("No OPQ-PQ candidates")

    passing = [
        row
        for row in rows
        if float(row["mean_parent_retention"])
        >= float(quality_floor)
    ]
    if passing:
        selected = sorted(
            passing,
            key=lambda row: (
                int(row["code_bytes"]),
                -float(row["mean_parent_retention"]),
            ),
        )[0]
        floor_met = True
    else:
        selected = sorted(
            rows,
            key=lambda row: (
                -float(row["mean_parent_retention"]),
                int(row["code_bytes"]),
            ),
        )[0]
        floor_met = False

    output = dict(selected)
    output["quality_floor"] = float(quality_floor)
    output["quality_floor_met"] = bool(floor_met)
    output["selection_rule"] = (
        "Minimum code bytes among candidates whose three-seed "
        "mean validation Balanced retention versus the corresponding "
        "FP32 parent is at least {:.4f}; otherwise highest retention."
    ).format(float(quality_floor))
    return output


def _set_clustering_parameters(
    product_quantizer: Any,
    training_seed: int,
    niter: int,
) -> None:
    if hasattr(product_quantizer, "cp"):
        product_quantizer.cp.seed = int(training_seed)
        product_quantizer.cp.niter = int(niter)
        product_quantizer.cp.nredo = 1
        product_quantizer.cp.verbose = False


def _serialize_vector_transform_bytes(
    transform: Any,
    theoretical_bytes: int,
) -> int:
    import faiss

    if hasattr(faiss, "serialize_VectorTransform"):
        try:
            serialized = faiss.serialize_VectorTransform(
                transform
            )
            return int(np.asarray(serialized).nbytes)
        except Exception:
            pass
    return int(theoretical_bytes)


def reconstruct_pq_items(
    index: Any,
    transformed_items: np.ndarray,
) -> np.ndarray:
    transformed_items = np.ascontiguousarray(
        transformed_items,
        dtype=np.float32,
    )

    if hasattr(index, "sa_encode") and hasattr(
        index,
        "sa_decode",
    ):
        try:
            codes = index.sa_encode(transformed_items)
            decoded = index.sa_decode(codes)
            decoded = np.asarray(
                decoded,
                dtype=np.float32,
            )
            if decoded.shape == transformed_items.shape:
                return np.ascontiguousarray(decoded)
        except Exception:
            pass

    if hasattr(index, "pq"):
        try:
            codes = index.pq.compute_codes(
                transformed_items
            )
            decoded = index.pq.decode(codes)
            decoded = np.asarray(
                decoded,
                dtype=np.float32,
            )
            if decoded.shape == transformed_items.shape:
                return np.ascontiguousarray(decoded)
        except Exception:
            pass

    output = np.empty_like(transformed_items)
    try:
        index.reconstruct_n(
            0,
            int(index.ntotal),
            output,
        )
        return np.ascontiguousarray(output)
    except TypeError:
        decoded = index.reconstruct_n(
            0,
            int(index.ntotal),
        )
        return np.ascontiguousarray(
            np.asarray(decoded, dtype=np.float32)
        )


def score_rotation_audit(
    users: np.ndarray,
    items: np.ndarray,
    transformed_users: np.ndarray,
    transformed_items: np.ndarray,
    max_users: int = 64,
    max_items: int = 512,
) -> Dict[str, float]:
    user_count = min(int(max_users), int(users.shape[0]))
    item_count = min(int(max_items), int(items.shape[0]))

    exact = (
        users[:user_count]
        @ items[:item_count].T
    )
    transformed = (
        transformed_users[:user_count]
        @ transformed_items[:item_count].T
    )
    difference = transformed - exact
    denominator = max(
        float(np.linalg.norm(exact)),
        1e-12,
    )
    relative_error = float(
        np.linalg.norm(difference) / denominator
    )
    max_abs_error = float(
        np.max(np.abs(difference))
    )
    return {
        "relative_frobenius_error": relative_error,
        "max_absolute_error": max_abs_error,
        "audited_users": user_count,
        "audited_items": item_count,
    }


def train_opq_pq_and_decode(
    user_embeddings: np.ndarray,
    item_embeddings: np.ndarray,
    subvector_dim: int,
    nbits: int,
    training_seed: int,
    opq_niter: int,
    pq_niter: int,
) -> Dict[str, Any]:
    import faiss

    users = np.ascontiguousarray(
        np.asarray(user_embeddings, dtype=np.float32)
    )
    items = np.ascontiguousarray(
        np.asarray(item_embeddings, dtype=np.float32)
    )
    if users.ndim != 2 or items.ndim != 2:
        raise ValueError("Embeddings must be 2D")
    if users.shape[1] != items.shape[1]:
        raise ValueError("User/item dimensions differ")

    dimension = int(items.shape[1])
    subquantizers, _ = build_opq_candidate_dimensions(
        dimension,
        int(subvector_dim),
    )

    opq = faiss.OPQMatrix(
        dimension,
        subquantizers,
    )
    if hasattr(opq, "niter"):
        opq.niter = int(opq_niter)
    if hasattr(opq, "niter_pq_0"):
        opq.niter_pq_0 = int(pq_niter)
    if hasattr(opq, "niter_pq"):
        opq.niter_pq = int(pq_niter)
    if hasattr(opq, "verbose"):
        opq.verbose = False

    opq_training_pq = faiss.ProductQuantizer(
        dimension,
        subquantizers,
        int(nbits),
    )
    _set_clustering_parameters(
        opq_training_pq,
        training_seed=int(training_seed),
        niter=int(pq_niter),
    )
    opq.pq = opq_training_pq

    start = time.perf_counter()
    opq.train(items)
    opq_train_seconds = float(
        time.perf_counter() - start
    )
    if not opq.is_trained:
        raise RuntimeError("OPQ training failed")

    start = time.perf_counter()
    transformed_items = np.ascontiguousarray(
        opq.apply_py(items),
        dtype=np.float32,
    )
    transformed_users = np.ascontiguousarray(
        opq.apply_py(users),
        dtype=np.float32,
    )
    transform_seconds = float(
        time.perf_counter() - start
    )

    rotation_audit = score_rotation_audit(
        users,
        items,
        transformed_users,
        transformed_items,
    )
    if (
        rotation_audit[
            "relative_frobenius_error"
        ]
        > 5e-4
    ):
        raise RuntimeError(
            "OPQ rotation did not preserve inner products: {}".format(
                rotation_audit
            )
        )

    index = faiss.IndexPQ(
        dimension,
        subquantizers,
        int(nbits),
        faiss.METRIC_INNER_PRODUCT,
    )
    _set_clustering_parameters(
        index.pq,
        training_seed=int(training_seed) + 1,
        niter=int(pq_niter),
    )

    start = time.perf_counter()
    index.train(transformed_items)
    pq_train_seconds = float(
        time.perf_counter() - start
    )
    if not index.is_trained:
        raise RuntimeError("PQ training failed")

    start = time.perf_counter()
    index.add(transformed_items)
    pq_add_seconds = float(
        time.perf_counter() - start
    )
    if int(index.ntotal) != int(items.shape[0]):
        raise RuntimeError("PQ item count mismatch")

    start = time.perf_counter()
    reconstructed_items = reconstruct_pq_items(
        index,
        transformed_items,
    )
    decode_seconds = float(
        time.perf_counter() - start
    )

    serialized_index = faiss.serialize_index(index)
    serialized_index_bytes = int(
        np.asarray(serialized_index).nbytes
    )

    theoretical_opq_bytes = int(
        dimension * dimension * 4
        + dimension * 4
    )
    opq_matrix_bytes = (
        _serialize_vector_transform_bytes(
            opq,
            theoretical_bytes=theoretical_opq_bytes,
        )
    )

    metadata = {
        "dimension": dimension,
        "subvector_dim": int(subvector_dim),
        "subquantizers": int(subquantizers),
        "nbits": int(nbits),
        "code_bytes_per_item": int(index.code_size),
        "raw_codes_bytes": int(
            int(index.ntotal) * int(index.code_size)
        ),
        "serialized_pq_index_bytes":
            serialized_index_bytes,
        "opq_matrix_bytes": int(opq_matrix_bytes),
        "serialized_system_bytes": int(
            serialized_index_bytes
            + opq_matrix_bytes
        ),
        "opq_train_seconds": opq_train_seconds,
        "rotation_apply_seconds": transform_seconds,
        "pq_train_seconds": pq_train_seconds,
        "pq_add_seconds": pq_add_seconds,
        "decode_seconds": decode_seconds,
        "training_seed": int(training_seed),
        "opq_niter": int(opq_niter),
        "pq_niter": int(pq_niter),
        "rotation_score_audit": rotation_audit,
    }

    return {
        "opq": opq,
        "index": index,
        "transformed_users": transformed_users,
        "transformed_items": transformed_items,
        "reconstructed_items": reconstructed_items,
        "metadata": metadata,
        "_opq_training_pq": opq_training_pq,
    }


def run_selftest() -> None:
    import faiss

    rng = np.random.default_rng(20260728)
    items = rng.normal(
        size=(12000, 32)
    ).astype(np.float32)
    users = rng.normal(
        size=(12, 32)
    ).astype(np.float32)

    result = train_opq_pq_and_decode(
        user_embeddings=users,
        item_embeddings=items,
        subvector_dim=8,
        nbits=8,
        training_seed=20260728,
        opq_niter=3,
        pq_niter=5,
    )
    index = result["index"]
    transformed_users = result[
        "transformed_users"
    ]
    reconstructed_items = result[
        "reconstructed_items"
    ]

    adc_scores, adc_indices = index.search(
        transformed_users,
        20,
    )
    dense_scores = (
        transformed_users
        @ reconstructed_items.T
    )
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
            "OPQ-PQ decoded ranking mismatch: {}".format(
                overlap
            )
        )

    print("faiss_version =", faiss.__version__)
    print(
        "rotation_relative_error =",
        result["metadata"][
            "rotation_score_audit"
        ]["relative_frobenius_error"],
    )
    print(
        "decoded_adc_top20_overlap =",
        overlap,
    )
    print("C2SIF_OPQ_PQ_SELFTEST = PASS")


def run_validation(args: argparse.Namespace) -> None:
    import faiss
    from MITRec.load_data import load_data
    import train_c2drec_stage2 as stage2_utils

    project_root = Path(args.project_root).resolve()
    datasets = parse_str_list(args.datasets)
    seeds = parse_int_list(args.seeds)
    subvector_dims = parse_int_list(
        args.subvector_dims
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

    print("=" * 120)
    print("C²SIF OPQ + PQ VALIDATION-ONLY SELECTION")
    print("=" * 120)
    print("datasets =", datasets)
    print("seeds =", seeds)
    print("subvector_dims =", subvector_dims)
    print("nbits =", args.nbits)
    print("opq_niter =", args.opq_niter)
    print("pq_niter =", args.pq_niter)
    print("quality_floor =", args.quality_floor)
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
            Dict[int, List[Dict[str, Any]]],
        ] = {
            "exact": {
                subdim: []
                for subdim in subvector_dims
            },
            "c2sif": {
                subdim: []
                for subdim in subvector_dims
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
            if (
                user_a0.shape[1]
                != int(config["teacher_dim"])
            ):
                raise ValueError(
                    "Teacher dimension mismatch"
                )

            exact_users, exact_items = (
                build_exact_embeddings(
                    user_a0,
                    item_a0,
                    user_a3,
                    item_a3,
                )
            )
            if (
                exact_users.shape[1]
                != int(config["exact_dim"])
            ):
                raise ValueError(
                    "Exact dimension mismatch"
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

                for subvector_dim in subvector_dims:
                    training_seed = (
                        int(args.faiss_seed_base)
                        + seed
                        + 1000 * int(subvector_dim)
                        + (
                            100000
                            if representation == "c2sif"
                            else 0
                        )
                    )
                    opq_result = (
                        train_opq_pq_and_decode(
                            user_embeddings=users_np,
                            item_embeddings=items_np,
                            subvector_dim=int(
                                subvector_dim
                            ),
                            nbits=int(args.nbits),
                            training_seed=training_seed,
                            opq_niter=int(
                                args.opq_niter
                            ),
                            pq_niter=int(
                                args.pq_niter
                            ),
                        )
                    )
                    transformed_users = opq_result[
                        "transformed_users"
                    ]
                    reconstructed_items = opq_result[
                        "reconstructed_items"
                    ]
                    metadata = opq_result["metadata"]

                    metrics = evaluate_embeddings(
                        stage2_utils.evaluate_embeddings,
                        transformed_users,
                        reconstructed_items,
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
                        "subvector_dim":
                            int(subvector_dim),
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
                                        "serialized_system_bytes"
                                    ]
                                    / parent_fp32_bytes
                                ),
                            "serialized_reduction_vs_exact_fp32":
                                float(
                                    1.0
                                    - metadata[
                                        "serialized_system_bytes"
                                    ]
                                    / exact_fp32_bytes
                                ),
                        },
                    }
                    rep_rows.append(row)
                    collector[representation][
                        int(subvector_dim)
                    ].append(row)

                    print(
                        "  rep={} subdim={} code={}B "
                        "balanced={:.10f} parent_ret={:.4f}% "
                        "exact_ret={:.4f}% rotation_err={:.3e}".format(
                            representation,
                            subvector_dim,
                            metadata[
                                "code_bytes_per_item"
                            ],
                            balanced,
                            100.0 * parent_retention,
                            100.0 * exact_retention,
                            metadata[
                                "rotation_score_audit"
                            ][
                                "relative_frobenius_error"
                            ],
                        ),
                        flush=True,
                    )

                    del opq_result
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
                "opq_pq_candidates":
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

            for subvector_dim in subvector_dims:
                rows = collector[
                    representation
                ][int(subvector_dim)]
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
                serialized_system_bytes = [
                    int(
                        row["storage"][
                            "serialized_system_bytes"
                        ]
                    )
                    for row in rows
                ]
                opq_train_seconds = [
                    float(
                        row["storage"][
                            "opq_train_seconds"
                        ]
                    )
                    for row in rows
                ]
                pq_train_seconds = [
                    float(
                        row["storage"][
                            "pq_train_seconds"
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
                    "subvector_dim":
                        int(subvector_dim),
                    "code_bytes": code_bytes,
                    "balanced_score":
                        summarize(balanced_values),
                    "parent_balanced_retention":
                        summarize(parent_retentions),
                    "exact_fusion_balanced_retention":
                        summarize(exact_retentions),
                    "serialized_system_bytes":
                        summarize(
                            serialized_system_bytes
                        ),
                    "opq_train_seconds":
                        summarize(
                            opq_train_seconds
                        ),
                    "pq_train_seconds":
                        summarize(
                            pq_train_seconds
                        ),
                    "quality_floor_pass":
                        bool(
                            statistics.mean(
                                parent_retentions
                            )
                            >= float(
                                args.quality_floor
                            )
                        ),
                }
                candidate_map[
                    str(subvector_dim)
                ] = candidate
                selection_rows.append({
                    "subvector_dim":
                        int(subvector_dim),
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
                    "mean_serialized_system_bytes":
                        float(
                            statistics.mean(
                                serialized_system_bytes
                            )
                        ),
                })

            aggregate[representation] = {
                "candidates": candidate_map,
            }
            recommendations[representation] = (
                select_opq_candidate(
                    selection_rows,
                    float(args.quality_floor),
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
            "c2sif_opq_pq_validation_selection",
        "datasets": datasets,
        "seeds": seeds,
        "protocol": {
            "split": "validation",
            "test_targets_used": False,
            "labels_used_for_opq_training":
                False,
            "labels_used_for_pq_training":
                False,
            "item_catalog_used_for_training":
                True,
            "quantizer": "Faiss OPQMatrix + IndexPQ",
            "metric": "inner_product",
            "nbits": int(args.nbits),
            "candidate_subvector_dims":
                subvector_dims,
            "quality_floor":
                float(args.quality_floor),
            "selection_reference":
                "corresponding FP32 parent representation",
            "selection_rule":
                "minimum code bytes among candidates whose "
                "three-seed mean validation Balanced retention "
                "versus its FP32 parent reaches the quality floor; "
                "otherwise highest retention",
            "opq_niter": int(args.opq_niter),
            "pq_niter": int(args.pq_niter),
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

    print("\n" + "=" * 120)
    print("OPQ + PQ VALIDATION SELECTION SUMMARY")
    print("=" * 120)
    for dataset in datasets:
        for representation in (
            "exact",
            "c2sif",
        ):
            selected = results[dataset][
                "recommendation"
            ][representation]
            print(
                "{} {:5s}: subdim={} code={}B "
                "parent_retention={:.4f}% floor_met={}".format(
                    dataset,
                    representation,
                    selected[
                        "subvector_dim"
                    ],
                    selected["code_bytes"],
                    100.0
                    * selected[
                        "mean_parent_retention"
                    ],
                    selected[
                        "quality_floor_met"
                    ],
                )
            )
    print("RESULT_SAVED =", output_path)
    print(
        "C2SIF_OPQ_PQ_VALIDATION_SELECTION = PASS"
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
        "--subvector_dims",
        default="2,4",
    )
    parser.add_argument(
        "--nbits",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--quality_floor",
        type=float,
        default=0.995,
    )
    parser.add_argument(
        "--opq_niter",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--pq_niter",
        type=int,
        default=25,
    )
    parser.add_argument(
        "--faiss_seed_base",
        type=int,
        default=20260728,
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
            "sports_opq_pq_validation_highrate.json"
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
