#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One-shot final test for frozen C²SIF + SQ8 configurations.

The script:
1. verifies the frozen manifest against an explicitly supplied SHA256;
2. verifies that validation source files and upstream embedding manifests
   have not changed;
3. evaluates four systems on the test split:
   Exact Single FP32, C²SIF FP32, Exact Single SQ8, C²SIF SQ8;
4. records actual Faiss serialized index sizes;
5. benchmarks CPU Faiss search latency and QPS;
6. writes one immutable JSON result.

No model, dimension, quantizer, threshold, or seed is selected in this
script. Test results are report-only and post-test tuning is forbidden.

Python 3.8 compatible.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import statistics
import sys
import time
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
    parse_int_list,
    parse_str_list,
    resolve_path,
    sha256_file,
    to_pair_array,
)
from validate_c2sif_scalar_quantization import (
    train_scalar_quantizer_and_decode,
)


EXPECTED_SEEDS = [42, 999, 2024]
EXPECTED_DATASETS = ["sports", "baby", "clothing"]
EXPECTED_CONFIGS: Dict[str, Dict[str, int]] = {
    "sports": {
        "teacher_dimension": 192,
        "exact_dimension": 384,
        "c2sif_dimension": 288,
        "exact_code_bytes": 384,
        "c2sif_code_bytes": 288,
    },
    "baby": {
        "teacher_dimension": 256,
        "exact_dimension": 512,
        "c2sif_dimension": 320,
        "exact_code_bytes": 512,
        "c2sif_code_bytes": 320,
    },
    "clothing": {
        "teacher_dimension": 256,
        "exact_dimension": 512,
        "c2sif_dimension": 384,
        "exact_code_bytes": 512,
        "c2sif_code_bytes": 384,
    },
}
METHODS = (
    "exact_fp32",
    "c2sif_fp32",
    "exact_sq8",
    "c2sif_sq8",
)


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


def validate_frozen_dataset(
    manifest: Mapping[str, Any],
    dataset: str,
) -> Dict[str, Any]:
    dataset = str(dataset).lower()
    if dataset not in EXPECTED_CONFIGS:
        raise ValueError(
            "Unsupported frozen dataset: {}".format(dataset)
        )
    if dataset not in manifest.get("datasets", {}):
        raise ValueError(
            "Dataset missing from frozen manifest: {}".format(
                dataset
            )
        )

    expected = EXPECTED_CONFIGS[dataset]
    row = dict(manifest["datasets"][dataset])

    for key in (
        "teacher_dimension",
        "exact_dimension",
        "c2sif_dimension",
    ):
        if int(row[key]) != int(expected[key]):
            raise ValueError(
                "{} {} mismatch: got {}, expected {}".format(
                    dataset,
                    key,
                    row[key],
                    expected[key],
                )
            )

    for representation, code_key, dim_key in (
        (
            "exact",
            "exact_code_bytes",
            "exact_dimension",
        ),
        (
            "c2sif",
            "c2sif_code_bytes",
            "c2sif_dimension",
        ),
    ):
        choice = row[representation]
        if choice["quantizer"] != "8bit":
            raise ValueError(
                "{} {} quantizer is not SQ8".format(
                    dataset,
                    representation,
                )
            )
        if (
            choice["faiss_quantizer_type"]
            != "QT_8bit"
        ):
            raise ValueError(
                "{} {} Faiss type mismatch".format(
                    dataset,
                    representation,
                )
            )
        if choice["metric"] != "inner_product":
            raise ValueError(
                "{} {} metric mismatch".format(
                    dataset,
                    representation,
                )
            )
        if int(choice["target_dimension"]) != int(
            expected[dim_key]
        ):
            raise ValueError(
                "{} {} target dimension mismatch".format(
                    dataset,
                    representation,
                )
            )
        if int(choice["code_bytes_per_item"]) != int(
            expected[code_key]
        ):
            raise ValueError(
                "{} {} code bytes mismatch".format(
                    dataset,
                    representation,
                )
            )
        if choice["both_floors_met"] is not True:
            raise ValueError(
                "{} {} did not meet frozen floors".format(
                    dataset,
                    representation,
                )
            )

    return row


def load_frozen_manifest(
    manifest_path: Path,
    expected_sha256: str,
    verify_source_files: bool = True,
) -> Tuple[Dict[str, Any], str]:
    manifest_path = Path(manifest_path).resolve()
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)

    expected_sha256 = str(expected_sha256).strip().lower()
    if len(expected_sha256) != 64:
        raise ValueError(
            "Expected manifest SHA256 must contain 64 hex characters"
        )
    try:
        int(expected_sha256, 16)
    except ValueError as error:
        raise ValueError(
            "Expected manifest SHA256 is not hexadecimal"
        ) from error

    actual_sha256 = sha256_file(manifest_path)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            "Frozen manifest SHA256 mismatch: got {}, expected {}".format(
                actual_sha256,
                expected_sha256,
            )
        )

    with manifest_path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        manifest = json.load(handle)

    if manifest.get("artifact_type") != (
        "c2sif_scalar_quantization_frozen_manifest"
    ):
        raise ValueError("Unexpected frozen artifact type")
    if manifest.get("status") != (
        "FROZEN_BEFORE_FINAL_TEST"
    ):
        raise ValueError("Manifest is not pre-test frozen")
    if manifest.get("protocol_version") != (
        "c2sif-sq8-final-test-v1"
    ):
        raise ValueError("Frozen protocol version mismatch")
    if list(manifest.get("seeds", [])) != EXPECTED_SEEDS:
        raise ValueError("Frozen seed list mismatch")
    if manifest.get("selection_split") != "validation":
        raise ValueError("Selection split was not validation")
    if (
        manifest.get(
            "test_targets_used_for_selection"
        )
        is not False
    ):
        raise ValueError(
            "Test targets were used during selection"
        )

    test_execution = manifest.get(
        "test_execution",
        {},
    )
    if test_execution.get("executed") is not False:
        raise ValueError(
            "Frozen manifest is already marked as tested"
        )
    if (
        test_execution.get("test_metrics_present")
        is not False
    ):
        raise ValueError(
            "Frozen manifest already contains test metrics"
        )
    if (
        test_execution.get("post_test_tuning_allowed")
        is not False
    ):
        raise ValueError(
            "Frozen manifest allows post-test tuning"
        )

    frozen_dataset_names = set(
        manifest.get("datasets", {}).keys()
    )
    if frozen_dataset_names != set(EXPECTED_DATASETS):
        raise ValueError(
            "Frozen dataset content mismatch: got {}, expected {}".format(
                sorted(frozen_dataset_names),
                sorted(EXPECTED_DATASETS),
            )
        )
    for dataset in EXPECTED_DATASETS:
        validate_frozen_dataset(
            manifest,
            dataset,
        )

    if verify_source_files:
        for source_name, source_row in manifest[
            "validation_sources"
        ].items():
            source_path = Path(
                source_row["path"]
            ).resolve()
            if not source_path.exists():
                raise FileNotFoundError(source_path)
            actual_source_hash = sha256_file(
                source_path
            )
            if (
                actual_source_hash
                != source_row["sha256"]
            ):
                raise ValueError(
                    "Validation source {} changed: {}".format(
                        source_name,
                        source_path,
                    )
                )

        verified_upstream = set()
        for dataset in EXPECTED_DATASETS:
            upstream = manifest["datasets"][dataset][
                "upstream_embedding_manifest"
            ]
            upstream_path = Path(
                upstream["path"]
            ).resolve()
            key = (
                str(upstream_path),
                str(upstream["sha256"]),
            )
            if key in verified_upstream:
                continue
            if not upstream_path.exists():
                raise FileNotFoundError(upstream_path)
            if (
                sha256_file(upstream_path)
                != upstream["sha256"]
            ):
                raise ValueError(
                    "Upstream embedding manifest changed: {}".format(
                        upstream_path
                    )
                )
            verified_upstream.add(key)

    return manifest, actual_sha256


def build_test_protocol(
    train_pairs: Any,
    validation_pairs: Any,
    test_pairs: Any,
    num_users: int,
    num_items: int,
) -> Tuple[
    Dict[int, List[int]],
    Dict[int, List[int]],
]:
    targets = build_user_item_dict(
        test_pairs,
        num_users,
        num_items,
    )
    masks = build_mask_dict(
        [train_pairs, validation_pairs],
        num_users,
        num_items,
    )
    assert_disjoint(targets, masks)
    return targets, masks


def make_flat_index(
    item_embeddings: np.ndarray,
) -> Any:
    import faiss

    items = np.ascontiguousarray(
        np.asarray(item_embeddings, dtype=np.float32)
    )
    index = faiss.IndexFlatIP(
        int(items.shape[1])
    )
    index.add(items)
    if int(index.ntotal) != int(items.shape[0]):
        raise RuntimeError(
            "IndexFlatIP item count mismatch"
        )
    return index


def serialized_index_bytes(index: Any) -> int:
    import faiss

    serialized = faiss.serialize_index(index)
    return int(np.asarray(serialized).nbytes)


def fixed_query_ids(
    num_users: int,
    max_batch_size: int,
    seed: int,
) -> np.ndarray:
    num_users = int(num_users)
    max_batch_size = int(max_batch_size)
    if num_users <= 0 or max_batch_size <= 0:
        raise ValueError("Invalid query sampling size")
    rng = np.random.default_rng(int(seed))
    if num_users >= max_batch_size:
        ids = rng.choice(
            num_users,
            size=max_batch_size,
            replace=False,
        )
    else:
        base = rng.permutation(num_users)
        repeats = int(
            np.ceil(max_batch_size / num_users)
        )
        ids = np.tile(base, repeats)[
            :max_batch_size
        ]
    return np.asarray(ids, dtype=np.int64)


def benchmark_faiss_index(
    index: Any,
    user_embeddings: np.ndarray,
    query_ids: np.ndarray,
    batch_sizes: Sequence[int],
    topk: int,
    warmup: int,
    repeats: int,
) -> Dict[str, Any]:
    users = np.ascontiguousarray(
        np.asarray(user_embeddings, dtype=np.float32)
    )
    query_ids = np.asarray(
        query_ids,
        dtype=np.int64,
    )
    result: Dict[str, Any] = {}

    for batch_size in batch_sizes:
        batch_size = int(batch_size)
        if batch_size > len(query_ids):
            raise ValueError(
                "query_ids shorter than batch size"
            )
        queries = np.ascontiguousarray(
            users[query_ids[:batch_size]],
            dtype=np.float32,
        )

        for _ in range(int(warmup)):
            scores, indices = index.search(
                queries,
                int(topk),
            )
            if scores.shape != (
                batch_size,
                int(topk),
            ):
                raise RuntimeError(
                    "Unexpected Faiss score shape"
                )
            if indices.shape != (
                batch_size,
                int(topk),
            ):
                raise RuntimeError(
                    "Unexpected Faiss index shape"
                )

        elapsed: List[float] = []
        for _ in range(int(repeats)):
            start = time.perf_counter()
            scores, indices = index.search(
                queries,
                int(topk),
            )
            elapsed.append(
                float(time.perf_counter() - start)
            )

        qps_values = [
            float(batch_size / seconds)
            for seconds in elapsed
        ]
        latency = summarize(elapsed)
        qps = summarize(qps_values)
        result[str(batch_size)] = {
            "batch_size": batch_size,
            "topk": int(topk),
            "warmup": int(warmup),
            "repeats": int(repeats),
            "latency_seconds": latency,
            "latency_ms": {
                key: (
                    float(value * 1000.0)
                    if key != "values"
                    else [
                        float(item * 1000.0)
                        for item in value
                    ]
                )
                for key, value in latency.items()
            },
            "qps": qps,
        }

    return result


def adc_decode_overlap(
    index: Any,
    user_embeddings: np.ndarray,
    reconstructed_items: np.ndarray,
    query_ids: np.ndarray,
    topk: int = 20,
    max_queries: int = 64,
) -> float:
    users = np.ascontiguousarray(
        np.asarray(user_embeddings, dtype=np.float32)
    )
    items = np.ascontiguousarray(
        np.asarray(
            reconstructed_items,
            dtype=np.float32,
        )
    )
    count = min(
        int(max_queries),
        int(len(query_ids)),
    )
    queries = np.ascontiguousarray(
        users[query_ids[:count]],
        dtype=np.float32,
    )
    _, adc_indices = index.search(
        queries,
        int(topk),
    )
    dense_scores = queries @ items.T
    dense_indices = np.argsort(
        -dense_scores,
        axis=1,
    )[:, : int(topk)]
    overlaps = [
        len(
            set(adc_indices[row].tolist()).intersection(
                dense_indices[row].tolist()
            )
        )
        / float(topk)
        for row in range(count)
    ]
    return float(statistics.mean(overlaps))


def aggregate_metrics(
    per_seed: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    output: Dict[str, Any] = {
        "metrics": {},
        "retention": {},
        "storage": {},
        "latency": {},
    }

    for method in METHODS:
        output["metrics"][method] = {}
        for metric in METRICS:
            values = [
                float(
                    row["test_metrics"][method][
                        metric
                    ]
                )
                for row in per_seed
            ]
            output["metrics"][method][
                metric
            ] = summarize(values)

    retention_keys = (
        "c2sif_fp32_vs_exact_fp32",
        "exact_sq8_vs_exact_fp32",
        "c2sif_sq8_vs_c2sif_fp32",
        "c2sif_sq8_vs_exact_fp32",
    )
    for key in retention_keys:
        output["retention"][key] = summarize([
            float(row["retention"][key])
            for row in per_seed
        ])

    for method in METHODS:
        output["storage"][method] = {}
        for key in (
            "serialized_index_bytes",
            "raw_item_storage_bytes",
            "code_bytes_per_item",
            "serialized_reduction_vs_exact_fp32",
            "raw_reduction_vs_exact_fp32",
        ):
            output["storage"][method][key] = summarize([
                float(row["storage"][method][key])
                for row in per_seed
            ])

    batch_sizes = list(
        per_seed[0]["latency"][METHODS[0]].keys()
    )
    for method in METHODS:
        output["latency"][method] = {}
        for batch_size in batch_sizes:
            median_latency = [
                float(
                    row["latency"][method][
                        batch_size
                    ]["latency_seconds"]["median"]
                )
                for row in per_seed
            ]
            median_qps = [
                float(
                    row["latency"][method][
                        batch_size
                    ]["qps"]["median"]
                )
                for row in per_seed
            ]
            output["latency"][method][
                batch_size
            ] = {
                "seed_median_latency_seconds":
                    summarize(median_latency),
                "seed_median_qps":
                    summarize(median_qps),
            }

    return output


def run_selftest() -> None:
    train = np.asarray(
        [[0, 1], [0, 2], [1, 3]],
        dtype=np.int64,
    )
    validation = np.asarray(
        [[0, 4], [1, 5]],
        dtype=np.int64,
    )
    test = np.asarray(
        [[0, 6], [1, 7]],
        dtype=np.int64,
    )
    targets, masks = build_test_protocol(
        train,
        validation,
        test,
        num_users=3,
        num_items=9,
    )
    assert targets[0] == [6]
    assert masks[0] == [1, 2, 4]
    assert summarize([1.0, 2.0, 3.0])[
        "mean"
    ] == 2.0
    print("C2SIF_SCALAR_FINAL_TEST_SELFTEST = PASS")


def run_final_test(args: argparse.Namespace) -> None:
    import faiss
    from MITRec.load_data import load_data
    import train_c2drec_stage2 as stage2_utils

    project_root = Path(args.project_root).resolve()
    manifest_path = resolve_path(
        args.frozen_manifest,
        project_root,
        must_exist=True,
    )
    manifest, manifest_sha256 = (
        load_frozen_manifest(
            manifest_path,
            expected_sha256=(
                args.expected_manifest_sha256
            ),
            verify_source_files=True,
        )
    )

    datasets = parse_str_list(args.datasets)
    seeds = parse_int_list(args.seeds)
    batch_sizes = parse_int_list(
        args.latency_batch_sizes
    )

    if datasets != EXPECTED_DATASETS:
        raise ValueError(
            "Formal final test requires datasets {}".format(
                EXPECTED_DATASETS
            )
        )
    if seeds != EXPECTED_SEEDS:
        raise ValueError(
            "Formal final test requires seeds {}".format(
                EXPECTED_SEEDS
            )
        )
    if int(args.latency_topk) != 20:
        raise ValueError(
            "Formal latency protocol requires topk=20"
        )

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
            "{} already exists; final test results must "
            "never be silently overwritten".format(
                output_path
            )
        )

    faiss.omp_set_num_threads(
        int(args.faiss_threads)
    )
    torch.set_num_threads(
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

    print("=" * 128)
    print("C²SIF + SQ8 FROZEN ONE-SHOT FINAL TEST")
    print("=" * 128)
    print("manifest =", manifest_path)
    print(
        "manifest_sha256 =",
        manifest_sha256,
    )
    print("datasets =", datasets)
    print("seeds =", seeds)
    print("eval_device =", eval_device)
    print(
        "faiss_threads =",
        args.faiss_threads,
    )
    print(
        "latency_batch_sizes =",
        batch_sizes,
    )
    print(
        "latency_warmup =",
        args.latency_warmup,
    )
    print(
        "latency_repeats =",
        args.latency_repeats,
    )
    print(
        "POST_TEST_TUNING_ALLOWED = False",
        flush=True,
    )

    dataset_results: Dict[str, Any] = {}

    for dataset in datasets:
        frozen = validate_frozen_dataset(
            manifest,
            dataset,
        )
        _, seed_rows = load_seed_rows(
            project_root,
            dataset,
        )

        loaded = load_data(dataset)
        train_pairs = to_pair_array(loaded[0])
        validation_pairs = to_pair_array(
            loaded[1]
        )
        test_pairs = to_pair_array(loaded[2])
        num_users = int(loaded[9])
        num_items = int(loaded[10])

        test_targets, test_masks = (
            build_test_protocol(
                train_pairs,
                validation_pairs,
                test_pairs,
                num_users,
                num_items,
            )
        )

        print("\n" + "=" * 128)
        print("DATASET =", dataset.upper())
        print("=" * 128)
        print(
            "users={} items={} train={} validation={} test={}".format(
                num_users,
                num_items,
                len(train_pairs),
                len(validation_pairs),
                len(test_pairs),
            ),
            flush=True,
        )

        per_seed: List[Dict[str, Any]] = []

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
            if int(user_a0.shape[1]) != int(
                frozen["teacher_dimension"]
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
            if int(exact_users.shape[1]) != int(
                frozen["exact_dimension"]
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
                    int(
                        frozen[
                            "c2sif_dimension"
                        ]
                    ),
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

            exact_sq8 = (
                train_scalar_quantizer_and_decode(
                    item_embeddings=exact_items,
                    quantizer="8bit",
                )
            )
            c2sif_sq8 = (
                train_scalar_quantizer_and_decode(
                    item_embeddings=c2sif_items,
                    quantizer="8bit",
                )
            )

            if (
                exact_sq8["metadata"][
                    "code_bytes_per_item"
                ]
                != frozen["exact"][
                    "code_bytes_per_item"
                ]
            ):
                raise RuntimeError(
                    "Exact SQ8 code size differs from frozen manifest"
                )
            if (
                c2sif_sq8["metadata"][
                    "code_bytes_per_item"
                ]
                != frozen["c2sif"][
                    "code_bytes_per_item"
                ]
            ):
                raise RuntimeError(
                    "C²SIF SQ8 code size differs from frozen manifest"
                )

            representations = {
                "exact_fp32": (
                    exact_users,
                    exact_items,
                ),
                "c2sif_fp32": (
                    c2sif_users,
                    c2sif_items,
                ),
                "exact_sq8": (
                    exact_users,
                    exact_sq8[
                        "reconstructed_items"
                    ],
                ),
                "c2sif_sq8": (
                    c2sif_users,
                    c2sif_sq8[
                        "reconstructed_items"
                    ],
                ),
            }

            test_metrics: Dict[str, Any] = {}
            for method in METHODS:
                users_np, items_np = (
                    representations[method]
                )
                test_metrics[method] = (
                    evaluate_embeddings(
                        stage2_utils.evaluate_embeddings,
                        users_np,
                        items_np,
                        test_targets,
                        test_masks,
                        eval_device,
                        args.eval_batch_size,
                    )
                )
                print(
                    "  {:12s} Balanced={:.10f}".format(
                        method,
                        test_metrics[method][
                            "balanced_score"
                        ],
                    ),
                    flush=True,
                )

            exact_balanced = float(
                test_metrics["exact_fp32"][
                    "balanced_score"
                ]
            )
            c2sif_balanced = float(
                test_metrics["c2sif_fp32"][
                    "balanced_score"
                ]
            )
            exact_sq8_balanced = float(
                test_metrics["exact_sq8"][
                    "balanced_score"
                ]
            )
            c2sif_sq8_balanced = float(
                test_metrics["c2sif_sq8"][
                    "balanced_score"
                ]
            )
            retention = {
                "c2sif_fp32_vs_exact_fp32":
                    float(
                        c2sif_balanced
                        / exact_balanced
                    ),
                "exact_sq8_vs_exact_fp32":
                    float(
                        exact_sq8_balanced
                        / exact_balanced
                    ),
                "c2sif_sq8_vs_c2sif_fp32":
                    float(
                        c2sif_sq8_balanced
                        / c2sif_balanced
                    ),
                "c2sif_sq8_vs_exact_fp32":
                    float(
                        c2sif_sq8_balanced
                        / exact_balanced
                    ),
            }

            exact_flat = make_flat_index(
                exact_items
            )
            c2sif_flat = make_flat_index(
                c2sif_items
            )
            indexes = {
                "exact_fp32": exact_flat,
                "c2sif_fp32": c2sif_flat,
                "exact_sq8": exact_sq8["index"],
                "c2sif_sq8": c2sif_sq8["index"],
            }

            exact_fp32_serialized = (
                serialized_index_bytes(
                    exact_flat
                )
            )
            method_items = {
                "exact_fp32": exact_items,
                "c2sif_fp32": c2sif_items,
                "exact_sq8": exact_sq8[
                    "reconstructed_items"
                ],
                "c2sif_sq8": c2sif_sq8[
                    "reconstructed_items"
                ],
            }
            code_bytes = {
                "exact_fp32":
                    int(exact_items.shape[1] * 4),
                "c2sif_fp32":
                    int(c2sif_items.shape[1] * 4),
                "exact_sq8":
                    int(
                        exact_sq8["metadata"][
                            "code_bytes_per_item"
                        ]
                    ),
                "c2sif_sq8":
                    int(
                        c2sif_sq8["metadata"][
                            "code_bytes_per_item"
                        ]
                    ),
            }
            storage: Dict[str, Any] = {}
            for method in METHODS:
                index_bytes = (
                    serialized_index_bytes(
                        indexes[method]
                    )
                )
                raw_bytes = int(
                    num_items * code_bytes[method]
                )
                storage[method] = {
                    "code_bytes_per_item":
                        int(code_bytes[method]),
                    "raw_item_storage_bytes":
                        raw_bytes,
                    "serialized_index_bytes":
                        index_bytes,
                    "raw_reduction_vs_exact_fp32":
                        float(
                            1.0
                            - raw_bytes
                            / (
                                num_items
                                * int(
                                    exact_items.shape[1]
                                )
                                * 4
                            )
                        ),
                    "serialized_reduction_vs_exact_fp32":
                        float(
                            1.0
                            - index_bytes
                            / exact_fp32_serialized
                        ),
                }

            query_ids = fixed_query_ids(
                num_users=num_users,
                max_batch_size=max(batch_sizes),
                seed=(
                    int(
                        args.latency_query_seed_base
                    )
                    + seed
                ),
            )
            query_arrays = {
                "exact_fp32": exact_users,
                "c2sif_fp32": c2sif_users,
                "exact_sq8": exact_users,
                "c2sif_sq8": c2sif_users,
            }
            latency: Dict[str, Any] = {}
            for method in METHODS:
                latency[method] = (
                    benchmark_faiss_index(
                        indexes[method],
                        query_arrays[method],
                        query_ids,
                        batch_sizes,
                        topk=args.latency_topk,
                        warmup=args.latency_warmup,
                        repeats=args.latency_repeats,
                    )
                )
                bmax = str(max(batch_sizes))
                print(
                    "  {:12s} batch={} median={:.4f}ms QPS={:.2f}".format(
                        method,
                        bmax,
                        latency[method][bmax][
                            "latency_ms"
                        ]["median"],
                        latency[method][bmax][
                            "qps"
                        ]["median"],
                    ),
                    flush=True,
                )

            adc_audit = {
                "exact_sq8_top20_overlap":
                    adc_decode_overlap(
                        exact_sq8["index"],
                        exact_users,
                        exact_sq8[
                            "reconstructed_items"
                        ],
                        query_ids,
                    ),
                "c2sif_sq8_top20_overlap":
                    adc_decode_overlap(
                        c2sif_sq8["index"],
                        c2sif_users,
                        c2sif_sq8[
                            "reconstructed_items"
                        ],
                        query_ids,
                    ),
            }
            if min(adc_audit.values()) < 0.99:
                raise RuntimeError(
                    "ADC/decode audit failed: {}".format(
                        adc_audit
                    )
                )

            per_seed.append({
                "seed": seed,
                "paths": {
                    "a0_path": str(a0_path),
                    "a3_path": str(a3_path),
                },
                "dimensions": {
                    "teacher_dimension":
                        int(
                            frozen[
                                "teacher_dimension"
                            ]
                        ),
                    "exact_dimension":
                        int(
                            frozen[
                                "exact_dimension"
                            ]
                        ),
                    "c2sif_dimension":
                        int(
                            frozen[
                                "c2sif_dimension"
                            ]
                        ),
                    "num_users": num_users,
                    "num_items": num_items,
                },
                "test_metrics": test_metrics,
                "retention": retention,
                "storage": storage,
                "latency": latency,
                "adc_decode_audit":
                    adc_audit,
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
                exact_sq8,
                c2sif_sq8,
                exact_flat,
                c2sif_flat,
                indexes,
                representations,
            )
            gc.collect()
            if eval_device.type == "cuda":
                torch.cuda.empty_cache()

        aggregate = aggregate_metrics(per_seed)
        dataset_results[dataset] = {
            "frozen_configuration": frozen,
            "data_audit": {
                "num_users": num_users,
                "num_items": num_items,
                "train_rows": int(
                    len(train_pairs)
                ),
                "validation_rows": int(
                    len(validation_pairs)
                ),
                "test_rows": int(
                    len(test_pairs)
                ),
                "test_masks_include":
                    ["train", "validation"],
                "test_targets_used_after_freeze":
                    True,
                "post_test_selection_or_tuning":
                    False,
            },
            "per_seed": per_seed,
            "aggregate": aggregate,
        }

        print("\n{} FINAL AGGREGATE".format(
            dataset.upper()
        ))
        for method in METHODS:
            balanced = aggregate["metrics"][
                method
            ]["balanced_score"]
            print(
                "  {:12s} Balanced={:.10f} ± {:.10f}".format(
                    method,
                    balanced["mean"],
                    balanced["std"],
                )
            )
        end_to_end = aggregate["retention"][
            "c2sif_sq8_vs_exact_fp32"
        ]
        print(
            "  C²SIF+SQ8 / Exact FP32 = {:.4f}%".format(
                100.0 * end_to_end["mean"]
            )
        )

    report = {
        "artifact_type":
            "c2sif_scalar_quantization_final_test",
        "status": "FINAL_TEST_EXECUTED",
        "protocol_version":
            "c2sif-sq8-final-test-v1",
        "frozen_manifest": {
            "path": str(manifest_path),
            "sha256": manifest_sha256,
        },
        "datasets": datasets,
        "seeds": seeds,
        "methods": list(METHODS),
        "protocol": {
            "selection_split": "validation",
            "test_split_used_only_after_freeze":
                True,
            "post_test_tuning_allowed": False,
            "test_mask":
                "train plus validation interactions",
            "test_targets": "test interactions",
            "evaluation_device":
                str(eval_device),
            "evaluation_batch_size":
                int(args.eval_batch_size),
            "faiss_search_device": "cpu",
            "faiss_threads":
                int(args.faiss_threads),
            "latency_batch_sizes":
                batch_sizes,
            "latency_topk":
                int(args.latency_topk),
            "latency_warmup":
                int(args.latency_warmup),
            "latency_repeats":
                int(args.latency_repeats),
            "latency_scope":
                "Faiss index.search only; excludes index build, "
                "embedding construction, transfer, masks, and I/O",
            "latency_query_seed_base":
                int(
                    args.latency_query_seed_base
                ),
            "quantizer":
                "Faiss IndexScalarQuantizer QT_8bit",
            "quantizer_metric":
                "inner_product",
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
            "cpu_count": os.cpu_count(),
            "cuda_available":
                bool(torch.cuda.is_available()),
            "gpu_name": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None
            ),
        },
        "results": dataset_results,
    }

    temporary_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )
    temporary_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(output_path)

    output_hash = sha256_file(output_path)

    print("\n" + "=" * 128)
    print("C²SIF + SQ8 FINAL TEST COMPLETE")
    print("=" * 128)
    print("RESULT_SAVED =", output_path)
    print("RESULT_SHA256 =", output_hash)
    print("POST_TEST_TUNING_ALLOWED = False")
    print("C2SIF_SCALAR_FINAL_TEST = PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("selftest", "final_test"),
        default="selftest",
    )
    parser.add_argument(
        "--project_root",
        default=".",
    )
    parser.add_argument(
        "--frozen_manifest",
        default=(
            "formal_c2sif_pq_results/"
            "frozen_scalar_quantization_before_final_test.json"
        ),
    )
    parser.add_argument(
        "--expected_manifest_sha256",
        default=None,
    )
    parser.add_argument(
        "--datasets",
        default="sports,baby,clothing",
    )
    parser.add_argument(
        "--seeds",
        default="42,999,2024",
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
        "--latency_batch_sizes",
        default="1,64,256,1024",
    )
    parser.add_argument(
        "--latency_topk",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--latency_warmup",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--latency_repeats",
        type=int,
        default=30,
    )
    parser.add_argument(
        "--latency_query_seed_base",
        type=int,
        default=20260730,
    )
    parser.add_argument(
        "--output",
        default=(
            "formal_c2sif_pq_results/"
            "c2sif_scalar_quantization_final_test.json"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )
    args = parser.parse_args()

    if args.mode == "selftest":
        run_selftest()
        return

    if not args.expected_manifest_sha256:
        raise ValueError(
            "--expected_manifest_sha256 is required "
            "for final_test mode"
        )
    run_final_test(args)


if __name__ == "__main__":
    main()
