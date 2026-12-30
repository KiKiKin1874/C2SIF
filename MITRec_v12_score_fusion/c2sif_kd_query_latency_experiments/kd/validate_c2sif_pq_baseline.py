#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validation-only Product Quantization study for C²SIF.

For each frozen dataset/seed, this script compares:
- Exact Single FP32
- C²SIF FP32
- Exact Single + IndexPQ
- C²SIF + IndexPQ

PQ subvector dimensions are selected only from validation data. Test targets
are not used. The script uses Faiss CPU IndexPQ with inner-product distance.

Python 3.8 compatible.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch


DATASET_CONFIGS: Dict[str, Dict[str, int]] = {
    "sports": {
        "teacher_dim": 192,
        "exact_dim": 384,
        "c2sif_dim": 288,
    },
    "baby": {
        "teacher_dim": 256,
        "exact_dim": 512,
        "c2sif_dim": 320,
    },
    "clothing": {
        "teacher_dim": 256,
        "exact_dim": 512,
        "c2sif_dim": 384,
    },
}
EXPECTED_SEEDS = [42, 999, 2024]
METRICS = (
    "recall@10",
    "recall@20",
    "ndcg@10",
    "ndcg@20",
    "balanced_score",
)


def validate_dataset_config(dataset: str) -> Dict[str, int]:
    dataset = dataset.lower()
    if dataset not in DATASET_CONFIGS:
        raise ValueError("Unsupported dataset: {}".format(dataset))
    return dict(DATASET_CONFIGS[dataset])


def parse_str_list(raw: str) -> List[str]:
    values: List[str] = []
    for token in raw.split(","):
        token = token.strip().lower()
        if token and token not in values:
            values.append(token)
    if not values:
        raise ValueError("No string values supplied")
    return values


def parse_int_list(raw: str) -> List[int]:
    values: List[int] = []
    for token in raw.split(","):
        token = token.strip()
        if token:
            value = int(token)
            if value not in values:
                values.append(value)
    if not values:
        raise ValueError("No integer values supplied")
    return values


def resolve_path(
    raw_path: str,
    project_root: Path,
    must_exist: bool = True,
) -> Path:
    path = Path(raw_path)
    if not path.is_absolute():
        path = project_root / path
    path = path.resolve()
    if must_exist and not path.exists():
        raise FileNotFoundError(path)
    return path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def to_pair_array(values: Any) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 2 or array.shape[1] < 2:
        raise ValueError(
            "Interaction array must have shape [N, >=2]"
        )
    return np.ascontiguousarray(
        array[:, :2],
        dtype=np.int64,
    )


def build_user_item_dict(
    pairs: Any,
    num_users: int,
    num_items: int,
) -> Dict[int, List[int]]:
    array = to_pair_array(pairs)
    result: Dict[int, set] = {
        user: set() for user in range(int(num_users))
    }
    for user_raw, item_raw in array:
        user = int(user_raw)
        item = int(item_raw)
        if not 0 <= user < int(num_users):
            raise ValueError("User ID outside range")
        if not 0 <= item < int(num_items):
            raise ValueError("Item ID outside range")
        result[user].add(item)
    return {
        user: sorted(items)
        for user, items in result.items()
    }


def build_mask_dict(
    pair_groups: Sequence[Any],
    num_users: int,
    num_items: int,
) -> Dict[int, List[int]]:
    result: Dict[int, set] = {
        user: set() for user in range(int(num_users))
    }
    for pairs in pair_groups:
        array = to_pair_array(pairs)
        for user_raw, item_raw in array:
            user = int(user_raw)
            item = int(item_raw)
            if not 0 <= user < int(num_users):
                raise ValueError("User ID outside range")
            if not 0 <= item < int(num_items):
                raise ValueError("Item ID outside range")
            result[user].add(item)
    return {
        user: sorted(items)
        for user, items in result.items()
    }


def assert_disjoint(
    targets: Mapping[int, Sequence[int]],
    masks: Mapping[int, Sequence[int]],
) -> None:
    overlap = 0
    for user, target_items in targets.items():
        overlap += len(
            set(target_items).intersection(
                masks.get(user, [])
            )
        )
    if overlap:
        raise ValueError(
            "Validation targets overlap masks in {} entries".format(
                overlap
            )
        )


def build_exact_embeddings(
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    user_a3: np.ndarray,
    item_a3: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    user_a0 = np.ascontiguousarray(
        np.asarray(user_a0, dtype=np.float32)
    )
    item_a0 = np.ascontiguousarray(
        np.asarray(item_a0, dtype=np.float32)
    )
    user_a3 = np.ascontiguousarray(
        np.asarray(user_a3, dtype=np.float32)
    )
    item_a3 = np.ascontiguousarray(
        np.asarray(item_a3, dtype=np.float32)
    )
    if user_a0.shape != user_a3.shape:
        raise ValueError("A0/A3 user shapes differ")
    if item_a0.shape != item_a3.shape:
        raise ValueError("A0/A3 item shapes differ")
    exact_users = np.ascontiguousarray(
        np.concatenate(
            (0.5 * user_a0, 0.5 * user_a3),
            axis=1,
        ),
        dtype=np.float32,
    )
    exact_items = np.ascontiguousarray(
        np.concatenate(
            (item_a0, item_a3),
            axis=1,
        ),
        dtype=np.float32,
    )
    return exact_users, exact_items


@torch.no_grad()
def factorize_score_optimal(
    exact_users: torch.Tensor,
    exact_items: torch.Tensor,
    target_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if exact_users.ndim != 2 or exact_items.ndim != 2:
        raise ValueError("Embeddings must be 2D")
    if exact_users.shape[1] != exact_items.shape[1]:
        raise ValueError("User/item dimensions differ")
    target_dim = int(target_dim)
    exact_dim = int(exact_users.shape[1])
    if not 0 < target_dim <= exact_dim:
        raise ValueError("Invalid target dimension")

    q_user, r_user = torch.linalg.qr(
        exact_users,
        mode="reduced",
    )
    q_item, r_item = torch.linalg.qr(
        exact_items,
        mode="reduced",
    )
    core = r_user @ r_item.T
    left, singular, right_h = torch.linalg.svd(
        core,
        full_matrices=False,
    )
    root = torch.sqrt(
        torch.clamp(
            singular[:target_dim],
            min=0.0,
        )
    )
    compressed_users = q_user @ (
        left[:, :target_dim] * root
    )
    compressed_items = q_item @ (
        right_h.T[:, :target_dim] * root
    )
    return (
        compressed_users.contiguous(),
        compressed_items.contiguous(),
    )


def summarize(values: Sequence[float]) -> Dict[str, Any]:
    values = [float(value) for value in values]
    if not values:
        raise ValueError("values must not be empty")
    return {
        "mean": float(statistics.mean(values)),
        "std": float(statistics.pstdev(values)),
        "median": float(statistics.median(values)),
        "min": float(min(values)),
        "max": float(max(values)),
        "values": values,
    }


def select_pq_candidate(
    candidates: Sequence[Mapping[str, Any]],
    quality_floor: float,
) -> Dict[str, Any]:
    if not candidates:
        raise ValueError("No PQ candidates")
    normalized = [dict(row) for row in candidates]
    passing = [
        row
        for row in normalized
        if float(row["mean_parent_retention"])
        >= float(quality_floor)
    ]
    if passing:
        selected = sorted(
            passing,
            key=lambda row: (
                int(row["code_bytes"]),
                -float(row["mean_parent_retention"]),
                -int(row["subvector_dim"]),
            ),
        )[0]
        quality_floor_met = True
    else:
        selected = sorted(
            normalized,
            key=lambda row: (
                -float(row["mean_parent_retention"]),
                int(row["code_bytes"]),
            ),
        )[0]
        quality_floor_met = False

    result = dict(selected)
    result["quality_floor"] = float(quality_floor)
    result["quality_floor_met"] = bool(
        quality_floor_met
    )
    result["selection_rule"] = (
        "Minimum code bytes among candidates whose "
        "three-seed mean validation Balanced retention "
        "versus the corresponding FP32 parent is at least "
        "{:.4f}; otherwise highest retention.".format(
            float(quality_floor)
        )
    )
    return result


def load_seed_rows(
    project_root: Path,
    dataset: str,
) -> Tuple[Path, List[Dict[str, Any]]]:
    dataset = dataset.lower()
    if dataset == "sports":
        manifest_path = (
            project_root
            / "formal_c2sif_final_results"
            / "sports"
            / "c2sif_three_seed_final_test.json"
        ).resolve()
        with manifest_path.open(
            "r",
            encoding="utf-8",
        ) as handle:
            data = json.load(handle)
        rows = [
            {
                "seed": int(row["seed"]),
                "a0_path": str(row["paths"]["a0_path"]),
                "a3_path": str(row["paths"]["a3_path"]),
            }
            for row in data["per_seed"]
        ]
    else:
        manifest_path = (
            project_root
            / "formal_c2sif_cross_dataset_results"
            / "baby_clothing_same_budget_ablation.json"
        ).resolve()
        with manifest_path.open(
            "r",
            encoding="utf-8",
        ) as handle:
            data = json.load(handle)
        rows = [
            {
                "seed": int(row["model_seed"]),
                "a0_path": str(row["paths"]["a0_path"]),
                "a3_path": str(row["paths"]["a3_path"]),
            }
            for row in data["results"][dataset]["per_seed"]
        ]

    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    if [row["seed"] for row in rows] != EXPECTED_SEEDS:
        raise ValueError(
            "{} seed order mismatch".format(dataset)
        )
    return manifest_path, rows


def load_embedding_pair(
    a0_path: Path,
    a3_path: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from formal_dynamic_gate_fusion_v4_complementary import (
        load_embeddings,
    )

    user_a0, item_a0 = load_embeddings(str(a0_path))
    user_a3, item_a3 = load_embeddings(str(a3_path))
    return (
        np.ascontiguousarray(
            np.asarray(user_a0, dtype=np.float32)
        ),
        np.ascontiguousarray(
            np.asarray(item_a0, dtype=np.float32)
        ),
        np.ascontiguousarray(
            np.asarray(user_a3, dtype=np.float32)
        ),
        np.ascontiguousarray(
            np.asarray(item_a3, dtype=np.float32)
        ),
    )


def make_index_pq(
    dimension: int,
    subvector_dim: int,
    nbits: int,
    training_seed: int,
    niter: int,
) -> Any:
    import faiss

    dimension = int(dimension)
    subvector_dim = int(subvector_dim)
    if dimension % subvector_dim != 0:
        raise ValueError(
            "dimension must be divisible by subvector_dim"
        )
    subquantizers = dimension // subvector_dim
    index = faiss.IndexPQ(
        dimension,
        subquantizers,
        int(nbits),
        faiss.METRIC_INNER_PRODUCT,
    )
    if hasattr(index.pq, "cp"):
        index.pq.cp.seed = int(training_seed)
        index.pq.cp.niter = int(niter)
        index.pq.cp.nredo = 1
        index.pq.cp.verbose = False
    return index


def reconstruct_pq_items(
    index: Any,
    original_items: np.ndarray,
) -> np.ndarray:
    original_items = np.ascontiguousarray(
        np.asarray(original_items, dtype=np.float32)
    )

    if hasattr(index, "sa_encode") and hasattr(
        index, "sa_decode"
    ):
        try:
            codes = index.sa_encode(original_items)
            reconstructed = index.sa_decode(codes)
            reconstructed = np.asarray(
                reconstructed,
                dtype=np.float32,
            )
            if reconstructed.shape == original_items.shape:
                return np.ascontiguousarray(reconstructed)
        except Exception:
            pass

    if hasattr(index, "pq"):
        try:
            codes = index.pq.compute_codes(original_items)
            reconstructed = index.pq.decode(codes)
            reconstructed = np.asarray(
                reconstructed,
                dtype=np.float32,
            )
            if reconstructed.shape == original_items.shape:
                return np.ascontiguousarray(reconstructed)
        except Exception:
            pass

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


def train_and_decode_pq(
    item_embeddings: np.ndarray,
    subvector_dim: int,
    nbits: int,
    training_seed: int,
    niter: int,
) -> Tuple[Any, np.ndarray, Dict[str, Any]]:
    import faiss

    items = np.ascontiguousarray(
        np.asarray(item_embeddings, dtype=np.float32)
    )
    dimension = int(items.shape[1])
    index = make_index_pq(
        dimension=dimension,
        subvector_dim=subvector_dim,
        nbits=nbits,
        training_seed=training_seed,
        niter=niter,
    )

    start = time.perf_counter()
    index.train(items)
    train_seconds = float(time.perf_counter() - start)
    if not index.is_trained:
        raise RuntimeError("IndexPQ training failed")

    start = time.perf_counter()
    index.add(items)
    add_seconds = float(time.perf_counter() - start)
    if int(index.ntotal) != int(items.shape[0]):
        raise RuntimeError("IndexPQ item count mismatch")

    start = time.perf_counter()
    reconstructed = reconstruct_pq_items(
        index,
        items,
    )
    decode_seconds = float(time.perf_counter() - start)

    serialized = faiss.serialize_index(index)
    serialized_bytes = int(
        np.asarray(serialized).nbytes
    )

    metadata = {
        "dimension": dimension,
        "subvector_dim": int(subvector_dim),
        "subquantizers": int(
            dimension // int(subvector_dim)
        ),
        "nbits": int(nbits),
        "code_bytes_per_item": int(index.code_size),
        "raw_codes_bytes": int(
            int(index.ntotal) * int(index.code_size)
        ),
        "serialized_index_bytes": serialized_bytes,
        "train_seconds": train_seconds,
        "add_seconds": add_seconds,
        "decode_seconds": decode_seconds,
        "faiss_training_seed": int(training_seed),
        "pq_niter": int(niter),
    }
    return index, reconstructed, metadata


@torch.no_grad()
def evaluate_embeddings(
    evaluator: Any,
    user_embeddings: np.ndarray,
    item_embeddings: np.ndarray,
    targets: Mapping[int, Sequence[int]],
    masks: Mapping[int, Sequence[int]],
    device: torch.device,
    batch_size: int,
) -> Dict[str, float]:
    users = torch.from_numpy(
        np.ascontiguousarray(
            user_embeddings,
            dtype=np.float32,
        )
    ).to(device)
    items = torch.from_numpy(
        np.ascontiguousarray(
            item_embeddings,
            dtype=np.float32,
        )
    ).to(device)
    metrics = evaluator(
        users,
        items,
        targets,
        masks,
        device,
        int(batch_size),
    )
    del users, items
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        metric: float(metrics[metric])
        for metric in METRICS
    }


def run_selftest() -> None:
    try:
        import faiss
    except ImportError as error:
        raise ImportError(
            "Faiss is required for the PQ selftest"
        ) from error

    rng = np.random.default_rng(20260727)
    items = rng.normal(
        size=(12000, 32)
    ).astype(np.float32)
    queries = rng.normal(
        size=(8, 32)
    ).astype(np.float32)

    index, reconstructed, metadata = train_and_decode_pq(
        item_embeddings=items,
        subvector_dim=8,
        nbits=8,
        training_seed=20260727,
        niter=5,
    )
    scores, indices = index.search(queries, 20)

    assert index.is_trained
    assert int(index.ntotal) == 12000
    assert reconstructed.shape == items.shape
    assert scores.shape == (8, 20)
    assert indices.shape == (8, 20)
    assert np.isfinite(scores).all()
    assert (indices >= 0).all()
    assert metadata["code_bytes_per_item"] == 4

    dense_scores = queries @ reconstructed.T
    dense_top = np.argsort(
        -dense_scores,
        axis=1,
    )[:, :20]
    mean_overlap = float(
        np.mean([
            len(
                set(indices[row].tolist()).intersection(
                    dense_top[row].tolist()
                )
            ) / 20.0
            for row in range(indices.shape[0])
        ])
    )
    if mean_overlap < 0.99:
        raise AssertionError(
            "Decoded-vector ranking does not match "
            "IndexPQ ADC ranking: overlap={}".format(
                mean_overlap
            )
        )

    print("faiss_version =", faiss.__version__)
    print("decoded_adc_top20_overlap =", mean_overlap)
    print("C2SIF_PQ_VALIDATION_SELFTEST = PASS")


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

    faiss.omp_set_num_threads(int(args.faiss_threads))
    if args.eval_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA evaluation requested but unavailable"
            )
        eval_device = torch.device("cuda")
    else:
        eval_device = torch.device("cpu")
        torch.set_num_threads(int(args.faiss_threads))

    print("=" * 120)
    print("C²SIF PQ VALIDATION-ONLY SELECTION")
    print("=" * 120)
    print("datasets =", datasets)
    print("seeds =", seeds)
    print("subvector_dims =", subvector_dims)
    print("nbits =", args.nbits)
    print("quality_floor =", args.quality_floor)
    print("faiss_version =", faiss.__version__)
    print("faiss_threads =", args.faiss_threads)
    print("evaluation_device =", eval_device)
    print("TEST_TARGETS_USED = False", flush=True)

    all_results: Dict[str, Any] = {}
    source_hashes: Dict[str, str] = {}

    for dataset in datasets:
        config = validate_dataset_config(dataset)
        manifest_path, seed_rows = load_seed_rows(
            project_root,
            dataset,
        )
        source_hashes[str(manifest_path)] = sha256_file(
            manifest_path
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
        collector: Dict[str, Dict[int, List[Dict[str, Any]]]] = {
            "exact": {
                subdim: [] for subdim in subvector_dims
            },
            "c2sif": {
                subdim: [] for subdim in subvector_dims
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
                    "Embedding count mismatch for {}".format(
                        dataset
                    )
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
            if exact_users.shape[1] != int(
                config["exact_dim"]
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
                parent_metrics["exact"]["balanced_score"]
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
                    if (
                        int(items_np.shape[1])
                        % int(subvector_dim)
                        != 0
                    ):
                        raise ValueError(
                            "{} dimension {} not divisible by "
                            "subvector_dim {}".format(
                                representation,
                                items_np.shape[1],
                                subvector_dim,
                            )
                        )

                    faiss_seed = (
                        int(args.faiss_seed_base)
                        + seed
                        + 1000 * subvector_dim
                        + (
                            100000
                            if representation == "c2sif"
                            else 0
                        )
                    )
                    index, reconstructed, metadata = (
                        train_and_decode_pq(
                            item_embeddings=items_np,
                            subvector_dim=subvector_dim,
                            nbits=args.nbits,
                            training_seed=faiss_seed,
                            niter=args.pq_niter,
                        )
                    )
                    pq_metrics = evaluate_embeddings(
                        stage2_utils.evaluate_embeddings,
                        users_np,
                        reconstructed,
                        validation_targets,
                        validation_masks,
                        eval_device,
                        args.eval_batch_size,
                    )
                    pq_balanced = float(
                        pq_metrics["balanced_score"]
                    )
                    row = {
                        "subvector_dim":
                            int(subvector_dim),
                        "metrics": pq_metrics,
                        "parent_fp32_metrics":
                            parent_metrics[representation],
                        "parent_balanced_retention":
                            float(
                                pq_balanced
                                / parent_balanced
                            ),
                        "exact_fusion_balanced_retention":
                            float(
                                pq_balanced
                                / exact_parent_balanced
                            ),
                        "storage": {
                            **metadata,
                            "parent_fp32_item_bytes":
                                int(
                                    items_np.size
                                    * items_np.itemsize
                                ),
                            "exact_fp32_item_bytes":
                                int(
                                    exact_items.size
                                    * exact_items.itemsize
                                ),
                            "serialized_reduction_vs_parent_fp32":
                                float(
                                    1.0
                                    - metadata[
                                        "serialized_index_bytes"
                                    ]
                                    / (
                                        items_np.size
                                        * items_np.itemsize
                                    )
                                ),
                            "serialized_reduction_vs_exact_fp32":
                                float(
                                    1.0
                                    - metadata[
                                        "serialized_index_bytes"
                                    ]
                                    / (
                                        exact_items.size
                                        * exact_items.itemsize
                                    )
                                ),
                        },
                    }
                    rep_rows.append(row)
                    collector[representation][
                        subvector_dim
                    ].append(row)
                    print(
                        "  rep={} subdim={} code={}B "
                        "balanced={:.10f} parent_ret={:.4f}% "
                        "exact_ret={:.4f}%".format(
                            representation,
                            subvector_dim,
                            metadata[
                                "code_bytes_per_item"
                            ],
                            pq_balanced,
                            100.0
                            * row[
                                "parent_balanced_retention"
                            ],
                            100.0
                            * row[
                                "exact_fusion_balanced_retention"
                            ],
                        ),
                        flush=True,
                    )
                    del index, reconstructed
                    gc.collect()

                seed_candidates[representation] = (
                    rep_rows
                )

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
                "pq_candidates": seed_candidates,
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
        selections: Dict[str, Any] = {}

        for representation in ("exact", "c2sif"):
            candidate_rows: Dict[str, Any] = {}
            selection_inputs: List[Dict[str, Any]] = []

            for subvector_dim in subvector_dims:
                rows = collector[representation][
                    subvector_dim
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
                balanced_values = [
                    float(
                        row["metrics"]["balanced_score"]
                    )
                    for row in rows
                ]
                code_bytes = int(
                    rows[0]["storage"][
                        "code_bytes_per_item"
                    ]
                )
                serialized_bytes = [
                    int(
                        row["storage"][
                            "serialized_index_bytes"
                        ]
                    )
                    for row in rows
                ]
                candidate = {
                    "subvector_dim":
                        int(subvector_dim),
                    "code_bytes":
                        code_bytes,
                    "balanced_score":
                        summarize(balanced_values),
                    "parent_balanced_retention":
                        summarize(parent_retentions),
                    "exact_fusion_balanced_retention":
                        summarize(exact_retentions),
                    "serialized_index_bytes":
                        summarize(serialized_bytes),
                    "quality_floor_pass":
                        bool(
                            statistics.mean(
                                parent_retentions
                            )
                            >= float(args.quality_floor)
                        ),
                }
                candidate_rows[
                    str(subvector_dim)
                ] = candidate
                selection_inputs.append({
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
                })

            aggregate[representation] = {
                "candidates": candidate_rows,
            }
            selections[representation] = (
                select_pq_candidate(
                    selection_inputs,
                    quality_floor=float(
                        args.quality_floor
                    ),
                )
            )

        all_results[dataset] = {
            "source_manifest": {
                "path": str(manifest_path),
                "sha256": sha256_file(
                    manifest_path
                ),
            },
            "data_audit": {
                "num_users": num_users,
                "num_items": num_items,
                "train_rows": int(len(train_pairs)),
                "validation_rows":
                    int(len(validation_pairs)),
                "test_targets_used": False,
            },
            "frozen_dimensions": config,
            "per_seed": per_seed,
            "aggregate": aggregate,
            "recommendation": selections,
        }

    report = {
        "artifact_type":
            "c2sif_pq_validation_selection",
        "datasets": datasets,
        "seeds": seeds,
        "protocol": {
            "split": "validation",
            "test_targets_used": False,
            "labels_used_for_pq_training": False,
            "item_catalog_used_for_pq_training":
                True,
            "pq_type": "Faiss IndexPQ",
            "metric": "inner_product",
            "nbits": int(args.nbits),
            "candidate_subvector_dims":
                subvector_dims,
            "quality_floor":
                float(args.quality_floor),
            "selection_reference":
                "corresponding FP32 parent representation",
            "selection_rule":
                "minimum serialized code bytes among candidates "
                "whose three-seed mean validation Balanced "
                "retention versus its FP32 parent is at least "
                "the quality floor; otherwise highest retention",
            "faiss_threads":
                int(args.faiss_threads),
            "pq_niter":
                int(args.pq_niter),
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
        "source_hashes": source_hashes,
        "results": all_results,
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
    print("PQ VALIDATION SELECTION SUMMARY")
    print("=" * 120)
    for dataset in datasets:
        for representation in (
            "exact",
            "c2sif",
        ):
            selected = all_results[dataset][
                "recommendation"
            ][representation]
            print(
                "{} {:5s}: subdim={} code={}B "
                "parent_retention={:.4f}% floor_met={}".format(
                    dataset,
                    representation,
                    selected["subvector_dim"],
                    selected["code_bytes"],
                    100.0
                    * selected[
                        "mean_parent_retention"
                    ],
                    selected["quality_floor_met"],
                )
            )
    print("RESULT_SAVED =", output_path)
    print("C2SIF_PQ_VALIDATION_SELECTION = PASS")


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
        default="8,16",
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
        "--pq_niter",
        type=int,
        default=25,
    )
    parser.add_argument(
        "--faiss_seed_base",
        type=int,
        default=20260727,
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
            "sports_pq_validation_selection.json"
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
