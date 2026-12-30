#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Frozen same-budget compression ablation for C²SIF on Baby/Clothing.

Methods
-------
- A0
- A3
- Fixed Dual 0.5/0.5 fusion (reported through its exact single-index form)
- Exact Single fusion
- Random Orthogonal Projection
- Item-PCA
- Score-Optimal compression

The target dimensions are read from the existing validation-only dimension
freeze manifest. Test mode performs no dimension scan, training, adapter,
or hyperparameter search.

Python 3.8 compatible.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

METRICS = (
    "recall@10",
    "recall@20",
    "ndcg@10",
    "ndcg@20",
    "balanced_score",
)
ABLATION_METHODS = (
    "a0",
    "a3",
    "fixed_dual",
    "exact_single",
    "random_orthogonal",
    "item_pca",
    "score_optimal",
)
EXPECTED_DIMENSIONS = {
    "sports": (384, 288),
    "baby": (512, 320),
    "clothing": (512, 384),
}


def parse_int_list(raw: str) -> List[int]:
    values: List[int] = []
    for token in raw.split(","):
        token = token.strip()
        if token:
            value = int(token)
            if value not in values:
                values.append(value)
    if not values:
        raise ValueError("No integers supplied")
    return values


def parse_str_list(raw: str) -> List[str]:
    values: List[str] = []
    for token in raw.split(","):
        token = token.strip().lower()
        if token and token not in values:
            values.append(token)
    if not values:
        raise ValueError("No values supplied")
    return values


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def resolve_path(
    raw: str,
    project_root: Path,
    must_exist: bool = True,
) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = project_root / path
    path = path.resolve()
    if must_exist and not path.exists():
        raise FileNotFoundError(path)
    return path


def to_pair_array(values: Any) -> np.ndarray:
    pairs = np.asarray(values)
    if pairs.ndim != 2 or pairs.shape[1] < 2:
        raise ValueError(
            "Interaction array must have shape [N, >=2], got {}".format(
                pairs.shape
            )
        )
    return np.ascontiguousarray(
        pairs[:, :2],
        dtype=np.int64,
    )


def build_user_item_dict(
    pairs: Any,
    num_users: int,
    num_items: int,
) -> Dict[int, List[int]]:
    pair_array = to_pair_array(pairs)
    result: Dict[int, set] = {
        user: set() for user in range(int(num_users))
    }
    for user_raw, item_raw in pair_array:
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
        pair_array = to_pair_array(pairs)
        for user_raw, item_raw in pair_array:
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


def count_interactions(
    values: Mapping[int, Sequence[int]],
) -> int:
    return int(sum(len(items) for items in values.values()))


def assert_target_mask_disjoint(
    targets: Mapping[int, Sequence[int]],
    masks: Mapping[int, Sequence[int]],
) -> None:
    overlap = 0
    for user, items in targets.items():
        overlap += len(
            set(items).intersection(masks.get(user, []))
        )
    if overlap:
        raise ValueError(
            "Test targets overlap with mask in {} entries".format(
                overlap
            )
        )


def summarize_metric_rows(
    rows: Sequence[Mapping[str, float]],
) -> Dict[str, Dict[str, Any]]:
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


def average_metric_rows(
    rows: Sequence[Mapping[str, float]],
) -> Dict[str, float]:
    if not rows:
        raise ValueError("rows must not be empty")
    return {
        metric: float(mean(float(row[metric]) for row in rows))
        for metric in METRICS
    }


def summarize_fidelity_rows(
    rows: Sequence[Mapping[str, float]],
    topk: int,
) -> Dict[str, Dict[str, Any]]:
    if not rows:
        raise ValueError("rows must not be empty")
    keys = (
        "row_centered_relative_frobenius_error",
        "top{}_overlap".format(int(topk)),
    )
    result: Dict[str, Dict[str, Any]] = {}
    for key in keys:
        values = [float(row[key]) for row in rows]
        result[key] = {
            "mean": float(mean(values)),
            "std": float(pstdev(values)),
            "values": values,
        }
    return result


def average_fidelity_rows(
    rows: Sequence[Mapping[str, float]],
    topk: int,
) -> Dict[str, float]:
    summary = summarize_fidelity_rows(rows, topk)
    return {
        key: float(value["mean"])
        for key, value in summary.items()
    }


def validate_dimension_freeze(
    freeze_path: Path,
) -> Dict[str, Dict[str, Any]]:
    with freeze_path.open("r", encoding="utf-8") as handle:
        frozen = json.load(handle)

    if frozen.get("selection_source") != "validation_only":
        raise ValueError(
            "Dimension freeze must come from validation only"
        )

    entries = frozen.get("frozen_datasets", {})
    for dataset, (
        expected_exact,
        expected_selected,
    ) in EXPECTED_DIMENSIONS.items():
        if dataset not in entries:
            raise ValueError(
                "Missing frozen dataset {}".format(dataset)
            )
        row = entries[dataset]
        if int(row["exact_dimension"]) != expected_exact:
            raise ValueError(
                "{} exact dimension mismatch".format(dataset)
            )
        if int(row["selected_dimension"]) != expected_selected:
            raise ValueError(
                "{} selected dimension mismatch".format(dataset)
            )

    return {
        dataset: dict(entries[dataset])
        for dataset in entries
    }


def canonicalize_columns(
    matrix: torch.Tensor,
) -> torch.Tensor:
    matrix = matrix.clone()
    for column in range(int(matrix.shape[1])):
        pivot = int(
            torch.argmax(torch.abs(matrix[:, column])).item()
        )
        if float(matrix[pivot, column]) < 0.0:
            matrix[:, column].mul_(-1.0)
    return matrix


def canonicalize_svd_pair(
    left: torch.Tensor,
    right: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    left = left.clone()
    right = right.clone()
    for column in range(int(left.shape[1])):
        pivot = int(
            torch.argmax(torch.abs(left[:, column])).item()
        )
        if float(left[pivot, column]) < 0.0:
            left[:, column].mul_(-1.0)
            right[:, column].mul_(-1.0)
    return left, right


@torch.no_grad()
def random_orthogonal_embeddings(
    user_full: np.ndarray,
    item_full: np.ndarray,
    target_dim: int,
    projection_seed: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    users_np = np.ascontiguousarray(
        np.asarray(user_full, dtype=np.float32)
    )
    items_np = np.ascontiguousarray(
        np.asarray(item_full, dtype=np.float32)
    )
    exact_dim = int(users_np.shape[1])
    target_dim = int(target_dim)
    if items_np.shape[1] != exact_dim:
        raise ValueError("User/item dimensions differ")
    if not 0 < target_dim <= exact_dim:
        raise ValueError("Invalid target dimension")

    rng = np.random.default_rng(int(projection_seed))
    gaussian = rng.normal(
        size=(exact_dim, target_dim)
    ).astype(np.float64)
    projection_np, _ = np.linalg.qr(
        gaussian,
        mode="reduced",
    )
    projection_np = np.ascontiguousarray(
        projection_np,
        dtype=np.float32,
    )
    projection = torch.from_numpy(projection_np).to(device)
    users = torch.from_numpy(users_np).to(device) @ projection
    items = torch.from_numpy(items_np).to(device) @ projection
    return (
        users.contiguous(),
        items.contiguous(),
        projection.contiguous(),
    )


@torch.no_grad()
def item_pca_embeddings(
    user_full: np.ndarray,
    item_full: np.ndarray,
    target_dim: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    users_np = np.ascontiguousarray(
        np.asarray(user_full, dtype=np.float32)
    )
    items_np = np.ascontiguousarray(
        np.asarray(item_full, dtype=np.float32)
    )
    exact_dim = int(users_np.shape[1])
    target_dim = int(target_dim)
    if items_np.shape[1] != exact_dim:
        raise ValueError("User/item dimensions differ")
    if not 0 < target_dim <= exact_dim:
        raise ValueError("Invalid target dimension")

    users = torch.from_numpy(users_np).to(device)
    items = torch.from_numpy(items_np).to(device)
    item_mean = items.mean(dim=0, keepdim=True)
    centered = items - item_mean

    covariance = centered.T @ centered
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    order = torch.argsort(eigenvalues, descending=True)
    eigenvalues = torch.clamp(eigenvalues[order], min=0.0)
    components = eigenvectors[:, order[:target_dim]]
    components = canonicalize_columns(components)

    compressed_users = users @ components
    compressed_items = centered @ components
    total_variance = float(torch.clamp(eigenvalues.sum(), min=1e-12))
    retained_variance = float(eigenvalues[:target_dim].sum())

    return (
        compressed_users.contiguous(),
        compressed_items.contiguous(),
        {
            "target_dim": int(target_dim),
            "exact_dim": int(exact_dim),
            "explained_variance_ratio": float(
                retained_variance / total_variance
            ),
            "item_centering_used": True,
            "ranking_invariance_note": (
                "The omitted user dot item-mean term is constant "
                "across items for each user and does not affect ranking."
            ),
        },
    )


@torch.no_grad()
def prepare_score_optimal_factorization(
    user_full: np.ndarray,
    item_full: np.ndarray,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    users_np = np.ascontiguousarray(
        np.asarray(user_full, dtype=np.float32)
    )
    items_np = np.ascontiguousarray(
        np.asarray(item_full, dtype=np.float32)
    )
    if (
        users_np.ndim != 2
        or items_np.ndim != 2
        or users_np.shape[1] != items_np.shape[1]
    ):
        raise ValueError("Invalid full embeddings")

    users = torch.from_numpy(users_np).to(device)
    items = torch.from_numpy(items_np).to(device)
    q_user, r_user = torch.linalg.qr(users, mode="reduced")
    q_item, r_item = torch.linalg.qr(items, mode="reduced")
    core = r_user @ r_item.T
    left, singular, right_h = torch.linalg.svd(
        core,
        full_matrices=False,
    )
    right = right_h.T
    left, right = canonicalize_svd_pair(left, right)
    return {
        "q_user": q_user.contiguous(),
        "q_item": q_item.contiguous(),
        "left": left.contiguous(),
        "right": right.contiguous(),
        "singular": singular.contiguous(),
    }


@torch.no_grad()
def embeddings_from_factorization(
    factors: Mapping[str, torch.Tensor],
    target_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    target_dim = int(target_dim)
    singular = factors["singular"]
    if (
        target_dim <= 0
        or target_dim > int(singular.numel())
    ):
        raise ValueError("target_dim outside available rank")

    singular_k = torch.clamp(
        singular[:target_dim],
        min=1e-12,
    )
    root = torch.sqrt(singular_k)
    users = factors["q_user"] @ (
        factors["left"][:, :target_dim] * root
    )
    items = factors["q_item"] @ (
        factors["right"][:, :target_dim] * root
    )
    return users.contiguous(), items.contiguous()


@torch.no_grad()
def fidelity_diagnostics(
    exact_user: torch.Tensor,
    exact_item: torch.Tensor,
    approximate_user: torch.Tensor,
    approximate_item: torch.Tensor,
    sample_users: np.ndarray,
    sample_items: np.ndarray,
    topk: int,
) -> Dict[str, float]:
    device = exact_user.device
    uid = torch.as_tensor(
        sample_users,
        dtype=torch.long,
        device=device,
    )
    iid = torch.as_tensor(
        sample_items,
        dtype=torch.long,
        device=device,
    )

    exact_scores = exact_user[uid] @ exact_item[iid].T
    approximate_scores = (
        approximate_user[uid] @ approximate_item[iid].T
    )
    exact_centered = (
        exact_scores
        - exact_scores.mean(dim=1, keepdim=True)
    )
    approximate_centered = (
        approximate_scores
        - approximate_scores.mean(dim=1, keepdim=True)
    )
    denominator = torch.clamp(
        torch.linalg.norm(exact_centered),
        min=1e-12,
    )
    error = float(
        (
            torch.linalg.norm(
                approximate_centered - exact_centered
            )
            / denominator
        ).detach().cpu()
    )

    k = min(int(topk), int(exact_scores.shape[1]))
    exact_top = torch.topk(
        exact_scores,
        k=k,
        dim=1,
    ).indices.detach().cpu().numpy()
    approximate_top = torch.topk(
        approximate_scores,
        k=k,
        dim=1,
    ).indices.detach().cpu().numpy()

    overlaps: List[float] = []
    for row_index in range(exact_top.shape[0]):
        left = set(
            int(value)
            for value in exact_top[row_index].tolist()
        )
        right = set(
            int(value)
            for value in approximate_top[row_index].tolist()
        )
        overlaps.append(
            len(left.intersection(right)) / float(k)
        )

    return {
        "row_centered_relative_frobenius_error": error,
        "top{}_overlap".format(k): float(mean(overlaps)),
        "sample_users": int(len(sample_users)),
        "sample_items": int(len(sample_items)),
    }


def sampled_exact_equivalence(
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    user_a3: np.ndarray,
    item_a3: np.ndarray,
    exact_user: np.ndarray,
    exact_item: np.ndarray,
    seed: int,
) -> Dict[str, float]:
    rng = np.random.default_rng(700000 + int(seed))
    user_ids = np.sort(
        rng.choice(
            user_a0.shape[0],
            size=min(128, user_a0.shape[0]),
            replace=False,
        )
    )
    item_ids = np.sort(
        rng.choice(
            item_a0.shape[0],
            size=min(1024, item_a0.shape[0]),
            replace=False,
        )
    )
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
        "fp64_relative_max_error": float(
            np.max(difference) / denominator
        ),
    }


def create_ablation_freeze(
    args: argparse.Namespace,
) -> None:
    project_root = Path(args.project_root).resolve()
    dimension_freeze_path = resolve_path(
        args.dimension_freeze_manifest,
        project_root,
        must_exist=True,
    )
    frozen_entries = validate_dimension_freeze(
        dimension_freeze_path
    )
    random_seeds = parse_int_list(
        args.random_projection_seeds
    )
    if random_seeds != [101, 202, 303]:
        raise ValueError(
            "Formal protocol requires random projection seeds "
            "101,202,303"
        )

    manifest = {
        "artifact_type":
            "c2sif_same_budget_ablation_freeze",
        "dimension_freeze_manifest_path":
            str(dimension_freeze_path),
        "dimension_freeze_manifest_sha256":
            sha256_file(dimension_freeze_path),
        "selection_source": "validation_only",
        "datasets": {
            "baby": {
                "exact_dimension":
                    int(
                        frozen_entries["baby"][
                            "exact_dimension"
                        ]
                    ),
                "target_dimension":
                    int(
                        frozen_entries["baby"][
                            "selected_dimension"
                        ]
                    ),
            },
            "clothing": {
                "exact_dimension":
                    int(
                        frozen_entries["clothing"][
                            "exact_dimension"
                        ]
                    ),
                "target_dimension":
                    int(
                        frozen_entries["clothing"][
                            "selected_dimension"
                        ]
                    ),
            },
        },
        "model_seeds": [42, 999, 2024],
        "random_projection_seeds": random_seeds,
        "methods": list(ABLATION_METHODS),
        "metrics": list(METRICS),
        "fidelity": [
            "row_centered_relative_frobenius_error",
            "top20_overlap",
        ],
        "protocol_constraints": {
            "split": "test",
            "dimension_scan": False,
            "training": False,
            "hyperparameter_search": False,
            "adapter": False,
            "post_test_tuning": False,
            "same_target_dimension_for_random_pca_score_optimal":
                True,
            "random_projection_aggregation": (
                "Average the three fixed projection seeds within "
                "each model seed, then aggregate across model seeds."
            ),
            "fixed_dual_metric_representation": (
                "Fixed Dual metrics equal Exact Single metrics "
                "because the concatenated representation is "
                "mathematically equivalent."
            ),
        },
    }

    output_path = resolve_path(
        args.ablation_manifest,
        project_root,
        must_exist=False,
    )
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            "{} already exists".format(output_path)
        )
    output_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("=" * 116)
    print("C²SIF SAME-BUDGET ABLATION FREEZE")
    print("=" * 116)
    print(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
        )
    )
    print(
        "ABLATION_MANIFEST_SHA256 =",
        sha256_file(output_path),
    )
    print(
        "ABLATION_MANIFEST_SAVED =",
        output_path,
    )


def evaluate_one_method(
    evaluator: Any,
    user_embeddings: torch.Tensor,
    item_embeddings: torch.Tensor,
    targets: Mapping[int, Sequence[int]],
    masks: Mapping[int, Sequence[int]],
    exact_user: torch.Tensor,
    exact_item: torch.Tensor,
    sample_users: np.ndarray,
    sample_items: np.ndarray,
    topk: int,
    device: torch.device,
    eval_batch_size: int,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    metrics = evaluator(
        user_embeddings,
        item_embeddings,
        targets,
        masks,
        device,
        int(eval_batch_size),
    )
    fidelity = fidelity_diagnostics(
        exact_user,
        exact_item,
        user_embeddings,
        item_embeddings,
        sample_users,
        sample_items,
        int(topk),
    )
    return metrics, fidelity


def run_ablation_test(
    args: argparse.Namespace,
) -> None:
    project_root = Path(args.project_root).resolve()
    manifest_path = resolve_path(
        args.ablation_manifest,
        project_root,
        must_exist=True,
    )
    manifest_sha_before = sha256_file(manifest_path)
    with manifest_path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        ablation_manifest = json.load(handle)

    dimension_freeze_path = Path(
        ablation_manifest[
            "dimension_freeze_manifest_path"
        ]
    )
    if not dimension_freeze_path.exists():
        raise FileNotFoundError(dimension_freeze_path)
    current_dimension_freeze_sha = sha256_file(
        dimension_freeze_path
    )
    if (
        current_dimension_freeze_sha
        != ablation_manifest[
            "dimension_freeze_manifest_sha256"
        ]
    ):
        raise ValueError(
            "Dimension freeze manifest has changed"
        )

    datasets = parse_str_list(args.datasets)
    if datasets != ["baby", "clothing"]:
        raise ValueError(
            "Formal protocol requires datasets baby,clothing"
        )
    model_seeds = parse_int_list(args.seeds)
    if model_seeds != [42, 999, 2024]:
        raise ValueError(
            "Formal protocol requires seeds 42,999,2024"
        )
    random_seeds = [
        int(value)
        for value in ablation_manifest[
            "random_projection_seeds"
        ]
    ]
    if random_seeds != [101, 202, 303]:
        raise ValueError(
            "Frozen random projection seeds mismatch"
        )

    output_path = resolve_path(
        args.output,
        project_root,
        must_exist=False,
    )
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            "{} already exists; do not silently rerun the "
            "test ablation".format(output_path)
        )
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    from MITRec.load_data import load_data
    import train_c2drec_stage2 as stage2_utils
    from formal_dynamic_gate_fusion_v4_complementary import (
        load_embeddings,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 116)
    print("C²SIF FROZEN SAME-BUDGET TEST ABLATION")
    print("=" * 116)
    print("datasets =", datasets)
    print("model_seeds =", model_seeds)
    print("random_projection_seeds =", random_seeds)
    print("device =", device)
    print("ablation_manifest_sha256 =", manifest_sha_before)
    print(
        "NO DIMENSION SCAN, TRAINING, ADAPTER, OR "
        "HYPERPARAMETER SEARCH.",
        flush=True,
    )

    all_results: Dict[str, Any] = {}

    for dataset in datasets:
        frozen_dataset = ablation_manifest[
            "datasets"
        ][dataset]
        exact_dim = int(
            frozen_dataset["exact_dimension"]
        )
        target_dim = int(
            frozen_dataset["target_dimension"]
        )

        loaded = load_data(dataset)
        train_pairs = to_pair_array(loaded[0])
        valid_pairs = to_pair_array(loaded[1])
        test_pairs = to_pair_array(loaded[2])
        num_users = int(loaded[9])
        num_items = int(loaded[10])

        test_targets = build_user_item_dict(
            test_pairs,
            num_users,
            num_items,
        )
        test_masks = build_mask_dict(
            [train_pairs, valid_pairs],
            num_users,
            num_items,
        )
        assert_target_mask_disjoint(
            test_targets,
            test_masks,
        )

        unique_test_pairs = len({
            (int(user), int(item))
            for user, item in test_pairs.tolist()
        })
        if count_interactions(test_targets) != unique_test_pairs:
            raise ValueError(
                "{} test target count mismatch".format(dataset)
            )

        per_seed: List[Dict[str, Any]] = []
        per_method_metrics: Dict[
            str,
            List[Mapping[str, float]],
        ] = {
            method: [] for method in ABLATION_METHODS
        }
        per_method_fidelity: Dict[
            str,
            List[Mapping[str, float]],
        ] = {
            method: [] for method in ABLATION_METHODS
        }

        for model_seed in model_seeds:
            print(
                "\nDATASET={} MODEL_SEED={}".format(
                    dataset,
                    model_seed,
                ),
                flush=True,
            )
            embedding_manifest_path = (
                project_root
                / "formal_c2drec_stage2b_results"
                / "kd02"
                / dataset
                / "seed{}".format(model_seed)
                / "c2drec_stage2_smoke.json"
            ).resolve()
            if not embedding_manifest_path.exists():
                raise FileNotFoundError(
                    embedding_manifest_path
                )
            with embedding_manifest_path.open(
                "r",
                encoding="utf-8",
            ) as handle:
                embedding_manifest = json.load(handle)

            a0_path = resolve_path(
                str(embedding_manifest["a0_path"]),
                project_root,
                must_exist=True,
            )
            a3_path = resolve_path(
                str(embedding_manifest["a3_path"]),
                project_root,
                must_exist=True,
            )
            user_a0, item_a0 = load_embeddings(
                str(a0_path)
            )
            user_a3, item_a3 = load_embeddings(
                str(a3_path)
            )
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

            if (
                user_a0.shape != user_a3.shape
                or item_a0.shape != item_a3.shape
            ):
                raise ValueError(
                    "A0/A3 embedding shapes differ"
                )
            if (
                user_a0.shape[0] != num_users
                or item_a0.shape[0] != num_items
            ):
                raise ValueError(
                    "Embedding counts do not match dataset"
                )

            exact_user_np = np.ascontiguousarray(
                np.concatenate(
                    (
                        0.5 * user_a0,
                        0.5 * user_a3,
                    ),
                    axis=1,
                ),
                dtype=np.float32,
            )
            exact_item_np = np.ascontiguousarray(
                np.concatenate(
                    (
                        item_a0,
                        item_a3,
                    ),
                    axis=1,
                ),
                dtype=np.float32,
            )
            if exact_user_np.shape[1] != exact_dim:
                raise ValueError(
                    "Exact dimension mismatch"
                )

            exact_equivalence = sampled_exact_equivalence(
                user_a0,
                item_a0,
                user_a3,
                item_a3,
                exact_user_np,
                exact_item_np,
                model_seed,
            )
            if (
                exact_equivalence["fp64_max_abs_error"]
                > 1e-10
            ):
                raise ValueError(
                    "Fixed Dual / Exact Single equivalence "
                    "diagnostic failed"
                )

            exact_user = torch.from_numpy(
                exact_user_np
            ).to(device)
            exact_item = torch.from_numpy(
                exact_item_np
            ).to(device)

            rng = np.random.default_rng(
                880000 + int(model_seed)
            )
            sample_users = np.sort(
                rng.choice(
                    num_users,
                    size=min(
                        int(args.fidelity_users),
                        num_users,
                    ),
                    replace=False,
                )
            ).astype(np.int64)
            sample_items = np.sort(
                rng.choice(
                    num_items,
                    size=min(
                        int(args.fidelity_items),
                        num_items,
                    ),
                    replace=False,
                )
            ).astype(np.int64)

            seed_metrics: Dict[str, Any] = {}
            seed_fidelity: Dict[str, Any] = {}
            method_metadata: Dict[str, Any] = {}

            # A0 and A3.
            for method, users_np, items_np in (
                ("a0", user_a0, item_a0),
                ("a3", user_a3, item_a3),
            ):
                users_t = torch.from_numpy(
                    users_np
                ).to(device)
                items_t = torch.from_numpy(
                    items_np
                ).to(device)
                metrics, fidelity = evaluate_one_method(
                    stage2_utils.evaluate_embeddings,
                    users_t,
                    items_t,
                    test_targets,
                    test_masks,
                    exact_user,
                    exact_item,
                    sample_users,
                    sample_items,
                    args.fidelity_topk,
                    device,
                    args.eval_batch_size,
                )
                seed_metrics[method] = metrics
                seed_fidelity[method] = fidelity
                per_method_metrics[method].append(metrics)
                per_method_fidelity[method].append(
                    fidelity
                )
                print(
                    "  method={} balanced={:.10f}".format(
                        method,
                        float(metrics["balanced_score"]),
                    ),
                    flush=True,
                )
                del users_t, items_t

            # Exact Single; Fixed Dual shares the same ranking metrics.
            exact_metrics, exact_fidelity = evaluate_one_method(
                stage2_utils.evaluate_embeddings,
                exact_user,
                exact_item,
                test_targets,
                test_masks,
                exact_user,
                exact_item,
                sample_users,
                sample_items,
                args.fidelity_topk,
                device,
                args.eval_batch_size,
            )
            seed_metrics["exact_single"] = exact_metrics
            seed_fidelity["exact_single"] = exact_fidelity
            seed_metrics["fixed_dual"] = dict(exact_metrics)
            seed_fidelity["fixed_dual"] = dict(
                exact_fidelity
            )
            per_method_metrics["exact_single"].append(
                exact_metrics
            )
            per_method_fidelity["exact_single"].append(
                exact_fidelity
            )
            per_method_metrics["fixed_dual"].append(
                dict(exact_metrics)
            )
            per_method_fidelity["fixed_dual"].append(
                dict(exact_fidelity)
            )
            method_metadata["fixed_dual"] = {
                "evaluated_via_exact_single_equivalent":
                    True,
                "equivalence": exact_equivalence,
            }
            print(
                "  method=exact_single/fixed_dual "
                "balanced={:.10f}".format(
                    float(
                        exact_metrics["balanced_score"]
                    )
                ),
                flush=True,
            )

            # Item-PCA.
            pca_start = time.perf_counter()
            pca_user, pca_item, pca_metadata = (
                item_pca_embeddings(
                    exact_user_np,
                    exact_item_np,
                    target_dim,
                    device,
                )
            )
            pca_seconds = time.perf_counter() - pca_start
            pca_metrics, pca_fidelity = evaluate_one_method(
                stage2_utils.evaluate_embeddings,
                pca_user,
                pca_item,
                test_targets,
                test_masks,
                exact_user,
                exact_item,
                sample_users,
                sample_items,
                args.fidelity_topk,
                device,
                args.eval_batch_size,
            )
            seed_metrics["item_pca"] = pca_metrics
            seed_fidelity["item_pca"] = pca_fidelity
            per_method_metrics["item_pca"].append(
                pca_metrics
            )
            per_method_fidelity["item_pca"].append(
                pca_fidelity
            )
            pca_metadata["build_seconds"] = float(
                pca_seconds
            )
            method_metadata["item_pca"] = pca_metadata
            print(
                "  method=item_pca balanced={:.10f}".format(
                    float(pca_metrics["balanced_score"])
                ),
                flush=True,
            )
            del pca_user, pca_item

            # Score-Optimal.
            score_start = time.perf_counter()
            score_factors = (
                prepare_score_optimal_factorization(
                    exact_user_np,
                    exact_item_np,
                    device,
                )
            )
            score_user, score_item = (
                embeddings_from_factorization(
                    score_factors,
                    target_dim,
                )
            )
            score_seconds = time.perf_counter() - score_start
            score_metrics, score_fidelity = (
                evaluate_one_method(
                    stage2_utils.evaluate_embeddings,
                    score_user,
                    score_item,
                    test_targets,
                    test_masks,
                    exact_user,
                    exact_item,
                    sample_users,
                    sample_items,
                    args.fidelity_topk,
                    device,
                    args.eval_batch_size,
                )
            )
            seed_metrics["score_optimal"] = score_metrics
            seed_fidelity["score_optimal"] = (
                score_fidelity
            )
            per_method_metrics["score_optimal"].append(
                score_metrics
            )
            per_method_fidelity[
                "score_optimal"
            ].append(score_fidelity)
            method_metadata["score_optimal"] = {
                "build_seconds": float(score_seconds),
                "available_rank": int(
                    score_factors["singular"].numel()
                ),
            }
            print(
                "  method=score_optimal balanced={:.10f}".format(
                    float(
                        score_metrics["balanced_score"]
                    )
                ),
                flush=True,
            )
            del (
                score_user,
                score_item,
                score_factors,
            )

            # Three fixed random orthogonal projections.
            random_variants: List[Dict[str, Any]] = []
            random_metric_rows: List[
                Mapping[str, float]
            ] = []
            random_fidelity_rows: List[
                Mapping[str, float]
            ] = []
            for projection_seed in random_seeds:
                random_user, random_item, projection = (
                    random_orthogonal_embeddings(
                        exact_user_np,
                        exact_item_np,
                        target_dim,
                        projection_seed,
                        device,
                    )
                )
                random_metrics, random_fidelity = (
                    evaluate_one_method(
                        stage2_utils.evaluate_embeddings,
                        random_user,
                        random_item,
                        test_targets,
                        test_masks,
                        exact_user,
                        exact_item,
                        sample_users,
                        sample_items,
                        args.fidelity_topk,
                        device,
                        args.eval_batch_size,
                    )
                )
                random_metric_rows.append(
                    random_metrics
                )
                random_fidelity_rows.append(
                    random_fidelity
                )
                random_variants.append(
                    {
                        "projection_seed":
                            int(projection_seed),
                        "metrics": random_metrics,
                        "fidelity":
                            random_fidelity,
                    }
                )
                print(
                    "  method=random seed={} "
                    "balanced={:.10f}".format(
                        projection_seed,
                        float(
                            random_metrics[
                                "balanced_score"
                            ]
                        ),
                    ),
                    flush=True,
                )
                del random_user, random_item, projection

            random_metrics_mean = average_metric_rows(
                random_metric_rows
            )
            random_fidelity_mean = (
                average_fidelity_rows(
                    random_fidelity_rows,
                    args.fidelity_topk,
                )
            )
            seed_metrics["random_orthogonal"] = (
                random_metrics_mean
            )
            seed_fidelity["random_orthogonal"] = (
                random_fidelity_mean
            )
            per_method_metrics[
                "random_orthogonal"
            ].append(random_metrics_mean)
            per_method_fidelity[
                "random_orthogonal"
            ].append(random_fidelity_mean)
            method_metadata["random_orthogonal"] = {
                "projection_seeds": random_seeds,
                "variants": random_variants,
                "aggregation": (
                    "Mean across fixed projection seeds "
                    "within this model seed."
                ),
            }

            per_seed.append(
                {
                    "model_seed": int(model_seed),
                    "paths": {
                        "embedding_manifest":
                            str(embedding_manifest_path),
                        "a0_path": str(a0_path),
                        "a3_path": str(a3_path),
                    },
                    "dimensions": {
                        "teacher_dimension":
                            int(user_a0.shape[1]),
                        "exact_dimension":
                            int(exact_dim),
                        "target_dimension":
                            int(target_dim),
                    },
                    "metrics": seed_metrics,
                    "fidelity": seed_fidelity,
                    "method_metadata":
                        method_metadata,
                }
            )

            del exact_user, exact_item
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        aggregate_metrics = {
            method: summarize_metric_rows(rows)
            for method, rows in per_method_metrics.items()
        }
        aggregate_fidelity = {
            method: summarize_fidelity_rows(
                rows,
                args.fidelity_topk,
            )
            for method, rows in per_method_fidelity.items()
        }

        topk_key = "top{}_overlap".format(
            int(args.fidelity_topk)
        )
        paired: Dict[str, Any] = {}
        for baseline in (
            "item_pca",
            "random_orthogonal",
        ):
            balanced_deltas: List[float] = []
            error_deltas: List[float] = []
            overlap_deltas: List[float] = []
            balanced_wins = 0
            lower_error_wins = 0
            overlap_wins = 0

            for seed_row in per_seed:
                score_metrics = seed_row["metrics"][
                    "score_optimal"
                ]
                base_metrics = seed_row["metrics"][
                    baseline
                ]
                score_fidelity = seed_row["fidelity"][
                    "score_optimal"
                ]
                base_fidelity = seed_row["fidelity"][
                    baseline
                ]

                balanced_delta = float(
                    score_metrics["balanced_score"]
                    - base_metrics["balanced_score"]
                )
                error_delta = float(
                    base_fidelity[
                        "row_centered_relative_frobenius_error"
                    ]
                    - score_fidelity[
                        "row_centered_relative_frobenius_error"
                    ]
                )
                overlap_delta = float(
                    score_fidelity[topk_key]
                    - base_fidelity[topk_key]
                )
                balanced_deltas.append(
                    balanced_delta
                )
                error_deltas.append(error_delta)
                overlap_deltas.append(overlap_delta)

                if balanced_delta > 0.0:
                    balanced_wins += 1
                if error_delta > 0.0:
                    lower_error_wins += 1
                if overlap_delta > 0.0:
                    overlap_wins += 1

            paired[
                "score_optimal_vs_{}".format(baseline)
            ] = {
                "balanced_delta_values":
                    balanced_deltas,
                "balanced_delta_mean":
                    float(mean(balanced_deltas)),
                "balanced_wins":
                    int(balanced_wins),
                "lower_score_error_delta_values":
                    error_deltas,
                "lower_score_error_wins":
                    int(lower_error_wins),
                "topk_overlap_delta_values":
                    overlap_deltas,
                "topk_overlap_wins":
                    int(overlap_wins),
                "model_seed_count":
                    int(len(per_seed)),
            }

        exact_balanced = aggregate_metrics[
            "exact_single"
        ]["balanced_score"]["mean"]
        method_retention = {
            method: float(
                aggregate_metrics[method][
                    "balanced_score"
                ]["mean"]
                / exact_balanced
            )
            for method in ABLATION_METHODS
        }

        all_results[dataset] = {
            "protocol": {
                "exact_dimension": int(exact_dim),
                "target_dimension": int(target_dim),
                "storage_ratio":
                    float(target_dim / exact_dim),
                "storage_reduction":
                    float(1.0 - target_dim / exact_dim),
                "same_budget_methods": [
                    "random_orthogonal",
                    "item_pca",
                    "score_optimal",
                ],
            },
            "data_audit": {
                "num_users": int(num_users),
                "num_items": int(num_items),
                "train_rows": int(len(train_pairs)),
                "validation_rows":
                    int(len(valid_pairs)),
                "test_rows": int(len(test_pairs)),
                "unique_test_targets":
                    int(unique_test_pairs),
                "test_mask_interactions":
                    int(count_interactions(test_masks)),
                "target_mask_overlap": 0,
            },
            "per_seed": per_seed,
            "aggregate": {
                "metrics": aggregate_metrics,
                "fidelity": aggregate_fidelity,
                "balanced_retention_vs_exact":
                    method_retention,
                "paired_comparisons": paired,
            },
            "decision": {
                "score_optimal_beats_item_pca_mean_balanced":
                    bool(
                        aggregate_metrics[
                            "score_optimal"
                        ]["balanced_score"]["mean"]
                        > aggregate_metrics[
                            "item_pca"
                        ]["balanced_score"]["mean"]
                    ),
                "score_optimal_beats_random_mean_balanced":
                    bool(
                        aggregate_metrics[
                            "score_optimal"
                        ]["balanced_score"]["mean"]
                        > aggregate_metrics[
                            "random_orthogonal"
                        ]["balanced_score"]["mean"]
                    ),
                "post_test_tuning_permitted": False,
            },
        }

    manifest_sha_after = sha256_file(manifest_path)
    if manifest_sha_after != manifest_sha_before:
        raise RuntimeError(
            "Ablation manifest changed during execution"
        )

    report = {
        "artifact_type":
            "c2sif_cross_dataset_same_budget_ablation",
        "datasets": datasets,
        "model_seeds": model_seeds,
        "random_projection_seeds": random_seeds,
        "protocol": {
            "split": "test",
            "dimension_source":
                "validation-only frozen manifest",
            "dimension_scan_on_test": False,
            "training_on_test": False,
            "hyperparameter_search_on_test": False,
            "adapter_used": False,
            "ablation_manifest_path":
                str(manifest_path),
            "ablation_manifest_sha256":
                manifest_sha_before,
            "dimension_freeze_manifest_sha256":
                current_dimension_freeze_sha,
            "eval_batch_size":
                int(args.eval_batch_size),
            "fidelity_users":
                int(args.fidelity_users),
            "fidelity_items":
                int(args.fidelity_items),
            "fidelity_topk":
                int(args.fidelity_topk),
        },
        "environment": {
            "python": sys.version,
            "torch": torch.__version__,
            "cuda_available":
                bool(torch.cuda.is_available()),
            "device": str(device),
            "gpu_name": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None
            ),
        },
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

    print("\n" + "=" * 116)
    print("C²SIF SAME-BUDGET ABLATION SUMMARY")
    print("=" * 116)
    for dataset in datasets:
        row = all_results[dataset]
        metrics = row["aggregate"]["metrics"]
        fidelity = row["aggregate"]["fidelity"]
        topk_key = "top{}_overlap".format(
            int(args.fidelity_topk)
        )
        print(
            "{} target={}D exact={}D "
            "random={:.10f} pca={:.10f} "
            "scoreopt={:.10f} "
            "score_error={:.8f} overlap={:.4f}".format(
                dataset,
                row["protocol"]["target_dimension"],
                row["protocol"]["exact_dimension"],
                metrics["random_orthogonal"][
                    "balanced_score"
                ]["mean"],
                metrics["item_pca"][
                    "balanced_score"
                ]["mean"],
                metrics["score_optimal"][
                    "balanced_score"
                ]["mean"],
                fidelity["score_optimal"][
                    "row_centered_relative_frobenius_error"
                ]["mean"],
                fidelity["score_optimal"][
                    topk_key
                ]["mean"],
            ),
            flush=True,
        )
        print(
            "  scoreopt_vs_pca = {}".format(
                json.dumps(
                    row["aggregate"][
                        "paired_comparisons"
                    ][
                        "score_optimal_vs_item_pca"
                    ],
                    ensure_ascii=False,
                )
            ),
            flush=True,
        )
        print(
            "  scoreopt_vs_random = {}".format(
                json.dumps(
                    row["aggregate"][
                        "paired_comparisons"
                    ][
                        "score_optimal_vs_random_orthogonal"
                    ],
                    ensure_ascii=False,
                )
            ),
            flush=True,
        )

    print(
        "ABLATION_MANIFEST_UNCHANGED = True",
        flush=True,
    )
    print("RESULT_SAVED =", output_path, flush=True)


def run_selftest() -> None:
    pairs = np.asarray([
        [1, 5],
        [0, 3],
        [1, 2],
        [1, 5],
    ])
    result = build_user_item_dict(
        pairs,
        num_users=3,
        num_items=8,
    )
    assert result[0] == [3]
    assert result[1] == [2, 5]
    assert result[2] == []

    rng = np.random.default_rng(5)
    users = rng.normal(
        size=(17, 10)
    ).astype(np.float32)
    items = rng.normal(
        size=(23, 10)
    ).astype(np.float32)

    random_users, random_items, projection = (
        random_orthogonal_embeddings(
            users,
            items,
            6,
            101,
            torch.device("cpu"),
        )
    )
    assert tuple(random_users.shape) == (17, 6)
    assert tuple(random_items.shape) == (23, 6)
    torch.testing.assert_close(
        projection.T @ projection,
        torch.eye(6),
        rtol=1e-5,
        atol=1e-5,
    )

    pca_users, pca_items, metadata = (
        item_pca_embeddings(
            users,
            items,
            6,
            torch.device("cpu"),
        )
    )
    assert tuple(pca_users.shape) == (17, 6)
    assert tuple(pca_items.shape) == (23, 6)
    assert (
        0.0
        <= metadata["explained_variance_ratio"]
        <= 1.0
    )

    factors = prepare_score_optimal_factorization(
        users,
        items,
        torch.device("cpu"),
    )
    full_users, full_items = (
        embeddings_from_factorization(
            factors,
            10,
        )
    )
    exact_scores = (
        torch.from_numpy(users)
        @ torch.from_numpy(items).T
    )
    reconstructed_scores = (
        full_users @ full_items.T
    )
    torch.testing.assert_close(
        exact_scores,
        reconstructed_scores,
        rtol=3e-4,
        atol=3e-4,
    )

    diagnostics = fidelity_diagnostics(
        torch.from_numpy(users),
        torch.from_numpy(items),
        torch.from_numpy(users),
        torch.from_numpy(items),
        np.arange(10),
        np.arange(15),
        5,
    )
    assert (
        diagnostics[
            "row_centered_relative_frobenius_error"
        ]
        < 1e-7
    )
    assert math.isclose(
        diagnostics["top5_overlap"],
        1.0,
    )

    print(
        "C2SIF_CROSS_DATASET_ABLATION_SELFTEST = PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("selftest", "freeze", "test"),
        default="selftest",
    )
    parser.add_argument(
        "--project_root",
        default=".",
    )
    parser.add_argument(
        "--dimension_freeze_manifest",
        default=(
            "formal_c2sif_cross_dataset_results/"
            "frozen_dimensions_before_final_test.json"
        ),
    )
    parser.add_argument(
        "--ablation_manifest",
        default=(
            "formal_c2sif_cross_dataset_results/"
            "frozen_same_budget_ablation_protocol.json"
        ),
    )
    parser.add_argument(
        "--random_projection_seeds",
        default="101,202,303",
    )
    parser.add_argument(
        "--datasets",
        default="baby,clothing",
    )
    parser.add_argument(
        "--seeds",
        default="42,999,2024",
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=128,
    )
    parser.add_argument(
        "--fidelity_users",
        type=int,
        default=512,
    )
    parser.add_argument(
        "--fidelity_items",
        type=int,
        default=4096,
    )
    parser.add_argument(
        "--fidelity_topk",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--output",
        default=(
            "formal_c2sif_cross_dataset_results/"
            "baby_clothing_same_budget_ablation.json"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )
    args = parser.parse_args()

    if args.mode == "selftest":
        run_selftest()
    elif args.mode == "freeze":
        create_ablation_freeze(args)
    else:
        run_ablation_test(args)


if __name__ == "__main__":
    main()
