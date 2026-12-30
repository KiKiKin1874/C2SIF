#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
C²SIF core ablation on the frozen Sports test protocol.

Methods:
1. A0 single expert (192D)
2. A3 single expert (192D)
3. Fixed-0.5 / Exact Single-Index (384D, mathematically identical)
4. Gaussian Orthogonal Random Projection (288D, mean over fixed projection seeds)
5. Shared Item-PCA Projection (288D)
6. Score-Optimal Asymmetric Consolidation (288D)

The script does not tune any hyperparameter. It uses the already frozen:
- dataset: sports
- seeds: 42, 999, 2024
- target dimension: 288

It reports:
- Recall@10/20 and NDCG@10/20
- balanced score
- quality retention vs Fixed-0.5
- sampled row-centered score approximation error
- sampled Top-20 overlap with Fixed-0.5
- exact fusion equivalence error
- three-seed mean and population standard deviation

Test targets are used only for this predefined ablation report.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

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
        raise ValueError("No integer values supplied")
    return values


def resolve_existing_path(raw: str, root: Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    return path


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


def metric_delta(
    method: Mapping[str, float],
    baseline: Mapping[str, float],
) -> Dict[str, float]:
    return {
        key: float(method[key]) - float(baseline[key])
        for key in ALL_METRICS
    }


def average_metric_dicts(rows: Sequence[Mapping[str, float]]) -> Dict[str, float]:
    if not rows:
        raise ValueError("No metric rows supplied")
    result: Dict[str, float] = {}
    for key in ALL_METRICS:
        result[key] = float(mean([float(row[key]) for row in rows]))
    result["users"] = int(rows[0].get("users", 0))
    return result


def summarize_metric_dicts(
    rows: Sequence[Mapping[str, float]],
) -> Dict[str, Dict[str, Any]]:
    if not rows:
        raise ValueError("No metric rows supplied")
    result: Dict[str, Dict[str, Any]] = {}
    for key in ALL_METRICS:
        values = [float(row[key]) for row in rows]
        result[key] = {
            "mean": float(mean(values)),
            "std": float(pstdev(values)),
            "values": values,
        }
    return result


def canonicalize_columns(matrix: torch.Tensor) -> torch.Tensor:
    matrix = matrix.clone()
    for col in range(matrix.shape[1]):
        pivot = int(torch.argmax(torch.abs(matrix[:, col])).item())
        if float(matrix[pivot, col]) < 0.0:
            matrix[:, col].mul_(-1.0)
    return matrix


@torch.no_grad()
def item_pca_projection(
    user_full: np.ndarray,
    item_full: np.ndarray,
    target_dim: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fit a centered PCA subspace on item embeddings and project users with the
    same basis. Removing the item mean changes each user's scores only by a
    user-specific constant, which does not affect item ranking.
    """
    users = torch.as_tensor(user_full, dtype=torch.float32, device=device)
    items = torch.as_tensor(item_full, dtype=torch.float32, device=device)
    target_dim = int(target_dim)

    if users.ndim != 2 or items.ndim != 2:
        raise ValueError("Embeddings must be rank-2")
    if users.shape[1] != items.shape[1]:
        raise ValueError("User/item dimensions differ")
    if target_dim <= 0 or target_dim > int(items.shape[1]):
        raise ValueError("Invalid target_dim")

    item_mean = items.mean(dim=0, keepdim=True)
    centered_items = items - item_mean

    # Work in the small D x D covariance space.
    covariance = centered_items.T @ centered_items
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    order = torch.argsort(eigenvalues, descending=True)
    projection = eigenvectors[:, order[:target_dim]]
    projection = canonicalize_columns(projection)

    compressed_users = users @ projection
    compressed_items = centered_items @ projection
    return (
        compressed_users.contiguous(),
        compressed_items.contiguous(),
        projection.contiguous(),
    )


@torch.no_grad()
def random_orthogonal_projection(
    user_full: np.ndarray,
    item_full: np.ndarray,
    target_dim: int,
    projection_seed: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    users = torch.as_tensor(user_full, dtype=torch.float32, device=device)
    items = torch.as_tensor(item_full, dtype=torch.float32, device=device)
    full_dim = int(users.shape[1])
    target_dim = int(target_dim)
    if target_dim <= 0 or target_dim > full_dim:
        raise ValueError("Invalid target_dim")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(projection_seed))
    gaussian = torch.randn(
        full_dim,
        target_dim,
        generator=generator,
        dtype=torch.float32,
    )
    projection, _ = torch.linalg.qr(gaussian, mode="reduced")
    projection = canonicalize_columns(projection).to(device)

    return (
        (users @ projection).contiguous(),
        (items @ projection).contiguous(),
        projection.contiguous(),
    )


@torch.no_grad()
def exact_equivalence_error(
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    user_a3: np.ndarray,
    item_a3: np.ndarray,
    sample_users: np.ndarray,
    sample_items: np.ndarray,
    device: torch.device,
) -> float:
    u0 = torch.as_tensor(
        user_a0[sample_users], dtype=torch.float32, device=device
    )
    u3 = torch.as_tensor(
        user_a3[sample_users], dtype=torch.float32, device=device
    )
    i0 = torch.as_tensor(
        item_a0[sample_items], dtype=torch.float32, device=device
    )
    i3 = torch.as_tensor(
        item_a3[sample_items], dtype=torch.float32, device=device
    )

    dual = 0.5 * (u0 @ i0.T) + 0.5 * (u3 @ i3.T)
    exact_u = torch.cat((0.5 * u0, 0.5 * u3), dim=1)
    exact_i = torch.cat((i0, i3), dim=1)
    single = exact_u @ exact_i.T
    return float(torch.max(torch.abs(dual - single)).cpu())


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
    uid = torch.as_tensor(sample_users, dtype=torch.long, device=device)
    iid = torch.as_tensor(sample_items, dtype=torch.long, device=device)

    exact_scores = exact_user[uid] @ exact_item[iid].T
    approx_scores = approximate_user[uid] @ approximate_item[iid].T

    # Row centering removes user-specific additive constants, which do not
    # change rankings and arise naturally in centered PCA.
    exact_centered = exact_scores - exact_scores.mean(dim=1, keepdim=True)
    approx_centered = approx_scores - approx_scores.mean(dim=1, keepdim=True)

    numerator = torch.linalg.norm(approx_centered - exact_centered)
    denominator = torch.clamp(torch.linalg.norm(exact_centered), min=1e-12)
    relative_error = float((numerator / denominator).cpu())

    k = min(int(topk), int(exact_scores.shape[1]))
    exact_top = torch.topk(exact_scores, k=k, dim=1).indices
    approx_top = torch.topk(approx_scores, k=k, dim=1).indices

    overlaps: List[float] = []
    exact_top_cpu = exact_top.cpu().numpy()
    approx_top_cpu = approx_top.cpu().numpy()
    for row in range(exact_top_cpu.shape[0]):
        left = set(int(x) for x in exact_top_cpu[row].tolist())
        right = set(int(x) for x in approx_top_cpu[row].tolist())
        overlaps.append(len(left.intersection(right)) / float(k))

    return {
        "row_centered_relative_frobenius_error": relative_error,
        "top{}_overlap".format(k): float(mean(overlaps)),
        "sample_user_count": int(len(sample_users)),
        "sample_item_count": int(len(sample_items)),
    }


def run_selftest() -> None:
    rng = np.random.default_rng(20260717)
    users = rng.normal(size=(23, 12)).astype(np.float32)
    items = rng.normal(size=(31, 12)).astype(np.float32)

    pca_u, pca_i, pca_p = item_pca_projection(
        users, items, target_dim=7, device=torch.device("cpu")
    )
    assert tuple(pca_u.shape) == (23, 7)
    assert tuple(pca_i.shape) == (31, 7)
    torch.testing.assert_close(
        pca_p.T @ pca_p,
        torch.eye(7),
        rtol=1e-5,
        atol=1e-5,
    )

    rp_u, rp_i, rp_p = random_orthogonal_projection(
        users,
        items,
        target_dim=7,
        projection_seed=11,
        device=torch.device("cpu"),
    )
    assert tuple(rp_u.shape) == (23, 7)
    assert tuple(rp_i.shape) == (31, 7)
    torch.testing.assert_close(
        rp_p.T @ rp_p,
        torch.eye(7),
        rtol=1e-5,
        atol=1e-5,
    )

    user_a0 = rng.normal(size=(9, 4)).astype(np.float32)
    item_a0 = rng.normal(size=(13, 4)).astype(np.float32)
    user_a3 = rng.normal(size=(9, 4)).astype(np.float32)
    item_a3 = rng.normal(size=(13, 4)).astype(np.float32)
    error = exact_equivalence_error(
        user_a0,
        item_a0,
        user_a3,
        item_a3,
        np.arange(9),
        np.arange(13),
        torch.device("cpu"),
    )
    assert error < 2e-6

    baseline = {
        "recall@10": 0.10,
        "recall@20": 0.20,
        "ndcg@10": 0.05,
        "ndcg@20": 0.08,
        "balanced_score": 0.10,
    }
    method = dict(baseline)
    method["balanced_score"] = 0.0996
    assert math.isclose(
        metric_ratio(method, baseline)["balanced_score"],
        0.996,
        abs_tol=1e-12,
    )
    print("C2SIF_CORE_ABLATION_SELFTEST = PASS")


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
    parser.add_argument(
        "--stage2_template",
        default=(
            "formal_c2drec_stage2b_results/kd02/"
            "{dataset}/seed{seed}/c2drec_stage2_smoke.json"
        ),
    )
    parser.add_argument(
        "--random_projection_seeds",
        default="101,202,303",
    )
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument("--fidelity_users", type=int, default=512)
    parser.add_argument("--fidelity_items", type=int, default=4096)
    parser.add_argument("--fidelity_topk", type=int, default=20)
    parser.add_argument(
        "--output",
        default=(
            "formal_c2sif_ablation_results/sports/"
            "c2sif_core_ablation_test.json"
        ),
    )
    args = parser.parse_args()

    if args.mode == "selftest":
        run_selftest()
        return

    project_root = Path(args.project_root).resolve()
    seeds = parse_int_list(args.seeds)
    projection_seeds = parse_int_list(args.random_projection_seeds)
    target_dim = int(args.target_dim)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    import train_c2drec_stage2 as s2
    import analyze_c2sif_user_adapter as s5c
    from MITRec.load_data import load_data
    from formal_dynamic_gate_fusion_v4_complementary import load_embeddings

    loaded = load_data(args.dataset)
    test_user_items_dict = loaded[7]
    test_mask_user_items_dict = loaded[8]
    num_users = int(loaded[9])
    num_items = int(loaded[10])

    methods = (
        "a0_192d",
        "a3_192d",
        "fixed_exact_single_index_384d",
        "random_orthogonal_288d",
        "item_pca_288d",
        "score_optimal_288d",
    )
    per_seed: List[Dict[str, Any]] = []
    method_metric_rows: Dict[str, List[Mapping[str, float]]] = {
        method: [] for method in methods
    }

    print("=" * 110)
    print("C²SIF CORE ABLATION")
    print("=" * 110)
    print("dataset =", args.dataset)
    print("seeds =", seeds)
    print("target_dim =", target_dim)
    print("random_projection_seeds =", projection_seeds)
    print("device =", device)
    print(
        "PREDEFINED ABLATIONS ONLY; NO HYPERPARAMETER SEARCH.",
        flush=True,
    )

    for seed in seeds:
        print()
        print("#" * 110)
        print("SEED {}".format(seed))
        print("#" * 110, flush=True)

        stage2_raw = args.stage2_template.format(
            dataset=args.dataset,
            seed=seed,
        )
        stage2_path = resolve_existing_path(stage2_raw, project_root)
        with stage2_path.open("r", encoding="utf-8") as handle:
            stage2 = json.load(handle)

        if str(stage2["dataset"]) != args.dataset:
            raise ValueError("Stage-2 dataset mismatch")
        if int(stage2["seed"]) != int(seed):
            raise ValueError("Stage-2 seed mismatch")

        a0_path = resolve_existing_path(
            str(stage2["a0_path"]), project_root
        )
        a3_path = resolve_existing_path(
            str(stage2["a3_path"]), project_root
        )
        user_a0, item_a0 = load_embeddings(str(a0_path))
        user_a3, item_a3 = load_embeddings(str(a3_path))
        user_a0 = np.asarray(user_a0, dtype=np.float32)
        item_a0 = np.asarray(item_a0, dtype=np.float32)
        user_a3 = np.asarray(user_a3, dtype=np.float32)
        item_a3 = np.asarray(item_a3, dtype=np.float32)

        if user_a0.shape != user_a3.shape:
            raise ValueError("A0/A3 user shapes differ")
        if item_a0.shape != item_a3.shape:
            raise ValueError("A0/A3 item shapes differ")
        if user_a0.shape[0] != num_users:
            raise ValueError("User count mismatch")
        if item_a0.shape[0] != num_items:
            raise ValueError("Item count mismatch")

        exact_user_np = np.concatenate(
            (0.5 * user_a0, 0.5 * user_a3),
            axis=1,
        ).astype(np.float32)
        exact_item_np = np.concatenate(
            (item_a0, item_a3),
            axis=1,
        ).astype(np.float32)
        exact_dim = int(exact_user_np.shape[1])
        if target_dim <= 0 or target_dim > exact_dim:
            raise ValueError("target_dim outside exact dimension")

        rng = np.random.default_rng(900000 + int(seed))
        fidelity_user_ids = np.sort(
            rng.choice(
                num_users,
                size=min(args.fidelity_users, num_users),
                replace=False,
            )
        ).astype(np.int64)
        fidelity_item_ids = np.sort(
            rng.choice(
                num_items,
                size=min(args.fidelity_items, num_items),
                replace=False,
            )
        ).astype(np.int64)

        equivalence_error = exact_equivalence_error(
            user_a0,
            item_a0,
            user_a3,
            item_a3,
            fidelity_user_ids,
            fidelity_item_ids,
            device,
        )

        a0_user_t = torch.from_numpy(user_a0)
        a0_item_t = torch.from_numpy(item_a0)
        a3_user_t = torch.from_numpy(user_a3)
        a3_item_t = torch.from_numpy(item_a3)
        exact_user_t = torch.from_numpy(exact_user_np).to(device)
        exact_item_t = torch.from_numpy(exact_item_np).to(device)

        metrics_a0 = s2.evaluate_embeddings(
            a0_user_t,
            a0_item_t,
            test_user_items_dict,
            test_mask_user_items_dict,
            device,
            args.eval_batch_size,
        )
        metrics_a3 = s2.evaluate_embeddings(
            a3_user_t,
            a3_item_t,
            test_user_items_dict,
            test_mask_user_items_dict,
            device,
            args.eval_batch_size,
        )
        metrics_exact = s2.evaluate_embeddings(
            exact_user_t,
            exact_item_t,
            test_user_items_dict,
            test_mask_user_items_dict,
            device,
            args.eval_batch_size,
        )

        pca_user, pca_item, _ = item_pca_projection(
            exact_user_np,
            exact_item_np,
            target_dim,
            device,
        )
        metrics_pca = s2.evaluate_embeddings(
            pca_user,
            pca_item,
            test_user_items_dict,
            test_mask_user_items_dict,
            device,
            args.eval_batch_size,
        )

        score_factors = s5c.score_optimal_with_query_projection(
            exact_user_np,
            exact_item_np,
            target_dim,
            device,
        )
        score_user = score_factors["user_embeddings"]
        score_item = score_factors["item_embeddings"]
        metrics_score = s2.evaluate_embeddings(
            score_user,
            score_item,
            test_user_items_dict,
            test_mask_user_items_dict,
            device,
            args.eval_batch_size,
        )

        random_metric_rows: List[Mapping[str, float]] = []
        random_fidelity_rows: List[Mapping[str, float]] = []
        for projection_seed in projection_seeds:
            rp_user, rp_item, _ = random_orthogonal_projection(
                exact_user_np,
                exact_item_np,
                target_dim,
                projection_seed,
                device,
            )
            rp_metrics = s2.evaluate_embeddings(
                rp_user,
                rp_item,
                test_user_items_dict,
                test_mask_user_items_dict,
                device,
                args.eval_batch_size,
            )
            random_metric_rows.append(rp_metrics)
            random_fidelity_rows.append(
                fidelity_diagnostics(
                    exact_user_t,
                    exact_item_t,
                    rp_user,
                    rp_item,
                    fidelity_user_ids,
                    fidelity_item_ids,
                    args.fidelity_topk,
                )
            )
        metrics_random = average_metric_dicts(random_metric_rows)

        fidelity_pca = fidelity_diagnostics(
            exact_user_t,
            exact_item_t,
            pca_user,
            pca_item,
            fidelity_user_ids,
            fidelity_item_ids,
            args.fidelity_topk,
        )
        fidelity_score = fidelity_diagnostics(
            exact_user_t,
            exact_item_t,
            score_user,
            score_item,
            fidelity_user_ids,
            fidelity_item_ids,
            args.fidelity_topk,
        )
        fidelity_random = {
            key: float(
                mean([float(row[key]) for row in random_fidelity_rows])
            )
            for key in random_fidelity_rows[0]
            if key not in ("sample_user_count", "sample_item_count")
        }
        fidelity_random["sample_user_count"] = int(
            random_fidelity_rows[0]["sample_user_count"]
        )
        fidelity_random["sample_item_count"] = int(
            random_fidelity_rows[0]["sample_item_count"]
        )

        seed_methods = {
            "a0_192d": metrics_a0,
            "a3_192d": metrics_a3,
            "fixed_exact_single_index_384d": metrics_exact,
            "random_orthogonal_288d": metrics_random,
            "item_pca_288d": metrics_pca,
            "score_optimal_288d": metrics_score,
        }
        for method, metrics in seed_methods.items():
            method_metric_rows[method].append(metrics)

        seed_row = {
            "seed": int(seed),
            "paths": {
                "stage2_result": str(stage2_path),
                "a0_path": str(a0_path),
                "a3_path": str(a3_path),
            },
            "dimensions": {
                "teacher_dim": int(user_a0.shape[1]),
                "fixed_total_dim": exact_dim,
                "compressed_dim": target_dim,
            },
            "fixed_dual_vs_single_max_abs_score_error":
                equivalence_error,
            "test_metrics": seed_methods,
            "ratio_vs_fixed_exact": {
                method: metric_ratio(metrics, metrics_exact)
                for method, metrics in seed_methods.items()
            },
            "delta_vs_fixed_exact": {
                method: metric_delta(metrics, metrics_exact)
                for method, metrics in seed_methods.items()
            },
            "fidelity": {
                "random_orthogonal_288d": fidelity_random,
                "item_pca_288d": fidelity_pca,
                "score_optimal_288d": fidelity_score,
            },
            "random_projection_runs": {
                "projection_seeds": projection_seeds,
                "metrics": random_metric_rows,
                "fidelity": random_fidelity_rows,
            },
        }
        per_seed.append(seed_row)
        print(
            "C2SIF_ABLATION_SEED = {}".format(
                json.dumps(seed_row, ensure_ascii=False)
            ),
            flush=True,
        )

    aggregate_methods = {
        method: summarize_metric_dicts(rows)
        for method, rows in method_metric_rows.items()
    }

    exact_balanced_mean = float(
        aggregate_methods[
            "fixed_exact_single_index_384d"
        ]["balanced_score"]["mean"]
    )
    score_balanced_mean = float(
        aggregate_methods[
            "score_optimal_288d"
        ]["balanced_score"]["mean"]
    )
    score_retention = (
        score_balanced_mean / exact_balanced_mean
        if abs(exact_balanced_mean) > 1e-15
        else float("nan")
    )

    score_beats_pca_seeds = sum(
        row["test_metrics"]["score_optimal_288d"]["balanced_score"]
        >
        row["test_metrics"]["item_pca_288d"]["balanced_score"]
        for row in per_seed
    )
    score_beats_random_seeds = sum(
        row["test_metrics"]["score_optimal_288d"]["balanced_score"]
        >
        row["test_metrics"]["random_orthogonal_288d"]["balanced_score"]
        for row in per_seed
    )
    score_error_beats_pca_seeds = sum(
        row["fidelity"]["score_optimal_288d"][
            "row_centered_relative_frobenius_error"
        ]
        <
        row["fidelity"]["item_pca_288d"][
            "row_centered_relative_frobenius_error"
        ]
        for row in per_seed
    )
    score_error_beats_random_seeds = sum(
        row["fidelity"]["score_optimal_288d"][
            "row_centered_relative_frobenius_error"
        ]
        <
        row["fidelity"]["random_orthogonal_288d"][
            "row_centered_relative_frobenius_error"
        ]
        for row in per_seed
    )
    exact_equivalence_pass = all(
        float(row["fixed_dual_vs_single_max_abs_score_error"]) < 1e-5
        for row in per_seed
    )

    checks = {
        "fixed_dual_and_exact_single_index_are_numerically_equivalent":
            exact_equivalence_pass,
        "score_optimal_beats_item_pca_in_at_least_2_seeds":
            score_beats_pca_seeds >= 2,
        "score_optimal_beats_random_projection_in_at_least_2_seeds":
            score_beats_random_seeds >= 2,
        "score_optimal_has_lower_score_error_than_pca_in_all_seeds":
            score_error_beats_pca_seeds == len(per_seed),
        "score_optimal_has_lower_score_error_than_random_in_all_seeds":
            score_error_beats_random_seeds == len(per_seed),
        "score_optimal_mean_balanced_retention_at_least_99_5_percent":
            score_retention >= 0.995,
        "single_index_dimension_reduction_is_25_percent":
            math.isclose(
                1.0 - target_dim / 384.0,
                0.25,
                abs_tol=1e-12,
            ),
    }

    report = {
        "dataset": args.dataset,
        "seeds": seeds,
        "protocol": {
            "split": "test",
            "hyperparameter_search": False,
            "target_dim": target_dim,
            "random_projection_seeds": projection_seeds,
            "note": (
                "The 288D target was frozen before this ablation. "
                "Methods are predefined baselines, not test-selected variants."
            ),
        },
        "per_seed": per_seed,
        "aggregate": {
            "methods": aggregate_methods,
            "score_optimal_balanced_retention_vs_fixed_exact":
                score_retention,
        },
        "efficiency": {
            "fixed_item_index_count": 2,
            "exact_single_item_index_count": 1,
            "compressed_item_index_count": 1,
            "fixed_total_compute_dimension": 384,
            "compressed_compute_dimension": target_dim,
            "compressed_storage_and_dot_reduction": float(
                1.0 - target_dim / 384.0
            ),
        },
        "decision": {
            "score_beats_pca_seeds": int(score_beats_pca_seeds),
            "score_beats_random_seeds":
                int(score_beats_random_seeds),
            "score_error_beats_pca_seeds":
                int(score_error_beats_pca_seeds),
            "score_error_beats_random_seeds":
                int(score_error_beats_random_seeds),
            "checks": checks,
            "passed_all": bool(all(checks.values())),
        },
    }

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = project_root / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(
        "C2SIF_CORE_ABLATION_AGGREGATE = {}".format(
            json.dumps(report["aggregate"], ensure_ascii=False)
        ),
        flush=True,
    )
    print(
        "C2SIF_CORE_ABLATION_DECISION = {}".format(
            json.dumps(report["decision"], ensure_ascii=False)
        ),
        flush=True,
    )
    print("RESULT_SAVED =", str(output_path), flush=True)


if __name__ == "__main__":
    main()
