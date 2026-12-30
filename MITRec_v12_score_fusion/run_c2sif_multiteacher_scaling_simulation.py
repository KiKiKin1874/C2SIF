#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Controlled M=2/3/4 scalability simulation for C²SIF.

This script uses the real frozen Sports A0/A3 embeddings as the M=2 base.
Additional teachers are synthetic score factors constructed by mixing the
empirical rank-d fused score subspace with orthogonal residual subspaces at
controlled score-cosine targets.

The experiment is label-free:
- no training labels are loaded;
- no validation or test targets are loaded;
- no Recall/NDCG metric is computed;
- the only selection target is 99.5% retained Frobenius score energy.

The output is a scalability simulation, not a real M=3/M=4 recommendation
experiment.

Python 3.8 compatible.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from validate_c2sif_pq_baseline import (
    load_embedding_pair,
    load_seed_rows,
    parse_int_list,
    resolve_path,
    sha256_file,
)

EXPECTED_DATASET = "sports"
EXPECTED_SEEDS = [42, 999, 2024]
DEFAULT_REDUNDANCY = {
    "high": 0.90,
    "medium": 0.50,
    "low": 0.10,
}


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


def canonicalize_columns(matrix: torch.Tensor) -> torch.Tensor:
    """Resolve QR/SVD sign ambiguity deterministically."""
    output = matrix.clone()
    for column in range(output.shape[1]):
        pivot = int(torch.argmax(torch.abs(output[:, column])).item())
        if float(output[pivot, column]) < 0.0:
            output[:, column].mul_(-1.0)
    return output


def score_frobenius_norm_sq(
    users: torch.Tensor,
    items: torch.Tensor,
) -> float:
    """Compute ||U I^T||_F^2 without materializing U I^T."""
    user_gram = users.T @ users
    item_gram = items.T @ items
    value = torch.sum(user_gram * item_gram)
    return float(value.detach().cpu())


def score_inner_product(
    users_a: torch.Tensor,
    items_a: torch.Tensor,
    users_b: torch.Tensor,
    items_b: torch.Tensor,
) -> float:
    """Compute <Ua Ia^T, Ub Ib^T>_F implicitly."""
    cross_users = users_a.T @ users_b
    cross_items = items_a.T @ items_b
    value = torch.sum(cross_users * cross_items)
    return float(value.detach().cpu())


def score_cosine(
    users_a: torch.Tensor,
    items_a: torch.Tensor,
    users_b: torch.Tensor,
    items_b: torch.Tensor,
) -> float:
    numerator = score_inner_product(
        users_a,
        items_a,
        users_b,
        items_b,
    )
    denominator = math.sqrt(
        max(score_frobenius_norm_sq(users_a, items_a), 1e-30)
        * max(score_frobenius_norm_sq(users_b, items_b), 1e-30)
    )
    return float(numerator / denominator)


@torch.no_grad()
def score_svd_bases(
    users: torch.Tensor,
    items: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return orthonormal score singular bases and singular values."""
    q_user, r_user = torch.linalg.qr(users, mode="reduced")
    q_item, r_item = torch.linalg.qr(items, mode="reduced")
    core = r_user @ r_item.T
    left, singular, right_h = torch.linalg.svd(
        core,
        full_matrices=False,
    )
    user_basis = canonicalize_columns(q_user @ left)
    item_basis = q_item @ right_h.T
    # Pair signs using the already canonicalized user basis.
    raw_user = q_user @ left
    for column in range(user_basis.shape[1]):
        pivot = int(torch.argmax(torch.abs(raw_user[:, column])).item())
        if float(raw_user[pivot, column]) < 0.0:
            item_basis[:, column].mul_(-1.0)
    return (
        user_basis.contiguous(),
        item_basis.contiguous(),
        singular.contiguous(),
    )


@torch.no_grad()
def fused_score_spectrum(
    teachers: Sequence[Tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    """Singular spectrum of the equal-weight teacher score ensemble."""
    if len(teachers) < 1:
        raise ValueError("At least one teacher is required")
    weight_root = 1.0 / math.sqrt(float(len(teachers)))
    users = torch.cat(
        [weight_root * pair[0] for pair in teachers],
        dim=1,
    )
    items = torch.cat(
        [weight_root * pair[1] for pair in teachers],
        dim=1,
    )
    q_user, r_user = torch.linalg.qr(users, mode="reduced")
    q_item, r_item = torch.linalg.qr(items, mode="reduced")
    del q_user, q_item
    core = r_user @ r_item.T
    singular = torch.linalg.svdvals(core)
    return singular.contiguous()


def effective_rank_for_energy(
    singular: torch.Tensor,
    retained_energy_floor: float,
) -> int:
    """Smallest k retaining the requested squared-singular-value energy."""
    floor = float(retained_energy_floor)
    if not 0.0 < floor <= 1.0:
        raise ValueError("retained_energy_floor must be in (0, 1]")
    energy = torch.square(
        torch.clamp(singular, min=0.0)
    )
    total = float(torch.sum(energy).detach().cpu())
    if total <= 0.0:
        raise ValueError("Score spectrum has zero Frobenius energy")
    cumulative = torch.cumsum(energy, dim=0) / torch.sum(energy)
    index = int(
        torch.searchsorted(
            cumulative,
            torch.tensor(
                floor,
                dtype=cumulative.dtype,
                device=cumulative.device,
            ),
            right=False,
        ).item()
    )
    return min(index + 1, int(len(singular)))


def retained_energy_at_rank(
    singular: torch.Tensor,
    rank: int,
) -> float:
    rank = int(rank)
    if rank <= 0 or rank > int(len(singular)):
        raise ValueError("rank outside spectrum")
    energy = torch.square(
        torch.clamp(singular, min=0.0)
    )
    return float(
        (
            torch.sum(energy[:rank])
            / torch.sum(energy)
        ).detach().cpu()
    )


@torch.no_grad()
def orthogonal_random_basis(
    rows: int,
    columns: int,
    forbidden: Sequence[torch.Tensor],
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Generate a deterministic orthonormal basis outside forbidden spans."""
    if rows < columns:
        raise ValueError("rows must be >= columns")
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    candidate = torch.randn(
        rows,
        columns,
        generator=generator,
        device=device,
        dtype=dtype,
    )
    # Two projection/QR passes reduce numerical leakage.
    for _ in range(2):
        for basis in forbidden:
            candidate = candidate - basis @ (basis.T @ candidate)
        candidate, _ = torch.linalg.qr(
            candidate,
            mode="reduced",
        )
    return canonicalize_columns(candidate).contiguous()


@torch.no_grad()
def build_synthetic_teacher(
    reference_user_basis: torch.Tensor,
    reference_item_basis: torch.Tensor,
    reference_singular: torch.Tensor,
    target_score_cosine: float,
    user_forbidden: Sequence[torch.Tensor],
    item_forbidden: Sequence[torch.Tensor],
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Create a rank-d teacher with controlled cosine to a reference score.

    Let rho = sqrt(target_score_cosine). User and item singular bases use
    rho * Q_ref + sqrt(1-rho^2) * Q_res. Because Q_res is orthogonal to
    Q_ref on both sides, the resulting score cosine to the reference is
    target_score_cosine up to numerical precision.
    """
    target = float(target_score_cosine)
    if not 0.0 <= target <= 1.0:
        raise ValueError("target_score_cosine must be in [0, 1]")
    d = int(reference_singular.numel())
    if reference_user_basis.shape[1] != d:
        raise ValueError("reference user basis dimension mismatch")
    if reference_item_basis.shape[1] != d:
        raise ValueError("reference item basis dimension mismatch")

    rho = math.sqrt(target)
    residual_weight = math.sqrt(max(0.0, 1.0 - rho * rho))
    user_residual = orthogonal_random_basis(
        rows=int(reference_user_basis.shape[0]),
        columns=d,
        forbidden=user_forbidden,
        seed=int(seed),
        device=reference_user_basis.device,
        dtype=reference_user_basis.dtype,
    )
    item_residual = orthogonal_random_basis(
        rows=int(reference_item_basis.shape[0]),
        columns=d,
        forbidden=item_forbidden,
        seed=int(seed) + 10_000_019,
        device=reference_item_basis.device,
        dtype=reference_item_basis.dtype,
    )

    new_user_basis = (
        rho * reference_user_basis
        + residual_weight * user_residual
    )
    new_item_basis = (
        rho * reference_item_basis
        + residual_weight * item_residual
    )
    # Numerical re-normalization only; no rotation is introduced.
    user_norm = torch.linalg.vector_norm(
        new_user_basis,
        dim=0,
    )
    item_norm = torch.linalg.vector_norm(
        new_item_basis,
        dim=0,
    )
    new_user_basis = new_user_basis / user_norm
    new_item_basis = new_item_basis / item_norm

    root = torch.sqrt(
        torch.clamp(reference_singular, min=0.0)
    )
    reference_users = reference_user_basis * root
    reference_items = reference_item_basis * root
    new_users = new_user_basis * root
    new_items = new_item_basis * root

    actual = score_cosine(
        reference_users,
        reference_items,
        new_users,
        new_items,
    )
    audit = {
        "target_score_cosine_vs_reference": target,
        "actual_score_cosine_vs_reference": actual,
        "absolute_cosine_error": abs(actual - target),
        "user_basis_max_orthogonality_error": float(
            torch.max(
                torch.abs(
                    new_user_basis.T @ new_user_basis
                    - torch.eye(
                        d,
                        device=new_user_basis.device,
                        dtype=new_user_basis.dtype,
                    )
                )
            ).detach().cpu()
        ),
        "item_basis_max_orthogonality_error": float(
            torch.max(
                torch.abs(
                    new_item_basis.T @ new_item_basis
                    - torch.eye(
                        d,
                        device=new_item_basis.device,
                        dtype=new_item_basis.dtype,
                    )
                )
            ).detach().cpu()
        ),
    }
    return (
        new_users.contiguous(),
        new_items.contiguous(),
        {
            **audit,
            "_user_residual": user_residual,
            "_item_residual": item_residual,
        },
    )


def pairwise_score_cosines(
    teachers: Sequence[Tuple[torch.Tensor, torch.Tensor]],
) -> List[float]:
    values: List[float] = []
    for left in range(len(teachers)):
        for right in range(left + 1, len(teachers)):
            values.append(
                score_cosine(
                    teachers[left][0],
                    teachers[left][1],
                    teachers[right][0],
                    teachers[right][1],
                )
            )
    return values


@torch.no_grad()
def build_reference_subspace(
    base_teachers: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    teacher_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rank-d empirical reference from the real M=2 fused score."""
    weight_root = 1.0 / math.sqrt(float(len(base_teachers)))
    users = torch.cat(
        [weight_root * pair[0] for pair in base_teachers],
        dim=1,
    )
    items = torch.cat(
        [weight_root * pair[1] for pair in base_teachers],
        dim=1,
    )
    user_basis, item_basis, singular = score_svd_bases(
        users,
        items,
    )
    d = int(teacher_dim)
    return (
        user_basis[:, :d].contiguous(),
        item_basis[:, :d].contiguous(),
        singular[:d].contiguous(),
    )


def parse_redundancy(raw: str) -> Dict[str, float]:
    result: Dict[str, float] = {}
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        if "=" not in token:
            raise ValueError(
                "Redundancy entries must use name=value"
            )
        name, value_raw = token.split("=", 1)
        name = name.strip()
        value = float(value_raw)
        if not name:
            raise ValueError("Redundancy name is empty")
        if not 0.0 <= value <= 1.0:
            raise ValueError(
                "Redundancy cosine must be in [0, 1]"
            )
        result[name] = value
    if not result:
        raise ValueError("No redundancy levels supplied")
    return result


def run_selftest() -> None:
    rng = np.random.default_rng(123)
    teachers = []
    for _ in range(3):
        u = torch.tensor(
            rng.normal(size=(12, 4)),
            dtype=torch.float64,
        )
        i = torch.tensor(
            rng.normal(size=(10, 4)),
            dtype=torch.float64,
        )
        teachers.append((u, i))
    spectrum = fused_score_spectrum(teachers)
    explicit = sum(
        u @ i.T for u, i in teachers
    ) / len(teachers)
    expected = torch.linalg.svdvals(explicit)
    torch.testing.assert_close(
        spectrum[: len(expected)],
        expected,
        rtol=1e-9,
        atol=1e-9,
    )
    assert effective_rank_for_energy(
        torch.tensor(
            [4.0, 3.0, 1.0],
            dtype=torch.float64,
        ),
        0.95,
    ) == 2
    print(
        "C2SIF_MULTITEACHER_SCALING_SELFTEST = PASS"
    )


def aggregate_rows(
    per_seed: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    grouped: Dict[
        Tuple[int, str],
        List[Mapping[str, Any]],
    ] = {}
    for seed_row in per_seed:
        for row in seed_row["conditions"]:
            key = (
                int(row["teacher_count"]),
                str(row["redundancy_level"]),
            )
            grouped.setdefault(key, []).append(row)

    output: List[Dict[str, Any]] = []
    for key in sorted(
        grouped,
        key=lambda value: (value[0], value[1]),
    ):
        teacher_count, redundancy_level = key
        rows = grouped[key]
        result = {
            "teacher_count": teacher_count,
            "redundancy_level": redundancy_level,
            "target_score_cosine_vs_reference": (
                None
                if redundancy_level == "real_m2"
                else float(
                    rows[0][
                        "target_score_cosine_vs_reference"
                    ]
                )
            ),
            "exact_dimension": int(
                rows[0]["exact_dimension"]
            ),
            "effective_rank": summarize([
                row["effective_rank"] for row in rows
            ]),
            "rank_ratio_k_over_D": summarize([
                row["rank_ratio_k_over_D"]
                for row in rows
            ]),
            "theoretical_fp32_item_storage_reduction":
                summarize([
                    row[
                        "theoretical_fp32_item_storage_reduction"
                    ]
                    for row in rows
                ]),
            "mean_pairwise_score_cosine": summarize([
                row["mean_pairwise_score_cosine"]
                for row in rows
            ]),
            "minimum_pairwise_score_cosine": summarize([
                row["minimum_pairwise_score_cosine"]
                for row in rows
            ]),
            "retained_frobenius_energy_at_k": summarize([
                row[
                    "retained_frobenius_energy_at_k"
                ]
                for row in rows
            ]),
        }
        output.append(result)
    return output


def write_csv(
    path: Path,
    aggregate: Sequence[Mapping[str, Any]],
) -> None:
    rows: List[Dict[str, Any]] = []
    for row in aggregate:
        rows.append({
            "teacher_count": row["teacher_count"],
            "redundancy_level":
                row["redundancy_level"],
            "target_score_cosine_vs_reference":
                row[
                    "target_score_cosine_vs_reference"
                ],
            "exact_dimension":
                row["exact_dimension"],
            "effective_rank_mean":
                row["effective_rank"]["mean"],
            "effective_rank_std":
                row["effective_rank"]["std"],
            "rank_ratio_mean":
                row["rank_ratio_k_over_D"]["mean"],
            "rank_ratio_std":
                row["rank_ratio_k_over_D"]["std"],
            "storage_reduction_mean":
                row[
                    "theoretical_fp32_item_storage_reduction"
                ]["mean"],
            "storage_reduction_std":
                row[
                    "theoretical_fp32_item_storage_reduction"
                ]["std"],
            "mean_pairwise_score_cosine_mean":
                row[
                    "mean_pairwise_score_cosine"
                ]["mean"],
            "mean_pairwise_score_cosine_std":
                row[
                    "mean_pairwise_score_cosine"
                ]["std"],
            "retained_energy_mean":
                row[
                    "retained_frobenius_energy_at_k"
                ]["mean"],
        })
    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def run_simulation(args: argparse.Namespace) -> None:
    project_root = Path(args.project_root).resolve()
    dataset = str(args.dataset).lower()
    if dataset != EXPECTED_DATASET:
        raise ValueError(
            "Formal simulation is locked to Sports"
        )
    seeds = parse_int_list(args.seeds)
    if seeds != EXPECTED_SEEDS:
        raise ValueError(
            "Formal simulation requires seeds {}".format(
                EXPECTED_SEEDS
            )
        )
    teacher_counts = parse_int_list(
        args.teacher_counts
    )
    if teacher_counts != [2, 3, 4]:
        raise ValueError(
            "Formal simulation requires M=2,3,4"
        )
    redundancy = parse_redundancy(
        args.redundancy_levels
    )
    if redundancy != DEFAULT_REDUNDANCY:
        raise ValueError(
            "Formal redundancy grid must be {}".format(
                DEFAULT_REDUNDANCY
            )
        )
    energy_floor = float(
        args.retained_energy_floor
    )
    if abs(energy_floor - 0.995) > 1e-12:
        raise ValueError(
            "Formal retained-energy floor must be 0.995"
        )

    output_path = resolve_path(
        args.output,
        project_root,
        must_exist=False,
    )
    csv_path = resolve_path(
        args.output_csv,
        project_root,
        must_exist=False,
    )
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    csv_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    if (
        output_path.exists()
        or csv_path.exists()
    ) and not args.overwrite:
        raise FileExistsError(
            "Simulation output already exists; "
            "do not silently overwrite"
        )

    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested but unavailable"
            )
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    torch.set_num_threads(
        int(args.cpu_threads)
    )
    manifest_path, seed_rows = load_seed_rows(
        project_root,
        dataset,
    )

    print("=" * 132)
    print("C²SIF CONTROLLED MULTI-TEACHER SCALABILITY SIMULATION")
    print("=" * 132)
    print("dataset =", dataset)
    print("seeds =", seeds)
    print("teacher_counts =", teacher_counts)
    print("redundancy_levels =", redundancy)
    print("retained_energy_floor =", energy_floor)
    print("device =", device)
    print("labels_used =", False)
    print("validation_targets_used =", False)
    print("test_targets_used =", False)
    print("recommendation_metrics_computed =", False)
    print(
        "interpretation = controlled score-spectrum simulation, "
        "not a real M=3/M=4 recommendation experiment",
        flush=True,
    )

    per_seed: List[Dict[str, Any]] = []

    for seed_row in seed_rows:
        seed = int(seed_row["seed"])
        if seed not in seeds:
            continue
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
            user_a0.shape != user_a3.shape
            or item_a0.shape != item_a3.shape
        ):
            raise ValueError(
                "Sports teacher shapes differ"
            )
        teacher_dim = int(user_a0.shape[1])
        if teacher_dim != 192:
            raise ValueError(
                "Expected Sports teacher_dim=192"
            )

        base_teachers = [
            (
                torch.from_numpy(user_a0).to(device),
                torch.from_numpy(item_a0).to(device),
            ),
            (
                torch.from_numpy(user_a3).to(device),
                torch.from_numpy(item_a3).to(device),
            ),
        ]
        reference_user, reference_item, reference_singular = (
            build_reference_subspace(
                base_teachers,
                teacher_dim=teacher_dim,
            )
        )
        reference_root = torch.sqrt(
            torch.clamp(
                reference_singular,
                min=0.0,
            )
        )
        reference_teacher = (
            reference_user * reference_root,
            reference_item * reference_root,
        )

        conditions: List[Dict[str, Any]] = []
        base_spectrum = fused_score_spectrum(
            base_teachers
        )
        base_k = effective_rank_for_energy(
            base_spectrum,
            energy_floor,
        )
        base_cosines = pairwise_score_cosines(
            base_teachers
        )
        conditions.append({
            "teacher_count": 2,
            "redundancy_level": "real_m2",
            "target_score_cosine_vs_reference":
                None,
            "exact_dimension":
                2 * teacher_dim,
            "effective_rank": base_k,
            "rank_ratio_k_over_D":
                float(base_k / (2 * teacher_dim)),
            "theoretical_fp32_item_storage_reduction":
                float(
                    1.0
                    - base_k
                    / (2 * teacher_dim)
                ),
            "retained_frobenius_energy_at_k":
                retained_energy_at_rank(
                    base_spectrum,
                    base_k,
                ),
            "mean_pairwise_score_cosine":
                float(statistics.mean(base_cosines)),
            "minimum_pairwise_score_cosine":
                float(min(base_cosines)),
            "maximum_pairwise_score_cosine":
                float(max(base_cosines)),
            "spectrum": [
                float(value)
                for value in (
                    base_spectrum.detach()
                    .cpu()
                    .to(torch.float64)
                    .numpy()
                )
            ],
            "synthetic_teacher_audits": [],
        })

        print(
            "\nseed={} M=2 real k={} D={} k/D={:.4f}".format(
                seed,
                base_k,
                2 * teacher_dim,
                base_k / (2 * teacher_dim),
            ),
            flush=True,
        )

        for level, target_cosine in redundancy.items():
            user_forbidden = [reference_user]
            item_forbidden = [reference_item]
            synthetic_teachers: List[
                Tuple[torch.Tensor, torch.Tensor]
            ] = []
            synthetic_audits: List[Dict[str, Any]] = []

            # Build two nested synthetic teachers once. The M=3 condition
            # uses the first and M=4 uses both, so teacher-count effects are
            # not confounded by a different synthetic draw.
            for synthetic_index in range(2):
                synthetic_seed = (
                    int(args.synthetic_seed_base)
                    + seed * 100
                    + synthetic_index
                    + {
                        "high": 1_000_000,
                        "medium": 2_000_000,
                        "low": 3_000_000,
                    }[level]
                )
                new_user, new_item, audit = (
                    build_synthetic_teacher(
                        reference_user_basis=
                            reference_user,
                        reference_item_basis=
                            reference_item,
                        reference_singular=
                            reference_singular,
                        target_score_cosine=
                            target_cosine,
                        user_forbidden=
                            user_forbidden,
                        item_forbidden=
                            item_forbidden,
                        seed=synthetic_seed,
                    )
                )
                residual_user = audit.pop(
                    "_user_residual"
                )
                residual_item = audit.pop(
                    "_item_residual"
                )
                user_forbidden.append(residual_user)
                item_forbidden.append(residual_item)
                audit.update({
                    "synthetic_teacher_index":
                        synthetic_index + 1,
                    "synthetic_seed":
                        synthetic_seed,
                })
                if (
                    audit["absolute_cosine_error"]
                    > float(args.cosine_tolerance)
                ):
                    raise RuntimeError(
                        "Synthetic teacher cosine audit failed: {}".format(
                            audit
                        )
                    )
                synthetic_audits.append(audit)
                synthetic_teachers.append(
                    (new_user, new_item)
                )

            for teacher_count in (3, 4):
                extra_count = teacher_count - 2
                teachers = (
                    list(base_teachers)
                    + synthetic_teachers[:extra_count]
                )
                audits = [
                    dict(row)
                    for row in synthetic_audits[
                        :extra_count
                    ]
                ]

                spectrum = fused_score_spectrum(
                    teachers
                )
                effective_rank = (
                    effective_rank_for_energy(
                        spectrum,
                        energy_floor,
                    )
                )
                exact_dim = (
                    teacher_count * teacher_dim
                )
                pairwise = pairwise_score_cosines(
                    teachers
                )
                row = {
                    "teacher_count":
                        teacher_count,
                    "redundancy_level": level,
                    "target_score_cosine_vs_reference":
                        target_cosine,
                    "exact_dimension": exact_dim,
                    "effective_rank":
                        effective_rank,
                    "rank_ratio_k_over_D":
                        float(
                            effective_rank
                            / exact_dim
                        ),
                    "theoretical_fp32_item_storage_reduction":
                        float(
                            1.0
                            - effective_rank
                            / exact_dim
                        ),
                    "retained_frobenius_energy_at_k":
                        retained_energy_at_rank(
                            spectrum,
                            effective_rank,
                        ),
                    "mean_pairwise_score_cosine":
                        float(
                            statistics.mean(pairwise)
                        ),
                    "minimum_pairwise_score_cosine":
                        float(min(pairwise)),
                    "maximum_pairwise_score_cosine":
                        float(max(pairwise)),
                    "spectrum": [
                        float(value)
                        for value in (
                            spectrum.detach()
                            .cpu()
                            .to(torch.float64)
                            .numpy()
                        )
                    ],
                    "synthetic_teacher_audits":
                        audits,
                }
                conditions.append(row)
                print(
                    "seed={} M={} redundancy={} target_cos={:.2f} "
                    "pair_cos={:.4f} k={} D={} k/D={:.4f} "
                    "reduction={:.2f}%".format(
                        seed,
                        teacher_count,
                        level,
                        target_cosine,
                        row[
                            "mean_pairwise_score_cosine"
                        ],
                        effective_rank,
                        exact_dim,
                        row[
                            "rank_ratio_k_over_D"
                        ],
                        100.0
                        * row[
                            "theoretical_fp32_item_storage_reduction"
                        ],
                    ),
                    flush=True,
                )
                del (
                    teachers,
                    spectrum,
                    pairwise,
                    audits,
                )
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            del (
                synthetic_teachers,
                synthetic_audits,
                user_forbidden,
                item_forbidden,
            )
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        per_seed.append({
            "seed": seed,
            "source_paths": {
                "a0_path": str(a0_path),
                "a3_path": str(a3_path),
            },
            "source_hashes": {
                "a0_sha256":
                    sha256_file(a0_path),
                "a3_sha256":
                    sha256_file(a3_path),
            },
            "dimensions": {
                "num_users":
                    int(user_a0.shape[0]),
                "num_items":
                    int(item_a0.shape[0]),
                "teacher_dim":
                    teacher_dim,
            },
            "reference": {
                "construction":
                    "rank-d score-SVD of the real equal-weight M=2 ensemble",
                "rank":
                    teacher_dim,
                "score_frobenius_norm_sq":
                    score_frobenius_norm_sq(
                        reference_teacher[0],
                        reference_teacher[1],
                    ),
            },
            "conditions": conditions,
        })

        del (
            user_a0,
            item_a0,
            user_a3,
            item_a3,
            base_teachers,
            reference_user,
            reference_item,
            reference_singular,
            reference_root,
            reference_teacher,
            base_spectrum,
            base_cosines,
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    aggregate = aggregate_rows(per_seed)
    report = {
        "artifact_type":
            "c2sif_multiteacher_scalability_simulation",
        "status": "SIMULATION_EXECUTED",
        "dataset": dataset,
        "seeds": seeds,
        "protocol": {
            "simulation_type":
                "real M=2 Sports embeddings plus controlled synthetic score teachers",
            "teacher_counts":
                teacher_counts,
            "redundancy_levels":
                redundancy,
            "retained_frobenius_energy_floor":
                energy_floor,
            "synthetic_teacher_reference":
                "rank-192 score-SVD subspace of the real equal-weight M=2 ensemble",
            "synthetic_teacher_construction":
                "reference singular bases mixed with orthogonal residual bases",
            "labels_used": False,
            "validation_targets_used": False,
            "test_targets_used": False,
            "recommendation_metrics_computed":
                False,
            "interpretation_constraint":
                "This is a controlled score-spectrum scalability simulation, "
                "not a real M=3/M=4 recommendation experiment and not evidence "
                "that Recall or NDCG is preserved.",
        },
        "source_manifest": {
            "path": str(manifest_path),
            "sha256":
                sha256_file(manifest_path),
        },
        "environment": {
            "python": sys.version,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "device": str(device),
            "gpu_name": (
                torch.cuda.get_device_name(0)
                if device.type == "cuda"
                else None
            ),
            "cpu_count": os.cpu_count(),
            "cpu_threads":
                int(args.cpu_threads),
        },
        "per_seed": per_seed,
        "aggregate": aggregate,
    }

    temporary = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )
    temporary.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(output_path)
    write_csv(csv_path, aggregate)

    print("\n" + "=" * 132)
    print("MULTI-TEACHER SCALABILITY AGGREGATE")
    print("=" * 132)
    for row in aggregate:
        print(
            "M={} redundancy={:7s} "
            "k={:.2f}±{:.2f} D={} "
            "k/D={:.4f}±{:.4f} "
            "storage_reduction={:.2f}% "
            "pair_cos={:.4f}".format(
                row["teacher_count"],
                row["redundancy_level"],
                row["effective_rank"]["mean"],
                row["effective_rank"]["std"],
                row["exact_dimension"],
                row[
                    "rank_ratio_k_over_D"
                ]["mean"],
                row[
                    "rank_ratio_k_over_D"
                ]["std"],
                100.0
                * row[
                    "theoretical_fp32_item_storage_reduction"
                ]["mean"],
                row[
                    "mean_pairwise_score_cosine"
                ]["mean"],
            )
        )
    print()
    print("RESULT_JSON =", output_path)
    print("RESULT_CSV =", csv_path)
    print(
        "RESULT_JSON_SHA256 =",
        sha256_file(output_path),
    )
    print(
        "RESULT_CSV_SHA256 =",
        sha256_file(csv_path),
    )
    print(
        "C2SIF_MULTITEACHER_SCALING_SIMULATION = PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("selftest", "simulate"),
        default="selftest",
    )
    parser.add_argument(
        "--project_root",
        default=".",
    )
    parser.add_argument(
        "--dataset",
        default="sports",
    )
    parser.add_argument(
        "--seeds",
        default="42,999,2024",
    )
    parser.add_argument(
        "--teacher_counts",
        default="2,3,4",
    )
    parser.add_argument(
        "--redundancy_levels",
        default="high=0.9,medium=0.5,low=0.1",
    )
    parser.add_argument(
        "--retained_energy_floor",
        type=float,
        default=0.995,
    )
    parser.add_argument(
        "--synthetic_seed_base",
        type=int,
        default=20260801,
    )
    parser.add_argument(
        "--cosine_tolerance",
        type=float,
        default=5e-5,
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda",
    )
    parser.add_argument(
        "--cpu_threads",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--output",
        default=(
            "formal_c2sif_scalability_results/"
            "sports_multiteacher_scalability_simulation.json"
        ),
    )
    parser.add_argument(
        "--output_csv",
        default=(
            "formal_c2sif_scalability_results/"
            "sports_multiteacher_scalability_summary.csv"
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
    run_simulation(args)


if __name__ == "__main__":
    main()
