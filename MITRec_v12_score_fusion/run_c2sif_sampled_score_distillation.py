#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sampled score-distillation baseline for C²SIF.

Modes
-----
selftest
    Run deterministic unit-level protocol checks.
validate
    Train two same-dimension embedding-table students using sampled teacher
    scores only, evaluate them on validation interactions, select one
    candidate per dataset, save only the selected checkpoints, and write a
    frozen pre-test manifest.
test
    Verify the frozen manifest and selected checkpoint hashes, then execute
    one untouched test evaluation.

Student
-------
The student is a transductive two-tower embedding model with one k-dimensional
vector per user and item. Its deployed index/query storage is therefore the
same shape as C²SIF. Training minimizes teacher-score MSE, optionally combined
with pairwise score-difference MSE. No recommendation labels are used for
training. Validation interactions are used only to choose between two locked
distillation objectives.

This is a deliberately small but direct knowledge-distillation baseline:
it is iterative and sampled, whereas C²SIF is deterministic and closed-form.

Python 3.8 compatible.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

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
)

EXPECTED_DATASETS = ["sports", "baby", "clothing"]
EXPECTED_SEEDS = [42, 999, 2024]
EXPECTED_CONFIGS: Dict[str, Dict[str, int]] = {
    "sports": {
        "teacher_dimension": 192,
        "exact_dimension": 384,
        "target_dimension": 288,
    },
    "baby": {
        "teacher_dimension": 256,
        "exact_dimension": 512,
        "target_dimension": 320,
    },
    "clothing": {
        "teacher_dimension": 256,
        "exact_dimension": 512,
        "target_dimension": 384,
    },
}
PROTOCOL_VERSION = "c2sif-sampled-score-kd-v1"


@dataclass(frozen=True)
class DistillationCandidate:
    candidate_id: str
    steps: int
    batch_size: int
    learning_rate: float
    pairwise_weight: float

    def __post_init__(self) -> None:
        if not self.candidate_id:
            raise ValueError("candidate_id must not be empty")
        if int(self.steps) <= 0:
            raise ValueError("steps must be positive")
        if int(self.batch_size) <= 0:
            raise ValueError("batch_size must be positive")
        if float(self.learning_rate) <= 0.0:
            raise ValueError("learning_rate must be positive")
        if not 0.0 <= float(self.pairwise_weight) <= 1.0:
            raise ValueError("pairwise_weight must be in [0, 1]")


LOCKED_CANDIDATES = (
    DistillationCandidate(
        candidate_id="score_mse",
        steps=1000,
        batch_size=16384,
        learning_rate=0.03,
        pairwise_weight=0.0,
    ),
    DistillationCandidate(
        candidate_id="score_plus_pairwise",
        steps=1000,
        batch_size=16384,
        learning_rate=0.03,
        pairwise_weight=0.5,
    ),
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


def verify_file_hash(path: Path, expected_sha256: str) -> str:
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    expected = str(expected_sha256).strip().lower()
    if len(expected) != 64:
        raise ValueError("Expected SHA256 must have 64 characters")
    try:
        int(expected, 16)
    except ValueError as error:
        raise ValueError("Expected SHA256 is not hexadecimal") from error
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(
            "SHA256 mismatch for {}: got {}, expected {}".format(
                path, actual, expected
            )
        )
    return actual


def row_centered_fidelity(
    exact_scores: np.ndarray,
    approximate_scores: np.ndarray,
    topk: int,
) -> Dict[str, float]:
    exact = np.asarray(exact_scores, dtype=np.float64)
    approximate = np.asarray(approximate_scores, dtype=np.float64)
    if exact.shape != approximate.shape or exact.ndim != 2:
        raise ValueError("Score matrices must be equal-shape 2D arrays")
    exact_centered = exact - exact.mean(axis=1, keepdims=True)
    approximate_centered = (
        approximate - approximate.mean(axis=1, keepdims=True)
    )
    denominator = max(
        float(np.linalg.norm(exact_centered)),
        1e-12,
    )
    error = float(
        np.linalg.norm(approximate_centered - exact_centered)
        / denominator
    )
    k = min(int(topk), int(exact.shape[1]))
    exact_top = np.argpartition(
        -exact, kth=k - 1, axis=1
    )[:, :k]
    approximate_top = np.argpartition(
        -approximate, kth=k - 1, axis=1
    )[:, :k]
    overlaps = []
    for row in range(exact.shape[0]):
        overlaps.append(
            len(
                set(exact_top[row].tolist()).intersection(
                    approximate_top[row].tolist()
                )
            )
            / float(k)
        )
    return {
        "row_centered_relative_frobenius_error": error,
        "top{}_overlap".format(k): float(statistics.mean(overlaps)),
    }


def fidelity_diagnostics(
    exact_users: np.ndarray,
    exact_items: np.ndarray,
    approximate_users: np.ndarray,
    approximate_items: np.ndarray,
    seed: int,
    topk: int = 20,
    sample_users: int = 512,
    sample_items: int = 4096,
) -> Dict[str, float]:
    rng = np.random.default_rng(910000 + int(seed))
    user_ids = np.sort(
        rng.choice(
            exact_users.shape[0],
            size=min(int(sample_users), exact_users.shape[0]),
            replace=False,
        )
    )
    item_ids = np.sort(
        rng.choice(
            exact_items.shape[0],
            size=min(int(sample_items), exact_items.shape[0]),
            replace=False,
        )
    )
    exact_scores = (
        exact_users[user_ids].astype(np.float64, copy=False)
        @ exact_items[item_ids].astype(np.float64, copy=False).T
    )
    approximate_scores = (
        approximate_users[user_ids].astype(np.float64, copy=False)
        @ approximate_items[item_ids].astype(np.float64, copy=False).T
    )
    result = row_centered_fidelity(
        exact_scores,
        approximate_scores,
        topk=topk,
    )
    result["sample_users"] = int(len(user_ids))
    result["sample_items"] = int(len(item_ids))
    return result


def distillation_loss(
    teacher_a: torch.Tensor,
    teacher_b: torch.Tensor,
    student_a: torch.Tensor,
    student_b: torch.Tensor,
    teacher_scale: float,
    pairwise_weight: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    scale = max(float(teacher_scale), 1e-8)
    weight = float(pairwise_weight)
    score_mse = 0.5 * (
        torch.mean(torch.square((student_a - teacher_a) / scale))
        + torch.mean(torch.square((student_b - teacher_b) / scale))
    )
    pairwise_mse = torch.mean(
        torch.square(
            ((student_a - student_b) - (teacher_a - teacher_b))
            / (math.sqrt(2.0) * scale)
        )
    )
    loss = (1.0 - weight) * score_mse + weight * pairwise_mse
    return loss, {
        "score_mse": float(score_mse.detach().cpu()),
        "pairwise_mse": float(pairwise_mse.detach().cpu()),
        "total_loss": float(loss.detach().cpu()),
    }


def select_candidate(
    candidates: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    if not candidates:
        raise ValueError("No validation candidates")
    ranked = sorted(
        [dict(row) for row in candidates],
        key=lambda row: (
            -float(row["aggregate"]["balanced_score"]["mean"]),
            -float(row["aggregate"]["top20_overlap"]["mean"]),
            float(row["aggregate"]["training_seconds"]["mean"]),
            str(row["candidate_id"]),
        ),
    )
    selected = dict(ranked[0])
    selected["selection_rule"] = (
        "Highest three-seed mean validation Balanced score; "
        "ties broken by higher Top-20 overlap, lower training time, "
        "then candidate_id."
    )
    return selected


class DistilledEmbeddingStudent(torch.nn.Module):
    def __init__(
        self,
        num_users: int,
        num_items: int,
        target_dimension: int,
        initial_factor_std: float,
        seed: int,
        device: torch.device,
    ) -> None:
        super().__init__()
        torch.manual_seed(int(seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
        self.user = torch.nn.Embedding(
            int(num_users),
            int(target_dimension),
            sparse=True,
            device=device,
        )
        self.item = torch.nn.Embedding(
            int(num_items),
            int(target_dimension),
            sparse=True,
            device=device,
        )
        with torch.no_grad():
            self.user.weight.normal_(
                mean=0.0,
                std=float(initial_factor_std),
            )
            self.item.weight.normal_(
                mean=0.0,
                std=float(initial_factor_std),
            )

    def paired_scores(
        self,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
    ) -> torch.Tensor:
        return torch.sum(
            self.user(user_ids) * self.item(item_ids),
            dim=1,
        )


@torch.no_grad()
def estimate_teacher_scale(
    exact_users: torch.Tensor,
    exact_items: torch.Tensor,
    sample_pairs: int,
    seed: int,
) -> Dict[str, float]:
    generator = torch.Generator(device=exact_users.device)
    generator.manual_seed(int(seed))
    user_ids = torch.randint(
        0,
        int(exact_users.shape[0]),
        (int(sample_pairs),),
        generator=generator,
        device=exact_users.device,
    )
    item_ids = torch.randint(
        0,
        int(exact_items.shape[0]),
        (int(sample_pairs),),
        generator=generator,
        device=exact_users.device,
    )
    scores = torch.sum(
        exact_users[user_ids] * exact_items[item_ids],
        dim=1,
    )
    return {
        "mean": float(scores.mean().detach().cpu()),
        "std": float(
            torch.clamp(scores.std(unbiased=False), min=1e-8)
            .detach()
            .cpu()
        ),
        "sample_pairs": int(sample_pairs),
    }


def train_student(
    exact_users_np: np.ndarray,
    exact_items_np: np.ndarray,
    target_dimension: int,
    candidate: DistillationCandidate,
    training_seed: int,
    device: torch.device,
    log_every: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], Dict[str, Any]]:
    exact_users = torch.from_numpy(
        np.ascontiguousarray(exact_users_np, dtype=np.float32)
    ).to(device)
    exact_items = torch.from_numpy(
        np.ascontiguousarray(exact_items_np, dtype=np.float32)
    ).to(device)

    scale_audit = estimate_teacher_scale(
        exact_users,
        exact_items,
        sample_pairs=min(
            200000,
            max(
                20000,
                int(exact_users.shape[0])
                + int(exact_items.shape[0]),
            ),
        ),
        seed=int(training_seed) + 17,
    )
    teacher_scale = float(scale_audit["std"])
    initial_factor_std = math.sqrt(
        max(teacher_scale, 1e-6)
        / math.sqrt(float(target_dimension))
    )
    model = DistilledEmbeddingStudent(
        num_users=int(exact_users.shape[0]),
        num_items=int(exact_items.shape[0]),
        target_dimension=int(target_dimension),
        initial_factor_std=initial_factor_std,
        seed=int(training_seed),
        device=device,
    )
    optimizer = torch.optim.SparseAdam(
        model.parameters(),
        lr=float(candidate.learning_rate),
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(int(training_seed) + 1009)

    start = time.perf_counter()
    snapshots: List[Dict[str, float]] = []
    final_parts: Dict[str, float] = {}

    for step in range(1, int(candidate.steps) + 1):
        user_ids = torch.randint(
            0,
            int(exact_users.shape[0]),
            (int(candidate.batch_size),),
            generator=generator,
            device=device,
        )
        item_a_ids = torch.randint(
            0,
            int(exact_items.shape[0]),
            (int(candidate.batch_size),),
            generator=generator,
            device=device,
        )
        item_b_ids = torch.randint(
            0,
            int(exact_items.shape[0]),
            (int(candidate.batch_size),),
            generator=generator,
            device=device,
        )

        with torch.no_grad():
            teacher_a = torch.sum(
                exact_users[user_ids] * exact_items[item_a_ids],
                dim=1,
            )
            teacher_b = torch.sum(
                exact_users[user_ids] * exact_items[item_b_ids],
                dim=1,
            )

        student_a = model.paired_scores(user_ids, item_a_ids)
        student_b = model.paired_scores(user_ids, item_b_ids)
        loss, parts = distillation_loss(
            teacher_a,
            teacher_b,
            student_a,
            student_b,
            teacher_scale=teacher_scale,
            pairwise_weight=float(candidate.pairwise_weight),
        )
        if not torch.isfinite(loss):
            raise RuntimeError(
                "Non-finite KD loss at step {}".format(step)
            )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        final_parts = parts

        if (
            step == 1
            or step == int(candidate.steps)
            or step % int(log_every) == 0
        ):
            row = {"step": int(step), **parts}
            snapshots.append(row)
            print(
                "KD candidate={} step={}/{} loss={:.6f} "
                "score_mse={:.6f} pairwise_mse={:.6f}".format(
                    candidate.candidate_id,
                    step,
                    candidate.steps,
                    parts["total_loss"],
                    parts["score_mse"],
                    parts["pairwise_mse"],
                ),
                flush=True,
            )

    training_seconds = float(time.perf_counter() - start)
    users = np.ascontiguousarray(
        model.user.weight.detach().cpu().numpy(),
        dtype=np.float32,
    )
    items = np.ascontiguousarray(
        model.item.weight.detach().cpu().numpy(),
        dtype=np.float32,
    )
    state = {
        "artifact_type": "c2sif_sampled_score_kd_checkpoint",
        "protocol_version": PROTOCOL_VERSION,
        "candidate": asdict(candidate),
        "training_seed": int(training_seed),
        "target_dimension": int(target_dimension),
        "num_users": int(users.shape[0]),
        "num_items": int(items.shape[0]),
        "teacher_scale": scale_audit,
        "initial_factor_std": float(initial_factor_std),
        "user_embeddings": torch.from_numpy(users),
        "item_embeddings": torch.from_numpy(items),
        "labels_used_for_training": False,
    }
    metadata = {
        "training_seconds": training_seconds,
        "final_loss": final_parts,
        "loss_snapshots": snapshots,
        "teacher_scale": scale_audit,
        "initial_factor_std": float(initial_factor_std),
        "sampled_score_pairs": int(
            candidate.steps * candidate.batch_size * 2
        ),
        "sampled_pair_fraction_of_catalog": float(
            candidate.steps
            * candidate.batch_size
            * 2
            / (
                int(exact_users.shape[0])
                * int(exact_items.shape[0])
            )
        ),
        "student_parameter_bytes": int(
            (users.size + items.size) * 4
        ),
    }
    del model, optimizer, exact_users, exact_items
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return users, items, state, metadata


def build_protocol(
    loaded: Any,
    split: str,
) -> Tuple[
    Dict[int, List[int]],
    Dict[int, List[int]],
    int,
    int,
]:
    split = str(split).lower()
    train_pairs = np.ascontiguousarray(
        np.asarray(loaded[0])[:, :2],
        dtype=np.int64,
    )
    validation_pairs = np.ascontiguousarray(
        np.asarray(loaded[1])[:, :2],
        dtype=np.int64,
    )
    num_users = int(loaded[9])
    num_items = int(loaded[10])
    if split == "validation":
        targets = build_user_item_dict(
            validation_pairs, num_users, num_items
        )
        masks = build_mask_dict(
            [train_pairs], num_users, num_items
        )
    elif split == "test":
        test_pairs = np.ascontiguousarray(
            np.asarray(loaded[2])[:, :2],
            dtype=np.int64,
        )
        targets = build_user_item_dict(
            test_pairs, num_users, num_items
        )
        masks = build_mask_dict(
            [train_pairs, validation_pairs],
            num_users,
            num_items,
        )
    else:
        raise ValueError("split must be validation or test")
    assert_disjoint(targets, masks)
    return targets, masks, num_users, num_items


def aggregate_candidate_rows(
    per_seed_rows: Sequence[Mapping[str, Any]],
    candidate_id: str,
) -> Dict[str, Any]:
    rows = [
        row["candidates"][candidate_id]
        for row in per_seed_rows
    ]
    output: Dict[str, Any] = {
        "balanced_score": summarize([
            row["validation_metrics"]["balanced_score"]
            for row in rows
        ]),
        "top20_overlap": summarize([
            row["fidelity"]["top20_overlap"]
            for row in rows
        ]),
        "row_centered_relative_frobenius_error":
            summarize([
                row["fidelity"][
                    "row_centered_relative_frobenius_error"
                ]
                for row in rows
            ]),
        "training_seconds": summarize([
            row["training"]["training_seconds"]
            for row in rows
        ]),
        "sampled_score_pairs": summarize([
            row["training"]["sampled_score_pairs"]
            for row in rows
        ]),
    }
    return output


def checkpoint_path(
    checkpoint_root: Path,
    dataset: str,
    seed: int,
    candidate_id: str,
) -> Path:
    return (
        checkpoint_root
        / dataset
        / "seed{}".format(int(seed))
        / "{}.pt".format(candidate_id)
    )


def run_selftest() -> None:
    teacher_a = torch.tensor([1.0, 2.0])
    teacher_b = torch.tensor([0.5, -1.0])
    loss, _ = distillation_loss(
        teacher_a,
        teacher_b,
        teacher_a,
        teacher_b,
        teacher_scale=1.0,
        pairwise_weight=0.5,
    )
    assert float(loss) == 0.0
    selected = select_candidate([
        {
            "candidate_id": "x",
            "aggregate": {
                "balanced_score": {"mean": 1.0},
                "top20_overlap": {"mean": 0.9},
                "training_seconds": {"mean": 2.0},
            },
        },
        {
            "candidate_id": "y",
            "aggregate": {
                "balanced_score": {"mean": 1.0},
                "top20_overlap": {"mean": 0.95},
                "training_seconds": {"mean": 3.0},
            },
        },
    ])
    assert selected["candidate_id"] == "y"
    print("C2SIF_SAMPLED_SCORE_KD_SELFTEST = PASS")


def run_validation(args: argparse.Namespace) -> None:
    from MITRec.load_data import load_data
    import train_c2drec_stage2 as stage2_utils

    project_root = Path(args.project_root).resolve()
    datasets = parse_str_list(args.datasets)
    seeds = parse_int_list(args.seeds)
    if datasets != EXPECTED_DATASETS:
        raise ValueError(
            "Formal protocol requires datasets {}".format(
                EXPECTED_DATASETS
            )
        )
    if seeds != EXPECTED_SEEDS:
        raise ValueError(
            "Formal protocol requires seeds {}".format(
                EXPECTED_SEEDS
            )
        )
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    torch.set_num_threads(int(args.cpu_threads))

    validation_path = resolve_path(
        args.validation_output,
        project_root,
        must_exist=False,
    )
    manifest_path = resolve_path(
        args.frozen_manifest,
        project_root,
        must_exist=False,
    )
    checkpoint_root = resolve_path(
        args.checkpoint_root,
        project_root,
        must_exist=False,
    )
    if (
        validation_path.exists()
        or manifest_path.exists()
        or checkpoint_root.exists()
    ) and not args.overwrite:
        raise FileExistsError(
            "KD validation outputs already exist; "
            "do not silently overwrite"
        )
    validation_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_root.mkdir(parents=True, exist_ok=True)

    print("=" * 132)
    print("C²SIF SAMPLED SCORE DISTILLATION VALIDATION + FREEZE")
    print("=" * 132)
    print("datasets =", datasets)
    print("seeds =", seeds)
    print("candidates =", [asdict(row) for row in LOCKED_CANDIDATES])
    print("labels_used_for_training =", False)
    print("validation_targets_used_for_training =", False)
    print("test_targets_used =", False)
    print("device =", device, flush=True)

    dataset_results: Dict[str, Any] = {}
    source_manifests: Dict[str, Any] = {}

    for dataset in datasets:
        config = EXPECTED_CONFIGS[dataset]
        embedding_manifest, seed_rows = load_seed_rows(
            project_root, dataset
        )
        source_manifests[dataset] = {
            "path": str(embedding_manifest),
            "sha256": sha256_file(embedding_manifest),
        }
        loaded = load_data(dataset)
        targets, masks, num_users, num_items = build_protocol(
            loaded, split="validation"
        )
        per_seed: List[Dict[str, Any]] = []

        for seed_row in seed_rows:
            seed = int(seed_row["seed"])
            print(
                "\nDATASET={} SEED={}".format(dataset, seed),
                flush=True,
            )
            a0_path = resolve_path(
                seed_row["a0_path"], project_root, True
            )
            a3_path = resolve_path(
                seed_row["a3_path"], project_root, True
            )
            user_a0, item_a0, user_a3, item_a3 = (
                load_embedding_pair(a0_path, a3_path)
            )
            if (
                user_a0.shape[0] != num_users
                or item_a0.shape[0] != num_items
                or user_a0.shape[1]
                != int(config["teacher_dimension"])
            ):
                raise ValueError(
                    "{} embedding shape mismatch".format(dataset)
                )
            exact_users, exact_items = build_exact_embeddings(
                user_a0, item_a0, user_a3, item_a3
            )
            exact_users_t = torch.from_numpy(exact_users).to(device)
            exact_items_t = torch.from_numpy(exact_items).to(device)
            c2_users_t, c2_items_t = factorize_score_optimal(
                exact_users_t,
                exact_items_t,
                int(config["target_dimension"]),
            )
            c2_users = np.ascontiguousarray(
                c2_users_t.detach().cpu().numpy(),
                dtype=np.float32,
            )
            c2_items = np.ascontiguousarray(
                c2_items_t.detach().cpu().numpy(),
                dtype=np.float32,
            )
            del exact_users_t, exact_items_t, c2_users_t, c2_items_t
            if device.type == "cuda":
                torch.cuda.empty_cache()

            parent_metrics = {
                "exact": evaluate_embeddings(
                    stage2_utils.evaluate_embeddings,
                    exact_users,
                    exact_items,
                    targets,
                    masks,
                    device,
                    int(args.eval_batch_size),
                ),
                "c2sif": evaluate_embeddings(
                    stage2_utils.evaluate_embeddings,
                    c2_users,
                    c2_items,
                    targets,
                    masks,
                    device,
                    int(args.eval_batch_size),
                ),
            }
            candidate_rows: Dict[str, Any] = {}

            for candidate_index, candidate in enumerate(
                LOCKED_CANDIDATES
            ):
                training_seed = (
                    int(args.training_seed_base)
                    + seed
                    + 100000 * candidate_index
                    + {
                        "sports": 1000000,
                        "baby": 2000000,
                        "clothing": 3000000,
                    }[dataset]
                )
                kd_users, kd_items, state, training = (
                    train_student(
                        exact_users,
                        exact_items,
                        int(config["target_dimension"]),
                        candidate,
                        training_seed,
                        device,
                        int(args.log_every),
                    )
                )
                metrics = evaluate_embeddings(
                    stage2_utils.evaluate_embeddings,
                    kd_users,
                    kd_items,
                    targets,
                    masks,
                    device,
                    int(args.eval_batch_size),
                )
                fidelity = fidelity_diagnostics(
                    exact_users,
                    exact_items,
                    kd_users,
                    kd_items,
                    seed=seed + 10000 * candidate_index,
                    topk=20,
                )
                cp_path = checkpoint_path(
                    checkpoint_root,
                    dataset,
                    seed,
                    candidate.candidate_id,
                )
                cp_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(state, cp_path)
                candidate_rows[candidate.candidate_id] = {
                    "candidate": asdict(candidate),
                    "training_seed": int(training_seed),
                    "validation_metrics": metrics,
                    "balanced_retention_vs_exact": float(
                        metrics["balanced_score"]
                        / parent_metrics["exact"]["balanced_score"]
                    ),
                    "balanced_retention_vs_c2sif": float(
                        metrics["balanced_score"]
                        / parent_metrics["c2sif"]["balanced_score"]
                    ),
                    "fidelity": {
                        "row_centered_relative_frobenius_error":
                            fidelity[
                                "row_centered_relative_frobenius_error"
                            ],
                        "top20_overlap":
                            fidelity["top20_overlap"],
                        "sample_users":
                            fidelity["sample_users"],
                        "sample_items":
                            fidelity["sample_items"],
                    },
                    "training": training,
                    "checkpoint_path": str(cp_path.resolve()),
                    "checkpoint_sha256": sha256_file(cp_path),
                }
                del kd_users, kd_items, state
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            per_seed.append({
                "seed": seed,
                "paths": {
                    "a0_path": str(a0_path),
                    "a3_path": str(a3_path),
                },
                "hashes": {
                    "a0_sha256": sha256_file(a0_path),
                    "a3_sha256": sha256_file(a3_path),
                },
                "parent_validation_metrics": parent_metrics,
                "candidates": candidate_rows,
            })
            del (
                user_a0,
                item_a0,
                user_a3,
                item_a3,
                exact_users,
                exact_items,
                c2_users,
                c2_items,
            )
            gc.collect()

        candidate_summaries: List[Dict[str, Any]] = []
        for candidate in LOCKED_CANDIDATES:
            candidate_summaries.append({
                "candidate_id": candidate.candidate_id,
                "candidate": asdict(candidate),
                "aggregate": aggregate_candidate_rows(
                    per_seed,
                    candidate.candidate_id,
                ),
            })
        selected = select_candidate(candidate_summaries)
        selected_id = str(selected["candidate_id"])

        selected_checkpoints = []
        for seed_row in per_seed:
            for candidate in LOCKED_CANDIDATES:
                row = seed_row["candidates"][
                    candidate.candidate_id
                ]
                cp_path = Path(row["checkpoint_path"])
                if candidate.candidate_id == selected_id:
                    row["checkpoint_retained"] = True
                    selected_checkpoints.append({
                        "seed": int(seed_row["seed"]),
                        "path": str(cp_path.resolve()),
                        "sha256": str(row["checkpoint_sha256"]),
                        "training_seed": int(row["training_seed"]),
                    })
                else:
                    cp_path.unlink()
                    row["checkpoint_retained"] = False
                    row["checkpoint_path"] = None

        dataset_results[dataset] = {
            "config": config,
            "per_seed": per_seed,
            "candidate_aggregate": candidate_summaries,
            "selection": {
                "selected_candidate_id": selected_id,
                "selected_candidate": selected["candidate"],
                "selection_rule": selected["selection_rule"],
                "validation_balanced_mean": float(
                    selected["aggregate"]["balanced_score"]["mean"]
                ),
                "validation_top20_overlap_mean": float(
                    selected["aggregate"]["top20_overlap"]["mean"]
                ),
            },
            "selected_checkpoints": selected_checkpoints,
        }

    validation_report = {
        "artifact_type":
            "c2sif_sampled_score_kd_validation_selection",
        "status": "VALIDATION_SELECTION_COMPLETE",
        "protocol_version": PROTOCOL_VERSION,
        "datasets": datasets,
        "seeds": seeds,
        "candidates": [
            asdict(row) for row in LOCKED_CANDIDATES
        ],
        "protocol": {
            "training_objective":
                "sampled teacher-score MSE with optional pairwise score-difference MSE",
            "student":
                "transductive k-dimensional user/item embedding tables",
            "same_target_dimension_as_c2sif": True,
            "labels_used_for_training": False,
            "validation_targets_used_for_training": False,
            "validation_targets_used_for_selection": True,
            "test_targets_used": False,
            "post_test_tuning_allowed": False,
        },
        "source_embedding_manifests": source_manifests,
        "results": dataset_results,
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
            "cpu_threads": int(torch.get_num_threads()),
        },
    }
    validation_path.write_text(
        json.dumps(
            validation_report,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    validation_sha = sha256_file(validation_path)

    frozen_manifest = {
        "artifact_type":
            "c2sif_sampled_score_kd_frozen_manifest",
        "status": "FROZEN_BEFORE_FINAL_TEST",
        "protocol_version": PROTOCOL_VERSION,
        "datasets": {
            dataset: {
                "config": dataset_results[dataset]["config"],
                "selection":
                    dataset_results[dataset]["selection"],
                "selected_checkpoints":
                    dataset_results[dataset][
                        "selected_checkpoints"
                    ],
            }
            for dataset in datasets
        },
        "seeds": seeds,
        "validation_source": {
            "path": str(validation_path.resolve()),
            "sha256": validation_sha,
        },
        "source_embedding_manifests": source_manifests,
        "selection_split": "validation",
        "test_execution": {
            "executed": False,
            "test_metrics_present": False,
            "post_test_tuning_allowed": False,
        },
    }
    manifest_path.write_text(
        json.dumps(
            frozen_manifest,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 132)
    print("KD VALIDATION SELECTION")
    print("=" * 132)
    for dataset in datasets:
        selection = dataset_results[dataset]["selection"]
        print(
            "{} selected={} Balanced={:.10f} Top20={:.6f}".format(
                dataset,
                selection["selected_candidate_id"],
                selection["validation_balanced_mean"],
                selection["validation_top20_overlap_mean"],
            )
        )
    print("VALIDATION_JSON =", validation_path)
    print("VALIDATION_JSON_SHA256 =", validation_sha)
    print("FROZEN_MANIFEST =", manifest_path)
    print(
        "FROZEN_MANIFEST_SHA256 =",
        sha256_file(manifest_path),
    )
    print("C2SIF_SAMPLED_SCORE_KD_VALIDATION = PASS")


def load_frozen_manifest(
    manifest_path: Path,
    expected_sha256: str,
) -> Tuple[Dict[str, Any], str]:
    actual = verify_file_hash(
        manifest_path,
        expected_sha256,
    )
    data = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )
    if data.get("artifact_type") != (
        "c2sif_sampled_score_kd_frozen_manifest"
    ):
        raise ValueError("Unexpected KD manifest artifact")
    if data.get("status") != "FROZEN_BEFORE_FINAL_TEST":
        raise ValueError("KD manifest is not pre-test frozen")
    if data.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("KD protocol version mismatch")
    if data.get("seeds") != EXPECTED_SEEDS:
        raise ValueError("KD seed list mismatch")
    if data.get("selection_split") != "validation":
        raise ValueError("KD selection split mismatch")
    execution = data.get("test_execution", {})
    if execution.get("executed") is not False:
        raise ValueError("KD manifest already marked tested")
    if execution.get("post_test_tuning_allowed") is not False:
        raise ValueError("KD manifest permits post-test tuning")
    validation_source = data["validation_source"]
    verify_file_hash(
        Path(validation_source["path"]),
        validation_source["sha256"],
    )
    for dataset in EXPECTED_DATASETS:
        entry = data["datasets"][dataset]
        if entry["config"] != EXPECTED_CONFIGS[dataset]:
            raise ValueError(
                "{} KD config mismatch".format(dataset)
            )
        checkpoints = entry["selected_checkpoints"]
        if [int(row["seed"]) for row in checkpoints] != EXPECTED_SEEDS:
            raise ValueError(
                "{} checkpoint seed mismatch".format(dataset)
            )
        for row in checkpoints:
            verify_file_hash(
                Path(row["path"]),
                row["sha256"],
            )
    return data, actual


def load_checkpoint_embeddings(
    path: Path,
    expected_sha256: str,
    dataset: str,
    seed: int,
    target_dimension: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    verify_file_hash(path, expected_sha256)
    state = torch.load(
        path,
        map_location="cpu",
    )
    if state.get("artifact_type") != (
        "c2sif_sampled_score_kd_checkpoint"
    ):
        raise ValueError("Unexpected KD checkpoint artifact")
    if state.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("KD checkpoint protocol mismatch")
    if int(state["target_dimension"]) != int(target_dimension):
        raise ValueError("KD checkpoint target dimension mismatch")
    users = np.ascontiguousarray(
        state["user_embeddings"].numpy(),
        dtype=np.float32,
    )
    items = np.ascontiguousarray(
        state["item_embeddings"].numpy(),
        dtype=np.float32,
    )
    metadata = {
        key: value
        for key, value in state.items()
        if key not in ("user_embeddings", "item_embeddings")
    }
    metadata["dataset"] = dataset
    metadata["seed"] = int(seed)
    return users, items, metadata


def aggregate_test_results(
    per_seed: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    output: Dict[str, Any] = {
        "metrics": {},
        "retention": {},
        "fidelity": {},
        "storage": {},
    }
    for method in ("exact", "c2sif", "kd"):
        output["metrics"][method] = {
            metric: summarize([
                row["test_metrics"][method][metric]
                for row in per_seed
            ])
            for metric in METRICS
        }
    for key in (
        "c2sif_vs_exact_balanced",
        "kd_vs_exact_balanced",
        "kd_vs_c2sif_balanced",
    ):
        output["retention"][key] = summarize([
            row["retention"][key] for row in per_seed
        ])
    for method in ("c2sif", "kd"):
        output["fidelity"][method] = {
            "row_centered_relative_frobenius_error":
                summarize([
                    row["fidelity"][method][
                        "row_centered_relative_frobenius_error"
                    ]
                    for row in per_seed
                ]),
            "top20_overlap": summarize([
                row["fidelity"][method]["top20_overlap"]
                for row in per_seed
            ]),
        }
    for method in ("exact", "c2sif", "kd"):
        output["storage"][method] = {
            "user_bytes": summarize([
                row["storage"][method]["user_bytes"]
                for row in per_seed
            ]),
            "item_bytes": summarize([
                row["storage"][method]["item_bytes"]
                for row in per_seed
            ]),
            "total_embedding_bytes": summarize([
                row["storage"][method][
                    "total_embedding_bytes"
                ]
                for row in per_seed
            ]),
        }
    return output


def run_test(args: argparse.Namespace) -> None:
    from MITRec.load_data import load_data
    import train_c2drec_stage2 as stage2_utils

    project_root = Path(args.project_root).resolve()
    manifest_path = resolve_path(
        args.frozen_manifest,
        project_root,
        True,
    )
    manifest, manifest_sha = load_frozen_manifest(
        manifest_path,
        args.expected_manifest_sha256,
    )
    output_path = resolve_path(
        args.test_output,
        project_root,
        must_exist=False,
    )
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            "KD final test output already exists; "
            "do not silently overwrite"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    torch.set_num_threads(int(args.cpu_threads))

    print("=" * 132)
    print("C²SIF SAMPLED SCORE DISTILLATION FROZEN FINAL TEST")
    print("=" * 132)
    print("frozen_manifest_sha256 =", manifest_sha)
    print("datasets =", EXPECTED_DATASETS)
    print("seeds =", EXPECTED_SEEDS)
    print("post_test_tuning_allowed =", False)
    print("device =", device, flush=True)

    results: Dict[str, Any] = {}

    for dataset in EXPECTED_DATASETS:
        config = EXPECTED_CONFIGS[dataset]
        loaded = load_data(dataset)
        targets, masks, num_users, num_items = build_protocol(
            loaded,
            split="test",
        )
        _, seed_rows = load_seed_rows(project_root, dataset)
        checkpoint_rows = {
            int(row["seed"]): row
            for row in manifest["datasets"][dataset][
                "selected_checkpoints"
            ]
        }
        per_seed: List[Dict[str, Any]] = []

        for seed_row in seed_rows:
            seed = int(seed_row["seed"])
            print(
                "\nTEST DATASET={} SEED={}".format(dataset, seed),
                flush=True,
            )
            a0_path = resolve_path(
                seed_row["a0_path"], project_root, True
            )
            a3_path = resolve_path(
                seed_row["a3_path"], project_root, True
            )
            user_a0, item_a0, user_a3, item_a3 = (
                load_embedding_pair(a0_path, a3_path)
            )
            exact_users, exact_items = build_exact_embeddings(
                user_a0, item_a0, user_a3, item_a3
            )
            exact_users_t = torch.from_numpy(exact_users).to(device)
            exact_items_t = torch.from_numpy(exact_items).to(device)
            c2_users_t, c2_items_t = factorize_score_optimal(
                exact_users_t,
                exact_items_t,
                int(config["target_dimension"]),
            )
            c2_users = np.ascontiguousarray(
                c2_users_t.detach().cpu().numpy(),
                dtype=np.float32,
            )
            c2_items = np.ascontiguousarray(
                c2_items_t.detach().cpu().numpy(),
                dtype=np.float32,
            )
            del exact_users_t, exact_items_t, c2_users_t, c2_items_t
            if device.type == "cuda":
                torch.cuda.empty_cache()

            cp = checkpoint_rows[seed]
            kd_users, kd_items, kd_meta = (
                load_checkpoint_embeddings(
                    Path(cp["path"]),
                    cp["sha256"],
                    dataset,
                    seed,
                    int(config["target_dimension"]),
                )
            )
            if (
                kd_users.shape != (
                    num_users,
                    int(config["target_dimension"]),
                )
                or kd_items.shape != (
                    num_items,
                    int(config["target_dimension"]),
                )
            ):
                raise ValueError(
                    "{} seed {} KD checkpoint shape mismatch".format(
                        dataset, seed
                    )
                )

            metrics = {
                "exact": evaluate_embeddings(
                    stage2_utils.evaluate_embeddings,
                    exact_users,
                    exact_items,
                    targets,
                    masks,
                    device,
                    int(args.eval_batch_size),
                ),
                "c2sif": evaluate_embeddings(
                    stage2_utils.evaluate_embeddings,
                    c2_users,
                    c2_items,
                    targets,
                    masks,
                    device,
                    int(args.eval_batch_size),
                ),
                "kd": evaluate_embeddings(
                    stage2_utils.evaluate_embeddings,
                    kd_users,
                    kd_items,
                    targets,
                    masks,
                    device,
                    int(args.eval_batch_size),
                ),
            }
            fidelity = {
                "c2sif": fidelity_diagnostics(
                    exact_users,
                    exact_items,
                    c2_users,
                    c2_items,
                    seed=seed,
                    topk=20,
                ),
                "kd": fidelity_diagnostics(
                    exact_users,
                    exact_items,
                    kd_users,
                    kd_items,
                    seed=seed,
                    topk=20,
                ),
            }
            exact_balanced = metrics["exact"]["balanced_score"]
            c2_balanced = metrics["c2sif"]["balanced_score"]
            kd_balanced = metrics["kd"]["balanced_score"]

            storage = {}
            for method, users, items in (
                ("exact", exact_users, exact_items),
                ("c2sif", c2_users, c2_items),
                ("kd", kd_users, kd_items),
            ):
                storage[method] = {
                    "user_bytes": int(users.nbytes),
                    "item_bytes": int(items.nbytes),
                    "total_embedding_bytes": int(
                        users.nbytes + items.nbytes
                    ),
                    "dimension": int(users.shape[1]),
                }

            per_seed.append({
                "seed": seed,
                "selected_candidate_id":
                    manifest["datasets"][dataset][
                        "selection"
                    ]["selected_candidate_id"],
                "checkpoint": {
                    "path": str(Path(cp["path"]).resolve()),
                    "sha256": cp["sha256"],
                    "metadata": kd_meta,
                },
                "test_metrics": metrics,
                "retention": {
                    "c2sif_vs_exact_balanced": float(
                        c2_balanced / exact_balanced
                    ),
                    "kd_vs_exact_balanced": float(
                        kd_balanced / exact_balanced
                    ),
                    "kd_vs_c2sif_balanced": float(
                        kd_balanced / c2_balanced
                    ),
                },
                "fidelity": {
                    method: {
                        "row_centered_relative_frobenius_error":
                            row[
                                "row_centered_relative_frobenius_error"
                            ],
                        "top20_overlap": row["top20_overlap"],
                        "sample_users": row["sample_users"],
                        "sample_items": row["sample_items"],
                    }
                    for method, row in fidelity.items()
                },
                "storage": storage,
            })
            del (
                user_a0,
                item_a0,
                user_a3,
                item_a3,
                exact_users,
                exact_items,
                c2_users,
                c2_items,
                kd_users,
                kd_items,
            )
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        results[dataset] = {
            "config": config,
            "selection":
                manifest["datasets"][dataset]["selection"],
            "per_seed": per_seed,
            "aggregate": aggregate_test_results(per_seed),
        }

    report = {
        "artifact_type":
            "c2sif_sampled_score_kd_final_test",
        "status": "FINAL_TEST_EXECUTED",
        "protocol_version": PROTOCOL_VERSION,
        "frozen_manifest": {
            "path": str(manifest_path.resolve()),
            "sha256": manifest_sha,
        },
        "datasets": EXPECTED_DATASETS,
        "seeds": EXPECTED_SEEDS,
        "protocol": {
            "student":
                "transductive same-dimension user/item embedding tables",
            "training_labels_used": False,
            "selection_split": "validation",
            "test_targets_used_for_selection": False,
            "post_test_tuning_allowed": False,
            "interpretation":
                "Direct sampled score-distillation baseline; iterative "
                "training is permitted, unlike C²SIF.",
        },
        "results": results,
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
        },
    }
    output_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print("\n" + "=" * 132)
    print("KD FINAL TEST SUMMARY")
    print("=" * 132)
    for dataset in EXPECTED_DATASETS:
        agg = results[dataset]["aggregate"]
        print(
            "{} Exact={:.10f} C2SIF={:.10f} KD={:.10f} "
            "KD/Exact={:.4f}% KD Top20={:.4f}%".format(
                dataset,
                agg["metrics"]["exact"]["balanced_score"]["mean"],
                agg["metrics"]["c2sif"]["balanced_score"]["mean"],
                agg["metrics"]["kd"]["balanced_score"]["mean"],
                100.0
                * agg["retention"][
                    "kd_vs_exact_balanced"
                ]["mean"],
                100.0
                * agg["fidelity"]["kd"]["top20_overlap"]["mean"],
            )
        )
    print("TEST_RESULT =", output_path)
    print("TEST_RESULT_SHA256 =", sha256_file(output_path))
    print("C2SIF_SAMPLED_SCORE_KD_FINAL_TEST = PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("selftest", "validate", "test"),
        default="selftest",
    )
    parser.add_argument("--project_root", default=".")
    parser.add_argument(
        "--datasets",
        default="sports,baby,clothing",
    )
    parser.add_argument("--seeds", default="42,999,2024")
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
        "--eval_batch_size",
        type=int,
        default=128,
    )
    parser.add_argument(
        "--training_seed_base",
        type=int,
        default=20260802,
    )
    parser.add_argument(
        "--log_every",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--validation_output",
        default=(
            "formal_c2sif_kd_results/"
            "sampled_score_kd_validation_selection.json"
        ),
    )
    parser.add_argument(
        "--frozen_manifest",
        default=(
            "formal_c2sif_kd_results/"
            "sampled_score_kd_frozen_manifest.json"
        ),
    )
    parser.add_argument(
        "--checkpoint_root",
        default=(
            "formal_c2sif_kd_results/"
            "selected_checkpoints"
        ),
    )
    parser.add_argument(
        "--expected_manifest_sha256",
        default="",
    )
    parser.add_argument(
        "--test_output",
        default=(
            "formal_c2sif_kd_results/"
            "sampled_score_kd_final_test.json"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )
    args = parser.parse_args()

    if args.mode == "selftest":
        run_selftest()
    elif args.mode == "validate":
        run_validation(args)
    else:
        if not args.expected_manifest_sha256:
            raise ValueError(
                "--expected_manifest_sha256 is required in test mode"
            )
        run_test(args)


if __name__ == "__main__":
    main()
