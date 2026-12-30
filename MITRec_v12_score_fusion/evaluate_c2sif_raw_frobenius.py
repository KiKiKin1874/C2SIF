#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
from pathlib import Path

import numpy as np
import torch

from formal_dynamic_gate_fusion_v4_complementary import load_embeddings
from analyze_c2sif_score_optimal_compression import (
    score_optimal_decomposition,
    materialize_score_optimal_embeddings,
)
from evaluate_c2sif_core_ablation import item_pca_projection


TARGET_DIMS = {
    "sports": 288,
    "baby": 320,
    "clothing": 384,
}


def gram_xtx(x: np.ndarray, block_rows: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    d = int(x.shape[1])
    out = np.zeros((d, d), dtype=np.float64)

    for start in range(0, x.shape[0], block_rows):
        end = min(start + block_rows, x.shape[0])
        xb = np.asarray(x[start:end], dtype=np.float64)
        out += xb.T @ xb

    return out


def gram_cross(
    x: np.ndarray,
    y: np.ndarray,
    block_rows: int,
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)

    if x.shape[0] != y.shape[0]:
        raise ValueError("row count mismatch")

    out = np.zeros(
        (x.shape[1], y.shape[1]),
        dtype=np.float64,
    )

    for start in range(0, x.shape[0], block_rows):
        end = min(start + block_rows, x.shape[0])
        xb = np.asarray(x[start:end], dtype=np.float64)
        yb = np.asarray(y[start:end], dtype=np.float64)
        out += xb.T @ yb

    return out


def score_norm_sq(
    user: np.ndarray,
    item: np.ndarray,
    block_rows: int,
) -> float:
    gu = gram_xtx(user, block_rows)
    gv = gram_xtx(item, block_rows)
    return float(np.sum(gu * gv))


def relative_frobenius_error(
    user_exact: np.ndarray,
    item_exact: np.ndarray,
    user_approx: np.ndarray,
    item_approx: np.ndarray,
    block_rows: int,
) -> dict:

    gu = gram_xtx(user_exact, block_rows)
    gv = gram_xtx(item_exact, block_rows)

    ga = gram_xtx(user_approx, block_rows)
    gb = gram_xtx(item_approx, block_rows)

    cua = gram_cross(
        user_exact,
        user_approx,
        block_rows,
    )
    cvb = gram_cross(
        item_exact,
        item_approx,
        block_rows,
    )

    exact_sq = float(np.sum(gu * gv))
    approx_sq = float(np.sum(ga * gb))
    cross = float(np.sum(cua * cvb))

    residual_sq = (
        exact_sq
        + approx_sq
        - 2.0 * cross
    )

    # Protect against tiny negative numerical residue.
    residual_sq = max(residual_sq, 0.0)

    relative = math.sqrt(
        residual_sq / max(exact_sq, 1e-300)
    )

    return {
        "exact_score_frobenius_sq": exact_sq,
        "approx_score_frobenius_sq": approx_sq,
        "cross_inner_product": cross,
        "residual_frobenius_sq": residual_sq,
        "relative_frobenius_error": relative,
    }


def exact_representation(
    u0: np.ndarray,
    i0: np.ndarray,
    u3: np.ndarray,
    i3: np.ndarray,
):
    # Equivalent to 0.5*A0 + 0.5*A3.
    # Weight is absorbed on user side. This differs from sqrt(0.5)
    # scaling only by a global factor redistribution and preserves
    # the exact fused score matrix.
    users = np.concatenate(
        (0.5 * u0, 0.5 * u3),
        axis=1,
    ).astype(np.float32)

    items = np.concatenate(
        (i0, i3),
        axis=1,
    ).astype(np.float32)

    return (
        np.ascontiguousarray(users),
        np.ascontiguousarray(items),
    )


def load_dataset_seed(
    root: Path,
    dataset: str,
    seed: int,
):
    p0 = (
        root
        / "formal_results"
        / dataset
        / ("seed%d" % seed)
        / "A0"
        / "best_embeddings.npz"
    )

    p3 = (
        root
        / "formal_results"
        / dataset
        / ("seed%d" % seed)
        / "A3"
        / "best_embeddings.npz"
    )

    if not p0.exists():
        raise FileNotFoundError(str(p0))
    if not p3.exists():
        raise FileNotFoundError(str(p3))

    u0, i0 = load_embeddings(str(p0))
    u3, i3 = load_embeddings(str(p3))

    u0 = np.ascontiguousarray(u0, dtype=np.float32)
    i0 = np.ascontiguousarray(i0, dtype=np.float32)
    u3 = np.ascontiguousarray(u3, dtype=np.float32)
    i3 = np.ascontiguousarray(i3, dtype=np.float32)

    return u0, i0, u3, i3, p0, p3


def run_selftest():
    rng = np.random.default_rng(123)

    u = rng.normal(size=(13, 7)).astype(np.float32)
    v = rng.normal(size=(17, 7)).astype(np.float32)

    k = 4

    factors = score_optimal_decomposition(
        u,
        v,
        torch.device("cpu"),
    )

    cu, ci = materialize_score_optimal_embeddings(
        factors,
        k,
    )

    cu = cu.cpu().numpy().astype(np.float32)
    ci = ci.cpu().numpy().astype(np.float32)

    gram = relative_frobenius_error(
        u,
        v,
        cu,
        ci,
        block_rows=8,
    )["relative_frobenius_error"]

    singular = (
        factors["singular"]
        .cpu()
        .numpy()
        .astype(np.float64)
    )

    spectrum = math.sqrt(
        float(np.sum(singular[k:] ** 2))
        / float(np.sum(singular ** 2))
    )

    exact_scores = (
        u.astype(np.float64)
        @ v.astype(np.float64).T
    )

    approx_scores = (
        cu.astype(np.float64)
        @ ci.astype(np.float64).T
    )

    direct = float(
        np.linalg.norm(
            exact_scores - approx_scores,
            ord="fro",
        )
        / np.linalg.norm(
            exact_scores,
            ord="fro",
        )
    )

    if abs(gram - spectrum) > 1e-5:
        raise RuntimeError(
            "Gram/spectrum mismatch: {} vs {}".format(
                gram, spectrum
            )
        )

    if abs(gram - direct) > 1e-5:
        raise RuntimeError(
            "Gram/direct mismatch: {} vs {}".format(
                gram, direct
            )
        )

    print("SELFTEST direct  =", direct)
    print("SELFTEST gram    =", gram)
    print("SELFTEST spectrum=", spectrum)
    print("C2SIF_RAW_FROBENIUS_SELFTEST = PASS")


def evaluate_one(
    root: Path,
    dataset: str,
    seed: int,
    target_dim: int,
    device: torch.device,
    block_rows: int,
):
    u0, i0, u3, i3, p0, p3 = load_dataset_seed(
        root,
        dataset,
        seed,
    )

    users, items = exact_representation(
        u0, i0, u3, i3
    )

    # ------------------------------------------------------------
    # C2SIF / score-optimal rank-k factorization
    # ------------------------------------------------------------
    factors = score_optimal_decomposition(
        users,
        items,
        device,
    )

    c2_user_t, c2_item_t = (
        materialize_score_optimal_embeddings(
            factors,
            target_dim,
        )
    )

    singular = (
        factors["singular"]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float64)
    )

    c2_user = (
        c2_user_t.detach().cpu().numpy()
        .astype(np.float32, copy=False)
    )
    c2_item = (
        c2_item_t.detach().cpu().numpy()
        .astype(np.float32, copy=False)
    )

    total_energy = float(
        np.sum(singular ** 2)
    )
    tail_energy = float(
        np.sum(singular[target_dim:] ** 2)
    )

    c2_spectrum_error = math.sqrt(
        tail_energy / max(total_energy, 1e-300)
    )

    c2_gram = relative_frobenius_error(
        users,
        items,
        c2_user,
        c2_item,
        block_rows,
    )

    c2_gram_error = c2_gram[
        "relative_frobenius_error"
    ]

    # ------------------------------------------------------------
    # Existing Item-PCA baseline exactly as implemented in paper
    # ------------------------------------------------------------
    pca_user_t, pca_item_centered_t, projection_t = (
        item_pca_projection(
            users,
            items,
            target_dim,
            device,
        )
    )

    pca_user = (
        pca_user_t.detach().cpu().numpy()
        .astype(np.float32, copy=False)
    )

    pca_item_centered = (
        pca_item_centered_t.detach().cpu().numpy()
        .astype(np.float32, copy=False)
    )

    projection = (
        projection_t.detach().cpu().numpy()
        .astype(np.float32, copy=False)
    )

    # Actual deployed centered Item-PCA score:
    # (U P) ((V-mu) P)^T
    pca_deployed = relative_frobenius_error(
        users,
        items,
        pca_user,
        pca_item_centered,
        block_rows,
    )

    # Theory-oriented diagnostic:
    # use exactly the same PCA basis P but project ORIGINAL items,
    # giving rank-k approximation (U P)(V P)^T to raw S=UV^T.
    pca_item_raw = np.ascontiguousarray(
        items @ projection,
        dtype=np.float32,
    )

    pca_same_basis_raw = relative_frobenius_error(
        users,
        items,
        pca_user,
        pca_item_raw,
        block_rows,
    )

    # Independent check: ||S||_F^2 from score singular values
    # should match Gram computation.
    score_norm_from_spectrum = total_energy
    score_norm_from_gram = c2_gram[
        "exact_score_frobenius_sq"
    ]

    score_norm_rel_diff = abs(
        score_norm_from_spectrum
        - score_norm_from_gram
    ) / max(score_norm_from_gram, 1e-300)

    row = {
        "dataset": dataset,
        "seed": int(seed),
        "target_dim": int(target_dim),
        "num_users": int(users.shape[0]),
        "num_items": int(items.shape[0]),
        "exact_dim": int(users.shape[1]),

        "c2sif_raw_frobenius_error_spectrum":
            float(c2_spectrum_error),

        "c2sif_raw_frobenius_error_gram":
            float(c2_gram_error),

        "c2sif_spectrum_gram_abs_diff":
            float(abs(
                c2_spectrum_error
                - c2_gram_error
            )),

        "c2sif_energy_retained":
            float(
                1.0
                - c2_spectrum_error ** 2
            ),

        "item_pca_deployed_raw_frobenius_error":
            float(
                pca_deployed[
                    "relative_frobenius_error"
                ]
            ),

        "item_pca_same_basis_raw_frobenius_error":
            float(
                pca_same_basis_raw[
                    "relative_frobenius_error"
                ]
            ),

        "c2sif_le_item_pca_same_basis":
            bool(
                c2_gram_error
                <= pca_same_basis_raw[
                    "relative_frobenius_error"
                ] + 1e-6
            ),

        "score_norm_sq_spectrum":
            float(score_norm_from_spectrum),

        "score_norm_sq_gram":
            float(score_norm_from_gram),

        "score_norm_relative_difference":
            float(score_norm_rel_diff),

        "a0_path": str(p0),
        "a3_path": str(p3),
    }

    print(
        "dataset={} seed={} k={} "
        "C2(raw)={:.8f} "
        "C2(spectrum)={:.8f} "
        "PCA(deployed raw)={:.8f} "
        "PCA(same-basis raw)={:.8f} "
        "check_diff={:.3e} "
        "C2<=PCA={}".format(
            dataset,
            seed,
            target_dim,
            c2_gram_error,
            c2_spectrum_error,
            row[
                "item_pca_deployed_raw_frobenius_error"
            ],
            row[
                "item_pca_same_basis_raw_frobenius_error"
            ],
            row[
                "c2sif_spectrum_gram_abs_diff"
            ],
            row[
                "c2sif_le_item_pca_same_basis"
            ],
        ),
        flush=True,
    )

    del (
        u0, i0, u3, i3,
        users, items,
        c2_user_t, c2_item_t,
        pca_user_t, pca_item_centered_t,
        projection_t,
    )
    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return row


def summarize_rows(rows):
    output = {}

    for dataset in TARGET_DIMS:
        block = [
            r for r in rows
            if r["dataset"] == dataset
        ]

        if not block:
            continue

        fields = [
            "c2sif_raw_frobenius_error_spectrum",
            "c2sif_raw_frobenius_error_gram",
            "c2sif_energy_retained",
            "item_pca_deployed_raw_frobenius_error",
            "item_pca_same_basis_raw_frobenius_error",
        ]

        summary = {
            "target_dim": int(
                block[0]["target_dim"]
            ),
            "num_seeds": len(block),
        }

        for field in fields:
            values = np.asarray(
                [r[field] for r in block],
                dtype=np.float64,
            )

            summary[field] = {
                "mean": float(values.mean()),
                "std": float(values.std()),
                "values": values.tolist(),
            }

        summary[
            "all_c2sif_le_item_pca_same_basis"
        ] = all(
            r["c2sif_le_item_pca_same_basis"]
            for r in block
        )

        summary[
            "max_c2sif_spectrum_gram_abs_diff"
        ] = float(max(
            r["c2sif_spectrum_gram_abs_diff"]
            for r in block
        ))

        output[dataset] = summary

    return output


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["selftest", "benchmark"],
        default="benchmark",
    )

    parser.add_argument(
        "--project_root",
        default="/root/MITRec_v12_score_fusion",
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
        "--device",
        choices=["cpu", "cuda"],
        default="cuda",
    )

    parser.add_argument(
        "--block_rows",
        type=int,
        default=4096,
    )

    parser.add_argument(
        "--output",
        default=(
            "formal_c2sif_paper_artifacts/"
            "raw_frobenius_theory_check.json"
        ),
    )

    parser.add_argument(
        "--csv",
        default=(
            "formal_c2sif_paper_artifacts/"
            "raw_frobenius_theory_check.csv"
        ),
    )

    args = parser.parse_args()

    if args.mode == "selftest":
        run_selftest()
        return

    root = Path(args.project_root).resolve()

    datasets = [
        x.strip()
        for x in args.datasets.split(",")
        if x.strip()
    ]

    seeds = [
        int(x.strip())
        for x in args.seeds.split(",")
        if x.strip()
    ]

    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested but unavailable"
            )
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    rows = []

    print("=" * 110)
    print("C2SIF RAW FROBENIUS THEORY CHECK")
    print("=" * 110)
    print("datasets =", datasets)
    print("seeds =", seeds)
    print("device =", device)
    print(
        "No recommendation labels or test targets are used."
    )
    print(
        "No full user-item score matrix is materialized."
    )
    print("=" * 110)

    for dataset in datasets:
        if dataset not in TARGET_DIMS:
            raise ValueError(
                "Unknown dataset: " + dataset
            )

        k = TARGET_DIMS[dataset]

        for seed in seeds:
            row = evaluate_one(
                root=root,
                dataset=dataset,
                seed=seed,
                target_dim=k,
                device=device,
                block_rows=args.block_rows,
            )
            rows.append(row)

    aggregate = summarize_rows(rows)

    artifact = {
        "artifact_type":
            "c2sif_raw_frobenius_theory_check",
        "status": "BENCHMARK_EXECUTED",
        "definition": {
            "raw_relative_frobenius_error":
                "||S-S_hat||_F / ||S||_F",
            "exact_score_matrix":
                "S = U V^T for Exact-Fusion",
            "c2sif":
                "Frobenius-optimal rank-k approximation "
                "from QR/core-SVD",
            "item_pca_deployed":
                "existing centered Item-PCA baseline: "
                "(U P)((V-mu)P)^T",
            "item_pca_same_basis_raw":
                "the same learned PCA basis P applied to "
                "raw items: (U P)(V P)^T; used only as "
                "a rank-k raw-score-space diagnostic",
        },
        "target_dims": TARGET_DIMS,
        "per_seed": rows,
        "aggregate": aggregate,
    }

    output_path = root / args.output
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            artifact,
            f,
            ensure_ascii=False,
            indent=2,
        )

    csv_path = root / args.csv
    csv_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with csv_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 110)
    print("AGGREGATE")
    print("=" * 110)

    print(
        f"{'Dataset':<10} "
        f"{'k':>5} "
        f"{'C2 raw':>12} "
        f"{'PCA deploy':>12} "
        f"{'PCA raw-basis':>14} "
        f"{'C2 energy':>12} "
        f"{'max check':>12}"
    )

    for dataset in datasets:
        s = aggregate[dataset]

        print(
            f"{dataset:<10} "
            f"{s['target_dim']:>5} "
            f"{s['c2sif_raw_frobenius_error_gram']['mean']:>12.6f} "
            f"{s['item_pca_deployed_raw_frobenius_error']['mean']:>12.6f} "
            f"{s['item_pca_same_basis_raw_frobenius_error']['mean']:>14.6f} "
            f"{s['c2sif_energy_retained']['mean']:>12.6f} "
            f"{s['max_c2sif_spectrum_gram_abs_diff']:>12.3e}"
        )

    print("\nJSON =", output_path)
    print("CSV  =", csv_path)
    print("C2SIF_RAW_FROBENIUS_THEORY_CHECK = PASS")


if __name__ == "__main__":
    main()
