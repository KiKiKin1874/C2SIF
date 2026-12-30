#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import torch

from formal_dynamic_gate_fusion_v4_complementary import (
    load_embeddings,
)

from analyze_c2sif_dimension_pareto_v2 import (
    prepare_score_optimal_factorization,
    embeddings_from_factorization,
)

from evaluate_c2sif_core_ablation import (
    item_pca_projection,
)

from evaluate_c2sif_raw_frobenius import (
    relative_frobenius_error,
)


SEEDS = (42, 999, 2024)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            block = f.read(1024 * 1024)

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def embedding_paths(
    root: Path,
    dataset: str,
    seed: int,
):
    paths = {
        "a0": (
            root
            / "formal_results"
            / dataset
            / f"seed{seed}"
            / "A0"
            / "best_embeddings.npz"
        ),
        "a3": (
            root
            / "formal_results"
            / dataset
            / f"seed{seed}"
            / "A3"
            / "best_embeddings.npz"
        ),
        "a4": (
            root
            / "formal_m3_teachers"
            / dataset
            / f"seed{seed}"
            / "A4"
            / "best_embeddings.npz"
        ),
    }

    for name, path in paths.items():
        path = path.resolve()

        if not path.exists():
            raise FileNotFoundError(
                f"{name}: {path}"
            )

        paths[name] = path

    return paths


def construct_exact_single(
    u0,
    i0,
    u3,
    i3,
    u4,
    i4,
    weights,
):
    users = []
    items = []

    for name, u, i in (
        ("a0", u0, i0),
        ("a3", u3, i3),
        ("a4", u4, i4),
    ):
        scale = np.float32(
            math.sqrt(
                float(weights[name])
            )
        )

        users.append(
            np.asarray(
                scale * u,
                dtype=np.float32,
            )
        )

        items.append(
            np.asarray(
                scale * i,
                dtype=np.float32,
            )
        )

    exact_user = np.ascontiguousarray(
        np.concatenate(
            users,
            axis=1,
        ),
        dtype=np.float32,
    )

    exact_item = np.ascontiguousarray(
        np.concatenate(
            items,
            axis=1,
        ),
        dtype=np.float32,
    )

    return exact_user, exact_item


def run_selftest():
    rng = np.random.default_rng(20260919)

    users = rng.normal(
        size=(31, 12)
    ).astype(np.float32)

    items = rng.normal(
        size=(37, 12)
    ).astype(np.float32)

    k = 7
    device = torch.device("cpu")

    factors = (
        prepare_score_optimal_factorization(
            users,
            items,
            device,
        )
    )

    c2u_t, c2i_t = (
        embeddings_from_factorization(
            factors,
            k,
        )
    )

    c2u = (
        c2u_t.detach().cpu().numpy()
        .astype(np.float32)
    )

    c2i = (
        c2i_t.detach().cpu().numpy()
        .astype(np.float32)
    )

    gram_error = relative_frobenius_error(
        users,
        items,
        c2u,
        c2i,
        block_rows=16,
    )["relative_frobenius_error"]

    singular = (
        factors["singular"]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float64)
    )

    spectrum_error = math.sqrt(
        float(
            np.sum(
                singular[k:] ** 2
            )
        )
        /
        float(
            np.sum(
                singular ** 2
            )
        )
    )

    if abs(
        gram_error
        - spectrum_error
    ) > 1e-5:
        raise RuntimeError(
            "C2SIF Gram/spectrum mismatch"
        )

    pca_u_t, _, projection_t = (
        item_pca_projection(
            users,
            items,
            k,
            device,
        )
    )

    pca_u = (
        pca_u_t.detach().cpu().numpy()
        .astype(np.float32)
    )

    projection = (
        projection_t.detach().cpu().numpy()
        .astype(np.float32)
    )

    pca_item_raw = (
        items @ projection
    ).astype(np.float32)

    pca_error = relative_frobenius_error(
        users,
        items,
        pca_u,
        pca_item_raw,
        block_rows=16,
    )["relative_frobenius_error"]

    if gram_error > pca_error + 1e-5:
        raise RuntimeError(
            "Score-optimal error unexpectedly "
            "exceeds Item-PCA error"
        )

    print(
        "SELFTEST C2SIF =",
        gram_error,
    )

    print(
        "SELFTEST PCA   =",
        pca_error,
    )

    print(
        "M3_RAW_FROBENIUS_SELFTEST = PASS"
    )


def evaluate_one(
    root,
    dataset,
    seed,
    target_dim,
    exact_dim,
    weights,
    device,
    block_rows,
):
    paths = embedding_paths(
        root,
        dataset,
        seed,
    )

    u0, i0 = load_embeddings(
        str(paths["a0"])
    )

    u3, i3 = load_embeddings(
        str(paths["a3"])
    )

    u4, i4 = load_embeddings(
        str(paths["a4"])
    )

    u0 = np.ascontiguousarray(
        u0,
        dtype=np.float32,
    )

    i0 = np.ascontiguousarray(
        i0,
        dtype=np.float32,
    )

    u3 = np.ascontiguousarray(
        u3,
        dtype=np.float32,
    )

    i3 = np.ascontiguousarray(
        i3,
        dtype=np.float32,
    )

    u4 = np.ascontiguousarray(
        u4,
        dtype=np.float32,
    )

    i4 = np.ascontiguousarray(
        i4,
        dtype=np.float32,
    )

    if not (
        u0.shape == u3.shape == u4.shape
    ):
        raise RuntimeError(
            "User shape mismatch"
        )

    if not (
        i0.shape == i3.shape == i4.shape
    ):
        raise RuntimeError(
            "Item shape mismatch"
        )

    users, items = (
        construct_exact_single(
            u0, i0,
            u3, i3,
            u4, i4,
            weights,
        )
    )

    if int(users.shape[1]) != exact_dim:
        raise RuntimeError(
            "Exact dimension mismatch: "
            f"{users.shape[1]} vs {exact_dim}"
        )

    # ------------------------------------------------------
    # C2SIF score-optimal rank-k representation
    # ------------------------------------------------------
    factors = (
        prepare_score_optimal_factorization(
            users,
            items,
            device,
        )
    )

    c2_user_t, c2_item_t = (
        embeddings_from_factorization(
            factors,
            target_dim,
        )
    )

    c2_user = (
        c2_user_t.detach()
        .cpu()
        .numpy()
        .astype(
            np.float32,
            copy=False,
        )
    )

    c2_item = (
        c2_item_t.detach()
        .cpu()
        .numpy()
        .astype(
            np.float32,
            copy=False,
        )
    )

    singular = (
        factors["singular"]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float64)
    )

    total_energy = float(
        np.sum(
            singular ** 2
        )
    )

    tail_energy = float(
        np.sum(
            singular[
                target_dim:
            ] ** 2
        )
    )

    c2_spectrum_error = (
        math.sqrt(
            tail_energy
            / max(
                total_energy,
                1e-300,
            )
        )
    )

    c2_gram = (
        relative_frobenius_error(
            users,
            items,
            c2_user,
            c2_item,
            block_rows,
        )
    )

    c2_error = float(
        c2_gram[
            "relative_frobenius_error"
        ]
    )

    # ------------------------------------------------------
    # Item-PCA baseline, identical basis definition to M=2.
    # ------------------------------------------------------
    (
        pca_user_t,
        pca_item_centered_t,
        projection_t,
    ) = item_pca_projection(
        users,
        items,
        target_dim,
        device,
    )

    pca_user = (
        pca_user_t.detach()
        .cpu()
        .numpy()
        .astype(
            np.float32,
            copy=False,
        )
    )

    pca_item_centered = (
        pca_item_centered_t.detach()
        .cpu()
        .numpy()
        .astype(
            np.float32,
            copy=False,
        )
    )

    projection = (
        projection_t.detach()
        .cpu()
        .numpy()
        .astype(
            np.float32,
            copy=False,
        )
    )

    # Actual deployed centered PCA representation.
    pca_deployed = (
        relative_frobenius_error(
            users,
            items,
            pca_user,
            pca_item_centered,
            block_rows,
        )
    )

    # Theory-comparable raw rank-k approximation:
    # (U P)(V P)^T.
    pca_item_raw = (
        np.ascontiguousarray(
            items @ projection,
            dtype=np.float32,
        )
    )

    pca_same_basis_raw = (
        relative_frobenius_error(
            users,
            items,
            pca_user,
            pca_item_raw,
            block_rows,
        )
    )

    pca_raw_error = float(
        pca_same_basis_raw[
            "relative_frobenius_error"
        ]
    )

    reduction = float(
        (
            pca_raw_error
            - c2_error
        )
        / max(
            pca_raw_error,
            1e-300,
        )
    )

    gram_spectrum_diff = float(
        abs(
            c2_error
            - c2_spectrum_error
        )
    )

    row = {
        "dataset":
            dataset,

        "seed":
            int(seed),

        "teacher_count":
            3,

        "exact_dim":
            int(exact_dim),

        "target_dim":
            int(target_dim),

        "fusion_weights":
            {
                k: float(v)
                for k, v
                in weights.items()
            },

        "num_users":
            int(users.shape[0]),

        "num_items":
            int(items.shape[0]),

        "c2sif_raw_frobenius_error":
            c2_error,

        "c2sif_spectrum_error":
            float(
                c2_spectrum_error
            ),

        "c2sif_gram_spectrum_abs_diff":
            gram_spectrum_diff,

        "c2sif_score_energy_retained":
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
            pca_raw_error,

        "c2sif_error_reduction_vs_item_pca":
            reduction,

        "c2sif_le_item_pca":
            bool(
                c2_error
                <= pca_raw_error
                + 1e-6
            ),

        "paths":
            {
                name: str(path)
                for name, path
                in paths.items()
            },
    }

    print(
        "{} seed={} "
        "{}D->{}D "
        "C2={:.8f} "
        "PCA(raw)={:.8f} "
        "PCA(deployed-centered)={:.8f} "
        "reduction={:.2f}% "
        "energy={:.8f} "
        "check={:.3e} "
        "C2<=PCA={}".format(
            dataset,
            seed,
            exact_dim,
            target_dim,
            c2_error,
            pca_raw_error,
            row[
                "item_pca_deployed_raw_frobenius_error"
            ],
            100.0 * reduction,
            row[
                "c2sif_score_energy_retained"
            ],
            gram_spectrum_diff,
            row[
                "c2sif_le_item_pca"
            ],
        ),
        flush=True,
    )

    del (
        u0, i0,
        u3, i3,
        u4, i4,
        users, items,
        factors,
        c2_user_t,
        c2_item_t,
        c2_user,
        c2_item,
        pca_user_t,
        pca_item_centered_t,
        projection_t,
        pca_user,
        pca_item_centered,
        projection,
        pca_item_raw,
    )

    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return row


def summarize_rows(rows):
    keys = (
        "c2sif_raw_frobenius_error",
        "item_pca_same_basis_raw_frobenius_error",
        "item_pca_deployed_raw_frobenius_error",
        "c2sif_error_reduction_vs_item_pca",
        "c2sif_score_energy_retained",
        "c2sif_gram_spectrum_abs_diff",
    )

    result = {}

    for key in keys:
        values = [
            float(row[key])
            for row in rows
        ]

        result[key] = {
            "mean":
                float(mean(values)),
            "std_population":
                float(pstdev(values)),
            "values":
                values,
        }

    result[
        "c2sif_le_item_pca_seed_count"
    ] = int(
        sum(
            bool(
                row[
                    "c2sif_le_item_pca"
                ]
            )
            for row in rows
        )
    )

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=(
            "selftest",
            "evaluate",
        ),
        default="evaluate",
    )

    parser.add_argument(
        "--project_root",
        default=".",
    )

    parser.add_argument(
        "--dimension_freeze",
        default=(
            "formal_m3_c2sif_pareto_results/"
            "frozen_m3_dimensions_before_final_test.json"
        ),
    )

    parser.add_argument(
        "--gpu",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--block_rows",
        type=int,
        default=4096,
    )

    parser.add_argument(
        "--output",
        default=(
            "formal_m3_c2sif_frobenius_results/"
            "m3_raw_frobenius_theory_check.json"
        ),
    )

    parser.add_argument(
        "--csv_output",
        default=(
            "formal_m3_c2sif_frobenius_results/"
            "m3_raw_frobenius_theory_check.csv"
        ),
    )

    args = parser.parse_args()

    if args.mode == "selftest":
        run_selftest()
        return

    root = Path(
        args.project_root
    ).resolve()

    freeze_path = (
        root
        / args.dimension_freeze
    ).resolve()

    if not freeze_path.exists():
        raise FileNotFoundError(
            freeze_path
        )

    freeze_raw = freeze_path.read_bytes()

    freeze = json.loads(
        freeze_raw
    )

    if freeze.get(
        "test_targets_used"
    ) is not False:
        raise RuntimeError(
            "Dimension manifest was not "
            "created before final test."
        )

    if torch.cuda.is_available():
        torch.cuda.set_device(
            args.gpu
        )

        device = torch.device(
            f"cuda:{args.gpu}"
        )
    else:
        device = torch.device(
            "cpu"
        )

    all_rows = []
    datasets = {}

    for dataset in (
        "sports",
        "baby",
        "clothing",
    ):
        frozen = freeze[
            "dimensions"
        ][dataset]

        exact_dim = int(
            frozen[
                "exact_dimension"
            ]
        )

        target_dim = int(
            frozen[
                "selected_c2sif_dimension"
            ]
        )

        weights = {
            k: float(v)
            for k, v
            in frozen[
                "fusion_weights"
            ].items()
        }

        print(
            "\n" + "=" * 100
        )

        print(
            "{} exact={} target={}".format(
                dataset.upper(),
                exact_dim,
                target_dim,
            )
        )

        print(
            "=" * 100
        )

        rows = []

        for seed in SEEDS:
            row = evaluate_one(
                root,
                dataset,
                seed,
                target_dim,
                exact_dim,
                weights,
                device,
                args.block_rows,
            )

            rows.append(
                row
            )

            all_rows.append(
                row
            )

        summary = (
            summarize_rows(
                rows
            )
        )

        datasets[
            dataset
        ] = {
            "exact_dimension":
                exact_dim,

            "target_dimension":
                target_dim,

            "fusion_weights":
                weights,

            "per_seed":
                rows,

            "summary":
                summary,
        }

        print(
            "\n{} SUMMARY".format(
                dataset.upper()
            )
        )

        print(
            "C2 mean error  = {:.8f}".format(
                summary[
                    "c2sif_raw_frobenius_error"
                ][
                    "mean"
                ]
            )
        )

        print(
            "PCA mean error = {:.8f}".format(
                summary[
                    "item_pca_same_basis_raw_frobenius_error"
                ][
                    "mean"
                ]
            )
        )

        print(
            "Error reduction= {:.2f}%".format(
                100.0
                * summary[
                    "c2sif_error_reduction_vs_item_pca"
                ][
                    "mean"
                ]
            )
        )

        print(
            "Energy retained= {:.8f}".format(
                summary[
                    "c2sif_score_energy_retained"
                ][
                    "mean"
                ]
            )
        )

        print(
            "C2<=PCA seeds  = {}/3".format(
                summary[
                    "c2sif_le_item_pca_seed_count"
                ]
            )
        )

    report = {
        "artifact_type":
            "m3_c2sif_raw_frobenius_theory_check",

        "teacher_count":
            3,

        "uses_relevance_targets":
            False,

        "dimension_selection":
            "frozen validation-selected dimensions",

        "dimension_freeze_manifest":
            str(
                freeze_path
            ),

        "dimension_freeze_sha256":
            hashlib.sha256(
                freeze_raw
            ).hexdigest(),

        "comparison_definition": {
            "c2sif":
                (
                    "Score-optimal rank-k "
                    "approximation of raw fused "
                    "score matrix."
                ),

            "item_pca":
                (
                    "Same centered Item-PCA basis "
                    "as deployed baseline, but "
                    "original uncentered items are "
                    "projected for the raw-score "
                    "rank-k theory comparison."
                ),

            "primary_error":
                (
                    "relative Frobenius norm "
                    "||S-S_k||_F / ||S||_F"
                ),
        },

        "datasets":
            datasets,
    }

    output_path = (
        root
        / args.output
    ).resolve()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    csv_path = (
        root
        / args.csv_output
    ).resolve()

    csv_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with csv_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        fields = [
            "dataset",
            "seed",
            "exact_dim",
            "target_dim",
            "c2sif_raw_frobenius_error",
            "item_pca_same_basis_raw_frobenius_error",
            "item_pca_deployed_raw_frobenius_error",
            "c2sif_error_reduction_vs_item_pca",
            "c2sif_score_energy_retained",
            "c2sif_gram_spectrum_abs_diff",
            "c2sif_le_item_pca",
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        writer.writeheader()

        for row in all_rows:
            writer.writerow(
                {
                    key: row[key]
                    for key in fields
                }
            )

    print(
        "\nSAVED:"
    )

    print(
        output_path
    )

    print(
        csv_path
    )


if __name__ == "__main__":
    main()
