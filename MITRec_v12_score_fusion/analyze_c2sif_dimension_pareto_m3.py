#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
M=3 C2SIF validation dimension Pareto analysis.

Protocol:
- A0 + A3 + A4
- Fixed dataset-specific M=3 fusion weights
- Exact-Single dimension inferred from embeddings
- Validation only
- One thin-QR/core-SVD factorization per seed
- Three-seed mean Balanced-score retention
- Select smallest dimension with retention >= 0.995
- Reuse the original M=2 C2SIF implementation utilities
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping

import numpy as np
import torch


_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))


# ------------------------------------------------------------
# Reuse EXACTLY the original C2SIF implementation.
# ------------------------------------------------------------
from analyze_c2sif_dimension_pareto_v2 import (
    METRICS,
    parse_int_list,
    resolve_dimensions,
    prepare_score_optimal_factorization,
    embeddings_from_factorization,
    select_smallest_passing_dimension,
    summarize_metric_rows,
    fidelity_diagnostics,
    average_diagnostics,
    write_csv,
)


# ------------------------------------------------------------
# Frozen M=3 fusion weights.
# ------------------------------------------------------------
M3_WEIGHTS = {
    "sports": {
        "a0": 0.39,
        "a3": 0.26,
        "a4": 0.35,
    },
    "baby": {
        "a0": 0.2925,
        "a3": 0.3575,
        "a4": 0.35,
    },
    "clothing": {
        "a0": 0.3575,
        "a3": 0.2925,
        "a4": 0.35,
    },
}


def embedding_paths(
    project_root: Path,
    dataset: str,
    seed: int,
) -> Dict[str, Path]:

    paths = {
        "a0": (
            project_root
            / "formal_results"
            / dataset
            / f"seed{seed}"
            / "A0"
            / "best_embeddings.npz"
        ),
        "a3": (
            project_root
            / "formal_results"
            / dataset
            / f"seed{seed}"
            / "A3"
            / "best_embeddings.npz"
        ),
        "a4": (
            project_root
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
                f"{dataset} seed={seed} "
                f"{name.upper()} missing: {path}"
            )

        paths[name] = path

    return paths


def inspect_embedding_shape(path: Path):
    with np.load(str(path)) as z:
        user_shape = tuple(
            int(x)
            for x in z["user_h"].shape
        )
        item_shape = tuple(
            int(x)
            for x in z["item_h"].shape
        )

    return user_shape, item_shape


def infer_exact_dimension(
    project_root: Path,
    dataset: str,
    seeds: List[int],
) -> int:

    exact_dims = []

    for seed in seeds:
        paths = embedding_paths(
            project_root,
            dataset,
            seed,
        )

        shapes = {
            name: inspect_embedding_shape(path)
            for name, path in paths.items()
        }

        user_counts = {
            shapes[name][0][0]
            for name in shapes
        }

        item_counts = {
            shapes[name][1][0]
            for name in shapes
        }

        if len(user_counts) != 1:
            raise ValueError(
                f"{dataset} seed={seed}: "
                f"user-count mismatch: {shapes}"
            )

        if len(item_counts) != 1:
            raise ValueError(
                f"{dataset} seed={seed}: "
                f"item-count mismatch: {shapes}"
            )

        for name in shapes:
            if (
                shapes[name][0][1]
                != shapes[name][1][1]
            ):
                raise ValueError(
                    f"{dataset} seed={seed} {name}: "
                    "user/item embedding dims differ"
                )

        exact_dim = sum(
            shapes[name][0][1]
            for name in ("a0", "a3", "a4")
        )

        exact_dims.append(
            int(exact_dim)
        )

    if len(set(exact_dims)) != 1:
        raise ValueError(
            "Exact dimensions differ across seeds: "
            f"{exact_dims}"
        )

    return exact_dims[0]


def construct_exact_single(
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    user_a3: np.ndarray,
    item_a3: np.ndarray,
    user_a4: np.ndarray,
    item_a4: np.ndarray,
    weights: Mapping[str, float],
):
    """
    Symmetric weighted concatenation:

    U~ = [sqrt(w0)U0, sqrt(w3)U3, sqrt(w4)U4]
    V~ = [sqrt(w0)V0, sqrt(w3)V3, sqrt(w4)V4]

    Therefore:
    U~ V~^T =
        w0 U0V0^T +
        w3 U3V3^T +
        w4 U4V4^T
    """

    user_parts = []
    item_parts = []

    for name, user, item in (
        ("a0", user_a0, item_a0),
        ("a3", user_a3, item_a3),
        ("a4", user_a4, item_a4),
    ):
        root_weight = np.float32(
            np.sqrt(
                np.float32(
                    weights[name]
                )
            )
        )

        user_parts.append(
            root_weight * user
        )

        item_parts.append(
            root_weight * item
        )

    exact_user = np.ascontiguousarray(
        np.concatenate(
            user_parts,
            axis=1,
        ),
        dtype=np.float32,
    )

    exact_item = np.ascontiguousarray(
        np.concatenate(
            item_parts,
            axis=1,
        ),
        dtype=np.float32,
    )

    return exact_user, exact_item


def run_selftest():
    rng = np.random.default_rng(20260919)

    u0 = rng.normal(
        size=(17, 4)
    ).astype(np.float32)
    i0 = rng.normal(
        size=(23, 4)
    ).astype(np.float32)

    u3 = rng.normal(
        size=(17, 4)
    ).astype(np.float32)
    i3 = rng.normal(
        size=(23, 4)
    ).astype(np.float32)

    u4 = rng.normal(
        size=(17, 4)
    ).astype(np.float32)
    i4 = rng.normal(
        size=(23, 4)
    ).astype(np.float32)

    weights = {
        "a0": 0.39,
        "a3": 0.26,
        "a4": 0.35,
    }

    eu, ei = construct_exact_single(
        u0, i0,
        u3, i3,
        u4, i4,
        weights,
    )

    direct = (
        weights["a0"] * (u0 @ i0.T)
        + weights["a3"] * (u3 @ i3.T)
        + weights["a4"] * (u4 @ i4.T)
    )

    single = eu @ ei.T

    np.testing.assert_allclose(
        direct,
        single,
        rtol=3e-5,
        atol=3e-5,
    )

    assert eu.shape[1] == 12
    assert ei.shape[1] == 12

    print(
        "M3_C2SIF_PARETO_SELFTEST = PASS"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=("selftest", "analyze"),
        default="analyze",
    )

    parser.add_argument(
        "--project_root",
        default=".",
    )

    parser.add_argument(
        "--dataset",
        choices=(
            "sports",
            "baby",
            "clothing",
        ),
        default="sports",
    )

    parser.add_argument(
        "--seeds",
        default="42,999,2024",
    )

    parser.add_argument(
        "--dimensions",
        default="auto",
    )

    parser.add_argument(
        "--auto_step",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--quality_floor",
        type=float,
        default=0.995,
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
        "--gpu",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--output",
        default=None,
    )

    parser.add_argument(
        "--csv_output",
        default=None,
    )

    args = parser.parse_args()

    if args.mode == "selftest":
        run_selftest()
        return

    if not (
        0.0 < args.quality_floor <= 1.0
    ):
        raise ValueError(
            "quality_floor must be in (0, 1]"
        )

    project_root = Path(
        args.project_root
    ).resolve()

    seeds = parse_int_list(
        args.seeds
    )

    weights = M3_WEIGHTS[
        args.dataset
    ]

    if not np.isclose(
        sum(weights.values()),
        1.0,
        rtol=0.0,
        atol=1e-8,
    ):
        raise ValueError(
            "Fusion weights do not sum to 1"
        )

    exact_dim = infer_exact_dimension(
        project_root,
        args.dataset,
        seeds,
    )

    dimensions = resolve_dimensions(
        args.dimensions,
        exact_dim,
        args.auto_step,
    )

    import train_c2drec_stage2 as stage2_utils

    from MITRec.load_data import (
        load_data,
    )

    from formal_dynamic_gate_fusion_v4_complementary import (
        load_embeddings,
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

    loaded = load_data(
        args.dataset
    )

    valid_user_items_dict = loaded[5]
    valid_mask_user_items_dict = loaded[6]

    num_users = int(
        loaded[9]
    )

    num_items = int(
        loaded[10]
    )

    print("=" * 116)
    print(
        "M=3 C²SIF DYNAMIC VALIDATION "
        "DIMENSION PARETO"
    )
    print("=" * 116)

    print(
        "dataset =",
        args.dataset,
    )

    print(
        "seeds =",
        seeds,
    )

    print(
        "weights =",
        weights,
    )

    print(
        "exact_dimension =",
        exact_dim,
    )

    print(
        "dimensions =",
        dimensions,
    )

    print(
        "quality_floor =",
        args.quality_floor,
    )

    print(
        "device =",
        device,
    )

    print(
        "ONE QR/SVD FACTORIZATION PER SEED; "
        "VALIDATION TARGETS ONLY; "
        "TEST TARGETS NOT USED.",
        flush=True,
    )

    per_seed: List[
        Dict[str, Any]
    ] = []

    metric_rows = {
        dim: []
        for dim in dimensions
    }

    fidelity_rows = {
        dim: []
        for dim in dimensions
    }

    for seed in seeds:

        print(
            "\n" + "#" * 116
        )

        print(
            f"SEED {seed}"
        )

        print(
            "#" * 116,
            flush=True,
        )

        paths = embedding_paths(
            project_root,
            args.dataset,
            seed,
        )

        user_a0, item_a0 = (
            load_embeddings(
                str(paths["a0"])
            )
        )

        user_a3, item_a3 = (
            load_embeddings(
                str(paths["a3"])
            )
        )

        user_a4, item_a4 = (
            load_embeddings(
                str(paths["a4"])
            )
        )

        user_a0 = np.ascontiguousarray(
            np.asarray(
                user_a0,
                dtype=np.float32,
            )
        )

        item_a0 = np.ascontiguousarray(
            np.asarray(
                item_a0,
                dtype=np.float32,
            )
        )

        user_a3 = np.ascontiguousarray(
            np.asarray(
                user_a3,
                dtype=np.float32,
            )
        )

        item_a3 = np.ascontiguousarray(
            np.asarray(
                item_a3,
                dtype=np.float32,
            )
        )

        user_a4 = np.ascontiguousarray(
            np.asarray(
                user_a4,
                dtype=np.float32,
            )
        )

        item_a4 = np.ascontiguousarray(
            np.asarray(
                item_a4,
                dtype=np.float32,
            )
        )

        if not (
            user_a0.shape
            == user_a3.shape
            == user_a4.shape
        ):
            raise ValueError(
                "A0/A3/A4 user shape mismatch"
            )

        if not (
            item_a0.shape
            == item_a3.shape
            == item_a4.shape
        ):
            raise ValueError(
                "A0/A3/A4 item shape mismatch"
            )

        if (
            user_a0.shape[0]
            != num_users
        ):
            raise ValueError(
                "User count mismatch"
            )

        if (
            item_a0.shape[0]
            != num_items
        ):
            raise ValueError(
                "Item count mismatch"
            )

        seed_exact_dim = int(
            user_a0.shape[1]
            + user_a3.shape[1]
            + user_a4.shape[1]
        )

        if (
            seed_exact_dim
            != exact_dim
        ):
            raise ValueError(
                "Exact dimension mismatch: "
                f"{seed_exact_dim} "
                f"vs {exact_dim}"
            )

        exact_user_np, exact_item_np = (
            construct_exact_single(
                user_a0,
                item_a0,
                user_a3,
                item_a3,
                user_a4,
                item_a4,
                weights,
            )
        )

        print(
            "A0 dimension =",
            user_a0.shape[1],
        )

        print(
            "A3 dimension =",
            user_a3.shape[1],
        )

        print(
            "A4 dimension =",
            user_a4.shape[1],
        )

        print(
            "Exact-Single shape =",
            exact_user_np.shape,
            exact_item_np.shape,
        )

        exact_user = (
            torch.from_numpy(
                exact_user_np
            ).to(device)
        )

        exact_item = (
            torch.from_numpy(
                exact_item_np
            ).to(device)
        )

        factor_start = (
            time.perf_counter()
        )

        factors = (
            prepare_score_optimal_factorization(
                exact_user_np,
                exact_item_np,
                device,
            )
        )

        factor_seconds = (
            time.perf_counter()
            - factor_start
        )

        available_rank = int(
            factors[
                "singular"
            ].numel()
        )

        if (
            max(dimensions)
            > available_rank
        ):
            raise ValueError(
                "Candidate dimension exceeds "
                f"available score rank "
                f"{available_rank}"
            )

        rng = (
            np.random.default_rng(
                910000
                + int(seed)
            )
        )

        sample_users = np.sort(
            rng.choice(
                num_users,
                size=min(
                    args.fidelity_users,
                    num_users,
                ),
                replace=False,
            )
        ).astype(
            np.int64
        )

        sample_items = np.sort(
            rng.choice(
                num_items,
                size=min(
                    args.fidelity_items,
                    num_items,
                ),
                replace=False,
            )
        ).astype(
            np.int64
        )

        seed_dimensions: Dict[
            str,
            Any,
        ] = {}

        for dim in dimensions:

            if dim == exact_dim:
                compressed_user = (
                    exact_user
                )

                compressed_item = (
                    exact_item
                )

            else:
                (
                    compressed_user,
                    compressed_item,
                ) = (
                    embeddings_from_factorization(
                        factors,
                        int(dim),
                    )
                )

            metrics = (
                stage2_utils.evaluate_embeddings(
                    compressed_user,
                    compressed_item,
                    valid_user_items_dict,
                    valid_mask_user_items_dict,
                    device,
                    args.eval_batch_size,
                )
            )

            diagnostics = (
                fidelity_diagnostics(
                    exact_user,
                    exact_item,
                    compressed_user,
                    compressed_item,
                    sample_users,
                    sample_items,
                    args.fidelity_topk,
                )
            )

            storage_ratio = float(
                dim / exact_dim
            )

            seed_dimensions[
                str(dim)
            ] = {
                "metrics":
                    metrics,
                "fidelity":
                    diagnostics,
                "storage_ratio":
                    storage_ratio,
                "storage_reduction":
                    float(
                        1.0
                        - storage_ratio
                    ),
            }

            metric_rows[
                dim
            ].append(
                metrics
            )

            fidelity_rows[
                dim
            ].append(
                diagnostics
            )

            print(
                "seed={} dim={} "
                "balanced={:.10f} "
                "error={:.8f} "
                "overlap={:.4f}".format(
                    seed,
                    dim,
                    float(
                        metrics[
                            "balanced_score"
                        ]
                    ),
                    float(
                        diagnostics[
                            "row_centered_relative_frobenius_error"
                        ]
                    ),
                    float(
                        diagnostics[
                            "top{}_overlap".format(
                                args.fidelity_topk
                            )
                        ]
                    ),
                ),
                flush=True,
            )

            if dim != exact_dim:
                del (
                    compressed_user,
                    compressed_item,
                )

                if (
                    device.type
                    == "cuda"
                ):
                    torch.cuda.empty_cache()

        per_seed.append(
            {
                "seed":
                    int(seed),

                "paths": {
                    "a0_path":
                        str(
                            paths["a0"]
                        ),
                    "a3_path":
                        str(
                            paths["a3"]
                        ),
                    "a4_path":
                        str(
                            paths["a4"]
                        ),
                },

                "fusion_weights": {
                    key:
                        float(value)
                    for key, value
                    in weights.items()
                },

                "embedding_dimensions": {
                    "a0_dimension":
                        int(
                            user_a0.shape[1]
                        ),
                    "a3_dimension":
                        int(
                            user_a3.shape[1]
                        ),
                    "a4_dimension":
                        int(
                            user_a4.shape[1]
                        ),
                    "exact_dimension":
                        int(
                            exact_dim
                        ),
                    "available_score_rank":
                        int(
                            available_rank
                        ),
                },

                "factorization": {
                    "count": 1,
                    "seconds":
                        float(
                            factor_seconds
                        ),
                },

                "dimensions":
                    seed_dimensions,
            }
        )

        del (
            factors,
            exact_user,
            exact_item,
        )

        if device.type == "cuda":
            torch.cuda.empty_cache()

    exact_balanced_mean = (
        summarize_metric_rows(
            metric_rows[
                exact_dim
            ]
        )[
            "balanced_score"
        ][
            "mean"
        ]
    )

    aggregate_dimensions = {}
    retentions = {}

    for dim in dimensions:

        metric_summary = (
            summarize_metric_rows(
                metric_rows[
                    dim
                ]
            )
        )

        fidelity_summary = (
            average_diagnostics(
                fidelity_rows[
                    dim
                ],
                args.fidelity_topk,
            )
        )

        balanced_mean = float(
            metric_summary[
                "balanced_score"
            ][
                "mean"
            ]
        )

        retention = float(
            balanced_mean
            / exact_balanced_mean
        )

        retentions[
            dim
        ] = retention

        aggregate_dimensions[
            str(dim)
        ] = {
            "metrics":
                metric_summary,

            "fidelity":
                fidelity_summary,

            "balanced_retention_vs_exact":
                retention,

            "storage_ratio":
                float(
                    dim
                    / exact_dim
                ),

            "storage_reduction":
                float(
                    1.0
                    - dim / exact_dim
                ),

            "passes_quality_floor":
                bool(
                    retention
                    >= args.quality_floor
                    - 1e-12
                ),
        }

    selected_dimension = (
        select_smallest_passing_dimension(
            retentions,
            args.quality_floor,
        )
    )

    report = {
        "dataset":
            args.dataset,

        "teacher_count":
            3,

        "seeds":
            seeds,

        "fusion_weights": {
            key:
                float(value)
            for key, value
            in weights.items()
        },

        "protocol": {
            "split":
                "validation",

            "exact_single_rule":
                (
                    "Symmetric sqrt-weighted "
                    "concatenation of A0/A3/A4."
                ),

            "exact_dimension":
                int(exact_dim),

            "dimensions":
                dimensions,

            "dimension_mode":
                args.dimensions,

            "auto_step":
                int(
                    args.auto_step
                ),

            "quality_floor":
                float(
                    args.quality_floor
                ),

            "selection_rule":
                (
                    "Choose the smallest dimension "
                    "whose three-seed mean "
                    "Balanced-score retention versus "
                    "the M=3 Exact-Single dimension "
                    "is at least the quality floor."
                ),

            "factorization_rule":
                (
                    "One thin-QR/core-SVD "
                    "factorization per seed; "
                    "all candidate dimensions are "
                    "truncations of the same "
                    "decomposition."
                ),

            "eval_batch_size":
                int(
                    args.eval_batch_size
                ),

            "fidelity_users":
                int(
                    args.fidelity_users
                ),

            "fidelity_items":
                int(
                    args.fidelity_items
                ),

            "fidelity_topk":
                int(
                    args.fidelity_topk
                ),

            "test_targets_used":
                False,
        },

        "per_seed":
            per_seed,

        "aggregate": {
            "dimensions":
                aggregate_dimensions,
        },

        "selection": {
            "selected_dimension":
                int(
                    selected_dimension
                ),

            "selected_retention":
                float(
                    retentions[
                        selected_dimension
                    ]
                ),

            "storage_ratio":
                float(
                    selected_dimension
                    / exact_dim
                ),

            "storage_reduction":
                float(
                    1.0
                    - selected_dimension
                    / exact_dim
                ),

            "quality_floor":
                float(
                    args.quality_floor
                ),

            "passed":
                True,
        },
    }

    if args.output:
        output_path = Path(
            args.output
        )

        if not output_path.is_absolute():
            output_path = (
                project_root
                / output_path
            )
    else:
        output_path = (
            project_root
            / "formal_m3_c2sif_pareto_results"
            / args.dataset
            / (
                "c2sif_m3_dynamic_dimension_"
                "quality_pareto_validation.json"
            )
        )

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

    if args.csv_output:
        csv_path = Path(
            args.csv_output
        )

        if not csv_path.is_absolute():
            csv_path = (
                project_root
                / csv_path
            )
    else:
        csv_path = (
            project_root
            / "formal_m3_c2sif_pareto_results"
            / args.dataset
            / (
                "c2sif_m3_dynamic_dimension_"
                "quality_pareto_validation.csv"
            )
        )

    write_csv(
        report,
        csv_path,
    )

    print(
        "\n" + "=" * 116
    )

    print(
        "M=3 C²SIF DYNAMIC DIMENSION "
        "PARETO SUMMARY"
    )

    print(
        "=" * 116
    )

    print(
        "dataset =",
        args.dataset,
    )

    print(
        "exact_dimension =",
        exact_dim,
    )

    print(
        "\nDimension / retention / storage:"
    )

    for dim in dimensions:

        row = aggregate_dimensions[
            str(dim)
        ]

        marker = (
            "  <-- SELECTED"
            if dim
            == selected_dimension
            else ""
        )

        print(
            "{:4d}D  retention={:.8f}  "
            "storage={:.4f}  "
            "reduction={:.2f}%  "
            "pass={}{}".format(
                dim,
                float(
                    row[
                        "balanced_retention_vs_exact"
                    ]
                ),
                float(
                    row[
                        "storage_ratio"
                    ]
                ),
                100.0
                * float(
                    row[
                        "storage_reduction"
                    ]
                ),
                row[
                    "passes_quality_floor"
                ],
                marker,
            )
        )

    print(
        "\nSELECTED DIMENSION =",
        selected_dimension,
    )

    print(
        "SELECTED RETENTION =",
        retentions[
            selected_dimension
        ],
    )

    print(
        "STORAGE REDUCTION = {:.2f}%".format(
            100.0
            * (
                1.0
                - selected_dimension
                / exact_dim
            )
        )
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
