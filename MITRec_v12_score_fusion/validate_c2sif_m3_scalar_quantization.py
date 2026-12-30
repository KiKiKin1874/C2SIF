#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import torch

from formal_dynamic_gate_fusion_v4_complementary import (
    load_embeddings,
)

from validate_c2sif_scalar_quantization import (
    train_scalar_quantizer_and_decode,
    select_scalar_candidate,
)

from analyze_c2sif_dimension_pareto_v2 import (
    prepare_score_optimal_factorization,
    embeddings_from_factorization,
)

from evaluate_c2sif_cross_dataset_ablation import (
    to_pair_array,
    build_user_item_dict,
    build_mask_dict,
    assert_target_mask_disjoint,
)


DATASETS = (
    "sports",
    "baby",
    "clothing",
)

SEEDS = (
    42,
    999,
    2024,
)

QUANTIZERS = (
    "8bit",
    "fp16",
)

PARENT_FLOOR = 0.995
EXACT_FLOOR = 0.995


def sha256_file(path: Path) -> str:
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def summarize(
    values: Sequence[float],
) -> Dict[str, Any]:

    values = [
        float(v)
        for v in values
    ]

    return {
        "mean":
            float(
                statistics.mean(values)
            ),

        "std_population":
            float(
                statistics.pstdev(values)
            ),

        "min":
            float(min(values)),

        "max":
            float(max(values)),

        "values":
            values,
    }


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

    user_parts = []
    item_parts = []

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

        user_parts.append(
            scale
            * np.asarray(
                u,
                dtype=np.float32,
            )
        )

        item_parts.append(
            scale
            * np.asarray(
                i,
                dtype=np.float32,
            )
        )

    exact_users = np.ascontiguousarray(
        np.concatenate(
            user_parts,
            axis=1,
        ),
        dtype=np.float32,
    )

    exact_items = np.ascontiguousarray(
        np.concatenate(
            item_parts,
            axis=1,
        ),
        dtype=np.float32,
    )

    return (
        exact_users,
        exact_items,
    )


def evaluate_np(
    users: np.ndarray,
    items: np.ndarray,
    targets,
    masks,
    device,
    batch_size,
):

    import train_c2drec_stage2 as s2

    users_t = torch.from_numpy(
        np.ascontiguousarray(
            users,
            dtype=np.float32,
        )
    ).to(device)

    items_t = torch.from_numpy(
        np.ascontiguousarray(
            items,
            dtype=np.float32,
        )
    ).to(device)

    metrics = s2.evaluate_embeddings(
        users_t,
        items_t,
        targets,
        masks,
        device,
        int(batch_size),
    )

    del users_t, items_t

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        key: (
            int(value)
            if key == "users"
            else float(value)
        )
        for key, value
        in metrics.items()
    }


def build_c2sif(
    exact_users,
    exact_items,
    target_dim,
    device,
):

    factors = (
        prepare_score_optimal_factorization(
            exact_users,
            exact_items,
            device,
        )
    )

    user_t, item_t = (
        embeddings_from_factorization(
            factors,
            int(target_dim),
        )
    )

    users = np.ascontiguousarray(
        user_t.detach().cpu().numpy(),
        dtype=np.float32,
    )

    items = np.ascontiguousarray(
        item_t.detach().cpu().numpy(),
        dtype=np.float32,
    )

    del factors, user_t, item_t

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return users, items


def run_selftest():

    # Reuse the exact scalar-quantizer self-test
    # already used by the M=2 implementation.
    from validate_c2sif_scalar_quantization import (
        run_selftest as scalar_selftest,
    )

    scalar_selftest()

    rng = np.random.default_rng(
        20260919
    )

    weights = {
        "a0": 0.39,
        "a3": 0.26,
        "a4": 0.35,
    }

    arrays = [
        rng.normal(
            size=(23, 6)
        ).astype(np.float32)
        for _ in range(3)
    ]

    items = [
        rng.normal(
            size=(31, 6)
        ).astype(np.float32)
        for _ in range(3)
    ]

    eu, ei = construct_exact_single(
        arrays[0], items[0],
        arrays[1], items[1],
        arrays[2], items[2],
        weights,
    )

    direct = (
        weights["a0"]
        * arrays[0] @ items[0].T
        + weights["a3"]
        * arrays[1] @ items[1].T
        + weights["a4"]
        * arrays[2] @ items[2].T
    )

    single = eu @ ei.T

    np.testing.assert_allclose(
        direct,
        single,
        atol=5e-5,
        rtol=5e-5,
    )

    print(
        "M3_SCALAR_QUANTIZATION_SELFTEST = PASS"
    )


def run_validation(args):

    from MITRec.load_data import (
        load_data,
    )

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

    freeze = json.loads(
        freeze_path.read_text(
            encoding="utf-8"
        )
    )

    if (
        freeze.get(
            "test_targets_used"
        )
        is not False
    ):
        raise RuntimeError(
            "Dimension freeze is not "
            "validation-only."
        )

    if args.eval_device == "cuda":

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested but unavailable"
            )

        torch.cuda.set_device(
            int(args.gpu)
        )

        device = torch.device(
            f"cuda:{args.gpu}"
        )

    else:

        device = torch.device(
            "cpu"
        )

        torch.set_num_threads(
            int(args.threads)
        )

    print(
        "=" * 124
    )

    print(
        "M=3 C2SIF SCALAR QUANTIZATION "
        "VALIDATION-ONLY SELECTION"
    )

    print(
        "=" * 124
    )

    print(
        "quantizers =",
        QUANTIZERS,
    )

    print(
        "parent_quality_floor =",
        PARENT_FLOOR,
    )

    print(
        "exact_quality_floor =",
        EXACT_FLOOR,
    )

    print(
        "evaluation_device =",
        device,
    )

    print(
        "TEST_TARGETS_USED = False",
        flush=True,
    )

    results = {}

    for dataset in DATASETS:

        frozen = freeze[
            "dimensions"
        ][dataset]

        exact_dim = int(
            frozen[
                "exact_dimension"
            ]
        )

        c2_dim = int(
            frozen[
                "selected_c2sif_dimension"
            ]
        )

        weights = {
            key: float(value)
            for key, value
            in frozen[
                "fusion_weights"
            ].items()
        }

        loaded = load_data(
            dataset
        )

        train_pairs = to_pair_array(
            loaded[0]
        )

        validation_pairs = (
            to_pair_array(
                loaded[1]
            )
        )

        num_users = int(
            loaded[9]
        )

        num_items = int(
            loaded[10]
        )

        validation_targets = (
            build_user_item_dict(
                validation_pairs,
                num_users,
                num_items,
            )
        )

        validation_masks = (
            build_mask_dict(
                [train_pairs],
                num_users,
                num_items,
            )
        )

        assert_target_mask_disjoint(
            validation_targets,
            validation_masks,
        )

        print(
            "\n" + "=" * 124
        )

        print(
            "{} exact={} C2={}".format(
                dataset.upper(),
                exact_dim,
                c2_dim,
            )
        )

        print(
            "=" * 124
        )

        per_seed = []

        collector = {
            "exact": {
                q: []
                for q in QUANTIZERS
            },

            "c2sif": {
                q: []
                for q in QUANTIZERS
            },
        }

        for seed in SEEDS:

            print(
                "\nDATASET={} SEED={}".format(
                    dataset,
                    seed,
                ),
                flush=True,
            )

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

            (
                u0, i0,
                u3, i3,
                u4, i4,
            ) = [
                np.ascontiguousarray(
                    x,
                    dtype=np.float32,
                )
                for x in (
                    u0, i0,
                    u3, i3,
                    u4, i4,
                )
            ]

            if not (
                u0.shape
                == u3.shape
                == u4.shape
            ):
                raise RuntimeError(
                    "User shapes differ"
                )

            if not (
                i0.shape
                == i3.shape
                == i4.shape
            ):
                raise RuntimeError(
                    "Item shapes differ"
                )

            if (
                u0.shape[0]
                != num_users
                or i0.shape[0]
                != num_items
            ):
                raise RuntimeError(
                    "Embedding/data count mismatch"
                )

            (
                exact_users,
                exact_items,
            ) = construct_exact_single(
                u0, i0,
                u3, i3,
                u4, i4,
                weights,
            )

            if (
                exact_users.shape[1]
                != exact_dim
            ):
                raise RuntimeError(
                    "Exact dimension mismatch"
                )

            (
                c2_users,
                c2_items,
            ) = build_c2sif(
                exact_users,
                exact_items,
                c2_dim,
                device,
            )

            parent_metrics = {
                "exact":
                    evaluate_np(
                        exact_users,
                        exact_items,
                        validation_targets,
                        validation_masks,
                        device,
                        args.eval_batch_size,
                    ),

                "c2sif":
                    evaluate_np(
                        c2_users,
                        c2_items,
                        validation_targets,
                        validation_masks,
                        device,
                        args.eval_batch_size,
                    ),
            }

            exact_parent_balanced = (
                float(
                    parent_metrics[
                        "exact"
                    ][
                        "balanced_score"
                    ]
                )
            )

            representations = {
                "exact": (
                    exact_users,
                    exact_items,
                ),

                "c2sif": (
                    c2_users,
                    c2_items,
                ),
            }

            seed_candidates = {}

            for representation, (
                users_np,
                items_np,
            ) in representations.items():

                parent_balanced = float(
                    parent_metrics[
                        representation
                    ][
                        "balanced_score"
                    ]
                )

                rows = []

                for quantizer in QUANTIZERS:

                    scalar = (
                        train_scalar_quantizer_and_decode(
                            items_np,
                            quantizer=quantizer,
                        )
                    )

                    reconstructed = (
                        np.ascontiguousarray(
                            scalar[
                                "reconstructed_items"
                            ],
                            dtype=np.float32,
                        )
                    )

                    metrics = evaluate_np(
                        users_np,
                        reconstructed,
                        validation_targets,
                        validation_masks,
                        device,
                        args.eval_batch_size,
                    )

                    balanced = float(
                        metrics[
                            "balanced_score"
                        ]
                    )

                    parent_retention = float(
                        balanced
                        / parent_balanced
                    )

                    exact_retention = float(
                        balanced
                        / exact_parent_balanced
                    )

                    metadata = (
                        scalar[
                            "metadata"
                        ]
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
                        "quantizer":
                            quantizer,

                        "metrics":
                            metrics,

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
                                        "serialized_index_bytes"
                                    ]
                                    / parent_fp32_bytes
                                ),

                            "serialized_reduction_vs_exact_fp32":
                                float(
                                    1.0
                                    - metadata[
                                        "serialized_index_bytes"
                                    ]
                                    / exact_fp32_bytes
                                ),
                        },
                    }

                    rows.append(
                        row
                    )

                    collector[
                        representation
                    ][
                        quantizer
                    ].append(
                        row
                    )

                    print(
                        "  rep={} quantizer={} "
                        "code={}B "
                        "balanced={:.10f} "
                        "parent_ret={:.4f}% "
                        "exact_ret={:.4f}%".format(
                            representation,
                            quantizer,
                            metadata[
                                "code_bytes_per_item"
                            ],
                            balanced,
                            100.0
                            * parent_retention,
                            100.0
                            * exact_retention,
                        ),
                        flush=True,
                    )

                    del (
                        scalar,
                        reconstructed,
                    )

                    gc.collect()

                seed_candidates[
                    representation
                ] = rows

            per_seed.append({
                "seed":
                    int(seed),

                "paths": {
                    name: str(path)
                    for name, path
                    in paths.items()
                },

                "validation_parent_fp32":
                    parent_metrics,

                "scalar_candidates":
                    seed_candidates,
            })

            del (
                u0, i0,
                u3, i3,
                u4, i4,
                exact_users,
                exact_items,
                c2_users,
                c2_items,
            )

            gc.collect()

            if device.type == "cuda":
                torch.cuda.empty_cache()

        aggregate = {}
        recommendation = {}

        for representation in (
            "exact",
            "c2sif",
        ):

            candidate_map = {}
            selection_rows = []

            for quantizer in QUANTIZERS:

                rows = collector[
                    representation
                ][quantizer]

                balanced_values = [
                    float(
                        row[
                            "metrics"
                        ][
                            "balanced_score"
                        ]
                    )
                    for row in rows
                ]

                parent_retention = [
                    float(
                        row[
                            "parent_balanced_retention"
                        ]
                    )
                    for row in rows
                ]

                exact_retention = [
                    float(
                        row[
                            "exact_fusion_balanced_retention"
                        ]
                    )
                    for row in rows
                ]

                bytes_values = [
                    int(
                        row[
                            "storage"
                        ][
                            "serialized_index_bytes"
                        ]
                    )
                    for row in rows
                ]

                code_bytes = int(
                    rows[0][
                        "storage"
                    ][
                        "code_bytes_per_item"
                    ]
                )

                candidate = {
                    "quantizer":
                        quantizer,

                    "code_bytes":
                        code_bytes,

                    "balanced_score":
                        summarize(
                            balanced_values
                        ),

                    "parent_balanced_retention":
                        summarize(
                            parent_retention
                        ),

                    "exact_fusion_balanced_retention":
                        summarize(
                            exact_retention
                        ),

                    "serialized_index_bytes":
                        summarize(
                            bytes_values
                        ),

                    "parent_floor_pass":
                        bool(
                            statistics.mean(
                                parent_retention
                            )
                            >= PARENT_FLOOR
                        ),

                    "exact_floor_pass":
                        bool(
                            statistics.mean(
                                exact_retention
                            )
                            >= EXACT_FLOOR
                        ),
                }

                candidate[
                    "both_floors_pass"
                ] = bool(
                    candidate[
                        "parent_floor_pass"
                    ]
                    and candidate[
                        "exact_floor_pass"
                    ]
                )

                candidate_map[
                    quantizer
                ] = candidate

                selection_rows.append({
                    "quantizer":
                        quantizer,

                    "code_bytes":
                        code_bytes,

                    "mean_parent_retention":
                        float(
                            statistics.mean(
                                parent_retention
                            )
                        ),

                    "mean_exact_retention":
                        float(
                            statistics.mean(
                                exact_retention
                            )
                        ),
                })

            aggregate[
                representation
            ] = {
                "candidates":
                    candidate_map
            }

            recommendation[
                representation
            ] = select_scalar_candidate(
                selection_rows,
                parent_floor=PARENT_FLOOR,
                exact_floor=EXACT_FLOOR,
            )

        results[
            dataset
        ] = {
            "dimensions": {
                "exact_dimension":
                    exact_dim,

                "c2sif_dimension":
                    c2_dim,
            },

            "fusion_weights":
                weights,

            "data_audit": {
                "num_users":
                    num_users,

                "num_items":
                    num_items,

                "train_rows":
                    int(
                        len(train_pairs)
                    ),

                "validation_rows":
                    int(
                        len(validation_pairs)
                    ),

                "test_targets_used":
                    False,
            },

            "per_seed":
                per_seed,

            "aggregate":
                aggregate,

            "recommendation":
                recommendation,
        }

        print(
            "\n{} SELECTION".format(
                dataset.upper()
            )
        )

        for representation in (
            "exact",
            "c2sif",
        ):

            selected = recommendation[
                representation
            ]

            print(
                "{}: quantizer={} "
                "code={}B "
                "parent_ret={:.6f} "
                "exact_ret={:.6f} "
                "both_floors={}".format(
                    representation,
                    selected[
                        "quantizer"
                    ],
                    selected[
                        "code_bytes"
                    ],
                    selected[
                        "mean_parent_retention"
                    ],
                    selected[
                        "mean_exact_retention"
                    ],
                    selected[
                        "both_floors_met"
                    ],
                )
            )

    report = {
        "artifact_type":
            "m3_c2sif_scalar_quantization_validation",

        "status":
            "VALIDATION_SELECTION_EXECUTED",

        "teacher_count":
            3,

        "datasets":
            list(DATASETS),

        "seeds":
            list(SEEDS),

        "protocol": {
            "split":
                "validation",

            "test_targets_used":
                False,

            "labels_used_for_quantizer_training":
                False,

            "item_catalog_used_for_training":
                True,

            "quantizers":
                list(QUANTIZERS),

            "metric":
                "inner_product",

            "parent_quality_floor":
                PARENT_FLOOR,

            "exact_quality_floor":
                EXACT_FLOOR,

            "selection_rule":
                (
                    "For each dataset and parent "
                    "representation, select the minimum-code "
                    "scalar quantizer satisfying both "
                    "three-seed mean validation Balanced "
                    "retention floors; otherwise choose the "
                    "highest Exact-Fusion retention."
                ),

            "eval_batch_size":
                int(
                    args.eval_batch_size
                ),

            "evaluation_device":
                str(device),
        },

        "dimension_freeze_manifest":
            str(
                freeze_path
            ),

        "dimension_freeze_sha256":
            sha256_file(
                freeze_path
            ),

        "results":
            results,
    }

    output = (
        root
        / args.output
    ).resolve()

    if output.exists():
        raise FileExistsError(
            "{} already exists; do not "
            "silently rerun selection.".format(
                output
            )
        )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        "\nSAVED:",
        output,
    )


def freeze_selection(args):

    root = Path(
        args.project_root
    ).resolve()

    validation_path = (
        root
        / args.output
    ).resolve()

    if not validation_path.exists():
        raise FileNotFoundError(
            validation_path
        )

    validation = json.loads(
        validation_path.read_text(
            encoding="utf-8"
        )
    )

    if (
        validation[
            "protocol"
        ][
            "test_targets_used"
        ]
        is not False
    ):
        raise RuntimeError(
            "Validation artifact used test targets"
        )

    datasets = {}

    for dataset in DATASETS:

        source = validation[
            "results"
        ][dataset]

        datasets[
            dataset
        ] = {
            "exact_dimension":
                int(
                    source[
                        "dimensions"
                    ][
                        "exact_dimension"
                    ]
                ),

            "c2sif_dimension":
                int(
                    source[
                        "dimensions"
                    ][
                        "c2sif_dimension"
                    ]
                ),

            "fusion_weights":
                source[
                    "fusion_weights"
                ],

            "exact":
                source[
                    "recommendation"
                ][
                    "exact"
                ],

            "c2sif":
                source[
                    "recommendation"
                ][
                    "c2sif"
                ],
        }

    frozen = {
        "artifact_type":
            "m3_c2sif_scalar_quantization_frozen_manifest",

        "status":
            "FROZEN_BEFORE_QUANTIZED_FINAL_TEST",

        "protocol_version":
            "m3-c2sif-scalar-final-v1",

        "teacher_count":
            3,

        "seeds":
            list(SEEDS),

        "test_targets_used":
            False,

        "protocol": {
            "parent_balanced_retention_floor":
                PARENT_FLOOR,

            "exact_fusion_balanced_retention_floor":
                EXACT_FLOOR,

            "selection_rule":
                (
                    "Minimum-code scalar quantizer "
                    "meeting both validation retention "
                    "floors for each dataset and "
                    "representation."
                ),
        },

        "datasets":
            datasets,

        "source_validation":
            str(
                validation_path
            ),

        "source_validation_sha256":
            sha256_file(
                validation_path
            ),
    }

    freeze_path = (
        root
        / args.freeze_output
    ).resolve()

    if freeze_path.exists():
        raise FileExistsError(
            "{} already exists".format(
                freeze_path
            )
        )

    freeze_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    freeze_path.write_text(
        json.dumps(
            frozen,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            frozen,
            indent=2,
            ensure_ascii=False,
        )
    )

    print(
        "\nFROZEN:",
        freeze_path,
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=(
            "selftest",
            "validation",
            "freeze",
        ),
        required=True,
    )

    parser.add_argument(
        "--project_root",
        default=(
            "/root/"
            "MITRec_v12_score_fusion"
        ),
    )

    parser.add_argument(
        "--dimension_freeze",
        default=(
            "formal_m3_c2sif_pareto_results/"
            "frozen_m3_dimensions_before_final_test.json"
        ),
    )

    parser.add_argument(
        "--eval_device",
        choices=(
            "cpu",
            "cuda",
        ),
        default="cuda",
    )

    parser.add_argument(
        "--gpu",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--output",
        default=(
            "formal_m3_c2sif_sq8_results/"
            "m3_scalar_quantization_validation.json"
        ),
    )

    parser.add_argument(
        "--freeze_output",
        default=(
            "formal_m3_c2sif_sq8_results/"
            "frozen_m3_scalar_quantization_before_final_test.json"
        ),
    )

    args = parser.parse_args()

    if args.mode == "selftest":
        run_selftest()

    elif args.mode == "validation":
        run_validation(
            args
        )

    else:
        freeze_selection(
            args
        )


if __name__ == "__main__":
    main()
