#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, List, Mapping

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

METHODS = (
    "exact_single",
    "item_pca",
    "c2sif",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def parse_int_list(raw: str) -> List[int]:
    out = []
    for token in raw.split(","):
        value = int(token.strip())
        if value not in out:
            out.append(value)
    return out


def embedding_paths(
    root: Path,
    dataset: str,
    seed: int,
) -> Dict[str, Path]:

    paths = {
        "a0": (
            root / "formal_results"
            / dataset / f"seed{seed}"
            / "A0" / "best_embeddings.npz"
        ),
        "a3": (
            root / "formal_results"
            / dataset / f"seed{seed}"
            / "A3" / "best_embeddings.npz"
        ),
        "a4": (
            root / "formal_m3_teachers"
            / dataset / f"seed{seed}"
            / "A4" / "best_embeddings.npz"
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

    us = []
    vs = []

    for name, u, v in (
        ("a0", u0, i0),
        ("a3", u3, i3),
        ("a4", u4, i4),
    ):
        scale = np.float32(
            math.sqrt(
                float(weights[name])
            )
        )

        us.append(
            np.asarray(
                scale * u,
                dtype=np.float32,
            )
        )

        vs.append(
            np.asarray(
                scale * v,
                dtype=np.float32,
            )
        )

    return (
        np.ascontiguousarray(
            np.concatenate(
                us,
                axis=1,
            ),
            dtype=np.float32,
        ),
        np.ascontiguousarray(
            np.concatenate(
                vs,
                axis=1,
            ),
            dtype=np.float32,
        ),
    )


def summarize(rows):
    result = {}

    for metric in METRICS:
        values = [
            float(row[metric])
            for row in rows
        ]

        result[metric] = {
            "mean": float(mean(values)),
            "std_population":
                float(pstdev(values)),
            "values": values,
        }

    return result


def summarize_fidelity(rows, topk):
    keys = (
        "row_centered_relative_frobenius_error",
        f"top{topk}_overlap",
    )

    result = {}

    for key in keys:
        values = [
            float(row[key])
            for row in rows
        ]

        result[key] = {
            "mean": float(mean(values)),
            "std_population":
                float(pstdev(values)),
            "values": values,
        }

    return result


def run_selftest(device):

    from evaluate_c2sif_core_ablation import (
        item_pca_projection,
    )

    from analyze_c2sif_dimension_pareto_v2 import (
        prepare_score_optimal_factorization,
        embeddings_from_factorization,
    )

    rng = np.random.default_rng(
        20260919
    )

    u0 = rng.normal(
        size=(19, 6)
    ).astype(np.float32)

    i0 = rng.normal(
        size=(23, 6)
    ).astype(np.float32)

    u3 = rng.normal(
        size=(19, 6)
    ).astype(np.float32)

    i3 = rng.normal(
        size=(23, 6)
    ).astype(np.float32)

    u4 = rng.normal(
        size=(19, 6)
    ).astype(np.float32)

    i4 = rng.normal(
        size=(23, 6)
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
        weights["a0"]
        * (u0 @ i0.T)
        + weights["a3"]
        * (u3 @ i3.T)
        + weights["a4"]
        * (u4 @ i4.T)
    )

    single = eu @ ei.T

    np.testing.assert_allclose(
        direct,
        single,
        rtol=5e-5,
        atol=5e-5,
    )

    pca_u, pca_i, _ = (
        item_pca_projection(
            eu,
            ei,
            target_dim=9,
            device=device,
        )
    )

    assert pca_u.shape[1] == 9
    assert pca_i.shape[1] == 9

    factors = (
        prepare_score_optimal_factorization(
            eu,
            ei,
            device,
        )
    )

    c2u, c2i = (
        embeddings_from_factorization(
            factors,
            9,
        )
    )

    assert c2u.shape[1] == 9
    assert c2i.shape[1] == 9

    print(
        "M3_SAME_BUDGET_SELFTEST = PASS"
    )


def create_freeze(args):

    root = Path(
        args.project_root
    ).resolve()

    dimension_path = (
        root
        / args.dimension_freeze
    ).resolve()

    if not dimension_path.exists():
        raise FileNotFoundError(
            dimension_path
        )

    dimension_data = json.loads(
        dimension_path.read_text(
            encoding="utf-8"
        )
    )

    if dimension_data.get(
        "test_targets_used"
    ) is not False:
        raise RuntimeError(
            "Dimension freeze is not "
            "validation-only."
        )

    datasets = {}

    for dataset in (
        "sports",
        "baby",
        "clothing",
    ):
        row = dimension_data[
            "dimensions"
        ][dataset]

        datasets[dataset] = {
            "exact_dimension":
                int(
                    row[
                        "exact_dimension"
                    ]
                ),

            "target_dimension":
                int(
                    row[
                        "selected_c2sif_dimension"
                    ]
                ),

            "fusion_weights":
                row[
                    "fusion_weights"
                ],

            "validation_balanced_retention":
                float(
                    row[
                        "validation_balanced_retention"
                    ]
                ),

            "quality_floor":
                float(
                    row[
                        "quality_floor"
                    ]
                ),
        }

    freeze = {
        "artifact_type":
            "m3_c2sif_same_budget_freeze",

        "teacher_count":
            3,

        "seeds":
            parse_int_list(
                args.seeds
            ),

        "datasets":
            datasets,

        "methods": [
            "exact_single",
            "item_pca",
            "c2sif",
        ],

        "protocol": {
            "dimension_scan_on_test":
                False,

            "test_targets_used_at_freeze":
                False,

            "item_pca":
                (
                    "Centered Item-PCA; "
                    "project users and centered "
                    "items with the same PCA basis."
                ),

            "c2sif":
                (
                    "Score-optimal thin-QR/"
                    "core-SVD rank-k "
                    "factorization."
                ),

            "same_target_dimension":
                True,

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

            "fidelity_rng_rule":
                "900000 + seed",

            "evaluation_split_after_freeze":
                "test",
        },

        "dimension_freeze_manifest":
            str(
                dimension_path
            ),

        "dimension_freeze_sha256":
            sha256_file(
                dimension_path
            ),
    }

    output = (
        root / args.protocol_freeze
    ).resolve()

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(
            freeze,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            freeze,
            indent=2,
            ensure_ascii=False,
        )
    )

    print(
        "\nFREEZE SAVED:",
        output,
    )


def run_evaluation(args):

    root = Path(
        args.project_root
    ).resolve()

    freeze_path = (
        root
        / args.protocol_freeze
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

    dimension_path = Path(
        freeze[
            "dimension_freeze_manifest"
        ]
    )

    if not dimension_path.exists():
        raise FileNotFoundError(
            dimension_path
        )

    current_hash = sha256_file(
        dimension_path
    )

    if (
        current_hash
        != freeze[
            "dimension_freeze_sha256"
        ]
    ):
        raise RuntimeError(
            "Dimension freeze manifest "
            "changed after protocol freeze."
        )

    seeds = [
        int(x)
        for x in freeze[
            "seeds"
        ]
    ]

    from MITRec.load_data import (
        load_data,
    )

    from formal_dynamic_gate_fusion_v4_complementary import (
        load_embeddings,
    )

    import train_c2drec_stage2 as stage2_utils

    from evaluate_c2sif_core_ablation import (
        item_pca_projection,
    )

    from analyze_c2sif_dimension_pareto_v2 import (
        prepare_score_optimal_factorization,
        embeddings_from_factorization,
        fidelity_diagnostics,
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

    all_dataset_results = {}

    for dataset in (
        "sports",
        "baby",
        "clothing",
    ):

        frozen = freeze[
            "datasets"
        ][dataset]

        exact_dim = int(
            frozen[
                "exact_dimension"
            ]
        )

        target_dim = int(
            frozen[
                "target_dimension"
            ]
        )

        weights = {
            k: float(v)
            for k, v
            in frozen[
                "fusion_weights"
            ].items()
        }

        loaded = load_data(
            dataset
        )

        test_user_items_dict = (
            loaded[7]
        )

        test_mask_user_items_dict = (
            loaded[8]
        )

        num_users = int(
            loaded[9]
        )

        num_items = int(
            loaded[10]
        )

        print(
            "\n" + "=" * 116
        )

        print(
            dataset.upper(),
            "exact={} target={}".format(
                exact_dim,
                target_dim,
            )
        )

        print(
            "weights =",
            weights,
        )

        print(
            "=" * 116
        )

        metric_rows = {
            method: []
            for method in METHODS
        }

        fidelity_rows = {
            method: []
            for method in METHODS
        }

        per_seed = []

        for seed in seeds:

            print(
                "\nSEED",
                seed,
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

            arrays = [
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

            (
                u0, i0,
                u3, i3,
                u4, i4,
            ) = arrays

            if not (
                u0.shape
                == u3.shape
                == u4.shape
            ):
                raise RuntimeError(
                    "User embedding shape mismatch"
                )

            if not (
                i0.shape
                == i3.shape
                == i4.shape
            ):
                raise RuntimeError(
                    "Item embedding shape mismatch"
                )

            if (
                u0.shape[0]
                != num_users
            ):
                raise RuntimeError(
                    "User count mismatch"
                )

            if (
                i0.shape[0]
                != num_items
            ):
                raise RuntimeError(
                    "Item count mismatch"
                )

            exact_user_np, exact_item_np = (
                construct_exact_single(
                    u0, i0,
                    u3, i3,
                    u4, i4,
                    weights,
                )
            )

            if (
                exact_user_np.shape[1]
                != exact_dim
            ):
                raise RuntimeError(
                    "Frozen exact dimension "
                    "does not match embeddings"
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

            rng = np.random.default_rng(
                900000
                + int(seed)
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

            seed_metrics = {}
            seed_fidelity = {}
            build_times = {}

            # --------------------------------------------------
            # Exact-Single
            # --------------------------------------------------
            metrics_exact = (
                stage2_utils.evaluate_embeddings(
                    exact_user,
                    exact_item,
                    test_user_items_dict,
                    test_mask_user_items_dict,
                    device,
                    args.eval_batch_size,
                )
            )

            fidelity_exact = (
                fidelity_diagnostics(
                    exact_user,
                    exact_item,
                    exact_user,
                    exact_item,
                    sample_users,
                    sample_items,
                    args.fidelity_topk,
                )
            )

            seed_metrics[
                "exact_single"
            ] = metrics_exact

            seed_fidelity[
                "exact_single"
            ] = fidelity_exact

            metric_rows[
                "exact_single"
            ].append(
                metrics_exact
            )

            fidelity_rows[
                "exact_single"
            ].append(
                fidelity_exact
            )

            # --------------------------------------------------
            # Item-PCA
            # --------------------------------------------------
            start = time.perf_counter()

            (
                pca_user,
                pca_item,
                pca_projection,
            ) = item_pca_projection(
                exact_user_np,
                exact_item_np,
                target_dim,
                device,
            )

            build_times[
                "item_pca"
            ] = float(
                time.perf_counter()
                - start
            )

            metrics_pca = (
                stage2_utils.evaluate_embeddings(
                    pca_user,
                    pca_item,
                    test_user_items_dict,
                    test_mask_user_items_dict,
                    device,
                    args.eval_batch_size,
                )
            )

            fidelity_pca = (
                fidelity_diagnostics(
                    exact_user,
                    exact_item,
                    pca_user,
                    pca_item,
                    sample_users,
                    sample_items,
                    args.fidelity_topk,
                )
            )

            seed_metrics[
                "item_pca"
            ] = metrics_pca

            seed_fidelity[
                "item_pca"
            ] = fidelity_pca

            metric_rows[
                "item_pca"
            ].append(
                metrics_pca
            )

            fidelity_rows[
                "item_pca"
            ].append(
                fidelity_pca
            )

            # --------------------------------------------------
            # C2SIF / score-optimal
            # --------------------------------------------------
            start = time.perf_counter()

            factors = (
                prepare_score_optimal_factorization(
                    exact_user_np,
                    exact_item_np,
                    device,
                )
            )

            c2_user, c2_item = (
                embeddings_from_factorization(
                    factors,
                    target_dim,
                )
            )

            build_times[
                "c2sif"
            ] = float(
                time.perf_counter()
                - start
            )

            metrics_c2 = (
                stage2_utils.evaluate_embeddings(
                    c2_user,
                    c2_item,
                    test_user_items_dict,
                    test_mask_user_items_dict,
                    device,
                    args.eval_batch_size,
                )
            )

            fidelity_c2 = (
                fidelity_diagnostics(
                    exact_user,
                    exact_item,
                    c2_user,
                    c2_item,
                    sample_users,
                    sample_items,
                    args.fidelity_topk,
                )
            )

            seed_metrics[
                "c2sif"
            ] = metrics_c2

            seed_fidelity[
                "c2sif"
            ] = fidelity_c2

            metric_rows[
                "c2sif"
            ].append(
                metrics_c2
            )

            fidelity_rows[
                "c2sif"
            ].append(
                fidelity_c2
            )

            print(
                "  exact  balanced={:.10f}".format(
                    metrics_exact[
                        "balanced_score"
                    ]
                )
            )

            print(
                "  PCA    balanced={:.10f} "
                "error={:.8f} "
                "overlap={:.4f}".format(
                    metrics_pca[
                        "balanced_score"
                    ],
                    fidelity_pca[
                        "row_centered_relative_frobenius_error"
                    ],
                    fidelity_pca[
                        f"top{args.fidelity_topk}_overlap"
                    ],
                )
            )

            print(
                "  C2SIF  balanced={:.10f} "
                "error={:.8f} "
                "overlap={:.4f}".format(
                    metrics_c2[
                        "balanced_score"
                    ],
                    fidelity_c2[
                        "row_centered_relative_frobenius_error"
                    ],
                    fidelity_c2[
                        f"top{args.fidelity_topk}_overlap"
                    ],
                )
            )

            per_seed.append(
                {
                    "seed":
                        int(seed),

                    "paths": {
                        k: str(v)
                        for k, v
                        in paths.items()
                    },

                    "metrics":
                        seed_metrics,

                    "fidelity":
                        seed_fidelity,

                    "build_seconds":
                        build_times,
                }
            )

            del (
                exact_user,
                exact_item,
                pca_user,
                pca_item,
                pca_projection,
                factors,
                c2_user,
                c2_item,
            )

            gc.collect()

            if device.type == "cuda":
                torch.cuda.empty_cache()

        aggregate_metrics = {
            method:
                summarize(
                    metric_rows[
                        method
                    ]
                )
            for method in METHODS
        }

        aggregate_fidelity = {
            method:
                summarize_fidelity(
                    fidelity_rows[
                        method
                    ],
                    args.fidelity_topk,
                )
            for method in METHODS
        }

        exact_balanced = float(
            aggregate_metrics[
                "exact_single"
            ][
                "balanced_score"
            ][
                "mean"
            ]
        )

        retention = {
            method: float(
                aggregate_metrics[
                    method
                ][
                    "balanced_score"
                ][
                    "mean"
                ]
                / exact_balanced
            )
            for method in METHODS
        }

        pca_balanced = float(
            aggregate_metrics[
                "item_pca"
            ][
                "balanced_score"
            ][
                "mean"
            ]
        )

        c2_balanced = float(
            aggregate_metrics[
                "c2sif"
            ][
                "balanced_score"
            ][
                "mean"
            ]
        )

        pca_error = float(
            aggregate_fidelity[
                "item_pca"
            ][
                "row_centered_relative_frobenius_error"
            ][
                "mean"
            ]
        )

        c2_error = float(
            aggregate_fidelity[
                "c2sif"
            ][
                "row_centered_relative_frobenius_error"
            ][
                "mean"
            ]
        )

        pca_overlap = float(
            aggregate_fidelity[
                "item_pca"
            ][
                f"top{args.fidelity_topk}_overlap"
            ][
                "mean"
            ]
        )

        c2_overlap = float(
            aggregate_fidelity[
                "c2sif"
            ][
                f"top{args.fidelity_topk}_overlap"
            ][
                "mean"
            ]
        )

        comparisons = {
            "c2sif_minus_item_pca_balanced":
                float(
                    c2_balanced
                    - pca_balanced
                ),

            "c2sif_balanced_win_seeds":
                int(
                    sum(
                        float(
                            metric_rows[
                                "c2sif"
                            ][i][
                                "balanced_score"
                            ]
                        )
                        >
                        float(
                            metric_rows[
                                "item_pca"
                            ][i][
                                "balanced_score"
                            ]
                        )
                        for i in range(
                            len(seeds)
                        )
                    )
                ),

            "pca_error_minus_c2sif_error":
                float(
                    pca_error
                    - c2_error
                ),

            "c2sif_lower_error":
                bool(
                    c2_error
                    < pca_error
                ),

            "c2sif_minus_pca_top20_overlap":
                float(
                    c2_overlap
                    - pca_overlap
                ),
        }

        all_dataset_results[
            dataset
        ] = {
            "protocol": {
                "split":
                    "test",

                "teacher_count":
                    3,

                "exact_dimension":
                    exact_dim,

                "target_dimension":
                    target_dim,

                "fusion_weights":
                    weights,

                "dimension_scan_on_test":
                    False,

                "same_budget":
                    True,
            },

            "per_seed":
                per_seed,

            "aggregate": {
                "metrics":
                    aggregate_metrics,

                "fidelity":
                    aggregate_fidelity,

                "balanced_retention_vs_exact":
                    retention,

                "comparisons":
                    comparisons,
            },
        }

        print(
            "\n{} SUMMARY".format(
                dataset.upper()
            )
        )

        print(
            "Exact balanced = {:.10f}".format(
                exact_balanced
            )
        )

        print(
            "PCA   balanced = {:.10f} "
            "retention={:.6f}".format(
                pca_balanced,
                retention[
                    "item_pca"
                ],
            )
        )

        print(
            "C2SIF balanced = {:.10f} "
            "retention={:.6f}".format(
                c2_balanced,
                retention[
                    "c2sif"
                ],
            )
        )

        print(
            "PCA error      = {:.8f}".format(
                pca_error
            )
        )

        print(
            "C2SIF error    = {:.8f}".format(
                c2_error
            )
        )

        print(
            "PCA Top20      = {:.6f}".format(
                pca_overlap
            )
        )

        print(
            "C2SIF Top20    = {:.6f}".format(
                c2_overlap
            )
        )

    result = {
        "artifact_type":
            "m3_c2sif_same_budget_final_test",

        "protocol_freeze":
            str(
                freeze_path
            ),

        "protocol_freeze_sha256":
            sha256_file(
                freeze_path
            ),

        "dimension_freeze_sha256":
            current_hash,

        "test_targets_used":
            True,

        "results":
            all_dataset_results,
    }

    output_path = (
        root / args.output
    ).resolve()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    csv_path = (
        root / args.csv_output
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
            "exact_dimension",
            "target_dimension",
            "method",
            "balanced_mean",
            "balanced_std",
            "balanced_retention_vs_exact",
            "score_error_mean",
            "score_error_std",
            "top20_overlap_mean",
            "top20_overlap_std",
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        writer.writeheader()

        for dataset, block in (
            all_dataset_results.items()
        ):
            agg = block[
                "aggregate"
            ]

            for method in METHODS:

                metrics = agg[
                    "metrics"
                ][method]

                fidelity = agg[
                    "fidelity"
                ][method]

                writer.writerow(
                    {
                        "dataset":
                            dataset,

                        "exact_dimension":
                            block[
                                "protocol"
                            ][
                                "exact_dimension"
                            ],

                        "target_dimension":
                            block[
                                "protocol"
                            ][
                                "target_dimension"
                            ],

                        "method":
                            method,

                        "balanced_mean":
                            metrics[
                                "balanced_score"
                            ][
                                "mean"
                            ],

                        "balanced_std":
                            metrics[
                                "balanced_score"
                            ][
                                "std_population"
                            ],

                        "balanced_retention_vs_exact":
                            agg[
                                "balanced_retention_vs_exact"
                            ][
                                method
                            ],

                        "score_error_mean":
                            fidelity[
                                "row_centered_relative_frobenius_error"
                            ][
                                "mean"
                            ],

                        "score_error_std":
                            fidelity[
                                "row_centered_relative_frobenius_error"
                            ][
                                "std_population"
                            ],

                        "top20_overlap_mean":
                            fidelity[
                                f"top{args.fidelity_topk}_overlap"
                            ][
                                "mean"
                            ],

                        "top20_overlap_std":
                            fidelity[
                                f"top{args.fidelity_topk}_overlap"
                            ][
                                "std_population"
                            ],
                    }
                )

    print(
        "\nFINAL TEST SAVED:"
    )

    print(
        output_path
    )

    print(
        csv_path
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=(
            "selftest",
            "freeze",
            "evaluate",
        ),
        required=True,
    )

    parser.add_argument(
        "--project_root",
        default=".",
    )

    parser.add_argument(
        "--seeds",
        default="42,999,2024",
    )

    parser.add_argument(
        "--gpu",
        type=int,
        default=0,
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
        "--dimension_freeze",
        default=(
            "formal_m3_c2sif_pareto_results/"
            "frozen_m3_dimensions_before_final_test.json"
        ),
    )

    parser.add_argument(
        "--protocol_freeze",
        default=(
            "formal_m3_c2sif_same_budget_results/"
            "frozen_same_budget_protocol_before_test.json"
        ),
    )

    parser.add_argument(
        "--output",
        default=(
            "formal_m3_c2sif_same_budget_results/"
            "m3_same_budget_final_test.json"
        ),
    )

    parser.add_argument(
        "--csv_output",
        default=(
            "formal_m3_c2sif_same_budget_results/"
            "m3_same_budget_final_test.csv"
        ),
    )

    args = parser.parse_args()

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

    if args.mode == "selftest":
        run_selftest(
            device
        )

    elif args.mode == "freeze":
        create_freeze(
            args
        )

    else:
        run_evaluation(
            args
        )


if __name__ == "__main__":
    main()
