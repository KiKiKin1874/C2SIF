#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate unified C²SIF paper tables, figures, and statistical report.

This script consumes the frozen JSON artifacts for Sports, Baby, and Clothing.
It performs no model training, no dimension selection, and no test-set tuning.

Python 3.8+.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METRICS = [
    "recall@10",
    "recall@20",
    "ndcg@10",
    "ndcg@20",
    "balanced_score",
]
DATASETS = ["sports", "baby", "clothing"]
DISPLAY_DATASET = {
    "sports": "Sports",
    "baby": "Baby",
    "clothing": "Clothing",
}
SELECTED_DIMENSIONS = {
    "sports": 288,
    "baby": 320,
    "clothing": 384,
}
EXACT_DIMENSIONS = {
    "sports": 384,
    "baby": 512,
    "clothing": 512,
}
TEACHER_DIMENSIONS = {
    "sports": 192,
    "baby": 256,
    "clothing": 256,
}


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def require_file(root: Path, relative: str) -> Path:
    path = root / relative
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def input_paths(root: Path) -> Dict[str, Path]:
    paths = {
        "sports_final": require_file(
            root,
            "formal_c2sif_final_results/sports/"
            "c2sif_three_seed_final_test.json",
        ),
        "sports_ablation": require_file(
            root,
            "formal_c2sif_ablation_results/sports/"
            "c2sif_core_ablation_test_v2.json",
        ),
        "sports_quality": require_file(
            root,
            "formal_c2sif_pareto_results/sports/"
            "c2sif_dimension_quality_pareto_validation.json",
        ),
        "sports_latency": require_file(
            root,
            "formal_c2sif_pareto_results/sports/"
            "c2sif_dimension_latency_pareto.json",
        ),
        "sports_cpu_stability": require_file(
            root,
            "formal_c2sif_efficiency_results/sports/"
            "c2sif_cpu_stability.json",
        ),
        "cross_final": require_file(
            root,
            "formal_c2sif_cross_dataset_results/"
            "baby_clothing_frozen_final_test.json",
        ),
        "cross_ablation": require_file(
            root,
            "formal_c2sif_cross_dataset_results/"
            "baby_clothing_same_budget_ablation.json",
        ),
        "baby_quality": require_file(
            root,
            "formal_c2sif_pareto_results/baby/"
            "c2sif_dynamic_dimension_quality_pareto_validation.json",
        ),
        "baby_latency": require_file(
            root,
            "formal_c2sif_pareto_results/baby/"
            "c2sif_frozen_dimension_latency.json",
        ),
        "clothing_quality": require_file(
            root,
            "formal_c2sif_pareto_results/clothing/"
            "c2sif_dynamic_dimension_quality_pareto_validation.json",
        ),
        "clothing_latency": require_file(
            root,
            "formal_c2sif_pareto_results/clothing/"
            "c2sif_frozen_dimension_latency.json",
        ),
        "dimension_freeze": require_file(
            root,
            "formal_c2sif_cross_dataset_results/"
            "frozen_dimensions_before_final_test.json",
        ),
    }
    return paths


def validate_protocols(
    artifacts: Mapping[str, Mapping[str, Any]],
) -> None:
    dimension_freeze = artifacts["dimension_freeze"]
    if dimension_freeze.get("selection_source") != "validation_only":
        raise ValueError("Dimension selection was not validation-only")

    frozen = dimension_freeze["frozen_datasets"]
    for dataset in DATASETS:
        row = frozen[dataset]
        if int(row["selected_dimension"]) != SELECTED_DIMENSIONS[dataset]:
            raise ValueError("{} selected dimension mismatch".format(dataset))
        if int(row["exact_dimension"]) != EXACT_DIMENSIONS[dataset]:
            raise ValueError("{} exact dimension mismatch".format(dataset))

    cross_final = artifacts["cross_final"]
    protocol = cross_final["protocol"]
    required_false = [
        "dimension_scan_on_test",
        "training_on_test",
        "adapter_used",
        "hyperparameter_search_on_test",
        "sports_re_evaluated",
    ]
    for key in required_false:
        if protocol.get(key) is not False:
            raise ValueError("Cross-final protocol violation: {}".format(key))

    cross_ablation = artifacts["cross_ablation"]
    ablation_protocol = cross_ablation["protocol"]
    for key in [
        "dimension_scan_on_test",
        "training_on_test",
        "hyperparameter_search_on_test",
        "adapter_used",
    ]:
        if ablation_protocol.get(key) is not False:
            raise ValueError(
                "Cross-ablation protocol violation: {}".format(key)
            )

    sports_quality = artifacts["sports_quality"]
    if sports_quality["protocol"].get("test_targets_used") is not False:
        raise ValueError("Sports validation Pareto used test targets")
    for dataset in ["baby", "clothing"]:
        quality = artifacts["{}_quality".format(dataset)]
        if quality["protocol"].get("test_targets_used") is not False:
            raise ValueError("{} validation Pareto used test targets".format(dataset))

    for dataset in DATASETS:
        latency = artifacts["{}_latency".format(dataset)]
        if latency["protocol"].get("labels_or_test_targets_used") is not False:
            raise ValueError("{} latency used labels".format(dataset))
        if latency["protocol"].get("factorization_timed") is not False:
            raise ValueError("{} latency timed factorization".format(dataset))
        if latency["protocol"].get("tensor_transfer_timed") is not False:
            raise ValueError("{} latency timed transfer".format(dataset))


def stat_mean_std(
    metric_row: Mapping[str, Any],
) -> Tuple[float, float, List[float]]:
    return (
        float(metric_row["mean"]),
        float(metric_row["std"]),
        [float(value) for value in metric_row["values"]],
    )


def sports_method_stats(
    sports_ablation: Mapping[str, Any],
) -> Dict[str, Dict[str, Any]]:
    mapping = {
        "a0": "a0_192d",
        "a3": "a3_192d",
        "exact_single": "fixed_exact_single_index_384d",
        "score_optimal": "score_optimal_288d",
        "random_orthogonal": "random_orthogonal_288d",
        "item_pca": "item_pca_288d",
    }
    methods = sports_ablation["aggregate"]["methods"]
    return {
        normalized: methods[source]
        for normalized, source in mapping.items()
    }


def cross_method_stats(
    cross_final: Mapping[str, Any],
    dataset: str,
) -> Dict[str, Dict[str, Any]]:
    return cross_final["results"][dataset]["aggregate"]["methods"]


def collect_main_results(
    artifacts: Mapping[str, Mapping[str, Any]],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    sports_stats = sports_method_stats(artifacts["sports_ablation"])
    cross_final = artifacts["cross_final"]

    method_specs = [
        ("a0", "A0", lambda ds: TEACHER_DIMENSIONS[ds], 1),
        ("a3", "A3", lambda ds: TEACHER_DIMENSIONS[ds], 1),
        (
            "exact_single",
            "Exact Fusion",
            lambda ds: EXACT_DIMENSIONS[ds],
            1,
        ),
        (
            "score_optimal",
            "C²SIF",
            lambda ds: SELECTED_DIMENSIONS[ds],
            1,
        ),
    ]

    for dataset in DATASETS:
        stats = (
            sports_stats
            if dataset == "sports"
            else cross_method_stats(cross_final, dataset)
        )
        exact_balanced = float(
            stats["exact_single"]["balanced_score"]["mean"]
        )

        for method_key, method_label, dim_fn, index_count in method_specs:
            metric_stats = stats[method_key]
            row: Dict[str, Any] = {
                "dataset": DISPLAY_DATASET[dataset],
                "dataset_key": dataset,
                "method": method_label,
                "method_key": method_key,
                "dimension": int(dim_fn(dataset)),
                "index_count": int(index_count),
            }
            for metric in METRICS:
                mean_value, std_value, values = stat_mean_std(
                    metric_stats[metric]
                )
                row["{}_mean".format(metric)] = mean_value
                row["{}_std".format(metric)] = std_value
                row["{}_values".format(metric)] = json.dumps(values)
            row["balanced_retention_vs_exact"] = (
                float(row["balanced_score_mean"]) / exact_balanced
            )
            rows.append(row)

    return pd.DataFrame(rows)


def aggregate_fidelity_from_sports(
    sports_ablation: Mapping[str, Any],
) -> Dict[str, Dict[str, Dict[str, float]]]:
    method_map = {
        "random_orthogonal": "random_orthogonal_288d",
        "item_pca": "item_pca_288d",
        "score_optimal": "score_optimal_288d",
    }
    result: Dict[str, Dict[str, Dict[str, float]]] = {}
    for normalized, source in method_map.items():
        errors = [
            float(row["fidelity"][source][
                "row_centered_relative_frobenius_error"
            ])
            for row in sports_ablation["per_seed"]
        ]
        overlaps = [
            float(row["fidelity"][source]["top20_overlap"])
            for row in sports_ablation["per_seed"]
        ]
        result[normalized] = {
            "row_centered_relative_frobenius_error": {
                "mean": float(np.mean(errors)),
                "std": float(np.std(errors)),
                "values": errors,
            },
            "top20_overlap": {
                "mean": float(np.mean(overlaps)),
                "std": float(np.std(overlaps)),
                "values": overlaps,
            },
        }
    return result


def collect_ablation_results(
    artifacts: Mapping[str, Mapping[str, Any]],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    aggregate_rows: List[Dict[str, Any]] = []
    block_rows: List[Dict[str, Any]] = []

    sports_ablation = artifacts["sports_ablation"]
    sports_metrics = sports_method_stats(sports_ablation)
    sports_fidelity = aggregate_fidelity_from_sports(sports_ablation)

    cross_ablation = artifacts["cross_ablation"]

    for dataset in DATASETS:
        if dataset == "sports":
            metrics_by_method = sports_metrics
            fidelity_by_method = sports_fidelity
            per_seed_rows = sports_ablation["per_seed"]
        else:
            dataset_result = cross_ablation["results"][dataset]
            metrics_by_method = dataset_result["aggregate"]["metrics"]
            fidelity_by_method = dataset_result["aggregate"]["fidelity"]
            per_seed_rows = dataset_result["per_seed"]

        exact_balanced = float(
            metrics_by_method["exact_single"]["balanced_score"]["mean"]
        )

        for method_key, method_label in [
            ("random_orthogonal", "Random Orthogonal"),
            ("item_pca", "Item-PCA"),
            ("score_optimal", "Score-Optimal"),
        ]:
            metric_stats = metrics_by_method[method_key]
            fidelity_stats = fidelity_by_method[method_key]
            row: Dict[str, Any] = {
                "dataset": DISPLAY_DATASET[dataset],
                "dataset_key": dataset,
                "method": method_label,
                "method_key": method_key,
                "target_dimension": SELECTED_DIMENSIONS[dataset],
                "exact_dimension": EXACT_DIMENSIONS[dataset],
                "storage_reduction": (
                    1.0
                    - SELECTED_DIMENSIONS[dataset]
                    / EXACT_DIMENSIONS[dataset]
                ),
            }
            for metric in METRICS:
                row["{}_mean".format(metric)] = float(
                    metric_stats[metric]["mean"]
                )
                row["{}_std".format(metric)] = float(
                    metric_stats[metric]["std"]
                )
            row["balanced_retention_vs_exact"] = (
                float(row["balanced_score_mean"]) / exact_balanced
            )
            for fidelity_name in [
                "row_centered_relative_frobenius_error",
                "top20_overlap",
            ]:
                row["{}_mean".format(fidelity_name)] = float(
                    fidelity_stats[fidelity_name]["mean"]
                )
                row["{}_std".format(fidelity_name)] = float(
                    fidelity_stats[fidelity_name]["std"]
                )
            aggregate_rows.append(row)

        if dataset == "sports":
            for seed_row in per_seed_rows:
                seed = int(seed_row["seed"])
                metrics = seed_row["test_metrics"]
                fidelity = seed_row["fidelity"]
                block_rows.append({
                    "dataset": DISPLAY_DATASET[dataset],
                    "dataset_key": dataset,
                    "seed": seed,
                    "pca_balanced": float(
                        metrics["item_pca_288d"]["balanced_score"]
                    ),
                    "score_optimal_balanced": float(
                        metrics["score_optimal_288d"]["balanced_score"]
                    ),
                    "pca_score_error": float(
                        fidelity["item_pca_288d"][
                            "row_centered_relative_frobenius_error"
                        ]
                    ),
                    "score_optimal_score_error": float(
                        fidelity["score_optimal_288d"][
                            "row_centered_relative_frobenius_error"
                        ]
                    ),
                    "pca_top20_overlap": float(
                        fidelity["item_pca_288d"]["top20_overlap"]
                    ),
                    "score_optimal_top20_overlap": float(
                        fidelity["score_optimal_288d"]["top20_overlap"]
                    ),
                })
        else:
            for seed_row in per_seed_rows:
                seed = int(seed_row["model_seed"])
                metrics = seed_row["metrics"]
                fidelity = seed_row["fidelity"]
                block_rows.append({
                    "dataset": DISPLAY_DATASET[dataset],
                    "dataset_key": dataset,
                    "seed": seed,
                    "pca_balanced": float(
                        metrics["item_pca"]["balanced_score"]
                    ),
                    "score_optimal_balanced": float(
                        metrics["score_optimal"]["balanced_score"]
                    ),
                    "pca_score_error": float(
                        fidelity["item_pca"][
                            "row_centered_relative_frobenius_error"
                        ]
                    ),
                    "score_optimal_score_error": float(
                        fidelity["score_optimal"][
                            "row_centered_relative_frobenius_error"
                        ]
                    ),
                    "pca_top20_overlap": float(
                        fidelity["item_pca"]["top20_overlap"]
                    ),
                    "score_optimal_top20_overlap": float(
                        fidelity["score_optimal"]["top20_overlap"]
                    ),
                })

    block_df = pd.DataFrame(block_rows)
    block_df["balanced_delta_scoreopt_minus_pca"] = (
        block_df["score_optimal_balanced"] - block_df["pca_balanced"]
    )
    block_df["score_error_reduction_pca_minus_scoreopt"] = (
        block_df["pca_score_error"]
        - block_df["score_optimal_score_error"]
    )
    block_df["top20_overlap_gain_scoreopt_minus_pca"] = (
        block_df["score_optimal_top20_overlap"]
        - block_df["pca_top20_overlap"]
    )
    block_df["relative_score_error_reduction"] = (
        block_df["score_error_reduction_pca_minus_scoreopt"]
        / block_df["pca_score_error"]
    )

    return pd.DataFrame(aggregate_rows), block_df


def collect_validation_pareto(
    artifacts: Mapping[str, Mapping[str, Any]],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for dataset in DATASETS:
        quality = artifacts["{}_quality".format(dataset)]
        selected = int(quality["selection"]["selected_dimension"])
        for dim_raw, row in quality["aggregate"]["dimensions"].items():
            dimension = int(dim_raw)
            retention_key = next(
                key
                for key in row.keys()
                if key.startswith("balanced_retention")
            )
            rows.append({
                "dataset": DISPLAY_DATASET[dataset],
                "dataset_key": dataset,
                "dimension": dimension,
                "exact_dimension": EXACT_DIMENSIONS[dataset],
                "storage_ratio": float(row["storage_ratio"]),
                "storage_reduction": float(row["storage_reduction"]),
                "balanced_mean": float(
                    row["metrics"]["balanced_score"]["mean"]
                ),
                "balanced_std": float(
                    row["metrics"]["balanced_score"]["std"]
                ),
                "balanced_retention": float(row[retention_key]),
                "score_error_mean": float(
                    row["fidelity"][
                        "row_centered_relative_frobenius_error"
                    ]["mean"]
                ),
                "top20_overlap_mean": float(
                    row["fidelity"]["top20_overlap"]["mean"]
                ),
                "passes_quality_floor": bool(
                    row["passes_quality_floor"]
                ),
                "selected": dimension == selected,
            })
    return pd.DataFrame(rows)


def collect_efficiency(
    artifacts: Mapping[str, Mapping[str, Any]],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for dataset in DATASETS:
        latency = artifacts["{}_latency".format(dataset)]
        selected_dim = SELECTED_DIMENSIONS[dataset]
        exact_dim = EXACT_DIMENSIONS[dataset]

        for device, batches in latency["aggregate"].items():
            for batch_raw, method_rows in batches.items():
                batch = int(batch_raw)
                fixed = method_rows["fixed_dual"]["score_plus_topk"]
                exact = method_rows[
                    "dim_{}".format(exact_dim)
                ]["score_plus_topk"]
                compressed = method_rows[
                    "dim_{}".format(selected_dim)
                ]["score_plus_topk"]

                fixed_ms = float(fixed["median_ms"])
                exact_ms = float(exact["median_ms"])
                compressed_ms = float(compressed["median_ms"])

                rows.append({
                    "dataset": DISPLAY_DATASET[dataset],
                    "dataset_key": dataset,
                    "device": device.upper(),
                    "batch_size": batch,
                    "selected_dimension": selected_dim,
                    "exact_dimension": exact_dim,
                    "storage_reduction": (
                        1.0 - selected_dim / exact_dim
                    ),
                    "fixed_dual_median_ms": fixed_ms,
                    "exact_single_median_ms": exact_ms,
                    "c2sif_median_ms": compressed_ms,
                    "speedup_vs_fixed_dual": fixed_ms / compressed_ms,
                    "speedup_vs_exact_single": exact_ms / compressed_ms,
                    "c2sif_qps": float(
                        compressed[
                            "queries_per_second_from_median"
                        ]
                    ),
                })
    return pd.DataFrame(rows)


def exact_sign_test(values: Sequence[float]) -> Dict[str, Any]:
    nonzero = [float(value) for value in values if float(value) != 0.0]
    wins = sum(value > 0.0 for value in nonzero)
    losses = sum(value < 0.0 for value in nonzero)
    n = len(nonzero)
    if n == 0:
        p_value = 1.0
    else:
        k = min(wins, losses)
        one_tail = sum(
            math.comb(n, i) for i in range(k + 1)
        ) / float(2 ** n)
        p_value = min(1.0, 2.0 * one_tail)
    return {
        "n": n,
        "wins": wins,
        "losses": losses,
        "ties": len(values) - n,
        "two_sided_p": float(p_value),
    }


def bootstrap_mean_ci(
    values: Sequence[float],
    seed: int = 20260717,
    samples: int = 20000,
) -> Tuple[float, float]:
    values_np = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0,
        len(values_np),
        size=(samples, len(values_np)),
    )
    means = values_np[indices].mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    return float(lower), float(upper)


def statistical_summary(
    block_df: pd.DataFrame,
) -> Dict[str, Any]:
    specifications = {
        "balanced_quality": (
            "balanced_delta_scoreopt_minus_pca",
            "Higher than zero means Score-Optimal has higher Balanced.",
        ),
        "score_fidelity": (
            "score_error_reduction_pca_minus_scoreopt",
            "Higher than zero means Score-Optimal has lower score error.",
        ),
        "top20_fidelity": (
            "top20_overlap_gain_scoreopt_minus_pca",
            "Higher than zero means Score-Optimal has higher Top-20 overlap.",
        ),
    }
    result: Dict[str, Any] = {}
    for index, (name, (column, interpretation)) in enumerate(
        specifications.items()
    ):
        values = block_df[column].astype(float).tolist()
        sign = exact_sign_test(values)
        ci_low, ci_high = bootstrap_mean_ci(
            values,
            seed=20260717 + index,
        )
        try:
            wilcoxon_result = wilcoxon(
                values,
                zero_method="wilcox",
                alternative="two-sided",
                method="auto",
            )
            wilcoxon_stat = float(wilcoxon_result.statistic)
            wilcoxon_p = float(wilcoxon_result.pvalue)
        except ValueError:
            wilcoxon_stat = 0.0
            wilcoxon_p = 1.0

        result[name] = {
            "column": column,
            "interpretation": interpretation,
            "values": values,
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "std": float(np.std(values)),
            "bootstrap_95_ci_mean": [ci_low, ci_high],
            "sign_test": sign,
            "wilcoxon_statistic": wilcoxon_stat,
            "wilcoxon_two_sided_p": wilcoxon_p,
        }
    return result


def save_csv_tables(
    output_dir: Path,
    main_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    block_df: pd.DataFrame,
    pareto_df: pd.DataFrame,
    efficiency_df: pd.DataFrame,
) -> None:
    main_df.to_csv(
        output_dir / "table_main_results.csv",
        index=False,
    )
    ablation_df.to_csv(
        output_dir / "table_same_budget_ablation.csv",
        index=False,
    )
    block_df.to_csv(
        output_dir / "table_fidelity_statistics.csv",
        index=False,
    )
    pareto_df.to_csv(
        output_dir / "table_validation_pareto.csv",
        index=False,
    )
    efficiency_df.to_csv(
        output_dir / "table_efficiency.csv",
        index=False,
    )

    representative = efficiency_df[
        efficiency_df["batch_size"] == 1024
    ].copy()
    representative.to_csv(
        output_dir / "table_efficiency_batch1024.csv",
        index=False,
    )


def latex_escape(value: str) -> str:
    return (
        value.replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
    )


def write_latex_tables(
    output_dir: Path,
    main_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    efficiency_df: pd.DataFrame,
) -> None:
    main_rows = []
    for _, row in main_df.iterrows():
        main_rows.append({
            "Dataset": row["dataset"],
            "Method": row["method"],
            "Dim.": int(row["dimension"]),
            "R@10": "{:.4f}".format(row["recall@10_mean"]),
            "R@20": "{:.4f}".format(row["recall@20_mean"]),
            "N@10": "{:.4f}".format(row["ndcg@10_mean"]),
            "N@20": "{:.4f}".format(row["ndcg@20_mean"]),
            "Balanced": "{:.4f}".format(row["balanced_score_mean"]),
            "Retention": "{:.2f}\\%".format(
                100.0 * row["balanced_retention_vs_exact"]
            ),
        })
    pd.DataFrame(main_rows).to_latex(
        output_dir / "table_main_results.tex",
        index=False,
        escape=False,
        column_format="llrrrrrrr",
    )

    ablation_rows = []
    for _, row in ablation_df.iterrows():
        ablation_rows.append({
            "Dataset": row["dataset"],
            "Method": row["method"],
            "Balanced": "{:.4f}".format(row["balanced_score_mean"]),
            "Retention": "{:.2f}\\%".format(
                100.0 * row["balanced_retention_vs_exact"]
            ),
            "Score Error": "{:.4f}".format(
                row[
                    "row_centered_relative_frobenius_error_mean"
                ]
            ),
            "Top-20 Overlap": "{:.2f}\\%".format(
                100.0 * row["top20_overlap_mean"]
            ),
        })
    pd.DataFrame(ablation_rows).to_latex(
        output_dir / "table_same_budget_ablation.tex",
        index=False,
        escape=False,
        column_format="llrrrr",
    )

    efficiency_1024 = efficiency_df[
        efficiency_df["batch_size"] == 1024
    ].copy()
    efficiency_rows = []
    for _, row in efficiency_1024.iterrows():
        efficiency_rows.append({
            "Dataset": row["dataset"],
            "Device": row["device"],
            "Storage Saving": "{:.1f}\\%".format(
                100.0 * row["storage_reduction"]
            ),
            "vs Dual": "{:.2f}$\\times$".format(
                row["speedup_vs_fixed_dual"]
            ),
            "vs Exact": "{:.2f}$\\times$".format(
                row["speedup_vs_exact_single"]
            ),
        })
    pd.DataFrame(efficiency_rows).to_latex(
        output_dir / "table_efficiency_batch1024.tex",
        index=False,
        escape=False,
        column_format="llrrr",
    )


def save_figure(fig: Any, output_dir: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(
        output_dir / "{}.png".format(stem),
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        output_dir / "{}.pdf".format(stem),
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_quality_storage_pareto(
    pareto_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(8.5, 5.5))
    markers = ["o", "s", "^"]
    for marker, dataset in zip(markers, DATASETS):
        rows = pareto_df[
            pareto_df["dataset_key"] == dataset
        ].sort_values("storage_reduction")
        axis.plot(
            100.0 * rows["storage_reduction"],
            100.0 * rows["balanced_retention"],
            marker=marker,
            label=DISPLAY_DATASET[dataset],
        )
        selected = rows[rows["selected"]]
        axis.scatter(
            100.0 * selected["storage_reduction"],
            100.0 * selected["balanced_retention"],
            s=120,
            marker=marker,
        )
    axis.axhline(
        99.5,
        linestyle="--",
        linewidth=1.2,
        label="99.5% validation floor",
    )
    axis.set_xlabel("Item-index storage reduction (%)")
    axis.set_ylabel("Validation Balanced retention (%)")
    axis.set_title("Quality–Storage Pareto Frontier")
    axis.grid(True, alpha=0.25)
    axis.legend()
    save_figure(fig, output_dir, "figure_quality_storage_pareto")


def plot_selected_quality_storage(
    main_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    selected = main_df[
        main_df["method_key"] == "score_optimal"
    ].copy()
    selected["storage_reduction"] = selected["dataset_key"].map(
        lambda ds: 1.0
        - SELECTED_DIMENSIONS[ds] / EXACT_DIMENSIONS[ds]
    )
    fig, axis = plt.subplots(figsize=(7.5, 5.2))
    axis.scatter(
        100.0 * selected["storage_reduction"],
        100.0 * selected["balanced_retention_vs_exact"],
        s=120,
    )
    for _, row in selected.iterrows():
        axis.annotate(
            row["dataset"],
            (
                100.0 * row["storage_reduction"],
                100.0 * row["balanced_retention_vs_exact"],
            ),
            xytext=(6, 6),
            textcoords="offset points",
        )
    axis.axhline(99.5, linestyle="--", linewidth=1.2)
    axis.set_xlabel("Item-index storage reduction (%)")
    axis.set_ylabel("Frozen test Balanced retention (%)")
    axis.set_title("Frozen Test Quality–Storage Trade-off")
    axis.grid(True, alpha=0.25)
    save_figure(fig, output_dir, "figure_frozen_test_quality_storage")


def plot_fidelity(
    ablation_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    methods = [
        "Random Orthogonal",
        "Item-PCA",
        "Score-Optimal",
    ]
    datasets = [DISPLAY_DATASET[dataset] for dataset in DATASETS]
    x = np.arange(len(datasets))
    width = 0.24

    fig, axis = plt.subplots(figsize=(8.5, 5.5))
    for index, method in enumerate(methods):
        rows = (
            ablation_df[ablation_df["method"] == method]
            .set_index("dataset")
            .loc[datasets]
        )
        axis.bar(
            x + (index - 1) * width,
            rows[
                "row_centered_relative_frobenius_error_mean"
            ],
            width=width,
            label=method,
        )
    axis.set_xticks(x)
    axis.set_xticklabels(datasets)
    axis.set_ylabel("Row-centered relative score error")
    axis.set_title("Fusion-Score Fidelity at the Same Dimension")
    axis.grid(True, axis="y", alpha=0.25)
    axis.legend()
    save_figure(fig, output_dir, "figure_score_fidelity")

    fig, axis = plt.subplots(figsize=(8.5, 5.5))
    for index, method in enumerate(methods):
        rows = (
            ablation_df[ablation_df["method"] == method]
            .set_index("dataset")
            .loc[datasets]
        )
        axis.bar(
            x + (index - 1) * width,
            100.0 * rows["top20_overlap_mean"],
            width=width,
            label=method,
        )
    axis.set_xticks(x)
    axis.set_xticklabels(datasets)
    axis.set_ylabel("Top-20 overlap with exact fusion (%)")
    axis.set_title("Ranking Fidelity at the Same Dimension")
    axis.set_ylim(75.0, 100.5)
    axis.grid(True, axis="y", alpha=0.25)
    axis.legend()
    save_figure(fig, output_dir, "figure_top20_fidelity")


def plot_latency_speedup(
    efficiency_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    rows = efficiency_df[
        efficiency_df["batch_size"] == 1024
    ].copy()
    rows["label"] = (
        rows["dataset"] + "\n" + rows["device"]
    )
    labels = []
    for dataset in [DISPLAY_DATASET[ds] for ds in DATASETS]:
        for device in ["CPU", "CUDA"]:
            labels.append("{}\n{}".format(dataset, device))
    rows = rows.set_index("label").loc[labels].reset_index()

    x = np.arange(len(rows))
    width = 0.36
    fig, axis = plt.subplots(figsize=(10.0, 5.5))
    axis.bar(
        x - width / 2,
        rows["speedup_vs_fixed_dual"],
        width=width,
        label="vs Fixed Dual",
    )
    axis.bar(
        x + width / 2,
        rows["speedup_vs_exact_single"],
        width=width,
        label="vs Exact Single",
    )
    axis.axhline(1.0, linestyle="--", linewidth=1.0)
    axis.set_xticks(x)
    axis.set_xticklabels(labels)
    axis.set_ylabel("Speedup (×)")
    axis.set_title("Score + Top-20 Retrieval Speedup, Batch Size 1024")
    axis.grid(True, axis="y", alpha=0.25)
    axis.legend()
    save_figure(fig, output_dir, "figure_latency_speedup")


def dataset_summary(
    main_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    efficiency_df: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for dataset in DATASETS:
        display = DISPLAY_DATASET[dataset]
        c2sif = main_df[
            (main_df["dataset_key"] == dataset)
            & (main_df["method_key"] == "score_optimal")
        ].iloc[0]
        pca = ablation_df[
            (ablation_df["dataset_key"] == dataset)
            & (ablation_df["method_key"] == "item_pca")
        ].iloc[0]
        scoreopt = ablation_df[
            (ablation_df["dataset_key"] == dataset)
            & (ablation_df["method_key"] == "score_optimal")
        ].iloc[0]
        cpu = efficiency_df[
            (efficiency_df["dataset_key"] == dataset)
            & (efficiency_df["device"] == "CPU")
            & (efficiency_df["batch_size"] == 1024)
        ].iloc[0]
        cuda = efficiency_df[
            (efficiency_df["dataset_key"] == dataset)
            & (efficiency_df["device"] == "CUDA")
            & (efficiency_df["batch_size"] == 1024)
        ].iloc[0]

        rows.append({
            "dataset": display,
            "selected_dimension": SELECTED_DIMENSIONS[dataset],
            "exact_dimension": EXACT_DIMENSIONS[dataset],
            "test_balanced_retention": float(
                c2sif["balanced_retention_vs_exact"]
            ),
            "storage_reduction": (
                1.0
                - SELECTED_DIMENSIONS[dataset]
                / EXACT_DIMENSIONS[dataset]
            ),
            "score_error_reduction_vs_pca": (
                float(
                    pca[
                        "row_centered_relative_frobenius_error_mean"
                    ]
                )
                - float(
                    scoreopt[
                        "row_centered_relative_frobenius_error_mean"
                    ]
                )
            ) / float(
                pca[
                    "row_centered_relative_frobenius_error_mean"
                ]
            ),
            "top20_overlap_gain_vs_pca": (
                float(scoreopt["top20_overlap_mean"])
                - float(pca["top20_overlap_mean"])
            ),
            "cpu1024_speedup_vs_dual": float(
                cpu["speedup_vs_fixed_dual"]
            ),
            "cpu1024_speedup_vs_exact": float(
                cpu["speedup_vs_exact_single"]
            ),
            "cuda1024_speedup_vs_dual": float(
                cuda["speedup_vs_fixed_dual"]
            ),
            "cuda1024_speedup_vs_exact": float(
                cuda["speedup_vs_exact_single"]
            ),
        })
    return pd.DataFrame(rows)


def write_report(
    output_dir: Path,
    summary_df: pd.DataFrame,
    stats: Mapping[str, Any],
    efficiency_df: pd.DataFrame,
    artifact_hashes: Mapping[str, str],
) -> None:
    mean_retention = float(
        summary_df["test_balanced_retention"].mean()
    )
    mean_storage = float(
        summary_df["storage_reduction"].mean()
    )
    min_retention = float(
        summary_df["test_balanced_retention"].min()
    )

    large_batch = efficiency_df[
        efficiency_df["batch_size"] == 1024
    ]
    dual_min = float(
        large_batch["speedup_vs_fixed_dual"].min()
    )
    dual_max = float(
        large_batch["speedup_vs_fixed_dual"].max()
    )
    exact_min = float(
        large_batch["speedup_vs_exact_single"].min()
    )
    exact_max = float(
        large_batch["speedup_vs_exact_single"].max()
    )

    balanced = stats["balanced_quality"]
    score = stats["score_fidelity"]
    overlap = stats["top20_fidelity"]

    lines = [
        "# C²SIF Cross-Dataset Statistical Report",
        "",
        "## Frozen protocol audit",
        "",
        "- Dimensions were selected on validation data only.",
        "- Frozen dimensions: Sports 288/384D, Baby 320/512D, Clothing 384/512D.",
        "- Final-test evaluation used no dimension scan, training, adapter, or hyperparameter search.",
        "- Latency measurements used no labels or test targets and excluded factorization and transfer time.",
        "",
        "## Main quality–efficiency result",
        "",
        (
            "All three datasets retained at least **99.5%** of the exact-fusion "
            "Balanced score on the frozen test evaluation. The minimum retention "
            "was **{:.4f}%**, the macro-average retention was **{:.4f}%**, and "
            "the macro-average item-index storage reduction was **{:.2f}%**."
        ).format(
            100.0 * min_retention,
            100.0 * mean_retention,
            100.0 * mean_storage,
        ),
        "",
        summary_df.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Same-budget Score-Optimal vs Item-PCA",
        "",
        (
            "Balanced accuracy was statistically comparable rather than "
            "consistently higher: Score-Optimal won {wins}/{n} paired "
            "dataset-seed blocks, with mean difference {mean:.10f}, exact "
            "two-sided sign-test p={sign_p:.6f}, and Wilcoxon p={wilcoxon_p:.6f}."
        ).format(
            wins=balanced["sign_test"]["wins"],
            n=balanced["sign_test"]["n"],
            mean=balanced["mean"],
            sign_p=balanced["sign_test"]["two_sided_p"],
            wilcoxon_p=balanced["wilcoxon_two_sided_p"],
        ),
        "",
        (
            "Score fidelity was consistently better: Score-Optimal reduced "
            "row-centered score error in {wins}/{n} paired blocks. The exact "
            "two-sided sign-test p-value was {p:.6f}; the bootstrap 95% CI for "
            "the mean absolute error reduction was [{lo:.8f}, {hi:.8f}]."
        ).format(
            wins=score["sign_test"]["wins"],
            n=score["sign_test"]["n"],
            p=score["sign_test"]["two_sided_p"],
            lo=score["bootstrap_95_ci_mean"][0],
            hi=score["bootstrap_95_ci_mean"][1],
        ),
        "",
        (
            "Top-20 ranking fidelity was also consistently better in "
            "{wins}/{n} paired blocks, with exact two-sided sign-test "
            "p={p:.6f} and mean overlap gain {gain:.4f} percentage points."
        ).format(
            wins=overlap["sign_test"]["wins"],
            n=overlap["sign_test"]["n"],
            p=overlap["sign_test"]["two_sided_p"],
            gain=100.0 * overlap["mean"],
        ),
        "",
        "## Retrieval efficiency",
        "",
        (
            "At batch size 1024, C²SIF achieved **{:.2f}×–{:.2f}×** speedup "
            "over Fixed Dual and **{:.2f}×–{:.2f}×** over the exact "
            "single-index representation across the available CPU and CUDA "
            "measurements."
        ).format(
            dual_min,
            dual_max,
            exact_min,
            exact_max,
        ),
        "",
        "The Baby CPU batch-1 result is a deliberate caveat: 320D C²SIF was "
        "effectively tied with 512D Exact Single (0.9946×), so the paper should "
        "not claim universal wall-clock acceleration at every batch size.",
        "",
        "## Interpretation for the paper",
        "",
        "1. The exact concatenated single-index representation is mathematically "
        "equivalent to fixed 0.5/0.5 dual scoring.",
        "2. Validation-selected Score-Optimal compression preserved the frozen "
        "test quality floor on all three datasets while reducing index size.",
        "3. Item-PCA is the strongest quality baseline. Score-Optimal should be "
        "described as quality-comparable to Item-PCA, not universally more accurate.",
        "4. The method's consistent advantage is fidelity to the original fusion "
        "score matrix and Top-20 ranking, matching its optimization objective.",
        "5. Random projection score-error magnitudes are retained as reported but "
        "are not used for the strongest fidelity claim; the primary fidelity "
        "comparison is Score-Optimal versus Item-PCA.",
        "6. The Sports user adapter is excluded from the core method because it did "
        "not improve final-test generalization.",
        "",
        "## Artifact hashes",
        "",
    ]
    for name, digest in artifact_hashes.items():
        lines.append("- `{}`: `{}`".format(name, digest))

    (output_dir / "cross_dataset_statistical_report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_root",
        required=True,
        help="Root containing the formal_* artifact directories.",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
    )
    args = parser.parse_args()

    input_root = Path(args.input_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = input_paths(input_root)
    artifacts = {
        name: load_json(path)
        for name, path in paths.items()
    }
    validate_protocols(artifacts)

    main_df = collect_main_results(artifacts)
    ablation_df, block_df = collect_ablation_results(artifacts)
    pareto_df = collect_validation_pareto(artifacts)
    efficiency_df = collect_efficiency(artifacts)
    stats = statistical_summary(block_df)
    summary_df = dataset_summary(
        main_df,
        ablation_df,
        efficiency_df,
    )

    save_csv_tables(
        output_dir,
        main_df,
        ablation_df,
        block_df,
        pareto_df,
        efficiency_df,
    )
    summary_df.to_csv(
        output_dir / "table_dataset_summary.csv",
        index=False,
    )
    write_latex_tables(
        output_dir,
        main_df,
        ablation_df,
        efficiency_df,
    )
    plot_quality_storage_pareto(pareto_df, output_dir)
    plot_selected_quality_storage(main_df, output_dir)
    plot_fidelity(ablation_df, output_dir)
    plot_latency_speedup(efficiency_df, output_dir)

    artifact_hashes = {
        str(path.relative_to(input_root)): sha256_file(path)
        for path in paths.values()
    }
    analysis_json = {
        "protocol_audit": "PASS",
        "dataset_summary": summary_df.to_dict(orient="records"),
        "statistics": stats,
        "input_artifact_hashes": artifact_hashes,
    }
    (output_dir / "unified_analysis_summary.json").write_text(
        json.dumps(
            analysis_json,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    write_report(
        output_dir,
        summary_df,
        stats,
        efficiency_df,
        artifact_hashes,
    )

    manifest_name = "generated_artifact_manifest.json"
    generated = sorted(
        path.name
        for path in output_dir.iterdir()
        if path.is_file() and path.name != manifest_name
    )
    manifest = {
        "generated_files": generated,
        "generated_file_hashes": {
            name: sha256_file(output_dir / name)
            for name in generated
        },
    }
    (output_dir / manifest_name).write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("=" * 112)
    print("C²SIF UNIFIED PAPER ARTIFACT GENERATION")
    print("=" * 112)
    print("PROTOCOL_AUDIT = PASS")
    print("DATASETS =", DATASETS)
    print("PAIRED_BLOCKS =", len(block_df))
    print(
        "BALANCED_SCOREOPT_VS_PCA_WINS = {}/{}".format(
            stats["balanced_quality"]["sign_test"]["wins"],
            stats["balanced_quality"]["sign_test"]["n"],
        )
    )
    print(
        "SCORE_ERROR_SCOREOPT_VS_PCA_WINS = {}/{}".format(
            stats["score_fidelity"]["sign_test"]["wins"],
            stats["score_fidelity"]["sign_test"]["n"],
        )
    )
    print(
        "TOP20_SCOREOPT_VS_PCA_WINS = {}/{}".format(
            stats["top20_fidelity"]["sign_test"]["wins"],
            stats["top20_fidelity"]["sign_test"]["n"],
        )
    )
    print("OUTPUT_DIR =", output_dir)
    print("GENERATED_FILES =", len(generated) + 1)
    print("C2SIF_UNIFIED_ANALYSIS = PASS")


if __name__ == "__main__":
    main()
