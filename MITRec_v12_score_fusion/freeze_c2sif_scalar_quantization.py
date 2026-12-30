#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Freeze scalar-quantization configurations before the final test.

This script reads validation-only selection artifacts, validates that:
- only the validation split was used;
- no test targets were used;
- no labels were used for quantizer training;
- all frozen choices are SQ8;
- both parent and Exact-Fusion retention floors are met.

It then writes a deterministic manifest that records the frozen choices and
source SHA256 hashes. No test data are loaded.

Python 3.8 compatible.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence


EXPECTED_SEEDS = [42, 999, 2024]
EXPECTED_DATASETS = {
    "sports": {
        "teacher_dim": 192,
        "exact_dim": 384,
        "c2sif_dim": 288,
        "exact_code_bytes": 384,
        "c2sif_code_bytes": 288,
    },
    "baby": {
        "teacher_dim": 256,
        "exact_dim": 512,
        "c2sif_dim": 320,
        "exact_code_bytes": 512,
        "c2sif_code_bytes": 320,
    },
    "clothing": {
        "teacher_dim": 256,
        "exact_dim": 512,
        "c2sif_dim": 384,
        "exact_code_bytes": 512,
        "c2sif_code_bytes": 384,
    },
}
PARENT_FLOOR = 0.995
EXACT_FLOOR = 0.995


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
    raw_path: str,
    project_root: Path,
    must_exist: bool = True,
) -> Path:
    path = Path(raw_path)
    if not path.is_absolute():
        path = project_root / path
    path = path.resolve()
    if must_exist and not path.exists():
        raise FileNotFoundError(path)
    return path


def validate_validation_artifact(
    artifact: Mapping[str, Any],
    expected_datasets: Sequence[str],
) -> None:
    if artifact.get("artifact_type") != (
        "c2sif_scalar_quantization_validation"
    ):
        raise ValueError("Unexpected artifact type")

    if list(artifact.get("datasets", [])) != list(
        expected_datasets
    ):
        raise ValueError(
            "Dataset order mismatch: expected {}, got {}".format(
                list(expected_datasets),
                artifact.get("datasets"),
            )
        )

    if list(artifact.get("seeds", [])) != EXPECTED_SEEDS:
        raise ValueError("Seed list mismatch")

    protocol = artifact.get("protocol", {})
    if protocol.get("split") != "validation":
        raise ValueError("Artifact is not validation-only")
    if protocol.get("test_targets_used") is not False:
        raise ValueError("Test targets were used")
    if (
        protocol.get(
            "labels_used_for_quantizer_training"
        )
        is not False
    ):
        raise ValueError(
            "Labels were used for quantizer training"
        )
    if (
        protocol.get("post_validation_test_run", False)
        is not False
    ):
        raise ValueError(
            "A post-validation test run is already recorded"
        )
    if list(protocol.get("quantizers", [])) != [
        "8bit",
        "fp16",
    ]:
        raise ValueError("Unexpected quantizer grid")
    if abs(
        float(protocol.get("parent_quality_floor"))
        - PARENT_FLOOR
    ) > 1e-12:
        raise ValueError("Parent quality floor mismatch")
    if abs(
        float(protocol.get("exact_quality_floor"))
        - EXACT_FLOOR
    ) > 1e-12:
        raise ValueError("Exact quality floor mismatch")

    for dataset in expected_datasets:
        result = artifact["results"][dataset]
        if (
            result["data_audit"]["test_targets_used"]
            is not False
        ):
            raise ValueError(
                "{} data audit used test targets".format(
                    dataset
                )
            )


def _extract_choice(
    artifact: Mapping[str, Any],
    dataset: str,
    representation: str,
) -> Dict[str, Any]:
    expected = EXPECTED_DATASETS[dataset]
    result = artifact["results"][dataset]
    dimensions = result["frozen_dimensions"]

    if int(dimensions["teacher_dim"]) != int(
        expected["teacher_dim"]
    ):
        raise ValueError(
            "{} teacher dimension mismatch".format(
                dataset
            )
        )
    if int(dimensions["exact_dim"]) != int(
        expected["exact_dim"]
    ):
        raise ValueError(
            "{} exact dimension mismatch".format(
                dataset
            )
        )
    if int(dimensions["c2sif_dim"]) != int(
        expected["c2sif_dim"]
    ):
        raise ValueError(
            "{} C²SIF dimension mismatch".format(
                dataset
            )
        )

    recommendation = result["recommendation"][
        representation
    ]
    if recommendation["quantizer"] != "8bit":
        raise ValueError(
            "{} {} did not select SQ8".format(
                dataset,
                representation,
            )
        )
    if recommendation["both_floors_met"] is not True:
        raise ValueError(
            "{} {} did not meet both floors".format(
                dataset,
                representation,
            )
        )

    candidate = result["aggregate"][
        representation
    ]["candidates"]["8bit"]

    if candidate["both_floors_pass"] is not True:
        raise ValueError(
            "{} {} SQ8 candidate failed floors".format(
                dataset,
                representation,
            )
        )
    if candidate["parent_floor_pass"] is not True:
        raise ValueError(
            "{} {} parent floor failed".format(
                dataset,
                representation,
            )
        )
    if candidate["exact_floor_pass"] is not True:
        raise ValueError(
            "{} {} exact floor failed".format(
                dataset,
                representation,
            )
        )

    parent_retention = float(
        candidate["parent_balanced_retention"]["mean"]
    )
    exact_retention = float(
        candidate[
            "exact_fusion_balanced_retention"
        ]["mean"]
    )
    if parent_retention < PARENT_FLOOR:
        raise ValueError(
            "{} {} parent retention below floor".format(
                dataset,
                representation,
            )
        )
    if exact_retention < EXACT_FLOOR:
        raise ValueError(
            "{} {} exact retention below floor".format(
                dataset,
                representation,
            )
        )

    expected_code_key = (
        "exact_code_bytes"
        if representation == "exact"
        else "c2sif_code_bytes"
    )
    code_bytes = int(candidate["code_bytes"])
    if code_bytes != int(expected[expected_code_key]):
        raise ValueError(
            "{} {} code size mismatch".format(
                dataset,
                representation,
            )
        )

    if representation == "exact":
        target_dimension = int(
            expected["exact_dim"]
        )
    else:
        target_dimension = int(
            expected["c2sif_dim"]
        )

    exact_fp32_bytes_per_item = int(
        expected["exact_dim"] * 4
    )
    raw_code_reduction = float(
        1.0
        - code_bytes / exact_fp32_bytes_per_item
    )

    return {
        "representation": representation,
        "quantizer": "8bit",
        "faiss_quantizer_type": "QT_8bit",
        "metric": "inner_product",
        "target_dimension": target_dimension,
        "code_bytes_per_item": code_bytes,
        "validation_parent_balanced_retention":
            parent_retention,
        "validation_exact_fusion_balanced_retention":
            exact_retention,
        "parent_quality_floor": PARENT_FLOOR,
        "exact_quality_floor": EXACT_FLOOR,
        "both_floors_met": True,
        "raw_code_reduction_vs_exact_fp32":
            raw_code_reduction,
    }


def build_frozen_manifest(
    validation_sources: Mapping[str, Mapping[str, Any]],
    script_sha256: str,
) -> Dict[str, Any]:
    sports_source = validation_sources["sports"]
    cross_source = validation_sources[
        "baby_clothing"
    ]

    validate_validation_artifact(
        sports_source["data"],
        expected_datasets=["sports"],
    )
    validate_validation_artifact(
        cross_source["data"],
        expected_datasets=["baby", "clothing"],
    )

    source_for_dataset = {
        "sports": sports_source["data"],
        "baby": cross_source["data"],
        "clothing": cross_source["data"],
    }

    frozen_datasets: Dict[str, Any] = {}
    for dataset in (
        "sports",
        "baby",
        "clothing",
    ):
        artifact = source_for_dataset[dataset]
        result = artifact["results"][dataset]
        frozen_datasets[dataset] = {
            "teacher_dimension": int(
                result["frozen_dimensions"][
                    "teacher_dim"
                ]
            ),
            "exact_dimension": int(
                result["frozen_dimensions"][
                    "exact_dim"
                ]
            ),
            "c2sif_dimension": int(
                result["frozen_dimensions"][
                    "c2sif_dim"
                ]
            ),
            "exact": _extract_choice(
                artifact,
                dataset,
                "exact",
            ),
            "c2sif": _extract_choice(
                artifact,
                dataset,
                "c2sif",
            ),
            "upstream_embedding_manifest": dict(
                result["source_manifest"]
            ),
        }

    return {
        "artifact_type":
            "c2sif_scalar_quantization_frozen_manifest",
        "status": "FROZEN_BEFORE_FINAL_TEST",
        "protocol_version":
            "c2sif-sq8-final-test-v1",
        "seeds": list(EXPECTED_SEEDS),
        "selection_split": "validation",
        "test_targets_used_for_selection": False,
        "quality_constraints": {
            "parent_balanced_retention_floor":
                PARENT_FLOOR,
            "exact_fusion_balanced_retention_floor":
                EXACT_FLOOR,
            "selection_rule":
                "For each dataset and parent representation, "
                "select the minimum-code scalar quantizer that "
                "meets both three-seed mean validation Balanced "
                "retention floors. All datasets selected SQ8.",
        },
        "datasets": frozen_datasets,
        "validation_sources": {
            "sports": {
                "path": str(sports_source["path"]),
                "sha256": str(
                    sports_source["sha256"]
                ),
            },
            "baby_clothing": {
                "path": str(cross_source["path"]),
                "sha256": str(
                    cross_source["sha256"]
                ),
            },
        },
        "freeze_script_sha256": str(
            script_sha256
        ),
        "test_execution": {
            "executed": False,
            "test_metrics_present": False,
            "post_test_tuning_allowed": False,
        },
    }


def run_freeze(args: argparse.Namespace) -> None:
    project_root = Path(args.project_root).resolve()
    sports_path = resolve_path(
        args.sports_validation,
        project_root,
        must_exist=True,
    )
    cross_path = resolve_path(
        args.baby_clothing_validation,
        project_root,
        must_exist=True,
    )
    output_path = resolve_path(
        args.output,
        project_root,
        must_exist=False,
    )
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            "{} already exists; frozen manifests must not "
            "be silently overwritten".format(output_path)
        )

    with sports_path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        sports_data = json.load(handle)
    with cross_path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        cross_data = json.load(handle)

    script_path = Path(__file__).resolve()
    manifest = build_frozen_manifest(
        validation_sources={
            "sports": {
                "path": str(sports_path),
                "sha256": sha256_file(sports_path),
                "data": sports_data,
            },
            "baby_clothing": {
                "path": str(cross_path),
                "sha256": sha256_file(cross_path),
                "data": cross_data,
            },
        },
        script_sha256=sha256_file(script_path),
    )

    output_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    manifest_sha256 = sha256_file(output_path)

    print("=" * 124)
    print(
        "C²SIF SCALAR QUANTIZATION PRE-TEST FREEZE"
    )
    print("=" * 124)
    print("status =", manifest["status"])
    print("seeds =", manifest["seeds"])
    print(
        "test_targets_used_for_selection =",
        manifest[
            "test_targets_used_for_selection"
        ],
    )
    print(
        "post_test_tuning_allowed =",
        manifest["test_execution"][
            "post_test_tuning_allowed"
        ],
    )

    for dataset in (
        "sports",
        "baby",
        "clothing",
    ):
        row = manifest["datasets"][dataset]
        exact = row["exact"]
        c2sif = row["c2sif"]
        print()
        print(
            "{} exact={} {}B exact_ret={:.4f}%".format(
                dataset,
                exact["quantizer"],
                exact["code_bytes_per_item"],
                100.0
                * exact[
                    "validation_exact_fusion_balanced_retention"
                ],
            )
        )
        print(
            "{} c2sif={} {}B parent_ret={:.4f}% "
            "exact_ret={:.4f}% raw_reduction={:.4f}%".format(
                dataset,
                c2sif["quantizer"],
                c2sif["code_bytes_per_item"],
                100.0
                * c2sif[
                    "validation_parent_balanced_retention"
                ],
                100.0
                * c2sif[
                    "validation_exact_fusion_balanced_retention"
                ],
                100.0
                * c2sif[
                    "raw_code_reduction_vs_exact_fp32"
                ],
            )
        )

    print()
    print("FROZEN_MANIFEST =", output_path)
    print(
        "FROZEN_MANIFEST_SHA256 =",
        manifest_sha256,
    )
    print(
        "C2SIF_SCALAR_PRETEST_FREEZE = PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project_root",
        default=".",
    )
    parser.add_argument(
        "--sports_validation",
        default=(
            "formal_c2sif_pq_results/"
            "sports_scalar_quantization_validation.json"
        ),
    )
    parser.add_argument(
        "--baby_clothing_validation",
        default=(
            "formal_c2sif_pq_results/"
            "baby_clothing_scalar_quantization_validation.json"
        ),
    )
    parser.add_argument(
        "--output",
        default=(
            "formal_c2sif_pq_results/"
            "frozen_scalar_quantization_before_final_test.json"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )
    args = parser.parse_args()
    run_freeze(args)


if __name__ == "__main__":
    main()
