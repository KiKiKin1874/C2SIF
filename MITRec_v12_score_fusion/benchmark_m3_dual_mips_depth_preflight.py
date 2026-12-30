#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
M=3 Dual-MIPS candidate-depth preflight.

Formal protocol inherited from the M=2 benchmark:
- datasets: sports, baby, clothing
- seeds: 42, 999, 2024
- Faiss IndexFlatIP
- candidate depths: 20,50,100,200,500,1000
- scan queries: 1024 per seed
- Top-K: 20
- selection threshold: minimum seed Top-20 overlap >= 0.995
- no recommendation labels / masks / targets
- no timing-based selection

M=3:
A0 index + A3 index + A4 index
 -> independent Top-L
 -> candidate union
 -> exact frozen weighted rescoring
 -> final Top-20
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
from pathlib import Path
from typing import Dict, List, Sequence

import faiss
import numpy as np

from formal_dynamic_gate_fusion_v4_complementary import (
    load_embeddings,
)


WEIGHTS = {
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


def parse_int_list(raw: str) -> List[int]:
    values = []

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


def parse_str_list(raw: str) -> List[str]:
    values = []

    for token in raw.split(","):
        token = token.strip()

        if token and token not in values:
            values.append(token)

    if not values:
        raise ValueError("No string values supplied")

    return values


def build_flat_ip(items: np.ndarray):
    items = np.ascontiguousarray(
        items,
        dtype=np.float32,
    )

    index = faiss.IndexFlatIP(
        int(items.shape[1])
    )

    index.add(items)

    if int(index.ntotal) != int(items.shape[0]):
        raise RuntimeError(
            "Faiss index count mismatch"
        )

    return index


def load_triple(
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

    arrays = {}

    for name, path in paths.items():
        path = path.resolve()

        if not path.exists():
            raise FileNotFoundError(
                str(path)
            )

        user, item = load_embeddings(
            str(path)
        )

        arrays[name] = (
            np.ascontiguousarray(
                user,
                dtype=np.float32,
            ),
            np.ascontiguousarray(
                item,
                dtype=np.float32,
            ),
        )

        paths[name] = path

    u0, i0 = arrays["a0"]
    u3, i3 = arrays["a3"]
    u4, i4 = arrays["a4"]

    if not (
        u0.shape
        == u3.shape
        == u4.shape
    ):
        raise RuntimeError(
            "A0/A3/A4 user shape mismatch"
        )

    if not (
        i0.shape
        == i3.shape
        == i4.shape
    ):
        raise RuntimeError(
            "A0/A3/A4 item shape mismatch"
        )

    return (
        u0, i0,
        u3, i3,
        u4, i4,
        paths,
    )


def make_query_ids(
    n_users: int,
    count: int,
    seed: int,
) -> np.ndarray:

    count = min(
        int(count),
        int(n_users),
    )

    rng = np.random.default_rng(
        int(seed)
    )

    return rng.choice(
        int(n_users),
        size=count,
        replace=False,
    ).astype(np.int64)


def exact_query(
    u0: np.ndarray,
    u3: np.ndarray,
    u4: np.ndarray,
    weights: Dict[str, float],
) -> np.ndarray:
    """
    Weight absorbed on query side:

    [w0 U0, w3 U3, w4 U4]
       dot
    [V0, V3, V4]

    = w0 U0V0^T + w3 U3V3^T + w4 U4V4^T.
    """

    return np.ascontiguousarray(
        np.concatenate(
            (
                np.float32(
                    weights["a0"]
                ) * u0,
                np.float32(
                    weights["a3"]
                ) * u3,
                np.float32(
                    weights["a4"]
                ) * u4,
            ),
            axis=1,
        ),
        dtype=np.float32,
    )


def exact_items(
    i0: np.ndarray,
    i3: np.ndarray,
    i4: np.ndarray,
) -> np.ndarray:

    return np.ascontiguousarray(
        np.concatenate(
            (
                i0,
                i3,
                i4,
            ),
            axis=1,
        ),
        dtype=np.float32,
    )


def fuse_candidates(
    u0_batch: np.ndarray,
    u3_batch: np.ndarray,
    u4_batch: np.ndarray,
    i0: np.ndarray,
    i3: np.ndarray,
    i4: np.ndarray,
    ids0: np.ndarray,
    ids3: np.ndarray,
    ids4: np.ndarray,
    weights: Dict[str, float],
    topk: int,
):
    batch = int(
        u0_batch.shape[0]
    )

    out = np.empty(
        (batch, topk),
        dtype=np.int64,
    )

    union_sizes = []

    for row in range(batch):

        candidates = np.unique(
            np.concatenate(
                (
                    ids0[row],
                    ids3[row],
                    ids4[row],
                )
            )
        )

        # Protect against possible Faiss -1 padding.
        candidates = candidates[
            candidates >= 0
        ]

        union_sizes.append(
            int(len(candidates))
        )

        if len(candidates) < topk:
            raise RuntimeError(
                "Candidate union smaller "
                "than Top-K"
            )

        s0 = (
            i0[candidates]
            @ u0_batch[row]
        )

        s3 = (
            i3[candidates]
            @ u3_batch[row]
        )

        s4 = (
            i4[candidates]
            @ u4_batch[row]
        )

        scores = (
            float(weights["a0"]) * s0
            + float(weights["a3"]) * s3
            + float(weights["a4"]) * s4
        )

        k = min(
            int(topk),
            len(candidates),
        )

        if k < len(candidates):

            local = np.argpartition(
                -scores,
                k - 1,
            )[:k]

            local = local[
                np.argsort(
                    -scores[local],
                    kind="stable",
                )
            ]

        else:

            local = np.argsort(
                -scores,
                kind="stable",
            )[:k]

        chosen = candidates[
            local
        ]

        if len(chosen) != topk:
            raise RuntimeError(
                "Final Top-K size mismatch"
            )

        out[row] = chosen

    return (
        out,
        np.asarray(
            union_sizes,
            dtype=np.int64,
        ),
    )


def overlap_at_k(
    reference: np.ndarray,
    predicted: np.ndarray,
    k: int,
) -> float:

    values = []

    for left, right in zip(
        reference,
        predicted,
    ):
        values.append(
            len(
                set(
                    left.tolist()
                ).intersection(
                    right.tolist()
                )
            )
            / float(k)
        )

    return float(
        np.mean(values)
    )


def exact_match_rate(
    reference: np.ndarray,
    predicted: np.ndarray,
) -> float:

    return float(
        np.mean(
            np.all(
                reference == predicted,
                axis=1,
            )
        )
    )


def scan_one_seed(
    root: Path,
    dataset: str,
    seed: int,
    candidate_depths: Sequence[int],
    scan_queries: int,
    topk: int,
):

    (
        u0, i0,
        u3, i3,
        u4, i4,
        paths,
    ) = load_triple(
        root,
        dataset,
        seed,
    )

    weights = WEIGHTS[
        dataset
    ]

    n_users = int(
        u0.shape[0]
    )

    n_items = int(
        i0.shape[0]
    )

    depths = sorted(
        set(
            min(
                int(value),
                n_items,
            )
            for value
            in candidate_depths
            if int(value) >= topk
        )
    )

    if not depths:
        raise RuntimeError(
            "No valid candidate depths"
        )

    max_l = max(
        depths
    )

    idx0 = build_flat_ip(
        i0
    )

    idx3 = build_flat_ip(
        i3
    )

    idx4 = build_flat_ip(
        i4
    )

    exact_item = exact_items(
        i0,
        i3,
        i4,
    )

    exact_idx = build_flat_ip(
        exact_item
    )

    # Preserve the old M=2 query sampling rule.
    qids = make_query_ids(
        n_users,
        scan_queries,
        seed * 100003 + 17,
    )

    q0 = np.ascontiguousarray(
        u0[qids],
        dtype=np.float32,
    )

    q3 = np.ascontiguousarray(
        u3[qids],
        dtype=np.float32,
    )

    q4 = np.ascontiguousarray(
        u4[qids],
        dtype=np.float32,
    )

    qe = exact_query(
        q0,
        q3,
        q4,
        weights,
    )

    _, reference = (
        exact_idx.search(
            qe,
            int(topk),
        )
    )

    _, ids0_full = idx0.search(
        q0,
        max_l,
    )

    _, ids3_full = idx3.search(
        q3,
        max_l,
    )

    _, ids4_full = idx4.search(
        q4,
        max_l,
    )

    rows = {}

    for depth in depths:

        predicted, union_sizes = (
            fuse_candidates(
                q0,
                q3,
                q4,
                i0,
                i3,
                i4,
                ids0_full[:, :depth],
                ids3_full[:, :depth],
                ids4_full[:, :depth],
                weights,
                topk,
            )
        )

        overlap = overlap_at_k(
            reference,
            predicted,
            topk,
        )

        exact_rate = (
            exact_match_rate(
                reference,
                predicted,
            )
        )

        rows[
            str(depth)
        ] = {
            "top20_overlap":
                float(overlap),

            "exact_ranking_match_rate":
                float(exact_rate),

            "candidate_union_size_mean":
                float(
                    union_sizes.mean()
                ),

            "candidate_union_size_p50":
                float(
                    np.percentile(
                        union_sizes,
                        50,
                    )
                ),

            "candidate_union_size_p95":
                float(
                    np.percentile(
                        union_sizes,
                        95,
                    )
                ),

            "candidate_union_size_max":
                int(
                    union_sizes.max()
                ),
        }

        print(
            "dataset={} seed={} L={} "
            "overlap={:.6f} "
            "exact_match={:.6f} "
            "union_mean={:.2f} "
            "union_p95={:.1f}".format(
                dataset,
                seed,
                depth,
                overlap,
                exact_rate,
                float(
                    union_sizes.mean()
                ),
                float(
                    np.percentile(
                        union_sizes,
                        95,
                    )
                ),
            ),
            flush=True,
        )

    result = {
        "seed":
            int(seed),

        "num_users":
            n_users,

        "num_items":
            n_items,

        "teacher_dimension":
            int(
                u0.shape[1]
            ),

        "exact_dimension":
            int(
                u0.shape[1]
                + u3.shape[1]
                + u4.shape[1]
            ),

        "weights": {
            name:
                float(value)
            for name, value
            in weights.items()
        },

        "paths": {
            name:
                str(path)
            for name, path
            in paths.items()
        },

        "scan_queries":
            int(
                len(qids)
            ),

        "depths":
            rows,
    }

    del (
        idx0,
        idx3,
        idx4,
        exact_idx,
        exact_item,
        u0, i0,
        u3, i3,
        u4, i4,
        q0, q3, q4,
        qe,
        reference,
        ids0_full,
        ids3_full,
        ids4_full,
    )

    gc.collect()

    return result


def select_depth(
    scan_rows,
    candidate_depths: Sequence[int],
    threshold: float,
    topk: int,
):

    depths = sorted(
        set(
            int(value)
            for value
            in candidate_depths
            if int(value) >= topk
        )
    )

    summary = {}
    selected = None

    for depth in depths:

        values = []

        for seed_row in scan_rows:

            key = str(
                depth
            )

            if key not in seed_row[
                "depths"
            ]:
                continue

            values.append(
                float(
                    seed_row[
                        "depths"
                    ][key][
                        "top20_overlap"
                    ]
                )
            )

        if not values:
            continue

        mean_overlap = float(
            np.mean(values)
        )

        min_overlap = float(
            np.min(values)
        )

        summary[
            str(depth)
        ] = {
            "mean_overlap":
                mean_overlap,

            "min_seed_overlap":
                min_overlap,

            "passes_threshold":
                bool(
                    min_overlap
                    >= threshold
                ),
        }

        # Same conservative rule as M=2:
        # every seed must satisfy the threshold.
        if (
            selected is None
            and min_overlap
            >= threshold
        ):
            selected = int(
                depth
            )

    if selected is None:

        selected = max(
            int(value)
            for value
            in summary.keys()
        )

        status = (
            "threshold_not_met_use_max_depth"
        )

    else:

        status = (
            "threshold_met"
        )

    return (
        selected,
        status,
        summary,
    )


def cpu_model() -> str:
    try:
        with open(
            "/proc/cpuinfo",
            "r",
            encoding="utf-8",
        ) as f:

            for line in f:

                if (
                    line.lower()
                    .startswith(
                        "model name"
                    )
                ):
                    return (
                        line
                        .split(
                            ":",
                            1,
                        )[1]
                        .strip()
                    )

    except Exception:
        pass

    return "unknown"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--project_root",
        default=(
            "/root/"
            "MITRec_v12_score_fusion"
        ),
    )

    parser.add_argument(
        "--datasets",
        default=(
            "sports,baby,clothing"
        ),
    )

    parser.add_argument(
        "--seeds",
        default=(
            "42,999,2024"
        ),
    )

    parser.add_argument(
        "--candidate_depths",
        default=(
            "20,50,100,200,500,1000"
        ),
    )

    parser.add_argument(
        "--overlap_threshold",
        type=float,
        default=0.995,
    )

    parser.add_argument(
        "--scan_queries",
        type=int,
        default=1024,
    )

    parser.add_argument(
        "--topk",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--output",
        default=(
            "formal_m3_c2sif_latency_results/"
            "m3_dual_mips_depth_preflight.json"
        ),
    )

    args = parser.parse_args()

    root = Path(
        args.project_root
    ).resolve()

    datasets = parse_str_list(
        args.datasets
    )

    seeds = parse_int_list(
        args.seeds
    )

    depths = parse_int_list(
        args.candidate_depths
    )

    if datasets != [
        "sports",
        "baby",
        "clothing",
    ]:
        raise ValueError(
            "Formal protocol requires "
            "sports,baby,clothing"
        )

    if seeds != [
        42,
        999,
        2024,
    ]:
        raise ValueError(
            "Formal protocol requires "
            "42,999,2024"
        )

    if depths != [
        20,
        50,
        100,
        200,
        500,
        1000,
    ]:
        raise ValueError(
            "Formal protocol requires "
            "20,50,100,200,500,1000"
        )

    if int(
        args.scan_queries
    ) != 1024:
        raise ValueError(
            "Formal protocol requires "
            "scan_queries=1024"
        )

    if int(args.topk) != 20:
        raise ValueError(
            "Formal protocol requires "
            "topk=20"
        )

    if abs(
        float(
            args.overlap_threshold
        )
        - 0.995
    ) > 1e-12:
        raise ValueError(
            "Formal protocol requires "
            "overlap_threshold=0.995"
        )

    faiss.omp_set_num_threads(
        int(args.threads)
    )

    print(
        "=" * 116
    )

    print(
        "M=3 THREE-INDEX DUAL-MIPS "
        "CANDIDATE-DEPTH PREFLIGHT"
    )

    print(
        "=" * 116
    )

    print(
        "datasets =",
        datasets,
    )

    print(
        "seeds =",
        seeds,
    )

    print(
        "candidate_depths =",
        depths,
    )

    print(
        "scan_queries =",
        args.scan_queries,
    )

    print(
        "topk =",
        args.topk,
    )

    print(
        "overlap_threshold =",
        args.overlap_threshold,
    )

    print(
        "threads =",
        args.threads,
    )

    print(
        "SELECTION RULE: minimum L "
        "whose minimum seed Top-20 "
        "overlap >= 0.995."
    )

    print(
        "NO LABELS OR RECOMMENDATION "
        "TARGETS ARE USED.",
        flush=True,
    )

    scans = {}
    selections = {}

    for dataset in datasets:

        print(
            "\n" + "=" * 116
        )

        print(
            "DATASET:",
            dataset.upper(),
        )

        print(
            "=" * 116
        )

        rows = []

        for seed in seeds:

            row = scan_one_seed(
                root=root,
                dataset=dataset,
                seed=seed,
                candidate_depths=depths,
                scan_queries=
                    args.scan_queries,
                topk=args.topk,
            )

            rows.append(
                row
            )

        (
            selected,
            status,
            aggregate,
        ) = select_depth(
            rows,
            depths,
            args.overlap_threshold,
            args.topk,
        )

        scans[
            dataset
        ] = {
            "per_seed":
                rows,

            "aggregate":
                aggregate,
        }

        selections[
            dataset
        ] = {
            "selected_candidate_depth":
                int(selected),

            "status":
                status,
        }

        print(
            "\nSELECTED dataset={} "
            "L={} status={}".format(
                dataset,
                selected,
                status,
            ),
            flush=True,
        )

        for depth in depths:

            key = str(
                depth
            )

            if key not in aggregate:
                continue

            row = aggregate[
                key
            ]

            print(
                "  L={} mean_overlap={:.8f} "
                "min_seed_overlap={:.8f} "
                "pass={}".format(
                    depth,
                    row[
                        "mean_overlap"
                    ],
                    row[
                        "min_seed_overlap"
                    ],
                    row[
                        "passes_threshold"
                    ],
                )
            )

    report = {
        "artifact_type":
            "m3_three_index_dual_mips_depth_preflight",

        "status":
            "PREFLIGHT_EXECUTED",

        "protocol": {
            "teacher_count":
                3,

            "datasets":
                datasets,

            "seeds":
                seeds,

            "candidate_depths":
                depths,

            "candidate_selection_threshold":
                float(
                    args.overlap_threshold
                ),

            "candidate_selection_rule":
                (
                    "minimum L whose minimum "
                    "Top-20 overlap across "
                    "three seeds reaches 0.995"
                ),

            "scan_queries":
                int(
                    args.scan_queries
                ),

            "topk":
                int(
                    args.topk
                ),

            "threads":
                int(
                    args.threads
                ),

            "index_type":
                "Faiss IndexFlatIP",

            "m3_dual_mips_definition":
                (
                    "three independent teacher "
                    "MIPS searches, candidate "
                    "union, exact frozen-weight "
                    "fused rescoring, final Top-K"
                ),

            "fusion_weights":
                WEIGHTS,

            "labels_used":
                False,

            "recommendation_targets_used":
                False,

            "timing_used_for_selection":
                False,
        },

        "environment": {
            "python":
                platform.python_version(),

            "platform":
                platform.platform(),

            "numpy":
                np.__version__,

            "faiss":
                faiss.__version__,

            "cpu_model":
                cpu_model(),

            "faiss_threads":
                int(
                    args.threads
                ),

            "os_cpu_count":
                os.cpu_count(),
        },

        "candidate_scan":
            scans,

        "selection":
            selections,
    }

    output = Path(
        args.output
    )

    if not output.is_absolute():
        output = (
            root
            / output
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
        "\n" + "=" * 116
    )

    print(
        "FINAL M=3 DEPTH SELECTION"
    )

    print(
        "=" * 116
    )

    for dataset in datasets:

        print(
            "{}: L={} ({})".format(
                dataset,
                selections[
                    dataset
                ][
                    "selected_candidate_depth"
                ],
                selections[
                    dataset
                ][
                    "status"
                ],
            )
        )

    print(
        "\nSAVED:",
        output,
    )


if __name__ == "__main__":
    main()
