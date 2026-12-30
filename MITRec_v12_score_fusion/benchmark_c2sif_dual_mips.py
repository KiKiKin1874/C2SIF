#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Real Dual-MIPS benchmark for C2SIF paper.

Comparison:
1. Exact-Single:
   concatenate A0/A3 into one exact IndexFlatIP.
2. Dual-MIPS:
   A0 IndexFlatIP + A3 IndexFlatIP
   -> retrieve Top-L independently
   -> candidate union
   -> exact 0.5/0.5 fused rescoring
   -> final Top-K.

No labels, recommendation targets, masks, model forward passes,
or data loading are included in the timed region.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import faiss

from formal_dynamic_gate_fusion_v4_complementary import load_embeddings


def parse_int_list(raw: str) -> List[int]:
    out = []
    for x in raw.split(","):
        x = x.strip()
        if x:
            v = int(x)
            if v not in out:
                out.append(v)
    return out


def summarize(values: Sequence[float], batch_size: int) -> Dict[str, float]:
    x = np.asarray(values, dtype=np.float64)
    mean_ms = float(x.mean())
    return {
        "count": int(len(x)),
        "mean_ms": mean_ms,
        "p50_ms": float(np.percentile(x, 50)),
        "p95_ms": float(np.percentile(x, 95)),
        "std_ms": float(x.std()),
        "min_ms": float(x.min()),
        "max_ms": float(x.max()),
        "queries_per_second": (
            float(batch_size) / (mean_ms / 1000.0)
            if mean_ms > 0 else float("inf")
        ),
    }


def timed_operation(operation, warmup: int, repeats: int):
    result = None

    for _ in range(int(warmup)):
        result = operation()

    values = []
    for _ in range(int(repeats)):
        t0 = time.perf_counter()
        result = operation()
        values.append((time.perf_counter() - t0) * 1000.0)

    return values, result


def build_flat_ip(items: np.ndarray):
    items = np.ascontiguousarray(items, dtype=np.float32)
    index = faiss.IndexFlatIP(int(items.shape[1]))
    index.add(items)

    if index.ntotal != items.shape[0]:
        raise RuntimeError("Faiss index count mismatch")

    return index


def exact_query(u0: np.ndarray, u3: np.ndarray) -> np.ndarray:
    # 0.5*A0 score + 0.5*A3 score
    return np.ascontiguousarray(
        np.concatenate(
            (0.5 * u0, 0.5 * u3),
            axis=1,
        ),
        dtype=np.float32,
    )


def exact_items(i0: np.ndarray, i3: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(
        np.concatenate((i0, i3), axis=1),
        dtype=np.float32,
    )


def fuse_candidates(
    u0_batch: np.ndarray,
    u3_batch: np.ndarray,
    item0: np.ndarray,
    item3: np.ndarray,
    ids0: np.ndarray,
    ids3: np.ndarray,
    topk: int,
) -> np.ndarray:

    batch = int(u0_batch.shape[0])
    out = np.empty((batch, topk), dtype=np.int64)

    for r in range(batch):
        candidates = np.unique(
            np.concatenate((ids0[r], ids3[r]))
        )

        # Protect against possible -1 Faiss padding.
        candidates = candidates[candidates >= 0]

        s0 = item0[candidates] @ u0_batch[r]
        s3 = item3[candidates] @ u3_batch[r]

        scores = 0.5 * s0 + 0.5 * s3

        k = min(topk, len(candidates))

        if k < len(candidates):
            loc = np.argpartition(-scores, k - 1)[:k]
            loc = loc[np.argsort(-scores[loc], kind="stable")]
        else:
            loc = np.argsort(-scores, kind="stable")[:k]

        chosen = candidates[loc]

        if len(chosen) != topk:
            raise RuntimeError(
                "Candidate union smaller than final top-k"
            )

        out[r] = chosen

    return out


def overlap_at_k(
    reference: np.ndarray,
    predicted: np.ndarray,
    k: int,
) -> float:

    rows = []

    for a, b in zip(reference, predicted):
        rows.append(
            len(set(a.tolist()) & set(b.tolist())) / float(k)
        )

    return float(np.mean(rows))


def exact_match_rate(
    reference: np.ndarray,
    predicted: np.ndarray,
) -> float:
    return float(
        np.mean(
            np.all(reference == predicted, axis=1)
        )
    )


def load_pair(root: Path, dataset: str, seed: int):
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

    if u0.shape[0] != u3.shape[0]:
        raise RuntimeError("A0/A3 user count mismatch")

    if i0.shape[0] != i3.shape[0]:
        raise RuntimeError("A0/A3 item count mismatch")

    return u0, i0, u3, i3, p0, p3


def make_query_ids(
    n_users: int,
    count: int,
    seed: int,
) -> np.ndarray:

    count = min(int(count), int(n_users))
    rng = np.random.default_rng(int(seed))

    return rng.choice(
        n_users,
        size=count,
        replace=False,
    ).astype(np.int64)


def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return "unknown"


def scan_candidate_depths(
    root: Path,
    dataset: str,
    seeds: Sequence[int],
    candidate_depths: Sequence[int],
    scan_queries: int,
    topk: int,
):

    print("\n" + "=" * 100)
    print("CANDIDATE DEPTH SCAN:", dataset)
    print("=" * 100, flush=True)

    per_seed = []

    for seed in seeds:
        u0, i0, u3, i3, _, _ = load_pair(
            root, dataset, seed
        )

        n_users = u0.shape[0]
        n_items = i0.shape[0]

        depths = [
            min(int(x), n_items)
            for x in candidate_depths
            if int(x) >= topk
        ]
        depths = sorted(set(depths))

        max_l = max(depths)

        idx0 = build_flat_ip(i0)
        idx3 = build_flat_ip(i3)

        ei = exact_items(i0, i3)
        exact_idx = build_flat_ip(ei)

        qids = make_query_ids(
            n_users,
            scan_queries,
            seed * 100003 + 17,
        )

        q0 = np.ascontiguousarray(u0[qids])
        q3 = np.ascontiguousarray(u3[qids])
        qe = exact_query(q0, q3)

        _, reference = exact_idx.search(qe, topk)

        _, ids0_full = idx0.search(q0, max_l)
        _, ids3_full = idx3.search(q3, max_l)

        rows = {}

        for l in depths:
            pred = fuse_candidates(
                q0,
                q3,
                i0,
                i3,
                ids0_full[:, :l],
                ids3_full[:, :l],
                topk,
            )

            overlap = overlap_at_k(
                reference,
                pred,
                topk,
            )

            exact_rate = exact_match_rate(
                reference,
                pred,
            )

            rows[str(l)] = {
                "top20_overlap": overlap,
                "exact_ranking_match_rate": exact_rate,
            }

            print(
                "dataset={} seed={} L={} "
                "overlap={:.6f} exact_match={:.6f}".format(
                    dataset,
                    seed,
                    l,
                    overlap,
                    exact_rate,
                ),
                flush=True,
            )

        per_seed.append({
            "seed": int(seed),
            "num_users": int(n_users),
            "num_items": int(n_items),
            "scan_queries": int(len(qids)),
            "depths": rows,
        })

        del idx0, idx3, exact_idx
        del u0, i0, u3, i3, ei
        gc.collect()

    return per_seed


def select_depth(
    scan_rows,
    candidate_depths: Sequence[int],
    threshold: float,
    topk: int,
):

    depths = sorted(
        set(int(x) for x in candidate_depths if int(x) >= topk)
    )

    summary = {}

    selected = None

    for l in depths:
        vals = []

        for seed_row in scan_rows:
            key = str(l)

            if key not in seed_row["depths"]:
                continue

            vals.append(
                seed_row["depths"][key]["top20_overlap"]
            )

        if not vals:
            continue

        mean_overlap = float(np.mean(vals))
        min_overlap = float(np.min(vals))

        summary[str(l)] = {
            "mean_overlap": mean_overlap,
            "min_seed_overlap": min_overlap,
        }

        # Conservative choice: every seed must meet threshold.
        if selected is None and min_overlap >= threshold:
            selected = l

    status = "threshold_met"

    if selected is None:
        selected = max(
            int(x)
            for x in summary.keys()
        )
        status = "threshold_not_met_use_max_depth"

    return selected, status, summary


def benchmark_dataset_seed(
    root: Path,
    dataset: str,
    seed: int,
    candidate_depth: int,
    batch_sizes: Sequence[int],
    topk: int,
    warmup: int,
    repeats: int,
):

    u0, i0, u3, i3, p0, p3 = load_pair(
        root, dataset, seed
    )

    n_users = int(u0.shape[0])
    n_items = int(i0.shape[0])

    candidate_depth = min(
        int(candidate_depth),
        n_items,
    )

    idx0 = build_flat_ip(i0)
    idx3 = build_flat_ip(i3)

    ei = exact_items(i0, i3)
    exact_idx = build_flat_ip(ei)

    index_bytes = {
        "dual_mips_total_serialized_bytes": int(
            faiss.serialize_index(idx0).nbytes
            + faiss.serialize_index(idx3).nbytes
        ),
        "exact_single_serialized_bytes": int(
            faiss.serialize_index(exact_idx).nbytes
        ),
    }

    batch_results = {}

    for batch_size in batch_sizes:
        b = min(int(batch_size), n_users)

        qids = make_query_ids(
            n_users,
            b,
            seed * 1000003 + b,
        )

        q0 = np.ascontiguousarray(u0[qids])
        q3 = np.ascontiguousarray(u3[qids])
        qe = exact_query(q0, q3)

        # Precompute candidates for fusion-only timing.
        _, ids0_fixed = idx0.search(
            q0,
            candidate_depth,
        )
        _, ids3_fixed = idx3.search(
            q3,
            candidate_depth,
        )

        def exact_search_only():
            return exact_idx.search(qe, topk)

        def exact_concat_search():
            q = exact_query(q0, q3)
            return exact_idx.search(q, topk)

        def dual_search_only():
            a = idx0.search(q0, candidate_depth)
            b_ = idx3.search(q3, candidate_depth)
            return a, b_

        def dual_fusion_only():
            return fuse_candidates(
                q0,
                q3,
                i0,
                i3,
                ids0_fixed,
                ids3_fixed,
                topk,
            )

        def dual_end_to_end():
            _, a = idx0.search(
                q0,
                candidate_depth,
            )
            _, b_ = idx3.search(
                q3,
                candidate_depth,
            )

            return fuse_candidates(
                q0,
                q3,
                i0,
                i3,
                a,
                b_,
                topk,
            )

        timings = {}

        for name, op in [
            ("exact_single_search_only", exact_search_only),
            ("exact_single_concat_search", exact_concat_search),
            ("dual_mips_search_only", dual_search_only),
            ("dual_mips_fusion_only", dual_fusion_only),
            ("dual_mips_end_to_end", dual_end_to_end),
        ]:
            vals, result = timed_operation(
                op,
                warmup=warmup,
                repeats=repeats,
            )

            timings[name] = summarize(vals, b)

        _, reference = exact_idx.search(qe, topk)

        dual_final = dual_end_to_end()

        overlap = overlap_at_k(
            reference,
            dual_final,
            topk,
        )

        exact_rate = exact_match_rate(
            reference,
            dual_final,
        )

        exact_mean = timings[
            "exact_single_concat_search"
        ]["mean_ms"]

        dual_mean = timings[
            "dual_mips_end_to_end"
        ]["mean_ms"]

        timings["behavior"] = {
            "top20_overlap_vs_exact_fusion": overlap,
            "exact_ranking_match_rate": exact_rate,
        }

        timings["speedup"] = {
            "exact_single_vs_dual_mips_e2e":
                float(dual_mean / exact_mean)
        }

        batch_results[str(b)] = timings

        print(
            "dataset={} seed={} batch={} L={} "
            "ExactSingle={:.4f}ms "
            "DualSearch={:.4f}ms "
            "Fusion={:.4f}ms "
            "DualE2E={:.4f}ms "
            "speedup={:.3f}x "
            "overlap={:.5f}".format(
                dataset,
                seed,
                b,
                candidate_depth,
                exact_mean,
                timings[
                    "dual_mips_search_only"
                ]["mean_ms"],
                timings[
                    "dual_mips_fusion_only"
                ]["mean_ms"],
                dual_mean,
                dual_mean / exact_mean,
                overlap,
            ),
            flush=True,
        )

    result = {
        "seed": int(seed),
        "paths": {
            "a0": str(p0),
            "a3": str(p3),
        },
        "shape": {
            "num_users": int(n_users),
            "num_items": int(n_items),
            "teacher_dim": int(u0.shape[1]),
            "exact_dim": int(u0.shape[1] + u3.shape[1]),
        },
        "candidate_depth": int(candidate_depth),
        "index_bytes": index_bytes,
        "batches": batch_results,
    }

    del idx0, idx3, exact_idx
    del u0, i0, u3, i3, ei
    gc.collect()

    return result


def main():
    parser = argparse.ArgumentParser()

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
        "--candidate_depths",
        default="20,50,100,200,500,1000",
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
        "--batch_sizes",
        default="1,64,256,1024",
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
        "--warmup",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--output",
        default=(
            "formal_c2sif_latency_results/"
            "dual_mips_end_to_end_latency.json"
        ),
    )

    args = parser.parse_args()

    root = Path(args.project_root).resolve()

    datasets = [
        x.strip()
        for x in args.datasets.split(",")
        if x.strip()
    ]

    seeds = parse_int_list(args.seeds)
    candidate_depths = parse_int_list(
        args.candidate_depths
    )
    batch_sizes = parse_int_list(args.batch_sizes)

    faiss.omp_set_num_threads(int(args.threads))

    print("=" * 100)
    print("REAL DUAL-MIPS BENCHMARK")
    print("=" * 100)
    print("datasets:", datasets)
    print("seeds:", seeds)
    print("candidate depths:", candidate_depths)
    print("threads:", args.threads)
    print("topk:", args.topk)
    print(
        "selection rule: minimum L whose minimum "
        "Top-20 overlap across seeds >= {:.4f}".format(
            args.overlap_threshold
        )
    )
    print()

    scans = {}
    selections = {}

    # Phase 1: choose candidate depth without recommendation labels.
    for dataset in datasets:
        rows = scan_candidate_depths(
            root=root,
            dataset=dataset,
            seeds=seeds,
            candidate_depths=candidate_depths,
            scan_queries=args.scan_queries,
            topk=args.topk,
        )

        selected, status, summary = select_depth(
            rows,
            candidate_depths,
            args.overlap_threshold,
            args.topk,
        )

        scans[dataset] = {
            "per_seed": rows,
            "aggregate": summary,
        }

        selections[dataset] = {
            "selected_candidate_depth": int(selected),
            "status": status,
        }

        print(
            "\nSELECTED dataset={} L={} status={}".format(
                dataset,
                selected,
                status,
            ),
            flush=True,
        )

    # Phase 2: formal timing.
    results = {}

    for dataset in datasets:
        selected_l = selections[dataset][
            "selected_candidate_depth"
        ]

        rows = []

        print("\n" + "#" * 100)
        print(
            "FORMAL TIMING dataset={} L={}".format(
                dataset,
                selected_l,
            )
        )
        print("#" * 100)

        for seed in seeds:
            row = benchmark_dataset_seed(
                root=root,
                dataset=dataset,
                seed=seed,
                candidate_depth=selected_l,
                batch_sizes=batch_sizes,
                topk=args.topk,
                warmup=args.warmup,
                repeats=args.repeats,
            )
            rows.append(row)

        results[dataset] = {
            "selected_candidate_depth": int(selected_l),
            "per_seed": rows,
        }

    output = {
        "artifact_type": "c2sif_real_dual_mips_benchmark",
        "status": "BENCHMARK_EXECUTED",
        "protocol": {
            "datasets": datasets,
            "seeds": seeds,
            "candidate_depths": candidate_depths,
            "candidate_selection_threshold":
                float(args.overlap_threshold),
            "candidate_selection_rule":
                "minimum L whose minimum Top-20 overlap "
                "across three seeds reaches threshold",
            "scan_queries": int(args.scan_queries),
            "batch_sizes": batch_sizes,
            "topk": int(args.topk),
            "threads": int(args.threads),
            "warmup": int(args.warmup),
            "repeats": int(args.repeats),
            "index_type": "Faiss IndexFlatIP",
            "dual_mips_definition":
                "two independent teacher MIPS searches, "
                "candidate union, exact 0.5/0.5 fused rescoring, "
                "final Top-K",
            "timed_scope":
                "search/fusion/end-to-end only; excludes index build, "
                "data loading, recommendation masks, labels, and "
                "model forward passes",
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "faiss": faiss.__version__,
            "cpu_model": cpu_model(),
            "faiss_threads": int(args.threads),
            "os_cpu_count": os.cpu_count(),
        },
        "candidate_scan": scans,
        "selection": selections,
        "results": results,
    }

    out = Path(args.output)

    if not out.is_absolute():
        out = root / out

    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", encoding="utf-8") as f:
        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 100)
    print("DONE")
    print("result:", out)
    print("=" * 100)


if __name__ == "__main__":
    main()
