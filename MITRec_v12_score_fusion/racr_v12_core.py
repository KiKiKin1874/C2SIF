#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Core utilities for RACR-V1.2 no-op-aware listwise routing."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

METRIC_KEYS = ("recall@10", "recall@20", "ndcg@10", "ndcg@20")


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def as_int_set(values) -> set[int]:
    if values is None:
        return set()
    if isinstance(values, set):
        return {int(x) for x in values}
    if isinstance(values, np.ndarray):
        return {int(x) for x in values.tolist()}
    return {int(x) for x in values}


def load_embeddings(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as data:
        return (
            data["user_h"].astype(np.float32, copy=False),
            data["item_h"].astype(np.float32, copy=False),
        )


def normalize_vector(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).copy()
    finite = np.isfinite(x)
    if not np.all(finite):
        if np.any(finite):
            x[~finite] = float(np.min(x[finite])) - 1.0
        else:
            x.fill(0.0)
    std = float(np.std(x))
    if std < 1e-8:
        std = 1.0
    return ((x - float(np.mean(x))) / std).astype(np.float32)


def apply_mask(scores: np.ndarray, mask_items: np.ndarray) -> np.ndarray:
    if mask_items.size:
        valid = mask_items[(mask_items >= 0) & (mask_items < scores.shape[-1])]
        if valid.size:
            scores[..., valid] = -np.inf
    return scores


def get_mask_array(
    mask_dict: Mapping[int, Iterable[int]], user_id: int
) -> np.ndarray:
    return np.asarray(
        sorted(as_int_set(mask_dict.get(int(user_id)))), dtype=np.int64
    )


def topk_indices_1d(scores: np.ndarray, k: int) -> np.ndarray:
    scores = np.asarray(scores)
    k = min(max(int(k), 0), len(scores))
    if k == 0:
        return np.empty(0, dtype=np.int64)
    candidate = np.argpartition(-scores, kth=k - 1)[:k]
    order = np.argsort(-scores[candidate], kind="stable")
    return candidate[order].astype(np.int64)


def rank_percentiles(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-np.asarray(scores), kind="stable")
    ranks = np.empty_like(order, dtype=np.int64)
    ranks[order] = np.arange(len(order), dtype=np.int64)
    return (
        ranks.astype(np.float32) / float(max(len(order) - 1, 1))
    ).astype(np.float32)


def candidate_items_a3_minus_a0(
    scores0: np.ndarray,
    scores3: np.ndarray,
    candidate_k: int = 100,
    protected_topk: int = 20,
) -> np.ndarray:
    protected = set(topk_indices_1d(scores0, protected_topk).tolist())
    top3 = topk_indices_1d(scores3, candidate_k)
    return np.asarray(
        [int(item) for item in top3 if int(item) not in protected],
        dtype=np.int64,
    )


def compute_ranking_metrics(
    ranking: Sequence[int],
    target_items: Iterable[int],
    ks: Sequence[int] = (10, 20),
) -> dict[str, float]:
    target = as_int_set(target_items)
    result: dict[str, float] = {}
    if not target:
        for k in ks:
            result[f"recall@{k}"] = 0.0
            result[f"ndcg@{k}"] = 0.0
        return result
    ranking = [int(x) for x in ranking]
    for k in ks:
        hits = [1 if item in target else 0 for item in ranking[: int(k)]]
        result[f"recall@{k}"] = float(sum(hits)) / float(len(target))
        dcg = sum(
            hit / math.log2(rank + 2.0) for rank, hit in enumerate(hits)
        )
        ideal = min(len(target), int(k))
        idcg = sum(1.0 / math.log2(rank + 2.0) for rank in range(ideal))
        result[f"ndcg@{k}"] = 0.0 if idcg == 0 else float(dcg / idcg)
    return result


def balanced_metric_score(metrics: Mapping[str, float]) -> float:
    values = [max(float(metrics[key]), 0.0) for key in METRIC_KEYS]
    if any(value <= 0.0 for value in values):
        return 0.0
    return float(math.prod(values) ** (1.0 / len(values)))


def split_route_users(
    valid_user_ids: Sequence[int], seed: int, train_fraction: float = 0.8
) -> tuple[list[int], list[int]]:
    users = np.asarray(sorted({int(x) for x in valid_user_ids}), dtype=np.int64)
    if len(users) < 2:
        raise ValueError("At least two validation users are required")
    rng = np.random.default_rng(int(seed))
    rng.shuffle(users)
    split = int(round(float(train_fraction) * len(users)))
    split = min(max(split, 1), len(users) - 1)
    return users[:split].tolist(), users[split:].tolist()


def build_group_info(
    train_edges: np.ndarray, num_users: int, num_items: int
) -> dict:
    train_edges = np.asarray(train_edges, dtype=np.int64)
    item_degree = np.bincount(
        train_edges[:, 1], minlength=num_items
    ).astype(np.float32)
    user_degree = np.bincount(
        train_edges[:, 0], minlength=num_users
    ).astype(np.float32)
    active = item_degree[item_degree > 0]
    if active.size == 0:
        raise RuntimeError("No active item in train edges")
    median_degree = float(np.median(active))
    p90_degree = float(np.percentile(active, 90))
    group = np.zeros(num_items, dtype=np.int64)
    group[item_degree > median_degree] = 1
    group[item_degree > p90_degree] = 2
    return {
        "item_degree": item_degree,
        "user_degree": user_degree,
        "item_group": group,
        "item_pop_norm": normalize_vector(np.log1p(item_degree)),
        "user_act_norm": normalize_vector(np.log1p(user_degree)),
        "median_degree": median_degree,
        "p90_degree": p90_degree,
    }

NO_OP_ACTION = 0
CANDIDATE_K = 100
PROTECTED_TOPK = 20
PROMOTE_K = 10
MAX_RANKING_K = 20
NO_OP_BIASES = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)

V12_FEATURE_NAMES = (
    "a0_z",
    "a3_z",
    "score_diff",
    "abs_score_diff",
    "a0_rank_pct",
    "a3_rank_pct",
    "rank_diff_pct",
    "gap_to_top10",
    "gap_to_top20",
    "a3_top10",
    "a3_top20",
    "a3_top50",
    "user_activity_norm",
    "item_popularity_norm",
    "item_tail",
    "item_mid",
    "item_head",
    "candidate_set_size_log",
    "candidate_a3_z_mean",
    "candidate_a3_z_max",
    "candidate_score_diff_mean",
    "candidate_score_diff_max",
)


@dataclass
class ListRecord:
    user_id: int
    candidate_ids: np.ndarray
    candidate_features: np.ndarray
    candidate_utilities: np.ndarray
    candidate_a3_ranks: np.ndarray
    candidate_boundary_gaps: np.ndarray
    target_action: int
    targets: np.ndarray
    base_top20: np.ndarray
    a3_top20: np.ndarray
    static_top20: np.ndarray

    @property
    def has_intervention_target(self) -> bool:
        return int(self.target_action) != NO_OP_ACTION


def promote_one_at_boundary(
    base_ranking: Sequence[int],
    candidate: int,
    promote_k: int = PROMOTE_K,
    max_k: int = MAX_RANKING_K,
) -> np.ndarray:
    base = [int(x) for x in list(base_ranking)[: int(max_k)]]
    candidate = int(candidate)
    if candidate in base:
        return np.asarray(base, dtype=np.int64)
    insert_at = min(max(int(promote_k) - 1, 0), len(base))
    result = base[:insert_at] + [candidate] + base[insert_at:]
    return np.asarray(result[: int(max_k)], dtype=np.int64)


def apply_action_to_ranking(
    base_ranking: Sequence[int],
    candidate_ids: Sequence[int],
    action_index: int,
    promote_k: int = PROMOTE_K,
) -> np.ndarray:
    if int(action_index) == NO_OP_ACTION:
        return np.asarray(list(base_ranking)[:MAX_RANKING_K], dtype=np.int64).copy()
    candidate_ids = np.asarray(candidate_ids, dtype=np.int64)
    offset = int(action_index) - 1
    if offset < 0 or offset >= len(candidate_ids):
        raise IndexError(f"Invalid candidate action index: {action_index}")
    return promote_one_at_boundary(base_ranking, int(candidate_ids[offset]), promote_k)


def compute_action_utility(
    base_ranking: Sequence[int],
    candidate: int,
    targets: Iterable[int],
    promote_k: int = PROMOTE_K,
) -> float:
    before = compute_ranking_metrics(base_ranking, targets, ks=(10, 20))
    after_ranking = promote_one_at_boundary(base_ranking, candidate, promote_k)
    after = compute_ranking_metrics(after_ranking, targets, ks=(10, 20))
    return float(balanced_metric_score(after) - balanced_metric_score(before))


def select_target_action(
    candidate_ids: np.ndarray,
    utilities: np.ndarray,
    a3_ranks: np.ndarray,
    boundary_gaps: np.ndarray,
    epsilon: float = 1e-12,
) -> int:
    candidate_ids = np.asarray(candidate_ids, dtype=np.int64)
    utilities = np.asarray(utilities, dtype=np.float64)
    a3_ranks = np.asarray(a3_ranks, dtype=np.int64)
    boundary_gaps = np.asarray(boundary_gaps, dtype=np.float64)
    if not (
        len(candidate_ids)
        == len(utilities)
        == len(a3_ranks)
        == len(boundary_gaps)
    ):
        raise ValueError("Candidate action arrays must have equal length")
    positive = np.flatnonzero(utilities > float(epsilon))
    if positive.size == 0:
        return NO_OP_ACTION
    best = min(
        positive.tolist(),
        key=lambda index: (
            -float(utilities[index]),
            int(a3_ranks[index]),
            float(boundary_gaps[index]),
            int(candidate_ids[index]),
        ),
    )
    return int(best) + 1


def build_v12_candidate_features(
    *,
    items: np.ndarray,
    z0: np.ndarray,
    z3: np.ndarray,
    rank0_pct: np.ndarray,
    rank3_pct: np.ndarray,
    item_pop_norm: np.ndarray,
    user_activity_norm: float,
    item_group: np.ndarray,
    candidate_k: int = CANDIDATE_K,
) -> np.ndarray:
    items = np.asarray(items, dtype=np.int64)
    if items.size == 0:
        return np.zeros((0, len(V12_FEATURE_NAMES)), dtype=np.float32)

    top10 = topk_indices_1d(z0, 10)
    top20 = topk_indices_1d(z0, 20)
    boundary10 = float(z0[top10[-1]]) if len(top10) else 0.0
    boundary20 = float(z0[top20[-1]]) if len(top20) else 0.0
    top3_10 = set(topk_indices_1d(z3, 10).tolist())
    top3_20 = set(topk_indices_1d(z3, 20).tolist())
    top3_50 = set(topk_indices_1d(z3, min(50, int(candidate_k))).tolist())

    a0_i = np.asarray(z0[items], dtype=np.float32)
    a3_i = np.asarray(z3[items], dtype=np.float32)
    diff = a3_i - a0_i
    groups = np.asarray(item_group[items], dtype=np.int64)
    set_size_log = float(np.log1p(len(items)))
    a3_mean = float(np.mean(a3_i))
    a3_max = float(np.max(a3_i))
    diff_mean = float(np.mean(diff))
    diff_max = float(np.max(diff))

    return np.stack(
        [
            a0_i,
            a3_i,
            diff,
            np.abs(diff),
            rank0_pct[items],
            rank3_pct[items],
            rank0_pct[items] - rank3_pct[items],
            np.maximum(boundary10 - a0_i, 0.0),
            np.maximum(boundary20 - a0_i, 0.0),
            np.asarray([float(int(i) in top3_10) for i in items], dtype=np.float32),
            np.asarray([float(int(i) in top3_20) for i in items], dtype=np.float32),
            np.asarray([float(int(i) in top3_50) for i in items], dtype=np.float32),
            np.full(len(items), float(user_activity_norm), dtype=np.float32),
            np.asarray(item_pop_norm[items], dtype=np.float32),
            (groups == 0).astype(np.float32),
            (groups == 1).astype(np.float32),
            (groups == 2).astype(np.float32),
            np.full(len(items), set_size_log, dtype=np.float32),
            np.full(len(items), a3_mean, dtype=np.float32),
            np.full(len(items), a3_max, dtype=np.float32),
            np.full(len(items), diff_mean, dtype=np.float32),
            np.full(len(items), diff_max, dtype=np.float32),
        ],
        axis=1,
    ).astype(np.float32)


def prepare_user_state(
    *,
    user_id: int,
    mask_dict: Mapping[int, Iterable[int]],
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    user_a3: np.ndarray,
    item_a3: np.ndarray,
    group_info: Mapping,
    candidate_k: int = CANDIDATE_K,
    protected_topk: int = PROTECTED_TOPK,
) -> dict:
    scores0 = (item_a0 @ user_a0[int(user_id)]).astype(np.float32)
    scores3 = (item_a3 @ user_a3[int(user_id)]).astype(np.float32)
    mask = get_mask_array(mask_dict, int(user_id))
    apply_mask(scores0, mask)
    apply_mask(scores3, mask)
    z0 = normalize_vector(scores0)
    z3 = normalize_vector(scores3)
    rank0 = rank_percentiles(z0)
    rank3 = rank_percentiles(z3)
    base_top20 = topk_indices_1d(z0, 20)
    a3_top20 = topk_indices_1d(z3, 20)
    static_top20 = topk_indices_1d(0.5 * z0 + 0.5 * z3, 20)
    candidates = candidate_items_a3_minus_a0(
        z0,
        z3,
        candidate_k=int(candidate_k),
        protected_topk=int(protected_topk),
    )
    features = build_v12_candidate_features(
        items=candidates,
        z0=z0,
        z3=z3,
        rank0_pct=rank0,
        rank3_pct=rank3,
        item_pop_norm=np.asarray(group_info["item_pop_norm"], dtype=np.float32),
        user_activity_norm=float(group_info["user_act_norm"][int(user_id)]),
        item_group=np.asarray(group_info["item_group"], dtype=np.int64),
        candidate_k=int(candidate_k),
    )
    a3_rank = np.rint(
        rank3 * float(max(len(z3) - 1, 1))
    ).astype(np.int64)
    top10 = topk_indices_1d(z0, 10)
    boundary10 = float(z0[top10[-1]]) if len(top10) else 0.0
    gaps = np.maximum(boundary10 - z0[candidates], 0.0).astype(np.float32)
    return {
        "user_id": int(user_id),
        "z0": z0,
        "z3": z3,
        "rank0": rank0,
        "rank3": rank3,
        "base_top20": base_top20,
        "a3_top20": a3_top20,
        "static_top20": static_top20,
        "candidates": candidates,
        "features": features,
        "candidate_a3_ranks": a3_rank[candidates].astype(np.int64),
        "candidate_boundary_gaps": gaps,
    }


def generate_user_record(
    *,
    user_id: int,
    targets: Iterable[int],
    mask_dict: Mapping[int, Iterable[int]],
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    user_a3: np.ndarray,
    item_a3: np.ndarray,
    group_info: Mapping,
    candidate_k: int = CANDIDATE_K,
    protected_topk: int = PROTECTED_TOPK,
    promote_k: int = PROMOTE_K,
) -> ListRecord:
    state = prepare_user_state(
        user_id=user_id,
        mask_dict=mask_dict,
        user_a0=user_a0,
        item_a0=item_a0,
        user_a3=user_a3,
        item_a3=item_a3,
        group_info=group_info,
        candidate_k=candidate_k,
        protected_topk=protected_topk,
    )
    target_set = as_int_set(targets)
    # All candidates are outside A0 Top-20 and enter at the same boundary.
    # Their counterfactual metric effect therefore depends only on whether the
    # candidate is relevant. Cache the two possible values per user instead of
    # recomputing four ranking metrics for every candidate.
    utility_cache: dict[bool, float] = {}
    utility_values: list[float] = []
    for item in state["candidates"]:
        is_relevant = int(item) in target_set
        if is_relevant not in utility_cache:
            utility_cache[is_relevant] = compute_action_utility(
                state["base_top20"], int(item), target_set, promote_k=promote_k
            )
        utility_values.append(utility_cache[is_relevant])
    utilities = np.asarray(utility_values, dtype=np.float32)
    target_action = select_target_action(
        state["candidates"],
        utilities,
        state["candidate_a3_ranks"],
        state["candidate_boundary_gaps"],
    )
    return ListRecord(
        user_id=int(user_id),
        candidate_ids=np.asarray(state["candidates"], dtype=np.int64),
        candidate_features=np.asarray(state["features"], dtype=np.float32),
        candidate_utilities=utilities,
        candidate_a3_ranks=np.asarray(state["candidate_a3_ranks"], dtype=np.int64),
        candidate_boundary_gaps=np.asarray(
            state["candidate_boundary_gaps"], dtype=np.float32
        ),
        target_action=int(target_action),
        targets=np.asarray(sorted(target_set), dtype=np.int64),
        base_top20=np.asarray(state["base_top20"], dtype=np.int64),
        a3_top20=np.asarray(state["a3_top20"], dtype=np.int64),
        static_top20=np.asarray(state["static_top20"], dtype=np.int64),
    )


def _flatten_variable(arrays: Sequence[np.ndarray], dtype) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.zeros(len(arrays) + 1, dtype=np.int64)
    for index, array in enumerate(arrays):
        offsets[index + 1] = offsets[index] + len(array)
    if offsets[-1] == 0:
        flat = np.empty(0, dtype=dtype)
    else:
        flat = np.concatenate([np.asarray(array, dtype=dtype) for array in arrays])
    return flat, offsets


def save_user_list_dataset(path: str | Path, records: Sequence[ListRecord]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate_ids_flat, candidate_offsets = _flatten_variable(
        [record.candidate_ids for record in records], np.int64
    )
    utility_flat, _ = _flatten_variable(
        [record.candidate_utilities for record in records], np.float32
    )
    a3_rank_flat, _ = _flatten_variable(
        [record.candidate_a3_ranks for record in records], np.int64
    )
    gap_flat, _ = _flatten_variable(
        [record.candidate_boundary_gaps for record in records], np.float32
    )
    target_flat, target_offsets = _flatten_variable(
        [record.targets for record in records], np.int64
    )
    feature_offsets = candidate_offsets.copy()
    if candidate_offsets[-1] == 0:
        feature_flat = np.zeros((0, len(V12_FEATURE_NAMES)), dtype=np.float32)
    else:
        feature_flat = np.concatenate(
            [record.candidate_features for record in records], axis=0
        ).astype(np.float32)
    np.savez_compressed(
        path,
        user_ids=np.asarray([record.user_id for record in records], dtype=np.int64),
        candidate_offsets=candidate_offsets,
        candidate_ids_flat=candidate_ids_flat,
        candidate_features_flat=feature_flat,
        candidate_feature_offsets=feature_offsets,
        candidate_utilities_flat=utility_flat,
        candidate_a3_ranks_flat=a3_rank_flat,
        candidate_boundary_gaps_flat=gap_flat,
        target_actions=np.asarray(
            [record.target_action for record in records], dtype=np.int64
        ),
        target_offsets=target_offsets,
        targets_flat=target_flat,
        base_top20=np.stack([record.base_top20 for record in records]).astype(np.int64),
        a3_top20=np.stack([record.a3_top20 for record in records]).astype(np.int64),
        static_top20=np.stack([record.static_top20 for record in records]).astype(np.int64),
        feature_names=np.asarray(V12_FEATURE_NAMES),
    )


def load_user_list_dataset(path: str | Path) -> list[ListRecord]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as data:
        # Materialize each compressed array exactly once. Repeated indexing on
        # NpzFile would decompress the full array for every user record.
        user_ids = np.asarray(data["user_ids"], dtype=np.int64)
        candidate_offsets = np.asarray(data["candidate_offsets"], dtype=np.int64)
        target_offsets = np.asarray(data["target_offsets"], dtype=np.int64)
        candidate_ids_flat = np.asarray(data["candidate_ids_flat"], dtype=np.int64)
        candidate_features_flat = np.asarray(
            data["candidate_features_flat"], dtype=np.float32
        )
        candidate_utilities_flat = np.asarray(
            data["candidate_utilities_flat"], dtype=np.float32
        )
        candidate_a3_ranks_flat = np.asarray(
            data["candidate_a3_ranks_flat"], dtype=np.int64
        )
        candidate_boundary_gaps_flat = np.asarray(
            data["candidate_boundary_gaps_flat"], dtype=np.float32
        )
        target_actions = np.asarray(data["target_actions"], dtype=np.int64)
        targets_flat = np.asarray(data["targets_flat"], dtype=np.int64)
        base_top20 = np.asarray(data["base_top20"], dtype=np.int64)
        a3_top20 = np.asarray(data["a3_top20"], dtype=np.int64)
        static_top20 = np.asarray(data["static_top20"], dtype=np.int64)
        feature_names = tuple(str(x) for x in data["feature_names"].tolist())
        if feature_names != V12_FEATURE_NAMES:
            raise ValueError("Unexpected V1.2 feature order")

    records: list[ListRecord] = []
    for index, user_id in enumerate(user_ids):
        start, end = candidate_offsets[index : index + 2]
        t_start, t_end = target_offsets[index : index + 2]
        records.append(
            ListRecord(
                user_id=int(user_id),
                candidate_ids=candidate_ids_flat[start:end].copy(),
                candidate_features=candidate_features_flat[start:end].copy(),
                candidate_utilities=candidate_utilities_flat[start:end].copy(),
                candidate_a3_ranks=candidate_a3_ranks_flat[start:end].copy(),
                candidate_boundary_gaps=candidate_boundary_gaps_flat[start:end].copy(),
                target_action=int(target_actions[index]),
                targets=targets_flat[t_start:t_end].copy(),
                base_top20=base_top20[index].copy(),
                a3_top20=a3_top20[index].copy(),
                static_top20=static_top20[index].copy(),
            )
        )
    return records


def compute_feature_standardization(
    features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or features.shape[1] != len(V12_FEATURE_NAMES):
        raise ValueError("Feature matrix has an unexpected shape")
    if len(features) == 0:
        return (
            np.zeros(len(V12_FEATURE_NAMES), dtype=np.float32),
            np.ones(len(V12_FEATURE_NAMES), dtype=np.float32),
        )
    mean = features.mean(axis=0).astype(np.float32)
    std = features.std(axis=0).astype(np.float32)
    std[std < 1e-8] = 1.0
    return mean, std


def standardize_records(
    records: Sequence[ListRecord], mean: np.ndarray, std: np.ndarray
) -> list[ListRecord]:
    output: list[ListRecord] = []
    for record in records:
        output.append(
            ListRecord(
                user_id=record.user_id,
                candidate_ids=record.candidate_ids,
                candidate_features=(
                    (record.candidate_features - mean) / std
                ).astype(np.float32),
                candidate_utilities=record.candidate_utilities,
                candidate_a3_ranks=record.candidate_a3_ranks,
                candidate_boundary_gaps=record.candidate_boundary_gaps,
                target_action=record.target_action,
                targets=record.targets,
                base_top20=record.base_top20,
                a3_top20=record.a3_top20,
                static_top20=record.static_top20,
            )
        )
    return output


def pad_list_records(records: Sequence[ListRecord]) -> dict[str, torch.Tensor | list]:
    if not records:
        raise ValueError("Cannot collate an empty batch")
    max_candidates = max(1, max(len(record.candidate_ids) for record in records))
    batch_size = len(records)
    feature_dim = len(V12_FEATURE_NAMES)
    candidate_features = np.zeros(
        (batch_size, max_candidates, feature_dim), dtype=np.float32
    )
    candidate_mask = np.zeros((batch_size, max_candidates), dtype=bool)
    candidate_ids = np.full((batch_size, max_candidates), -1, dtype=np.int64)
    for row, record in enumerate(records):
        count = len(record.candidate_ids)
        if count:
            candidate_features[row, :count] = record.candidate_features
            candidate_mask[row, :count] = True
            candidate_ids[row, :count] = record.candidate_ids
    action_mask = np.zeros((batch_size, max_candidates + 1), dtype=bool)
    action_mask[:, 0] = True
    action_mask[:, 1:] = candidate_mask
    targets = np.asarray([record.target_action for record in records], dtype=np.int64)
    if np.any(targets >= action_mask.shape[1]):
        raise ValueError("Target action exceeds padded action count")
    return {
        "candidate_features": torch.from_numpy(candidate_features),
        "candidate_mask": torch.from_numpy(candidate_mask),
        "candidate_ids": torch.from_numpy(candidate_ids),
        "action_mask": torch.from_numpy(action_mask),
        "target_actions": torch.from_numpy(targets),
        "records": list(records),
    }


def masked_mean_max(
    encoded: torch.Tensor, candidate_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    mask = candidate_mask.unsqueeze(-1)
    count = mask.sum(dim=1).clamp_min(1).to(encoded.dtype)
    mean = (encoded * mask.to(encoded.dtype)).sum(dim=1) / count
    negative_inf = torch.tensor(
        float("-inf"), dtype=encoded.dtype, device=encoded.device
    )
    maximum = encoded.masked_fill(~mask, negative_inf).max(dim=1).values
    empty = ~candidate_mask.any(dim=1)
    if empty.any():
        mean = mean.clone()
        maximum = maximum.clone()
        mean[empty] = 0.0
        maximum[empty] = 0.0
    return mean, maximum


class NoOpAwareListwiseRouter(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        embedding_dim: int = 32,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.embedding_dim = int(embedding_dim)
        self.dropout = float(dropout)
        self.candidate_encoder = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.embedding_dim),
            nn.GELU(),
        )
        context_dim = 2 * self.embedding_dim
        self.candidate_scorer = nn.Sequential(
            nn.Linear(self.embedding_dim + context_dim, self.embedding_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.embedding_dim, 1),
        )
        self.noop_scorer = nn.Sequential(
            nn.Linear(context_dim, self.embedding_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.embedding_dim, 1),
        )

    def forward(
        self, candidate_features: torch.Tensor, candidate_mask: torch.Tensor
    ) -> torch.Tensor:
        encoded = self.candidate_encoder(candidate_features)
        mean, maximum = masked_mean_max(encoded, candidate_mask)
        context = torch.cat([mean, maximum], dim=-1)
        expanded_context = context.unsqueeze(1).expand(
            -1, encoded.shape[1], -1
        )
        candidate_logits = self.candidate_scorer(
            torch.cat([encoded, expanded_context], dim=-1)
        ).squeeze(-1)
        candidate_logits = candidate_logits.masked_fill(
            ~candidate_mask, float("-inf")
        )
        noop_logit = self.noop_scorer(context)
        return torch.cat([noop_logit, candidate_logits], dim=1)


def choose_action(
    action_logits: torch.Tensor,
    action_mask: torch.Tensor,
    no_op_bias: float,
) -> torch.Tensor:
    adjusted = action_logits.clone()
    adjusted[:, 0] = adjusted[:, 0] + float(no_op_bias)
    adjusted = adjusted.masked_fill(~action_mask, float("-inf"))
    return torch.argmax(adjusted, dim=1)


def compute_intervention_weight(target_actions: np.ndarray) -> float:
    targets = np.asarray(target_actions, dtype=np.int64)
    intervention = int(np.sum(targets != NO_OP_ACTION))
    noop = int(np.sum(targets == NO_OP_ACTION))
    if intervention == 0 or noop == 0:
        return 1.0
    return float(math.sqrt(noop / intervention))


def action_margin_loss(
    logits: torch.Tensor,
    action_mask: torch.Tensor,
    target_actions: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    masked = logits.masked_fill(~action_mask, float("-inf"))
    target_scores = masked.gather(1, target_actions.unsqueeze(1)).squeeze(1)
    competitor = masked.clone()
    competitor.scatter_(1, target_actions.unsqueeze(1), float("-inf"))
    competitor_scores = competitor.max(dim=1).values
    no_competitor = ~torch.isfinite(competitor_scores)
    competitor_scores = torch.where(
        no_competitor, target_scores.detach(), competitor_scores
    )
    losses = F.softplus(float(margin) - (target_scores - competitor_scores))
    losses = torch.where(no_competitor, torch.zeros_like(losses), losses)
    return losses.mean()


def compute_listwise_objective(
    logits: torch.Tensor,
    action_mask: torch.Tensor,
    target_actions: torch.Tensor,
    *,
    intervention_weight: float,
    margin: float,
    margin_weight: float,
) -> dict[str, torch.Tensor]:
    masked = logits.masked_fill(~action_mask, float("-inf"))
    per_user = F.cross_entropy(masked, target_actions, reduction="none")
    weights = torch.ones_like(per_user)
    weights[target_actions != NO_OP_ACTION] = float(intervention_weight)
    choice = (per_user * weights).sum() / weights.sum().clamp_min(1.0)
    margin_loss = action_margin_loss(
        masked, action_mask, target_actions, margin=float(margin)
    )
    total = choice + float(margin_weight) * margin_loss
    return {"total": total, "choice": choice, "margin": margin_loss}


def records_feature_matrix(records: Sequence[ListRecord]) -> np.ndarray:
    arrays = [record.candidate_features for record in records if len(record.candidate_ids)]
    if not arrays:
        return np.zeros((0, len(V12_FEATURE_NAMES)), dtype=np.float32)
    return np.concatenate(arrays, axis=0).astype(np.float32)


def relative_comparison(
    method: Mapping[str, float], baseline: Mapping[str, float]
) -> dict:
    output = {}
    values = []
    for key in METRIC_KEYS:
        base = float(baseline[key])
        delta = float(method[key]) - base
        relative = None if abs(base) < 1e-12 else 100.0 * delta / base
        output[key] = {
            "absolute_delta": delta,
            "relative_delta_percent": relative,
        }
        if relative is not None:
            values.append(relative)
    output["average_relative_delta_percent"] = (
        None if not values else float(np.mean(values))
    )
    return output
