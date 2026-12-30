#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
C²DRec Stage-2: Average-KD vs relative-confidence conditional KD.

This is a controlled proof-of-concept experiment. It does not modify MITRec.
Both students:
  * start from the same frozen A0 embedding snapshot;
  * learn a single deployable residual user/item embedding model;
  * use the same training interactions and hard-union negatives;
  * differ only in the distillation target.

Average-KD:
    every sample learns the average normalized teacher margin.

C²DRec conditional KD:
    consensus   -> average teacher margin
    A0-dominant -> A0 teacher margin
    A3-dominant -> A3 teacher margin
    uncertain   -> BPR only, no teacher imitation

Validation is used for checkpoint selection. Test targets are never loaded by
this script. The experiment is intentionally lightweight; shared/complementary
representation decomposition is Stage-3 and should only be added if this
conditional-KD ablation is positive.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

METRICS = ("recall@10", "recall@20", "ndcg@10", "ndcg@20")
STATE_NAMES = ("consensus", "a0_dominant", "a3_dominant", "uncertain")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def discover_embedding_path(project_root: Path, dataset: str, seed: int, key: str) -> str:
    patterns = (
        f"**/{dataset}/**/*seed{seed}*.log",
        f"**/{dataset}/seed{seed}/*.log",
        f"**/*{dataset}*seed{seed}*.log",
    )
    regex = re.compile(rf"^\s*{re.escape(key)}\s*=\s*(.+?)\s*$")
    seen: set[Path] = set()
    for pattern in patterns:
        for path in project_root.glob(pattern):
            if path in seen or not path.is_file():
                continue
            seen.add(path)
            try:
                lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
            except OSError:
                continue
            for line in lines:
                match = regex.match(line)
                if not match:
                    continue
                candidate = match.group(1).strip().strip("'\"")
                resolved = Path(candidate)
                if not resolved.is_absolute():
                    resolved = project_root / resolved
                if resolved.exists():
                    return str(resolved.resolve())
    raise FileNotFoundError(f"Could not auto-discover {key}. Pass --{key} explicitly.")


def robust_zero_scale(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 1.0
    median_abs = float(np.median(np.abs(finite)))
    p75_abs = float(np.quantile(np.abs(finite), 0.75))
    std = float(np.std(finite))
    scale = median_abs if median_abs > 1e-8 else p75_abs
    scale = scale if scale > 1e-8 else std
    return float(max(scale, 1e-8))


def classify_relative_states(z0: np.ndarray, z3: np.ndarray, delta: float) -> np.ndarray:
    z0 = np.asarray(z0, dtype=np.float64)
    z3 = np.asarray(z3, dtype=np.float64)
    if z0.shape != z3.shape:
        raise ValueError("z0 and z3 must have identical shapes")
    if delta <= 0:
        raise ValueError("delta must be positive")

    reliable0 = z0 > 0.0
    reliable3 = z3 > 0.0
    gap = z0 - z3

    states = np.full(z0.shape, 3, dtype=np.int64)
    consensus = reliable0 & reliable3 & (np.abs(gap) < delta)
    a0_dominant = reliable0 & (gap >= delta)
    a3_dominant = reliable3 & (gap <= -delta)
    states[consensus] = 0
    states[a0_dominant] = 1
    states[a3_dominant] = 2
    return states


def build_forbidden_sets(
    train_user_items_dict: Mapping[int, Iterable[int]],
    num_users: int,
) -> list[set[int]]:
    return [set(int(x) for x in train_user_items_dict.get(u, [])) for u in range(num_users)]


def sample_unseen_pool(
    users: np.ndarray,
    num_items: int,
    forbidden: Sequence[set[int]],
    pool_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    users = np.asarray(users, dtype=np.int64)
    out = rng.integers(0, num_items, size=(users.size, pool_size), dtype=np.int64)
    for row, user_id in enumerate(users.tolist()):
        blocked = forbidden[user_id]
        if len(blocked) >= num_items:
            raise RuntimeError(f"user {user_id} has no unseen training item")
        for col in range(pool_size):
            candidate = int(out[row, col])
            attempts = 0
            while candidate in blocked:
                candidate = int(rng.integers(0, num_items))
                attempts += 1
                if attempts > 10000:
                    raise RuntimeError(f"negative sampling failed for user {user_id}")
            out[row, col] = candidate
    return out


@dataclass
class DistillationSamples:
    users: np.ndarray
    positives: np.ndarray
    negatives: np.ndarray
    z0: np.ndarray
    z3: np.ndarray
    states: np.ndarray
    scale0: float
    scale3: float


def build_hard_union_samples(
    train_edges: np.ndarray,
    train_user_items_dict: Mapping[int, Iterable[int]],
    num_users: int,
    num_items: int,
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    user_a3: np.ndarray,
    item_a3: np.ndarray,
    max_samples: int,
    pool_size: int,
    chunk_size: int,
    seed: int,
    delta: float,
) -> DistillationSamples:
    train_edges = np.asarray(train_edges, dtype=np.int64)
    rng = np.random.default_rng(seed)
    sample_count = min(int(max_samples), int(train_edges.shape[0]))
    selected = rng.choice(train_edges.shape[0], size=sample_count, replace=False)
    sampled = train_edges[selected]
    users = sampled[:, 0]
    positives = sampled[:, 1]

    forbidden = build_forbidden_sets(train_user_items_dict, num_users)
    candidate_pool = sample_unseen_pool(
        users, num_items, forbidden, pool_size, rng
    )

    negatives = np.empty(sample_count, dtype=np.int64)
    margin0 = np.empty(sample_count, dtype=np.float32)
    margin3 = np.empty(sample_count, dtype=np.float32)

    for start in range(0, sample_count, chunk_size):
        end = min(start + chunk_size, sample_count)
        u = users[start:end]
        p = positives[start:end]
        pool = candidate_pool[start:end]

        ua0 = user_a0[u].astype(np.float32, copy=False)
        ua3 = user_a3[u].astype(np.float32, copy=False)
        pos0 = np.sum(ua0 * item_a0[p], axis=1)
        pos3 = np.sum(ua3 * item_a3[p], axis=1)
        neg0_scores = np.einsum("bd,bkd->bk", ua0, item_a0[pool], optimize=True)
        neg3_scores = np.einsum("bd,bkd->bk", ua3, item_a3[pool], optimize=True)

        mean0 = neg0_scores.mean(axis=1, keepdims=True)
        mean3 = neg3_scores.mean(axis=1, keepdims=True)
        std0 = np.maximum(neg0_scores.std(axis=1, keepdims=True), 1e-6)
        std3 = np.maximum(neg3_scores.std(axis=1, keepdims=True), 1e-6)
        union_score = np.maximum(
            (neg0_scores - mean0) / std0,
            (neg3_scores - mean3) / std3,
        )
        idx = np.argmax(union_score, axis=1)
        rows = np.arange(end - start)
        chosen = pool[rows, idx]
        negatives[start:end] = chosen
        margin0[start:end] = pos0 - neg0_scores[rows, idx]
        margin3[start:end] = pos3 - neg3_scores[rows, idx]

        if end % max(chunk_size * 10, 1) == 0 or end == sample_count:
            print(f"C2DREC_SAMPLE_PROGRESS = {end}/{sample_count}", flush=True)

    scale0 = robust_zero_scale(margin0)
    scale3 = robust_zero_scale(margin3)
    z0 = (margin0 / scale0).astype(np.float32)
    z3 = (margin3 / scale3).astype(np.float32)
    states = classify_relative_states(z0, z3, delta).astype(np.int64)
    return DistillationSamples(
        users=users,
        positives=positives,
        negatives=negatives,
        z0=z0,
        z3=z3,
        states=states,
        scale0=scale0,
        scale3=scale3,
    )


class ResidualEmbeddingStudent(nn.Module):
    """Single deployable student initialized exactly at A0 embeddings."""

    def __init__(self, user_base: np.ndarray, item_base: np.ndarray):
        super().__init__()
        user_tensor = torch.as_tensor(user_base, dtype=torch.float32)
        item_tensor = torch.as_tensor(item_base, dtype=torch.float32)
        self.register_buffer("user_base", user_tensor)
        self.register_buffer("item_base", item_tensor)
        self.user_delta = nn.Parameter(torch.zeros_like(user_tensor))
        self.item_delta = nn.Parameter(torch.zeros_like(item_tensor))

    def margin(self, users: torch.Tensor, positives: torch.Tensor, negatives: torch.Tensor) -> torch.Tensor:
        u = self.user_base[users] + self.user_delta[users]
        p = self.item_base[positives] + self.item_delta[positives]
        n = self.item_base[negatives] + self.item_delta[negatives]
        return (u * p).sum(dim=-1) - (u * n).sum(dim=-1)

    def selected_anchor(
        self,
        users: torch.Tensor,
        positives: torch.Tensor,
        negatives: torch.Tensor,
    ) -> torch.Tensor:
        return (
            self.user_delta[users].pow(2).mean()
            + self.item_delta[positives].pow(2).mean()
            + self.item_delta[negatives].pow(2).mean()
        ) / 3.0

    def full_embeddings(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.user_base + self.user_delta, self.item_base + self.item_delta


def balanced_score(metrics: Mapping[str, float]) -> float:
    values = [max(float(metrics[key]), 1e-15) for key in METRICS]
    return float(np.prod(values) ** (1.0 / len(values)))


def ndcg_single_ranking(ranking: Sequence[int], targets: set[int], k: int) -> float:
    if not targets:
        return 0.0
    dcg = 0.0
    for rank, item in enumerate(list(ranking)[:k]):
        if int(item) in targets:
            dcg += 1.0 / math.log2(rank + 2.0)
    ideal_len = min(len(targets), k)
    idcg = sum(1.0 / math.log2(rank + 2.0) for rank in range(ideal_len))
    return 0.0 if idcg <= 0 else float(dcg / idcg)


@torch.no_grad()
def evaluate_embeddings(
    user_embeddings: torch.Tensor,
    item_embeddings: torch.Tensor,
    valid_user_items_dict: Mapping[int, Iterable[int]],
    valid_mask_user_items_dict: Mapping[int, Iterable[int]],
    device: torch.device,
    batch_size: int,
) -> dict[str, float]:
    user_embeddings = user_embeddings.to(device)
    item_embeddings = item_embeddings.to(device)
    user_ids = [
        int(u) for u, items in valid_user_items_dict.items()
        if len(set(int(x) for x in items)) > 0
    ]
    sums = {key: 0.0 for key in METRICS}

    for start in range(0, len(user_ids), batch_size):
        batch_users = user_ids[start:start + batch_size]
        uid = torch.tensor(batch_users, dtype=torch.long, device=device)
        scores = user_embeddings[uid] @ item_embeddings.T
        for row, user_id in enumerate(batch_users):
            masked = list(set(int(x) for x in valid_mask_user_items_dict.get(user_id, [])))
            if masked:
                idx = torch.tensor(masked, dtype=torch.long, device=device)
                scores[row, idx] = -torch.inf
        top20 = torch.topk(scores, k=min(20, scores.size(1)), dim=1).indices.cpu().numpy()

        for row, user_id in enumerate(batch_users):
            targets = set(int(x) for x in valid_user_items_dict.get(user_id, []))
            ranking = top20[row].tolist()
            for k in (10, 20):
                rec = ranking[:k]
                hits = sum(1 for item in rec if int(item) in targets)
                sums[f"recall@{k}"] += hits / max(len(targets), 1)
                sums[f"ndcg@{k}"] += ndcg_single_ranking(rec, targets, k)

    denom = max(len(user_ids), 1)
    metrics = {key: float(value / denom) for key, value in sums.items()}
    metrics["balanced_score"] = balanced_score(metrics)
    metrics["users"] = len(user_ids)
    return metrics


def state_distribution(states: np.ndarray) -> dict[str, Any]:
    total = max(int(states.size), 1)
    result = {
        name: {
            "count": int(np.sum(states == state_id)),
            "rate": float(np.mean(states == state_id)),
        }
        for state_id, name in enumerate(STATE_NAMES)
    }
    result["total"] = total
    return result


def conditional_kd_loss(
    student_z: torch.Tensor,
    z0: torch.Tensor,
    z3: torch.Tensor,
    states: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    targets = {
        0: 0.5 * (z0 + z3),
        1: z0,
        2: z3,
    }
    losses: list[torch.Tensor] = []
    diagnostics: dict[str, float] = {}
    zero = student_z.sum() * 0.0
    for state_id, name in enumerate(STATE_NAMES[:3]):
        mask = states == state_id
        if bool(mask.any()):
            value = F.smooth_l1_loss(student_z[mask], targets[state_id][mask])
            losses.append(value)
            diagnostics[name] = float(value.detach().cpu())
        else:
            diagnostics[name] = 0.0
    total = torch.stack(losses).mean() if losses else zero
    diagnostics["uncertain_skipped"] = float((states == 3).float().mean().detach().cpu())
    return total, diagnostics


def average_kd_loss(student_z: torch.Tensor, z0: torch.Tensor, z3: torch.Tensor) -> torch.Tensor:
    return F.smooth_l1_loss(student_z, 0.5 * (z0 + z3))


@torch.no_grad()
def heldout_state_diagnostics(
    model: ResidualEmbeddingStudent,
    dataset: TensorDataset,
    indices: np.ndarray,
    scale0: float,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    loader = DataLoader(torch.utils.data.Subset(dataset, indices.tolist()), batch_size=batch_size, shuffle=False)
    accum = {
        name: {"count": 0, "positive_margin": 0, "abs_error_sum": 0.0}
        for name in STATE_NAMES
    }
    model.eval()
    for users, pos, neg, z0, z3, states in loader:
        users, pos, neg = users.to(device), pos.to(device), neg.to(device)
        z0, z3, states = z0.to(device), z3.to(device), states.to(device)
        margin = model.margin(users, pos, neg)
        student_z = margin / scale0
        target = 0.5 * (z0 + z3)
        target = torch.where(states == 1, z0, target)
        target = torch.where(states == 2, z3, target)
        for state_id, name in enumerate(STATE_NAMES):
            mask = states == state_id
            count = int(mask.sum().item())
            if count == 0:
                continue
            accum[name]["count"] += count
            accum[name]["positive_margin"] += int((margin[mask] > 0).sum().item())
            accum[name]["abs_error_sum"] += float(torch.abs(student_z[mask] - target[mask]).sum().item())
    out: dict[str, Any] = {}
    for name, row in accum.items():
        count = row["count"]
        out[name] = {
            "count": count,
            "positive_margin_rate": None if count == 0 else row["positive_margin"] / count,
            "mean_abs_target_error": None if count == 0 else row["abs_error_sum"] / count,
        }
    return out


def train_one_method(
    method: str,
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    dataset: TensorDataset,
    train_indices: np.ndarray,
    holdout_indices: np.ndarray,
    valid_user_items_dict: Mapping[int, Iterable[int]],
    valid_mask_user_items_dict: Mapping[int, Iterable[int]],
    scale0: float,
    device: torch.device,
    epochs: int,
    batch_size: int,
    eval_batch_size: int,
    lr: float,
    kd_weight: float,
    anchor_weight: float,
    patience: int,
    seed: int,
) -> tuple[ResidualEmbeddingStudent, dict[str, Any]]:
    if method not in {"average_kd", "c2drec"}:
        raise ValueError(f"unknown method: {method}")
    set_seed(seed)
    model = ResidualEmbeddingStudent(user_a0, item_a0).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        torch.utils.data.Subset(dataset, train_indices.tolist()),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    with torch.no_grad():
        initial_user, initial_item = model.full_embeddings()
        initial_metrics = evaluate_embeddings(
            initial_user, initial_item,
            valid_user_items_dict, valid_mask_user_items_dict,
            device, eval_batch_size,
        )

    best_score = -float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_metrics: dict[str, float] | None = None
    patience_count = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = bpr_sum = kd_sum = anchor_sum = 0.0
        batches = 0
        for users, pos, neg, z0, z3, states in train_loader:
            users, pos, neg = users.to(device), pos.to(device), neg.to(device)
            z0, z3, states = z0.to(device), z3.to(device), states.to(device)
            margin = model.margin(users, pos, neg)
            bpr = F.softplus(-margin).mean()
            student_z = margin / scale0
            if method == "average_kd":
                kd = average_kd_loss(student_z, z0, z3)
            else:
                kd, _ = conditional_kd_loss(student_z, z0, z3, states)
            anchor = model.selected_anchor(users, pos, neg)
            loss = bpr + kd_weight * kd + anchor_weight * anchor
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"non-finite loss in {method} epoch {epoch}")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            loss_sum += float(loss.detach().cpu())
            bpr_sum += float(bpr.detach().cpu())
            kd_sum += float(kd.detach().cpu())
            anchor_sum += float(anchor.detach().cpu())
            batches += 1

        model.eval()
        with torch.no_grad():
            user_emb, item_emb = model.full_embeddings()
            metrics = evaluate_embeddings(
                user_emb, item_emb,
                valid_user_items_dict, valid_mask_user_items_dict,
                device, eval_batch_size,
            )
        row = {
            "method": method,
            "epoch": epoch,
            "train_total": loss_sum / max(batches, 1),
            "train_bpr": bpr_sum / max(batches, 1),
            "train_kd": kd_sum / max(batches, 1),
            "train_anchor": anchor_sum / max(batches, 1),
            **metrics,
        }
        history.append(row)
        print(f"C2DREC_STAGE2_EPOCH = {json.dumps(row, ensure_ascii=False)}", flush=True)

        score = float(metrics["balanced_score"])
        if score > best_score + 1e-12:
            best_score = score
            best_epoch = epoch
            best_metrics = copy.deepcopy(metrics)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                break

    if best_state is None or best_metrics is None:
        raise RuntimeError(f"no valid checkpoint for {method}")
    model.load_state_dict(best_state)
    diagnostics = heldout_state_diagnostics(
        model, dataset, holdout_indices, scale0, device, batch_size
    )
    summary = {
        "method": method,
        "initial_metrics": initial_metrics,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "heldout_state_diagnostics": diagnostics,
        "history": history,
    }
    return model, summary


def metric_delta(method: Mapping[str, float], baseline: Mapping[str, float]) -> dict[str, float]:
    return {key: float(method[key] - baseline[key]) for key in (*METRICS, "balanced_score")}


def run_selftest() -> None:
    z0 = np.array([1.0, 1.5, 0.4, -0.2])
    z3 = np.array([1.05, 0.8, 1.2, -0.1])
    states = classify_relative_states(z0, z3, 0.25)
    assert states.tolist() == [0, 1, 2, 3]

    users = np.array([0, 1], dtype=np.int64)
    positives = np.array([0, 1], dtype=np.int64)
    forbidden = [{0}, {1}]
    pool = sample_unseen_pool(users, 5, forbidden, 4, np.random.default_rng(1))
    assert pool.shape == (2, 4)
    assert all(int(x) not in forbidden[0] for x in pool[0])
    assert all(int(x) not in forbidden[1] for x in pool[1])

    user = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    item = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float32)
    model = ResidualEmbeddingStudent(user, item)
    m = model.margin(
        torch.tensor([0]), torch.tensor([0]), torch.tensor([2])
    )
    assert torch.allclose(m, torch.tensor([2.0]))

    student_z = torch.tensor([0.0, 0.0, 0.0, 0.0], requires_grad=True)
    loss, _ = conditional_kd_loss(
        student_z,
        torch.tensor(z0, dtype=torch.float32),
        torch.tensor(z3, dtype=torch.float32),
        torch.tensor(states, dtype=torch.long),
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert student_z.grad is not None
    print("C2DREC_STAGE2_SELFTEST = PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("selftest", "smoke", "formal"), default="smoke")
    parser.add_argument("--dataset", default="sports", choices=("sports", "clothing", "baby"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--a0_path", default=None)
    parser.add_argument("--a3_path", default=None)
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--delta", type=float, default=0.25)
    parser.add_argument("--pool_size", type=int, default=64)
    parser.add_argument("--chunk_size", type=int, default=512)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--kd_weight", type=float, default=0.20)
    parser.add_argument("--anchor_weight", type=float, default=1e-4)
    parser.add_argument("--holdout_rate", type=float, default=0.20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--output_dir", default="formal_c2drec_stage2_results")
    args = parser.parse_args()

    if args.mode == "selftest":
        run_selftest()
        return

    mode_defaults = {
        "smoke": {"max_samples": 5000, "epochs": 2},
        "formal": {"max_samples": 30000, "epochs": 15},
    }
    max_samples = args.max_samples or mode_defaults[args.mode]["max_samples"]
    epochs = args.epochs or mode_defaults[args.mode]["epochs"]
    if not 0.0 < args.holdout_rate < 0.5:
        raise ValueError("--holdout_rate must be between 0 and 0.5")

    set_seed(args.seed)
    project_root = Path(args.project_root).resolve()
    a0_path = args.a0_path or discover_embedding_path(project_root, args.dataset, args.seed, "a0_path")
    a3_path = args.a3_path or discover_embedding_path(project_root, args.dataset, args.seed, "a3_path")

    # Deferred project imports let --mode selftest run without DGL/project data.
    from MITRec.load_data import load_data
    from formal_dynamic_gate_fusion_v4_complementary import load_embeddings

    print("=" * 100)
    print("C²DRec Stage-2: Average-KD vs Relative-Confidence Conditional KD")
    print("=" * 100)
    print("mode =", args.mode)
    print("dataset =", args.dataset)
    print("seed =", args.seed)
    print("a0_path =", a0_path)
    print("a3_path =", a3_path)
    print("VALIDATION FOR CHECKPOINT SELECTION; TEST TARGETS ARE NOT USED.", flush=True)

    user_a0, item_a0 = load_embeddings(a0_path)
    user_a3, item_a3 = load_embeddings(a3_path)
    user_a0 = np.asarray(user_a0, dtype=np.float32)
    item_a0 = np.asarray(item_a0, dtype=np.float32)
    user_a3 = np.asarray(user_a3, dtype=np.float32)
    item_a3 = np.asarray(item_a3, dtype=np.float32)

    (
        train_edges,
        _valid_edges,
        _test_edges,
        train_user_items_dict,
        _train_mask_user_items_dict,
        valid_user_items_dict,
        valid_mask_user_items_dict,
        _test_user_items_dict,
        _test_mask_user_items_dict,
        num_users,
        num_items,
        _v_feat,
        _t_feat,
    ) = load_data(args.dataset)

    if user_a0.shape != user_a3.shape or item_a0.shape != item_a3.shape:
        raise ValueError("A0/A3 embedding shapes differ")
    if user_a0.shape[0] != num_users or item_a0.shape[0] != num_items:
        raise ValueError("embedding and dataset user/item counts do not match")

    samples = build_hard_union_samples(
        np.asarray(train_edges, dtype=np.int64),
        train_user_items_dict,
        num_users,
        num_items,
        user_a0,
        item_a0,
        user_a3,
        item_a3,
        max_samples=max_samples,
        pool_size=args.pool_size,
        chunk_size=args.chunk_size,
        seed=args.seed,
        delta=args.delta,
    )
    print("C2DREC_STAGE2_STATE_DISTRIBUTION =", json.dumps(state_distribution(samples.states), ensure_ascii=False), flush=True)
    print("C2DREC_STAGE2_SCALES =", {"scale0": samples.scale0, "scale3": samples.scale3}, flush=True)

    dataset = TensorDataset(
        torch.from_numpy(samples.users).long(),
        torch.from_numpy(samples.positives).long(),
        torch.from_numpy(samples.negatives).long(),
        torch.from_numpy(samples.z0).float(),
        torch.from_numpy(samples.z3).float(),
        torch.from_numpy(samples.states).long(),
    )
    rng = np.random.default_rng(args.seed + 1009)
    order = rng.permutation(len(dataset))
    holdout_count = max(1, int(round(len(dataset) * args.holdout_rate)))
    holdout_indices = order[:holdout_count]
    train_indices = order[holdout_count:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device =", device)
    common = dict(
        user_a0=user_a0,
        item_a0=item_a0,
        dataset=dataset,
        train_indices=train_indices,
        holdout_indices=holdout_indices,
        valid_user_items_dict=valid_user_items_dict,
        valid_mask_user_items_dict=valid_mask_user_items_dict,
        scale0=samples.scale0,
        device=device,
        epochs=epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        lr=args.lr,
        kd_weight=args.kd_weight,
        anchor_weight=args.anchor_weight,
        patience=args.patience,
        seed=args.seed,
    )

    avg_model, avg_summary = train_one_method(method="average_kd", **common)
    c2d_model, c2d_summary = train_one_method(method="c2drec", **common)

    avg_metrics = avg_summary["best_metrics"]
    c2d_metrics = c2d_summary["best_metrics"]
    delta_metrics = metric_delta(c2d_metrics, avg_metrics)
    checks = {
        "balanced_above_average_kd": c2d_metrics["balanced_score"] > avg_metrics["balanced_score"] + 1e-12,
        "at_least_three_metrics_not_below_average_kd": sum(
            c2d_metrics[key] >= avg_metrics[key] - 1e-12 for key in METRICS
        ) >= 3,
        "a3_dominant_state_present": int(np.sum(samples.states == 2)) >= 500,
        "a0_dominant_state_present": int(np.sum(samples.states == 1)) >= 500,
    }
    decision = {
        "checks": checks,
        "passed_all": bool(all(checks.values())),
        "next_step": (
            "Proceed to Stage-3 shared/complementary representation decomposition."
            if all(checks.values())
            else "Do not add representation decomposition yet; inspect KD weighting and held-out state diagnostics."
        ),
    }

    result = {
        "mode": args.mode,
        "dataset": args.dataset,
        "seed": args.seed,
        "a0_path": a0_path,
        "a3_path": a3_path,
        "config": {
            "delta": args.delta,
            "pool_size": args.pool_size,
            "max_samples": max_samples,
            "epochs": epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "kd_weight": args.kd_weight,
            "anchor_weight": args.anchor_weight,
            "holdout_rate": args.holdout_rate,
        },
        "state_distribution": state_distribution(samples.states),
        "teacher_scales": {"a0": samples.scale0, "a3": samples.scale3},
        "average_kd": avg_summary,
        "c2drec": c2d_summary,
        "c2drec_minus_average_kd": delta_metrics,
        "decision": decision,
    }

    out_dir = Path(args.output_dir) / args.dataset / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / f"c2drec_stage2_{args.mode}.json"
    model_path = out_dir / f"c2drec_stage2_{args.mode}_student.pt"
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    torch.save(
        {
            "model_state_dict": {k: v.detach().cpu() for k, v in c2d_model.state_dict().items()},
            "user_base": user_a0,
            "item_base": item_a0,
            "config": result["config"],
            "best_metrics": c2d_metrics,
        },
        model_path,
    )

    print("AVERAGE_KD_BEST =", json.dumps(avg_summary, ensure_ascii=False), flush=True)
    print("C2DREC_BEST =", json.dumps(c2d_summary, ensure_ascii=False), flush=True)
    print("C2DREC_MINUS_AVERAGE_KD =", json.dumps(delta_metrics, ensure_ascii=False), flush=True)
    print("C2DREC_STAGE2_DECISION =", json.dumps(decision, ensure_ascii=False), flush=True)
    print("RESULT_SAVED =", str(result_path), flush=True)
    print("MODEL_SAVED =", str(model_path), flush=True)


if __name__ == "__main__":
    main()
