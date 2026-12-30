#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Candidate-level residual soft gate for A0/A3 score fusion.

Workflow:
1. Freeze the exported A0 and A3 user/item embeddings.
2. Train a small gate on train interactions with hard negative sampling.
3. Select the best gate epoch on validation metrics only.
4. Evaluate test metrics once after the best epoch is fixed.
5. At inference, rerank the union of A0/A3 top-N candidates.

This is a development script. Do not tune it using test results.
"""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from MITRec.load_data import load_data


METRICS = ("recall@10", "recall@20", "ndcg@10", "ndcg@20")

CONFIGS = {
    "sports": {
        "a0": Path("results_fusion/A0/best_embeddings.npz"),
        "a3": Path("results_fusion/A3/best_embeddings.npz"),
        "base_alpha": 0.40,
        "default_num_negs": 20,
    },
    "clothing": {
        "a0": Path("results_fusion/clothing/A0/best_embeddings.npz"),
        "a3": Path("results_fusion/clothing/A3/best_embeddings.npz"),
        "base_alpha": 0.45,
        "default_num_negs": 20,
    },
    "baby": {
        "a0": Path("results_fusion/baby/A0/best_embeddings.npz"),
        "a3": Path("results_fusion/baby/A3/best_embeddings.npz"),
        "base_alpha": 0.55,
        "default_num_negs": 20,
    },
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_items(mapping, user_id: int) -> np.ndarray:
    if isinstance(mapping, dict):
        value = mapping.get(user_id, mapping.get(str(user_id), []))
    else:
        value = mapping[user_id] if 0 <= user_id < len(mapping) else []

    if value is None:
        return np.empty(0, dtype=np.int64)

    return np.asarray(list(value), dtype=np.int64)


def get_users(user_items_dict) -> np.ndarray:
    if isinstance(user_items_dict, dict):
        users = [
            int(user_id)
            for user_id, items in user_items_dict.items()
            if items is not None and len(items) > 0
        ]
    else:
        users = [
            user_id
            for user_id, items in enumerate(user_items_dict)
            if items is not None and len(items) > 0
        ]
    return np.asarray(sorted(users), dtype=np.int64)


def mask_seen_items(
    score_matrix: np.ndarray,
    users: np.ndarray,
    mask_user_items_dict,
) -> None:
    item_count = score_matrix.shape[1]

    for row, user_id in enumerate(users):
        masked_items = get_items(mask_user_items_dict, int(user_id))
        if masked_items.size == 0:
            continue

        masked_items = masked_items[
            (masked_items >= 0) & (masked_items < item_count)
        ]
        score_matrix[row, masked_items] = -np.inf


def topk_indices(score_matrix: np.ndarray, k: int) -> np.ndarray:
    if score_matrix.shape[1] < k:
        raise ValueError(
            f"item count {score_matrix.shape[1]} is smaller than k={k}"
        )

    candidates = np.argpartition(score_matrix, -k, axis=1)[:, -k:]
    candidate_scores = np.take_along_axis(score_matrix, candidates, axis=1)
    order = np.argsort(-candidate_scores, axis=1)
    return np.take_along_axis(candidates, order, axis=1)


def per_user_metrics(
    top20_items: np.ndarray,
    users: np.ndarray,
    ground_truth_dict,
) -> np.ndarray:
    results = np.zeros((len(users), 4), dtype=np.float64)
    discount10 = 1.0 / np.log2(np.arange(2, 12))
    discount20 = 1.0 / np.log2(np.arange(2, 22))

    for row, user_id in enumerate(users):
        truth = get_items(ground_truth_dict, int(user_id))
        if truth.size == 0:
            continue

        truth_set = set(map(int, truth))
        top20 = top20_items[row]
        top10 = top20[:10]

        hit10 = np.asarray(
            [int(item) in truth_set for item in top10],
            dtype=np.float64,
        )
        hit20 = np.asarray(
            [int(item) in truth_set for item in top20],
            dtype=np.float64,
        )

        recall10 = float(hit10.sum()) / float(len(truth_set))
        recall20 = float(hit20.sum()) / float(len(truth_set))

        idcg10 = float(discount10[: min(len(truth_set), 10)].sum())
        idcg20 = float(discount20[: min(len(truth_set), 20)].sum())

        ndcg10 = (
            float((hit10 * discount10).sum()) / idcg10
            if idcg10 > 0
            else 0.0
        )
        ndcg20 = (
            float((hit20 * discount20).sum()) / idcg20
            if idcg20 > 0
            else 0.0
        )

        results[row] = (recall10, recall20, ndcg10, ndcg20)

    return results


def aggregate(per_user_values: np.ndarray) -> dict:
    means = per_user_values.mean(axis=0)
    return {
        name: float(value)
        for name, value in zip(METRICS, means)
    }


def balanced_score(results: dict) -> float:
    values = np.asarray(
        [max(float(results[name]), 1e-12) for name in METRICS],
        dtype=np.float64,
    )
    return float(np.exp(np.mean(np.log(values))))


def relative_summary(baseline: dict, current: dict) -> dict:
    changes = {
        name: (float(current[name]) / float(baseline[name]) - 1.0) * 100.0
        for name in METRICS
    }
    values = np.asarray(list(changes.values()), dtype=np.float64)

    return {
        "changes_percent": changes,
        "average_percent": float(values.mean()),
        "worst_percent": float(values.min()),
        "positive_count": int((values > 0).sum()),
    }


def print_comparison(title: str, baseline: dict, current: dict) -> dict:
    summary = relative_summary(baseline, current)

    print("\n" + title)
    print("-" * 100)

    for name in METRICS:
        print(
            f"{name:10s}: "
            f"A0={baseline[name]:.8f}  "
            f"Current={current[name]:.8f}  "
            f"Change={summary['changes_percent'][name]:+.3f}%"
        )

    print(f"平均相对提升：{summary['average_percent']:+.3f}%")
    print(f"最差单项变化：{summary['worst_percent']:+.3f}%")
    print(f"提升指标数量：{summary['positive_count']}/4")

    return summary


def build_candidate_union(
    top_a0: np.ndarray,
    top_a3: np.ndarray,
) -> tuple:
    batch_size = top_a0.shape[0]
    max_candidates = top_a0.shape[1] + top_a3.shape[1]

    candidate_matrix = np.full(
        (batch_size, max_candidates),
        -1,
        dtype=np.int64,
    )
    candidate_mask = np.zeros(
        (batch_size, max_candidates),
        dtype=bool,
    )

    for row in range(batch_size):
        values = np.concatenate([top_a0[row], top_a3[row]])
        unique_values = np.unique(values)
        length = len(unique_values)

        candidate_matrix[row, :length] = unique_values
        candidate_mask[row, :length] = True

    return candidate_matrix, candidate_mask


class CandidateResidualGate(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int,
        base_alpha: float,
        route_scale: float,
        score_mean0: float,
        score_std0: float,
        score_mean3: float,
        score_std3: float,
        user_degree_z: torch.Tensor,
        item_degree_z: torch.Tensor,
        user_cosine: torch.Tensor,
        item_cosine: torch.Tensor,
    ):
        super().__init__()

        self.base_alpha = float(base_alpha)
        self.route_scale = float(route_scale)
        self.base_logit = float(
            math.log(base_alpha / (1.0 - base_alpha))
        )

        self.register_buffer(
            "score_mean0",
            torch.tensor(float(score_mean0), dtype=torch.float32),
        )
        self.register_buffer(
            "score_std0",
            torch.tensor(max(float(score_std0), 1e-6), dtype=torch.float32),
        )
        self.register_buffer(
            "score_mean3",
            torch.tensor(float(score_mean3), dtype=torch.float32),
        )
        self.register_buffer(
            "score_std3",
            torch.tensor(max(float(score_std3), 1e-6), dtype=torch.float32),
        )

        self.register_buffer("user_degree_z", user_degree_z.float())
        self.register_buffer("item_degree_z", item_degree_z.float())
        self.register_buffer("user_cosine", user_cosine.float())
        self.register_buffer("item_cosine", item_cosine.float())

        self.gate = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        # Start exactly from the fixed-alpha solution.
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

        # Learnable score calibration. Initial value is 1.0.
        self.log_tau0 = nn.Parameter(torch.tensor(0.0))
        self.log_tau3 = nn.Parameter(torch.tensor(0.0))
        self.logit_scale = nn.Parameter(torch.tensor(0.0))

    def make_features(
        self,
        users: torch.Tensor,
        items: torch.Tensor,
        score0: torch.Tensor,
        score3: torch.Tensor,
    ) -> torch.Tensor:
        z0 = (score0 - self.score_mean0) / self.score_std0
        z3 = (score3 - self.score_mean3) / self.score_std3

        user_degree = self.user_degree_z[users].unsqueeze(1).expand_as(score0)
        item_degree = self.item_degree_z[items]

        user_cos = self.user_cosine[users].unsqueeze(1).expand_as(score0)
        item_cos = self.item_cosine[items]

        features = torch.stack(
            [
                z0,
                z3,
                z3 - z0,
                torch.abs(z3 - z0),
                torch.clamp(z0 * z3, min=-10.0, max=10.0),
                user_degree,
                item_degree,
                user_cos,
                item_cos,
            ],
            dim=-1,
        )

        return features

    def forward(
        self,
        users: torch.Tensor,
        items: torch.Tensor,
        score0: torch.Tensor,
        score3: torch.Tensor,
    ) -> tuple:
        features = self.make_features(users, items, score0, score3)

        route_delta = self.gate(features).squeeze(-1)
        route_delta = self.route_scale * torch.tanh(route_delta)

        alpha = torch.sigmoid(
            torch.tensor(
                self.base_logit,
                dtype=score0.dtype,
                device=score0.device,
            )
            + route_delta
        )

        tau0 = torch.exp(torch.clamp(self.log_tau0, min=-1.5, max=1.5))
        tau3 = torch.exp(torch.clamp(self.log_tau3, min=-1.5, max=1.5))
        scale = torch.exp(torch.clamp(self.logit_scale, min=-1.5, max=1.5))

        calibrated0 = score0 / tau0
        calibrated3 = score3 / tau3

        fused = (
            (1.0 - alpha) * calibrated0
            + alpha * calibrated3
        )
        fused = fused * scale

        return fused, alpha


def compute_cosine_vectors(
    left: np.ndarray,
    right: np.ndarray,
) -> np.ndarray:
    numerator = np.sum(left * right, axis=1)
    denominator = (
        np.linalg.norm(left, axis=1)
        * np.linalg.norm(right, axis=1)
        + 1e-8
    )
    return (numerator / denominator).astype(np.float32)


def standardize_log_degree(counts: np.ndarray) -> np.ndarray:
    values = np.log1p(counts.astype(np.float32))
    return (
        (values - values.mean())
        / (values.std() + 1e-6)
    ).astype(np.float32)


def estimate_score_stats(
    train_edges: np.ndarray,
    a0_user: torch.Tensor,
    a0_item: torch.Tensor,
    a3_user: torch.Tensor,
    a3_item: torch.Tensor,
    num_items: int,
    sample_size: int,
    seed: int,
    device: torch.device,
) -> tuple:
    rng = np.random.default_rng(seed)
    sample_size = min(sample_size, len(train_edges))

    indices = rng.choice(
        len(train_edges),
        size=sample_size,
        replace=False,
    )
    sampled_edges = train_edges[indices]

    users_np = sampled_edges[:, 0].astype(np.int64)
    positive_items_np = sampled_edges[:, 1].astype(np.int64)
    random_items_np = rng.integers(
        0,
        num_items,
        size=sample_size,
        dtype=np.int64,
    )

    all_users = np.concatenate([users_np, users_np])
    all_items = np.concatenate([positive_items_np, random_items_np])

    score0_parts = []
    score3_parts = []
    batch_size = 8192

    with torch.no_grad():
        for start in range(0, len(all_users), batch_size):
            end = min(start + batch_size, len(all_users))

            users = torch.from_numpy(all_users[start:end]).to(device)
            items = torch.from_numpy(all_items[start:end]).to(device)

            score0 = torch.sum(a0_user[users] * a0_item[items], dim=-1)
            score3 = torch.sum(a3_user[users] * a3_item[items], dim=-1)

            score0_parts.append(score0.cpu().numpy())
            score3_parts.append(score3.cpu().numpy())

    score0_values = np.concatenate(score0_parts)
    score3_values = np.concatenate(score3_parts)

    return (
        float(score0_values.mean()),
        float(score0_values.std() + 1e-6),
        float(score3_values.mean()),
        float(score3_values.std() + 1e-6),
    )


def sample_hard_negatives(
    users_np: np.ndarray,
    train_positive_sets,
    num_items: int,
    num_negs: int,
    hard_pool_size: int,
    base_alpha: float,
    rng: np.random.Generator,
    a0_user: torch.Tensor,
    a0_item: torch.Tensor,
    a3_user: torch.Tensor,
    a3_item: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    batch_size = len(users_np)

    pool_np = rng.integers(
        0,
        num_items,
        size=(batch_size, hard_pool_size),
        dtype=np.int64,
    )

    # Avoid known train positives. This is done with train labels only.
    for row, user_id in enumerate(users_np):
        positive_set = train_positive_sets[int(user_id)]

        if not positive_set:
            continue

        invalid = np.fromiter(
            (int(item) in positive_set for item in pool_np[row]),
            dtype=bool,
            count=hard_pool_size,
        )

        attempts = 0
        while invalid.any() and attempts < 20:
            pool_np[row, invalid] = rng.integers(
                0,
                num_items,
                size=int(invalid.sum()),
                dtype=np.int64,
            )
            invalid = np.fromiter(
                (int(item) in positive_set for item in pool_np[row]),
                dtype=bool,
                count=hard_pool_size,
            )
            attempts += 1

    users = torch.from_numpy(users_np).to(device)
    pool = torch.from_numpy(pool_np).to(device)

    with torch.no_grad():
        user0 = a0_user[users].unsqueeze(1)
        user3 = a3_user[users].unsqueeze(1)

        score0 = torch.sum(user0 * a0_item[pool], dim=-1)
        score3 = torch.sum(user3 * a3_item[pool], dim=-1)

        base_scores = (
            (1.0 - base_alpha) * score0
            + base_alpha * score3
        )

        top_columns = torch.topk(
            base_scores,
            k=num_negs,
            dim=1,
        ).indices

        hard_negatives = torch.gather(
            pool,
            dim=1,
            index=top_columns,
        )

    return hard_negatives


def train_one_epoch(
    model: CandidateResidualGate,
    optimizer: torch.optim.Optimizer,
    train_edges: np.ndarray,
    train_positive_sets,
    num_items: int,
    num_negs: int,
    hard_pool_size: int,
    batch_size: int,
    base_alpha: float,
    alpha_reg: float,
    temperature_reg: float,
    rng: np.random.Generator,
    a0_user: torch.Tensor,
    a0_item: torch.Tensor,
    a3_user: torch.Tensor,
    a3_item: torch.Tensor,
    device: torch.device,
) -> dict:
    model.train()

    order = rng.permutation(len(train_edges))
    total_loss = 0.0
    total_rank_loss = 0.0
    total_examples = 0
    alpha_sum = 0.0
    alpha_count = 0

    for start in range(0, len(order), batch_size):
        batch_indices = order[start : start + batch_size]
        batch_edges = train_edges[batch_indices]

        users_np = batch_edges[:, 0].astype(np.int64)
        positive_items_np = batch_edges[:, 1].astype(np.int64)

        hard_negatives = sample_hard_negatives(
            users_np=users_np,
            train_positive_sets=train_positive_sets,
            num_items=num_items,
            num_negs=num_negs,
            hard_pool_size=hard_pool_size,
            base_alpha=base_alpha,
            rng=rng,
            a0_user=a0_user,
            a0_item=a0_item,
            a3_user=a3_user,
            a3_item=a3_item,
            device=device,
        )

        users = torch.from_numpy(users_np).to(device)
        positive_items = torch.from_numpy(positive_items_np).to(device)

        candidates = torch.cat(
            [positive_items.unsqueeze(1), hard_negatives],
            dim=1,
        )

        user0 = a0_user[users].unsqueeze(1)
        user3 = a3_user[users].unsqueeze(1)

        score0 = torch.sum(user0 * a0_item[candidates], dim=-1)
        score3 = torch.sum(user3 * a3_item[candidates], dim=-1)

        logits, alpha = model(
            users=users,
            items=candidates,
            score0=score0,
            score3=score3,
        )

        targets = torch.zeros(
            len(users),
            dtype=torch.long,
            device=device,
        )

        rank_loss = F.cross_entropy(logits, targets)

        alpha_penalty = torch.mean(
            (alpha - base_alpha) ** 2
        )
        temperature_penalty = (
            model.log_tau0.pow(2)
            + model.log_tau3.pow(2)
            + model.logit_scale.pow(2)
        )

        loss = (
            rank_loss
            + alpha_reg * alpha_penalty
            + temperature_reg * temperature_penalty
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        batch_examples = len(users)
        total_loss += float(loss.item()) * batch_examples
        total_rank_loss += float(rank_loss.item()) * batch_examples
        total_examples += batch_examples
        alpha_sum += float(alpha.detach().sum().item())
        alpha_count += int(alpha.numel())

    return {
        "loss": total_loss / max(total_examples, 1),
        "rank_loss": total_rank_loss / max(total_examples, 1),
        "mean_alpha": alpha_sum / max(alpha_count, 1),
        "tau0": float(torch.exp(model.log_tau0.detach()).item()),
        "tau3": float(torch.exp(model.log_tau3.detach()).item()),
        "logit_scale": float(torch.exp(model.logit_scale.detach()).item()),
    }


def evaluate_gate(
    model: CandidateResidualGate,
    users: np.ndarray,
    ground_truth_dict,
    mask_user_items_dict,
    a0_user: torch.Tensor,
    a0_item: torch.Tensor,
    a3_user: torch.Tensor,
    a3_item: torch.Tensor,
    base_alpha: float,
    candidate_topn: int,
    eval_batch_size: int,
    device: torch.device,
) -> dict:
    model.eval()

    a0_parts = []
    fixed_parts = []
    gate_parts = []
    gate_alpha_sum = 0.0
    gate_alpha_count = 0

    with torch.no_grad():
        for start in range(0, len(users), eval_batch_size):
            end = min(start + eval_batch_size, len(users))
            batch_users_np = users[start:end]
            batch_users = torch.from_numpy(batch_users_np).to(device)

            score0 = a0_user[batch_users] @ a0_item.T
            score3 = a3_user[batch_users] @ a3_item.T

            score0_np = score0.cpu().numpy()
            score3_np = score3.cpu().numpy()

            mask_seen_items(
                score0_np,
                batch_users_np,
                mask_user_items_dict,
            )
            mask_seen_items(
                score3_np,
                batch_users_np,
                mask_user_items_dict,
            )

            top20_a0 = topk_indices(score0_np, 20)
            fixed_scores_np = (
                (1.0 - base_alpha) * score0_np
                + base_alpha * score3_np
            )
            top20_fixed = topk_indices(fixed_scores_np, 20)

            topn_a0 = topk_indices(score0_np, candidate_topn)
            topn_a3 = topk_indices(score3_np, candidate_topn)

            candidate_matrix_np, candidate_mask_np = build_candidate_union(
                topn_a0,
                topn_a3,
            )

            safe_candidates_np = candidate_matrix_np.copy()
            safe_candidates_np[~candidate_mask_np] = 0

            candidate_items = torch.from_numpy(
                safe_candidates_np
            ).to(device)
            candidate_mask = torch.from_numpy(
                candidate_mask_np
            ).to(device)

            user0 = a0_user[batch_users].unsqueeze(1)
            user3 = a3_user[batch_users].unsqueeze(1)

            candidate_score0 = torch.sum(
                user0 * a0_item[candidate_items],
                dim=-1,
            )
            candidate_score3 = torch.sum(
                user3 * a3_item[candidate_items],
                dim=-1,
            )

            gate_scores, alpha = model(
                users=batch_users,
                items=candidate_items,
                score0=candidate_score0,
                score3=candidate_score3,
            )

            gate_scores = gate_scores.masked_fill(
                ~candidate_mask,
                float("-inf"),
            )

            top_columns = torch.topk(
                gate_scores,
                k=20,
                dim=1,
            ).indices

            top20_gate = torch.gather(
                candidate_items,
                dim=1,
                index=top_columns,
            ).cpu().numpy()

            valid_alpha = alpha[candidate_mask]
            gate_alpha_sum += float(valid_alpha.sum().item())
            gate_alpha_count += int(valid_alpha.numel())

            a0_parts.append(
                per_user_metrics(
                    top20_a0,
                    batch_users_np,
                    ground_truth_dict,
                )
            )
            fixed_parts.append(
                per_user_metrics(
                    top20_fixed,
                    batch_users_np,
                    ground_truth_dict,
                )
            )
            gate_parts.append(
                per_user_metrics(
                    top20_gate,
                    batch_users_np,
                    ground_truth_dict,
                )
            )

            print(
                f"评价用户：{end}/{len(users)}",
                flush=True,
            )

    return {
        "a0": aggregate(np.concatenate(a0_parts, axis=0)),
        "fixed": aggregate(np.concatenate(fixed_parts, axis=0)),
        "gate": aggregate(np.concatenate(gate_parts, axis=0)),
        "mean_gate_alpha": gate_alpha_sum / max(gate_alpha_count, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        choices=("sports", "clothing", "baby"),
    )
    parser.add_argument("--seed", type=int, default=999)
    parser.add_argument("--gpu", type=int, default=0)

    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--eval_batch_size", type=int, default=256)
    parser.add_argument("--num_negs", type=int, default=None)
    parser.add_argument("--hard_pool_size", type=int, default=80)

    parser.add_argument("--hidden_dim", type=int, default=32)
    parser.add_argument("--route_scale", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--alpha_reg", type=float, default=1e-3)
    parser.add_argument("--temperature_reg", type=float, default=1e-3)

    parser.add_argument("--candidate_topn", type=int, default=100)
    parser.add_argument("--eval_every", type=int, default=2)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--score_stat_samples", type=int, default=100000)
    parser.add_argument(
        "--max_train_edges",
        type=int,
        default=0,
        help="Use only the first N shuffled train edges; 0 means all.",
    )
    parser.add_argument(
        "--max_valid_users",
        type=int,
        default=0,
        help="Use only the first N validation users; 0 means all.",
    )
    parser.add_argument(
        "--skip_test",
        action="store_true",
        help="Stop after validation; useful for a smoke test.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="results_candidate_gate",
    )

    args = parser.parse_args()
    set_seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)

    config = CONFIGS[args.dataset]
    base_alpha = float(config["base_alpha"])
    num_negs = (
        int(args.num_negs)
        if args.num_negs is not None
        else int(config["default_num_negs"])
    )

    if args.hard_pool_size < num_negs:
        raise ValueError("hard_pool_size must be >= num_negs")

    for path in (config["a0"], config["a3"]):
        if not path.exists():
            raise FileNotFoundError(f"Missing embedding file: {path}")

    with np.load(config["a0"]) as data:
        a0_user_np = data["user_h"].astype(np.float32, copy=False)
        a0_item_np = data["item_h"].astype(np.float32, copy=False)

    with np.load(config["a3"]) as data:
        a3_user_np = data["user_h"].astype(np.float32, copy=False)
        a3_item_np = data["item_h"].astype(np.float32, copy=False)

    if a0_user_np.shape != a3_user_np.shape:
        raise RuntimeError("A0/A3 user embedding shapes differ.")
    if a0_item_np.shape != a3_item_np.shape:
        raise RuntimeError("A0/A3 item embedding shapes differ.")

    (
        train_edges,
        _valid_edges,
        _test_edges,
        train_user_items_dict,
        _train_mask_user_items_dict,
        valid_user_items_dict,
        valid_mask_user_items_dict,
        test_user_items_dict,
        test_mask_user_items_dict,
        num_users,
        num_items,
        _v_feat,
        _t_feat,
    ) = load_data(args.dataset)

    train_edges = np.asarray(train_edges, dtype=np.int64)

    if args.max_train_edges > 0 and args.max_train_edges < len(train_edges):
        subset_rng = np.random.default_rng(args.seed + 909)
        subset_indices = subset_rng.choice(
            len(train_edges),
            size=args.max_train_edges,
            replace=False,
        )
        train_edges = train_edges[subset_indices]

    if train_edges.ndim != 2 or train_edges.shape[1] != 2:
        raise RuntimeError(
            f"Unexpected train edge shape: {train_edges.shape}"
        )

    if a0_user_np.shape[0] != num_users:
        raise RuntimeError("Exported user count does not match load_data.")
    if a0_item_np.shape[0] != num_items:
        raise RuntimeError("Exported item count does not match load_data.")

    a0_user = torch.from_numpy(a0_user_np).to(device)
    a0_item = torch.from_numpy(a0_item_np).to(device)
    a3_user = torch.from_numpy(a3_user_np).to(device)
    a3_item = torch.from_numpy(a3_item_np).to(device)

    # Frozen experts.
    a0_user.requires_grad_(False)
    a0_item.requires_grad_(False)
    a3_user.requires_grad_(False)
    a3_item.requires_grad_(False)

    user_degree = np.bincount(
        train_edges[:, 0],
        minlength=num_users,
    )
    item_degree = np.bincount(
        train_edges[:, 1],
        minlength=num_items,
    )

    user_degree_z_np = standardize_log_degree(user_degree)
    item_degree_z_np = standardize_log_degree(item_degree)

    user_cosine_np = compute_cosine_vectors(
        a0_user_np,
        a3_user_np,
    )
    item_cosine_np = compute_cosine_vectors(
        a0_item_np,
        a3_item_np,
    )

    score_stats = estimate_score_stats(
        train_edges=train_edges,
        a0_user=a0_user,
        a0_item=a0_item,
        a3_user=a3_user,
        a3_item=a3_item,
        num_items=num_items,
        sample_size=args.score_stat_samples,
        seed=args.seed + 71,
        device=device,
    )

    print("=" * 100)
    print("候选级残差软门控")
    print("=" * 100)
    print("dataset:", args.dataset)
    print("device:", device)
    print("train edges:", train_edges.shape)
    print("A0 user/item:", a0_user_np.shape, a0_item_np.shape)
    print("A3 user/item:", a3_user_np.shape, a3_item_np.shape)
    print("base alpha:", base_alpha)
    print("num negatives:", num_negs)
    print("hard pool size:", args.hard_pool_size)
    print("candidate topN:", args.candidate_topn)
    print("score stats:", score_stats)

    model = CandidateResidualGate(
        feature_dim=9,
        hidden_dim=args.hidden_dim,
        base_alpha=base_alpha,
        route_scale=args.route_scale,
        score_mean0=score_stats[0],
        score_std0=score_stats[1],
        score_mean3=score_stats[2],
        score_std3=score_stats[3],
        user_degree_z=torch.from_numpy(user_degree_z_np).to(device),
        item_degree_z=torch.from_numpy(item_degree_z_np).to(device),
        user_cosine=torch.from_numpy(user_cosine_np).to(device),
        item_cosine=torch.from_numpy(item_cosine_np).to(device),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    train_positive_sets = [
        set(map(int, get_items(train_user_items_dict, user_id)))
        for user_id in range(num_users)
    ]

    valid_users = get_users(valid_user_items_dict)
    test_users = get_users(test_user_items_dict)

    if args.max_valid_users > 0:
        valid_users = valid_users[: args.max_valid_users]

    output_dir = Path(args.output_dir) / args.dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_dir / f"best_gate_seed{args.seed}.pt"
    summary_path = output_dir / f"summary_seed{args.seed}.json"

    rng = np.random.default_rng(args.seed + 123)

    best_score = -float("inf")
    best_epoch = None
    patience_count = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_stats = train_one_epoch(
            model=model,
            optimizer=optimizer,
            train_edges=train_edges,
            train_positive_sets=train_positive_sets,
            num_items=num_items,
            num_negs=num_negs,
            hard_pool_size=args.hard_pool_size,
            batch_size=args.batch_size,
            base_alpha=base_alpha,
            alpha_reg=args.alpha_reg,
            temperature_reg=args.temperature_reg,
            rng=rng,
            a0_user=a0_user,
            a0_item=a0_item,
            a3_user=a3_user,
            a3_item=a3_item,
            device=device,
        )

        print(
            f"\nepoch={epoch} "
            f"loss={train_stats['loss']:.6f} "
            f"rank_loss={train_stats['rank_loss']:.6f} "
            f"mean_alpha={train_stats['mean_alpha']:.4f} "
            f"tau0={train_stats['tau0']:.4f} "
            f"tau3={train_stats['tau3']:.4f} "
            f"scale={train_stats['logit_scale']:.4f}"
        )

        record = {
            "epoch": epoch,
            "train": train_stats,
        }

        if epoch % args.eval_every != 0:
            history.append(record)
            continue

        print(f"\nEvaluation before epoch {epoch} ...")
        valid_results = evaluate_gate(
            model=model,
            users=valid_users,
            ground_truth_dict=valid_user_items_dict,
            mask_user_items_dict=valid_mask_user_items_dict,
            a0_user=a0_user,
            a0_item=a0_item,
            a3_user=a3_user,
            a3_item=a3_item,
            base_alpha=base_alpha,
            candidate_topn=args.candidate_topn,
            eval_batch_size=args.eval_batch_size,
            device=device,
        )

        valid_score = balanced_score(valid_results["gate"])
        record["valid"] = valid_results
        record["balanced_valid_score"] = valid_score
        history.append(record)

        print("\nVALID A0 =", valid_results["a0"])
        print("VALID FIXED =", valid_results["fixed"])
        print("VALID GATE =", valid_results["gate"])
        print("VALID GATE mean alpha =", valid_results["mean_gate_alpha"])
        print("balanced_valid_score =", valid_score)

        print_comparison(
            "验证集：固定融合相对A0",
            valid_results["a0"],
            valid_results["fixed"],
        )
        print_comparison(
            "验证集：候选级门控相对A0",
            valid_results["a0"],
            valid_results["gate"],
        )

        if valid_score > best_score + 1e-12:
            best_score = valid_score
            best_epoch = epoch
            patience_count = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "dataset": args.dataset,
                    "seed": args.seed,
                    "epoch": epoch,
                    "base_alpha": base_alpha,
                    "score_stats": score_stats,
                    "args": vars(args),
                    "valid_results": valid_results,
                    "balanced_valid_score": valid_score,
                },
                checkpoint_path,
            )
            print("BEST_GATE_SAVED =", checkpoint_path)
        else:
            patience_count += 1
            print(
                f"No improvement. patience={patience_count}/{args.patience}"
            )

            if patience_count >= args.patience:
                print("Early stopping.")
                break

    if best_epoch is None:
        raise RuntimeError("No gate checkpoint was saved.")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    if args.skip_test:
        smoke_summary = {
            "dataset": args.dataset,
            "seed": args.seed,
            "best_epoch": best_epoch,
            "best_valid_score": best_score,
            "checkpoint": str(checkpoint_path),
            "history": history,
            "status": "validation_only",
        }
        summary_path.write_text(
            json.dumps(smoke_summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print("\nSMOKE_TEST_OK")
        print("BEST_VALID_EPOCH =", best_epoch)
        print("RESULT_SAVED =", summary_path)
        return

    print("\n" + "=" * 100)
    print("冻结最佳验证轮次后，测试集只评价一次")
    print("=" * 100)
    print("best epoch:", best_epoch)
    print("best valid score:", best_score)

    test_results = evaluate_gate(
        model=model,
        users=test_users,
        ground_truth_dict=test_user_items_dict,
        mask_user_items_dict=test_mask_user_items_dict,
        a0_user=a0_user,
        a0_item=a0_item,
        a3_user=a3_user,
        a3_item=a3_item,
        base_alpha=base_alpha,
        candidate_topn=args.candidate_topn,
        eval_batch_size=args.eval_batch_size,
        device=device,
    )

    fixed_summary = print_comparison(
        "测试集：固定融合相对A0",
        test_results["a0"],
        test_results["fixed"],
    )
    gate_summary = print_comparison(
        "测试集：候选级门控相对A0",
        test_results["a0"],
        test_results["gate"],
    )

    print("\n测试集门控平均alpha：", test_results["mean_gate_alpha"])

    summary = {
        "dataset": args.dataset,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_valid_score": best_score,
        "base_alpha": base_alpha,
        "checkpoint": str(checkpoint_path),
        "history": history,
        "test": {
            "a0": test_results["a0"],
            "fixed_fusion": test_results["fixed"],
            "candidate_gate": test_results["gate"],
            "fixed_summary": fixed_summary,
            "gate_summary": gate_summary,
            "mean_gate_alpha": test_results["mean_gate_alpha"],
        },
    }

    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nFINAL_BEST_EPOCH =", best_epoch)
    print("FINAL_TEST_A0 =", test_results["a0"])
    print("FINAL_TEST_FIXED =", test_results["fixed"])
    print("FINAL_TEST_GATE =", test_results["gate"])
    print("RESULT_SAVED =", summary_path)


if __name__ == "__main__":
    main()
