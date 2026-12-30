#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Formal complementary-supervised user-item residual gate fusion for MITRec A0/A3 experts. V4.

Compared with V1:
1) The gate is anchored around Fixed-0.5 fusion:
       alpha(u,i) = 0.5 + scale * tanh(g(u,i))
   so the model starts from the strongest discovered baseline instead of freely
   perturbing every score.

2) The gate is trained with a pairwise ranking loss on validation users:
       loss = softplus(-(s_pos - s_neg)) + lambda * (alpha - 0.5)^2
   This better matches Top-K recommendation than pointwise BCE.

Protocol:
- A0/A3 are already trained by main_formal.py.
- The gate is trained only on validation users/items.
- Test set is evaluated once after the gate is selected.
- Do not tune hyperparameters on test results.

Output:
formal_cagate_v4_results/{dataset}/seed{seed}/cagate_v4_results.json
"""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from MITRec.load_data import load_data


METRIC_KEYS = ["recall@10", "recall@20", "ndcg@10", "ndcg@20"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def as_int_set(values):
    if values is None:
        return set()
    if isinstance(values, set):
        return {int(x) for x in values}
    if isinstance(values, np.ndarray):
        return {int(x) for x in values.tolist()}
    return {int(x) for x in list(values)}


def load_embeddings(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path) as data:
        user_h = data["user_h"].astype(np.float32, copy=False)
        item_h = data["item_h"].astype(np.float32, copy=False)
    return user_h, item_h


def normalize_vector(x):
    x = x.astype(np.float32, copy=False)
    finite = np.isfinite(x)
    if not np.all(finite):
        if np.any(finite):
            min_finite = float(np.min(x[finite]))
            x = x.copy()
            x[~finite] = min_finite - 1.0
        else:
            x = np.zeros_like(x, dtype=np.float32)
    mean = float(np.mean(x))
    std = float(np.std(x))
    if std < 1e-8:
        std = 1.0
    return (x - mean) / std


def normalize_rows(scores):
    scores = scores.astype(np.float32, copy=True)
    finite = np.isfinite(scores)
    if not np.all(finite):
        for row in range(scores.shape[0]):
            row_finite = finite[row]
            if np.any(row_finite):
                min_finite = float(np.min(scores[row, row_finite]))
                scores[row, ~row_finite] = min_finite - 1.0
            else:
                scores[row, :] = 0.0
    mean = scores.mean(axis=1, keepdims=True)
    std = scores.std(axis=1, keepdims=True) + 1e-8
    return (scores - mean) / std


def build_group_info(train_edges, num_users, num_items):
    train_edges = np.asarray(train_edges, dtype=np.int64)
    item_degree = np.bincount(train_edges[:, 1], minlength=num_items).astype(np.float32)
    user_degree = np.bincount(train_edges[:, 0], minlength=num_users).astype(np.float32)

    active_degree = item_degree[item_degree > 0]
    if active_degree.size == 0:
        raise RuntimeError("No active item in train_edges.")

    median_degree = float(np.median(active_degree))
    p90_degree = float(np.percentile(active_degree, 90))

    item_group = np.zeros(num_items, dtype=np.int64)
    item_group[item_degree > median_degree] = 1
    item_group[item_degree > p90_degree] = 2

    return {
        "item_degree": item_degree,
        "user_degree": user_degree,
        "item_group": item_group,
        "item_pop_norm": normalize_vector(np.log1p(item_degree)).astype(np.float32),
        "user_act_norm": normalize_vector(np.log1p(user_degree)).astype(np.float32),
        "median_degree": median_degree,
        "p90_degree": p90_degree,
    }


def get_mask_array(mask_dict, user_id):
    return np.asarray(list(as_int_set(mask_dict.get(int(user_id)))), dtype=np.int64)


def apply_mask(scores, mask_items):
    if mask_items.size > 0:
        valid = mask_items[(mask_items >= 0) & (mask_items < scores.shape[-1])]
        if valid.size > 0:
            scores[..., valid] = -np.inf
    return scores


def topk_unmasked(scores, mask_items, k):
    scores = scores.astype(np.float32, copy=True)
    apply_mask(scores, mask_items)
    k = min(k, scores.shape[0])
    candidate = np.argpartition(-scores, kth=k - 1)[:k]
    candidate = candidate[np.argsort(-scores[candidate])]
    return candidate.astype(np.int64)


def ranks_for_all_items(scores, mask_items):
    scores = scores.astype(np.float32, copy=True)
    apply_mask(scores, mask_items)
    order = np.argsort(-scores)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(order), dtype=np.int64)
    denom = max(len(order) - 1, 1)
    return ranks.astype(np.float32) / float(denom)


def rank_percent_batch(scores):
    order = np.argsort(-scores, axis=1)
    ranks = np.empty_like(order, dtype=np.int64)
    rows = np.arange(scores.shape[0])[:, None]
    ranks[rows, order] = np.arange(scores.shape[1])[None, :]
    denom = max(scores.shape[1] - 1, 1)
    return ranks.astype(np.float32) / float(denom)


def topk_indices(scores, k):
    k = min(k, scores.shape[1])
    candidate = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    rows = np.arange(scores.shape[0])[:, None]
    order = np.argsort(-scores[rows, candidate], axis=1)
    return candidate[rows, order]


def build_feature_rows_for_items(
    user_id,
    items,
    mask_items,
    user_a0,
    item_a0,
    user_a3,
    item_a3,
    group_info,
    candidate_k_for_flags,
):
    user_id = int(user_id)
    items = np.asarray([int(x) for x in items], dtype=np.int64)
    if items.size == 0:
        return np.zeros((0, 17), dtype=np.float32)

    s0_all = item_a0 @ user_a0[user_id]
    s3_all = item_a3 @ user_a3[user_id]

    z0_all = normalize_vector(s0_all)
    z3_all = normalize_vector(s3_all)

    rank0_pct = ranks_for_all_items(s0_all, mask_items)
    rank3_pct = ranks_for_all_items(s3_all, mask_items)

    top0 = set(topk_unmasked(s0_all, mask_items, candidate_k_for_flags).tolist())
    top3 = set(topk_unmasked(s3_all, mask_items, candidate_k_for_flags).tolist())

    z0 = z0_all[items]
    z3 = z3_all[items]
    diff = z3 - z0
    absdiff = np.abs(diff)
    max_score = np.maximum(z0, z3)
    min_score = np.minimum(z0, z3)

    r0 = rank0_pct[items]
    r3 = rank3_pct[items]
    rdiff = r3 - r0

    top0_flag = np.asarray([1.0 if int(i) in top0 else 0.0 for i in items], dtype=np.float32)
    top3_flag = np.asarray([1.0 if int(i) in top3 else 0.0 for i in items], dtype=np.float32)
    both_top_flag = top0_flag * top3_flag

    item_pop = group_info["item_pop_norm"][items]
    user_act = np.full(len(items), group_info["user_act_norm"][user_id], dtype=np.float32)

    groups = group_info["item_group"][items]
    tail = (groups == 0).astype(np.float32)
    mid = (groups == 1).astype(np.float32)
    head = (groups == 2).astype(np.float32)

    return np.stack(
        [
            z0,
            z3,
            diff,
            absdiff,
            max_score,
            min_score,
            r0,
            r3,
            rdiff,
            top0_flag,
            top3_flag,
            both_top_flag,
            item_pop,
            user_act,
            tail,
            mid,
            head,
        ],
        axis=1,
    ).astype(np.float32)


class ResidualDynamicGate(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout, alpha_scale):
        super().__init__()
        self.alpha_scale = float(alpha_scale)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        # Important: start from alpha = 0.5, i.e. Fixed-0.5 fusion.
        last = self.net[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, features):
        delta = self.alpha_scale * torch.tanh(self.net(features).squeeze(-1))
        return 0.5 + delta


def fused_score_from_features(features, alpha):
    z0 = features[:, 0]
    z3 = features[:, 1]
    return (1.0 - alpha) * z0 + alpha * z3


def expert_preference_targets(features, alpha_scale, rank_margin=0.0, invert_for_negative=False):
    """Build complementarity supervision targets for alpha.

    In this script alpha is the A3 weight:
        score = (1 - alpha) * A0 + alpha * A3.

    For a positive item:
    - if A3 ranks the item better than A0, target alpha is high;
    - if A0 ranks the item better than A3, target alpha is low;
    - if ranks are close, target alpha is 0.5.

    For a negative item, invert_for_negative=True can be used with a small loss
    weight. If an expert ranks a negative item too high, the target downweights
    that expert.
    """
    if isinstance(features, torch.Tensor):
        r0 = features[:, 6]
        r3 = features[:, 7]
        target = torch.full_like(r0, 0.5)
        low = 0.5 - float(alpha_scale)
        high = 0.5 + float(alpha_scale)
        a3_better = r3 + float(rank_margin) < r0
        a0_better = r0 + float(rank_margin) < r3
        if not invert_for_negative:
            target = torch.where(a3_better, torch.full_like(target, high), target)
            target = torch.where(a0_better, torch.full_like(target, low), target)
        else:
            target = torch.where(a3_better, torch.full_like(target, low), target)
            target = torch.where(a0_better, torch.full_like(target, high), target)
        return target.clamp(0.0, 1.0)

    arr = np.asarray(features, dtype=np.float32)
    r0 = arr[:, 6]
    r3 = arr[:, 7]
    target = np.full(arr.shape[0], 0.5, dtype=np.float32)
    low = np.float32(0.5 - float(alpha_scale))
    high = np.float32(0.5 + float(alpha_scale))
    a3_better = r3 + float(rank_margin) < r0
    a0_better = r0 + float(rank_margin) < r3
    if not invert_for_negative:
        target[a3_better] = high
        target[a0_better] = low
    else:
        target[a3_better] = low
        target[a0_better] = high
    return np.clip(target, 0.0, 1.0).astype(np.float32)


def build_pairwise_dataset(
    user_ids,
    target_dict,
    mask_dict,
    user_a0,
    item_a0,
    user_a3,
    item_a3,
    group_info,
    candidate_k,
    negatives_per_positive,
    alpha_scale,
    rank_margin,
):
    x_pos_all = []
    x_neg_all = []
    y_pos_all = []
    y_neg_all = []

    for idx, user_id in enumerate(user_ids):
        user_id = int(user_id)
        positives = sorted(as_int_set(target_dict.get(user_id)))
        if not positives:
            continue

        mask_items = get_mask_array(mask_dict, user_id)
        s0_all = item_a0 @ user_a0[user_id]
        s3_all = item_a3 @ user_a3[user_id]

        rec0 = topk_unmasked(s0_all, mask_items, candidate_k)
        rec3 = topk_unmasked(s3_all, mask_items, candidate_k)

        candidates = set(rec0.tolist()) | set(rec3.tolist()) | set(positives)
        negatives = [int(i) for i in candidates if int(i) not in set(positives)]
        if len(negatives) == 0:
            continue

        all_items = sorted(set(positives) | set(negatives))
        features = build_feature_rows_for_items(
            user_id=user_id,
            items=all_items,
            mask_items=mask_items,
            user_a0=user_a0,
            item_a0=item_a0,
            user_a3=user_a3,
            item_a3=item_a3,
            group_info=group_info,
            candidate_k_for_flags=candidate_k,
        )
        item_to_row = {int(item): row for row, item in enumerate(all_items)}

        for pos_item in positives:
            if negatives_per_positive > 0 and len(negatives) > negatives_per_positive:
                sampled_negatives = random.sample(negatives, negatives_per_positive)
            else:
                sampled_negatives = negatives

            pos_feat = features[item_to_row[int(pos_item)]]
            pos_target = expert_preference_targets(
                pos_feat[None, :],
                alpha_scale=alpha_scale,
                rank_margin=rank_margin,
                invert_for_negative=False,
            )[0]
            for neg_item in sampled_negatives:
                neg_feat = features[item_to_row[int(neg_item)]]
                neg_target = expert_preference_targets(
                    neg_feat[None, :],
                    alpha_scale=alpha_scale,
                    rank_margin=rank_margin,
                    invert_for_negative=True,
                )[0]
                x_pos_all.append(pos_feat)
                x_neg_all.append(neg_feat)
                y_pos_all.append(pos_target)
                y_neg_all.append(neg_target)

        if (idx + 1) % 1000 == 0:
            print("Built pairwise samples for {} users".format(idx + 1), flush=True)

    if not x_pos_all:
        raise RuntimeError("No pairwise samples were built.")

    return (
        np.asarray(x_pos_all, dtype=np.float32),
        np.asarray(x_neg_all, dtype=np.float32),
        np.asarray(y_pos_all, dtype=np.float32),
        np.asarray(y_neg_all, dtype=np.float32),
    )


def train_residual_gate(
    x_pos_train,
    x_neg_train,
    y_pos_train,
    y_neg_train,
    x_pos_dev,
    x_neg_dev,
    y_pos_dev,
    y_neg_dev,
    seed,
    hidden_dim,
    dropout,
    alpha_scale,
    lr,
    weight_decay,
    epochs,
    batch_size,
    patience,
    alpha_reg,
    preference_beta,
    negative_preference_weight,
    device,
):
    set_seed(seed)
    input_dim = x_pos_train.shape[1]
    model = ResidualDynamicGate(input_dim, hidden_dim, dropout, alpha_scale).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    xp_train = torch.from_numpy(x_pos_train).to(device)
    xn_train = torch.from_numpy(x_neg_train).to(device)
    yp_train = torch.from_numpy(y_pos_train).to(device)
    yn_train = torch.from_numpy(y_neg_train).to(device)
    xp_dev = torch.from_numpy(x_pos_dev).to(device)
    xn_dev = torch.from_numpy(x_neg_dev).to(device)
    yp_dev = torch.from_numpy(y_pos_dev).to(device)
    yn_dev = torch.from_numpy(y_neg_dev).to(device)

    n = x_pos_train.shape[0]
    indices = np.arange(n)

    best_state = None
    best_dev_loss = float("inf")
    bad_epochs = 0

    print("Pairwise train pairs = {}".format(n), flush=True)
    print("Pairwise dev pairs = {}".format(x_pos_dev.shape[0]), flush=True)

    for epoch in range(1, epochs + 1):
        model.train()
        np.random.shuffle(indices)
        total_loss = 0.0
        total_seen = 0

        for start in range(0, n, batch_size):
            idx = indices[start:start + batch_size]
            xp = xp_train[idx]
            xn = xn_train[idx]
            yp = yp_train[idx]
            yn = yn_train[idx]

            optimizer.zero_grad()
            ap = model(xp)
            an = model(xn)
            sp = fused_score_from_features(xp, ap)
            sn = fused_score_from_features(xn, an)

            rank_loss = torch.nn.functional.softplus(-(sp - sn)).mean()
            reg_loss = ((ap - 0.5) ** 2).mean() + ((an - 0.5) ** 2).mean()
            pref_pos_loss = torch.nn.functional.mse_loss(ap, yp)
            pref_neg_loss = torch.nn.functional.mse_loss(an, yn)
            pref_loss = pref_pos_loss + float(negative_preference_weight) * pref_neg_loss
            loss = rank_loss + alpha_reg * reg_loss + preference_beta * pref_loss
            loss.backward()
            optimizer.step()

            total_loss += float(loss.detach().cpu()) * len(idx)
            total_seen += len(idx)

        train_loss = total_loss / max(total_seen, 1)

        model.eval()
        with torch.no_grad():
            ap = model(xp_dev)
            an = model(xn_dev)
            sp = fused_score_from_features(xp_dev, ap)
            sn = fused_score_from_features(xn_dev, an)
            dev_rank_loss = torch.nn.functional.softplus(-(sp - sn)).mean()
            dev_reg_loss = ((ap - 0.5) ** 2).mean() + ((an - 0.5) ** 2).mean()
            dev_pref_pos_loss = torch.nn.functional.mse_loss(ap, yp_dev)
            dev_pref_neg_loss = torch.nn.functional.mse_loss(an, yn_dev)
            dev_pref_loss = dev_pref_pos_loss + float(negative_preference_weight) * dev_pref_neg_loss
            dev_loss_tensor = dev_rank_loss + alpha_reg * dev_reg_loss + preference_beta * dev_pref_loss
            dev_loss = float(dev_loss_tensor.detach().cpu())
            alpha_mean = float(torch.cat([ap, an]).mean().detach().cpu())
            alpha_std = float(torch.cat([ap, an]).std().detach().cpu())
            pref_pos = float(dev_pref_pos_loss.detach().cpu())
            pref_neg = float(dev_pref_neg_loss.detach().cpu())

        print(
            "Epoch {:03d} | train_loss {:.6f} | dev_loss {:.6f} | dev_pref_pos {:.6f} | dev_pref_neg {:.6f} | alpha_mean {:.4f} | alpha_std {:.4f}".format(
                epoch, train_loss, dev_loss, pref_pos, pref_neg, alpha_mean, alpha_std
            ),
            flush=True,
        )

        if dev_loss < best_dev_loss - 1e-6:
            best_dev_loss = dev_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1

        if bad_epochs >= patience:
            print("Early stop at epoch {}".format(epoch), flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    return model, {
        "best_dev_loss": best_dev_loss,
        "input_dim": input_dim,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "alpha_scale": alpha_scale,
        "lr": lr,
        "weight_decay": weight_decay,
        "epochs_ran": epoch,
        "alpha_reg": alpha_reg,
        "preference_beta": preference_beta,
        "negative_preference_weight": negative_preference_weight,
    }


def select_calibration_gamma_by_pairwise_dev(
    gate_model,
    x_pos_dev,
    x_neg_dev,
    gamma_candidates,
    device,
):
    """Select gamma on held-out validation-dev pairs only.

    gamma=0 means exact Fixed-0.5 fusion.
    gamma=1 means full dynamic residual gate.
    Smaller gamma is preferred in exact ties to keep the method conservative.
    """

    gate_model.eval()

    xp = torch.from_numpy(x_pos_dev).to(device)
    xn = torch.from_numpy(x_neg_dev).to(device)

    results = []

    with torch.no_grad():
        alpha_pos_raw = gate_model(xp)
        alpha_neg_raw = gate_model(xn)

        for gamma in gamma_candidates:
            gamma = float(gamma)

            alpha_pos = 0.5 + gamma * (alpha_pos_raw - 0.5)
            alpha_neg = 0.5 + gamma * (alpha_neg_raw - 0.5)

            score_pos = fused_score_from_features(xp, alpha_pos)
            score_neg = fused_score_from_features(xn, alpha_neg)

            rank_loss = torch.nn.functional.softplus(
                -(score_pos - score_neg)
            ).mean()

            margin = (score_pos - score_neg).mean()
            alpha_mean = torch.cat([alpha_pos, alpha_neg]).mean()
            alpha_std = torch.cat([alpha_pos, alpha_neg]).std()

            results.append({
                "gamma": gamma,
                "dev_pairwise_loss": float(rank_loss.detach().cpu()),
                "dev_margin": float(margin.detach().cpu()),
                "alpha_mean": float(alpha_mean.detach().cpu()),
                "alpha_std": float(alpha_std.detach().cpu()),
            })

    best = None
    for row in results:
        if best is None:
            best = row
            continue

        # Lower loss wins. In exact ties, choose smaller gamma.
        if row["dev_pairwise_loss"] < best["dev_pairwise_loss"] - 1e-12:
            best = row

    return float(best["gamma"]), results


def ndcg_for_hits(hits, num_targets, k):
    dcg = 0.0
    for rank, hit in enumerate(hits[:k]):
        if hit:
            dcg += 1.0 / math.log2(rank + 2.0)
    ideal_len = min(num_targets, k)
    idcg = sum(1.0 / math.log2(rank + 2.0) for rank in range(ideal_len))
    return 0.0 if idcg <= 0 else dcg / idcg


def make_empty_acc(ks):
    acc = {"users": 0}
    for k in ks:
        acc["recall@{}".format(k)] = 0.0
        acc["ndcg@{}".format(k)] = 0.0
    return acc


def update_metric_accumulator(acc, rec_items, target_items, ks):
    target_set = as_int_set(target_items)
    if not target_set:
        return
    acc["users"] += 1
    for k in ks:
        topk = rec_items[:k]
        hits = [1 if int(item) in target_set else 0 for item in topk]
        acc["recall@{}".format(k)] += sum(hits) / float(len(target_set))
        acc["ndcg@{}".format(k)] += ndcg_for_hits(hits, len(target_set), k)


def finalize_metric_accumulator(acc, ks):
    users = max(acc["users"], 1)
    result = {"users": int(acc["users"])}
    for k in ks:
        result["recall@{}".format(k)] = acc["recall@{}".format(k)] / users
        result["ndcg@{}".format(k)] = acc["ndcg@{}".format(k)] / users
    return result


def compute_batch_features(user_ids, scores0, scores3, rank0_pct, rank3_pct, group_info, candidate_k_for_flags):
    batch_size, num_items = scores0.shape
    z0 = normalize_rows(scores0)
    z3 = normalize_rows(scores3)
    diff = z3 - z0
    absdiff = np.abs(diff)
    max_score = np.maximum(z0, z3)
    min_score = np.minimum(z0, z3)
    rdiff = rank3_pct - rank0_pct

    top_threshold = candidate_k_for_flags / float(max(num_items - 1, 1))
    top0_flag = (rank0_pct <= top_threshold).astype(np.float32)
    top3_flag = (rank3_pct <= top_threshold).astype(np.float32)
    both_top_flag = top0_flag * top3_flag

    item_pop = np.tile(group_info["item_pop_norm"][None, :], (batch_size, 1)).astype(np.float32)
    user_act = np.asarray([group_info["user_act_norm"][int(u)] for u in user_ids], dtype=np.float32)[:, None]
    user_act = np.tile(user_act, (1, num_items)).astype(np.float32)

    groups = group_info["item_group"]
    tail = np.tile((groups == 0).astype(np.float32)[None, :], (batch_size, 1))
    mid = np.tile((groups == 1).astype(np.float32)[None, :], (batch_size, 1))
    head = np.tile((groups == 2).astype(np.float32)[None, :], (batch_size, 1))

    return np.stack(
        [
            z0,
            z3,
            diff,
            absdiff,
            max_score,
            min_score,
            rank0_pct,
            rank3_pct,
            rdiff,
            top0_flag,
            top3_flag,
            both_top_flag,
            item_pop,
            user_act,
            tail,
            mid,
            head,
        ],
        axis=2,
    ).astype(np.float32)


def evaluate_methods(
    user_ids,
    target_dict,
    mask_dict,
    user_a0,
    item_a0,
    user_a3,
    item_a3,
    gate_model,
    group_info,
    ks,
    eval_batch_size,
    gate_chunk_size,
    candidate_k_for_flags,
    device,
    calibration_gamma=1.0,
):
    max_k = max(ks)
    num_items = item_a0.shape[0]
    acc = {name: make_empty_acc(ks) for name in ["A0", "A3", "Fixed_0.5", "CAGateV4"]}
    alpha_sum = 0.0
    alpha_sq_sum = 0.0
    alpha_count = 0

    gate_model.eval()

    for start in range(0, len(user_ids), eval_batch_size):
        batch_user_ids = [int(x) for x in user_ids[start:start + eval_batch_size]]
        ua0 = user_a0[np.asarray(batch_user_ids, dtype=np.int64)]
        ua3 = user_a3[np.asarray(batch_user_ids, dtype=np.int64)]

        scores0 = ua0 @ item_a0.T
        scores3 = ua3 @ item_a3.T

        for row, user_id in enumerate(batch_user_ids):
            mask_items = get_mask_array(mask_dict, user_id)
            apply_mask(scores0[row], mask_items)
            apply_mask(scores3[row], mask_items)

        rank0_pct = rank_percent_batch(scores0)
        rank3_pct = rank_percent_batch(scores3)
        features = compute_batch_features(
            batch_user_ids,
            scores0,
            scores3,
            rank0_pct,
            rank3_pct,
            group_info,
            candidate_k_for_flags,
        )

        fixed_scores = 0.5 * features[:, :, 0] + 0.5 * features[:, :, 1]
        flat = features.reshape(-1, features.shape[-1])
        gate_scores_flat = np.empty(flat.shape[0], dtype=np.float32)
        alpha_flat = np.empty(flat.shape[0], dtype=np.float32)

        with torch.no_grad():
            for cstart in range(0, flat.shape[0], gate_chunk_size):
                chunk = flat[cstart:cstart + gate_chunk_size]
                x = torch.from_numpy(chunk).to(device)
                alpha = gate_model(x)
                # Validation-calibrated residual gate:
                # gamma=0 gives exactly Fixed-0.5; gamma=1 gives the full learned dynamic gate.
                alpha = 0.5 + float(calibration_gamma) * (alpha - 0.5)
                score = fused_score_from_features(x, alpha)
                alpha_np = alpha.detach().cpu().numpy().astype(np.float32)
                score_np = score.detach().cpu().numpy().astype(np.float32)
                alpha_flat[cstart:cstart + len(chunk)] = alpha_np
                gate_scores_flat[cstart:cstart + len(chunk)] = score_np

        gate_scores = gate_scores_flat.reshape(len(batch_user_ids), num_items)
        alpha_matrix = alpha_flat.reshape(len(batch_user_ids), num_items)
        alpha_sum += float(alpha_matrix.sum())
        alpha_sq_sum += float((alpha_matrix ** 2).sum())
        alpha_count += int(alpha_matrix.size)

        for row, user_id in enumerate(batch_user_ids):
            mask_items = get_mask_array(mask_dict, user_id)
            apply_mask(fixed_scores[row], mask_items)
            apply_mask(gate_scores[row], mask_items)

        recs = {
            "A0": topk_indices(scores0, max_k),
            "A3": topk_indices(scores3, max_k),
            "Fixed_0.5": topk_indices(fixed_scores, max_k),
            "CAGateV4": topk_indices(gate_scores, max_k),
        }

        for row, user_id in enumerate(batch_user_ids):
            target_items = target_dict.get(user_id)
            for method_name, rec_matrix in recs.items():
                update_metric_accumulator(acc[method_name], rec_matrix[row].tolist(), target_items, ks)

        print("Evaluated users {}/{}".format(min(start + eval_batch_size, len(user_ids)), len(user_ids)), flush=True)

    results = {name: finalize_metric_accumulator(acc[name], ks) for name in acc}
    alpha_mean = alpha_sum / max(alpha_count, 1)
    alpha_var = alpha_sq_sum / max(alpha_count, 1) - alpha_mean ** 2
    results["cagate_v4_alpha_mean_all_scored_items"] = alpha_mean
    results["cagate_v4_alpha_std_all_scored_items"] = math.sqrt(max(alpha_var, 0.0))
    return results


def relative_change(result, baseline):
    changes = {}
    for key in METRIC_KEYS:
        changes[key] = (result[key] - baseline[key]) / max(baseline[key], 1e-12) * 100.0
    values = list(changes.values())
    return {
        "changes_percent": changes,
        "average_percent": float(np.mean(values)),
        "worst_percent": float(np.min(values)),
        "positive_count": int(sum(v > 0 for v in values)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("sports", "clothing", "baby"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--a0_path", required=True)
    parser.add_argument("--a3_path", required=True)
    parser.add_argument("--output_dir", default="formal_dynamic_gate_v4_results")
    parser.add_argument("--candidate_k", type=int, default=100)
    parser.add_argument("--negatives_per_positive", type=int, default=20)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--alpha_scale", type=float, default=0.20)
    parser.add_argument("--alpha_reg", type=float, default=0.05)
    parser.add_argument("--preference_beta", type=float, default=0.50)
    parser.add_argument("--negative_preference_weight", type=float, default=0.25)
    parser.add_argument("--rank_margin", type=float, default=0.0)
    parser.add_argument("--gamma_candidates", default="0,0.25,0.5,0.75,1.0")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--train_batch_size", type=int, default=4096)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--gate_chunk_size", type=int, default=200000)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()

    set_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print("=" * 120)
    print("FORMAL COMPLEMENTARY-SUPERVISED USER-ITEM DYNAMIC GATE FUSION V4")
    print("=" * 120)
    print("dataset =", args.dataset)
    print("seed =", args.seed)
    print("device =", device)
    print("candidate_k =", args.candidate_k)
    print("negatives_per_positive =", args.negatives_per_positive)
    print("alpha_scale =", args.alpha_scale)
    print("alpha_reg =", args.alpha_reg)
    print("preference_beta =", args.preference_beta)
    print("negative_preference_weight =", args.negative_preference_weight)
    print("rank_margin =", args.rank_margin)
    print("gamma_candidates =", args.gamma_candidates)

    user_a0, item_a0 = load_embeddings(args.a0_path)
    user_a3, item_a3 = load_embeddings(args.a3_path)
    if user_a0.shape != user_a3.shape or item_a0.shape != item_a3.shape:
        raise RuntimeError("A0/A3 embedding shapes differ.")

    (
        train_edges,
        _valid_edges,
        _test_edges,
        _train_user_items_dict,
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

    group_info = build_group_info(train_edges, num_users, num_items)
    print("degree thresholds: median = {:.3f}, p90 = {:.3f}".format(group_info["median_degree"], group_info["p90_degree"]))

    valid_user_ids = sorted(int(u) for u, items in valid_user_items_dict.items() if len(as_int_set(items)) > 0)
    test_user_ids = sorted(int(u) for u, items in test_user_items_dict.items() if len(as_int_set(items)) > 0)

    rng = np.random.default_rng(args.seed)
    shuffled = np.asarray(valid_user_ids, dtype=np.int64)
    rng.shuffle(shuffled)
    split = max(1, int(round(0.8 * len(shuffled))))
    gate_train_users = shuffled[:split].tolist()
    gate_dev_users = shuffled[split:].tolist()
    if len(gate_dev_users) == 0:
        gate_dev_users = gate_train_users[-1:]
        gate_train_users = gate_train_users[:-1]

    print("valid users =", len(valid_user_ids))
    print("gate train users =", len(gate_train_users))
    print("gate dev users =", len(gate_dev_users))
    print("test users =", len(test_user_ids))

    print("\nBuilding pairwise train set...", flush=True)
    x_pos_train, x_neg_train, y_pos_train, y_neg_train = build_pairwise_dataset(
        gate_train_users,
        valid_user_items_dict,
        valid_mask_user_items_dict,
        user_a0,
        item_a0,
        user_a3,
        item_a3,
        group_info,
        args.candidate_k,
        args.negatives_per_positive,
        args.alpha_scale,
        args.rank_margin,
    )

    print("\nBuilding pairwise dev set...", flush=True)
    x_pos_dev, x_neg_dev, y_pos_dev, y_neg_dev = build_pairwise_dataset(
        gate_dev_users,
        valid_user_items_dict,
        valid_mask_user_items_dict,
        user_a0,
        item_a0,
        user_a3,
        item_a3,
        group_info,
        args.candidate_k,
        args.negatives_per_positive,
        args.alpha_scale,
        args.rank_margin,
    )

    print("x_pos_train shape =", x_pos_train.shape)
    print("x_pos_dev shape =", x_pos_dev.shape)

    gate_model, gate_meta = train_residual_gate(
        x_pos_train=x_pos_train,
        x_neg_train=x_neg_train,
        y_pos_train=y_pos_train,
        y_neg_train=y_neg_train,
        x_pos_dev=x_pos_dev,
        x_neg_dev=x_neg_dev,
        y_pos_dev=y_pos_dev,
        y_neg_dev=y_neg_dev,
        seed=args.seed,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        alpha_scale=args.alpha_scale,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        batch_size=args.train_batch_size,
        patience=args.patience,
        alpha_reg=args.alpha_reg,
        preference_beta=args.preference_beta,
        negative_preference_weight=args.negative_preference_weight,
        device=device,
    )

    gamma_candidates = [
        float(x.strip())
        for x in args.gamma_candidates.split(",")
        if x.strip() != ""
    ]

    selected_gamma, gamma_selection_table = select_calibration_gamma_by_pairwise_dev(
        gate_model=gate_model,
        x_pos_dev=x_pos_dev,
        x_neg_dev=x_neg_dev,
        gamma_candidates=gamma_candidates,
        device=device,
    )

    print("\nVALIDATION CALIBRATION")
    print("GAMMA_SELECTION_TABLE =", json.dumps(gamma_selection_table, ensure_ascii=False))
    print("SELECTED_GAMMA =", selected_gamma)

    print("\nEvaluating on TEST once...", flush=True)
    test_results = evaluate_methods(
        user_ids=test_user_ids,
        target_dict=test_user_items_dict,
        mask_dict=test_mask_user_items_dict,
        user_a0=user_a0,
        item_a0=item_a0,
        user_a3=user_a3,
        item_a3=item_a3,
        gate_model=gate_model,
        group_info=group_info,
        ks=[10, 20],
        eval_batch_size=args.eval_batch_size,
        gate_chunk_size=args.gate_chunk_size,
        candidate_k_for_flags=args.candidate_k,
        device=device,
        calibration_gamma=selected_gamma,
    )

    comparisons = {
        "A3_vs_A0": relative_change(test_results["A3"], test_results["A0"]),
        "Fixed_0.5_vs_A0": relative_change(test_results["Fixed_0.5"], test_results["A0"]),
        "CAGateV4_vs_A0": relative_change(test_results["CAGateV4"], test_results["A0"]),
        "CAGateV4_vs_Fixed_0.5": relative_change(test_results["CAGateV4"], test_results["Fixed_0.5"]),
    }

    output_dir = Path(args.output_dir) / args.dataset / "seed{}".format(args.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "cagate_v4_model.pt"
    torch.save({"model_state_dict": gate_model.state_dict(), "gate_meta": gate_meta, "args": vars(args)}, model_path)

    result = {
        "dataset": args.dataset,
        "seed": int(args.seed),
        "method": "Complementarity-aware user-item residual dynamic gate V4 with complementarity supervision and validation calibration",
        "evaluation_protocol": "A0/A3 fixed; gate trained on validation split with pairwise loss; test evaluated once",
        "feature_names": [
            "z0",
            "z3",
            "z3_minus_z0",
            "abs_z3_minus_z0",
            "max_z0_z3",
            "min_z0_z3",
            "rank0_percentile",
            "rank3_percentile",
            "rank3_minus_rank0",
            "top0_flag",
            "top3_flag",
            "both_top_flag",
            "item_popularity_norm",
            "user_activity_norm",
            "tail_flag",
            "mid_flag",
            "head_flag",
        ],
        "degree_thresholds_from_train": {"median": group_info["median_degree"], "p90": group_info["p90_degree"]},
        "complementarity_supervision": {"rank_margin": args.rank_margin, "alpha_scale": args.alpha_scale, "preference_beta": args.preference_beta, "negative_preference_weight": args.negative_preference_weight, "alpha_is_A3_weight": True},
        "gate_meta": gate_meta,
        "selected_gamma": selected_gamma,
        "gamma_selection_table": gamma_selection_table,
        "test_results": test_results,
        "comparisons": comparisons,
        "model_path": str(model_path),
    }

    result_path = output_dir / "cagate_v4_results.json"
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 120)
    print("TEST RESULTS")
    print("=" * 120)
    for name in ["A0", "A3", "Fixed_0.5", "CAGateV4"]:
        print(name, "=", test_results[name])

    print("\nCOMPARISONS")
    print(json.dumps(comparisons, ensure_ascii=False, indent=2))
    print("\nSELECTED_GAMMA =", selected_gamma)
    print("\nCAGATE_V4_ALPHA_MEAN =", test_results["cagate_v4_alpha_mean_all_scored_items"])
    print("CAGATE_V4_ALPHA_STD =", test_results["cagate_v4_alpha_std_all_scored_items"])
    print("RESULT_SAVED =", result_path)
    print("MODEL_SAVED =", model_path)


if __name__ == "__main__":
    main()
