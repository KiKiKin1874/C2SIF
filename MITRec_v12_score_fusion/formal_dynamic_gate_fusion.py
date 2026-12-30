#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Complementarity-aware user-item dynamic gate for MITRec A0/A3 experts.

This script does not retrain A0/A3. It trains a lightweight gate on the
validation split only, then evaluates the test split once.

Final score:
    s(u,i) = (1-alpha(u,i))*z_A0(u,i) + alpha(u,i)*z_A3(u,i)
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
FEATURE_NAMES = [
    "z0", "z3", "z3_minus_z0", "abs_z3_minus_z0",
    "max_z0_z3", "min_z0_z3",
    "rank0_percentile", "rank3_percentile", "rank3_minus_rank0",
    "top0_flag", "top3_flag", "both_top_flag",
    "item_popularity_norm", "user_activity_norm",
    "tail_flag", "mid_flag", "head_flag",
]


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
        return (
            data["user_h"].astype(np.float32, copy=False),
            data["item_h"].astype(np.float32, copy=False),
        )


def normalize_vector(x):
    x = x.astype(np.float32, copy=False)
    mean = float(np.mean(x))
    std = float(np.std(x))
    if std < 1e-8:
        std = 1.0
    return (x - mean) / std


def safe_scores(scores):
    scores = scores.astype(np.float32, copy=True)
    finite = np.isfinite(scores)
    if not np.all(finite):
        fill = np.min(scores[finite]) - 1.0 if np.any(finite) else 0.0
        scores[~finite] = fill
    return scores


def normalize_rows(scores):
    scores = safe_scores(scores)
    return (scores - scores.mean(axis=1, keepdims=True)) / (scores.std(axis=1, keepdims=True) + 1e-8)


def build_group_info(train_edges, num_users, num_items):
    train_edges = np.asarray(train_edges, dtype=np.int64)
    item_degree = np.bincount(train_edges[:, 1], minlength=num_items).astype(np.float32)
    user_degree = np.bincount(train_edges[:, 0], minlength=num_users).astype(np.float32)
    active = item_degree[item_degree > 0]
    if active.size == 0:
        raise RuntimeError("No active items in training data.")
    median_degree = float(np.median(active))
    p90_degree = float(np.percentile(active, 90))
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
        scores[..., valid] = -np.inf
    return scores


def topk_unmasked(scores, mask_items, k):
    scores = scores.astype(np.float32, copy=True)
    apply_mask(scores, mask_items)
    k = min(int(k), scores.shape[0])
    candidate = np.argpartition(-scores, kth=k - 1)[:k]
    candidate = candidate[np.argsort(-scores[candidate])]
    return candidate.astype(np.int64)


def rank_percent_1d(scores, mask_items):
    scores = scores.astype(np.float32, copy=True)
    apply_mask(scores, mask_items)
    order = np.argsort(-scores)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(order), dtype=np.int64)
    return ranks.astype(np.float32) / float(max(len(order) - 1, 1))


def rank_percent_batch(scores):
    order = np.argsort(-scores, axis=1)
    ranks = np.empty_like(order, dtype=np.int64)
    rows = np.arange(scores.shape[0])[:, None]
    ranks[rows, order] = np.arange(scores.shape[1])[None, :]
    return ranks.astype(np.float32) / float(max(scores.shape[1] - 1, 1))


def topk_indices(scores, k):
    k = min(int(k), scores.shape[1])
    candidate = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    rows = np.arange(scores.shape[0])[:, None]
    order = np.argsort(-scores[rows, candidate], axis=1)
    return candidate[rows, order]


def feature_rows_for_user(user_id, items, target_items, mask_items, user_a0, item_a0, user_a3, item_a3, group_info, candidate_k):
    user_id = int(user_id)
    items = np.asarray(sorted(set(int(x) for x in items)), dtype=np.int64)
    if items.size == 0:
        return None, None

    s0 = item_a0 @ user_a0[user_id]
    s3 = item_a3 @ user_a3[user_id]
    z0_all = normalize_vector(s0)
    z3_all = normalize_vector(s3)
    r0_all = rank_percent_1d(s0, mask_items)
    r3_all = rank_percent_1d(s3, mask_items)
    top0 = set(topk_unmasked(s0, mask_items, candidate_k).tolist())
    top3 = set(topk_unmasked(s3, mask_items, candidate_k).tolist())

    z0 = z0_all[items]
    z3 = z3_all[items]
    diff = z3 - z0
    absdiff = np.abs(diff)
    max_score = np.maximum(z0, z3)
    min_score = np.minimum(z0, z3)
    r0 = r0_all[items]
    r3 = r3_all[items]
    rdiff = r3 - r0
    top0_flag = np.asarray([1.0 if int(i) in top0 else 0.0 for i in items], dtype=np.float32)
    top3_flag = np.asarray([1.0 if int(i) in top3 else 0.0 for i in items], dtype=np.float32)
    both_top = top0_flag * top3_flag
    item_pop = group_info["item_pop_norm"][items]
    user_act = np.full(len(items), group_info["user_act_norm"][user_id], dtype=np.float32)
    groups = group_info["item_group"][items]
    tail = (groups == 0).astype(np.float32)
    mid = (groups == 1).astype(np.float32)
    head = (groups == 2).astype(np.float32)

    features = np.stack([
        z0, z3, diff, absdiff, max_score, min_score,
        r0, r3, rdiff,
        top0_flag, top3_flag, both_top,
        item_pop, user_act,
        tail, mid, head,
    ], axis=1).astype(np.float32)

    target_set = as_int_set(target_items)
    labels = np.asarray([1.0 if int(i) in target_set else 0.0 for i in items], dtype=np.float32)
    return features, labels


def build_gate_dataset(user_ids, target_dict, mask_dict, user_a0, item_a0, user_a3, item_a3, group_info, candidate_k, max_negatives_per_user):
    xs, ys = [], []
    for n, user_id in enumerate(user_ids, start=1):
        user_id = int(user_id)
        targets = as_int_set(target_dict.get(user_id))
        if not targets:
            continue
        mask_items = get_mask_array(mask_dict, user_id)
        s0 = item_a0 @ user_a0[user_id]
        s3 = item_a3 @ user_a3[user_id]
        rec0 = topk_unmasked(s0, mask_items, candidate_k)
        rec3 = topk_unmasked(s3, mask_items, candidate_k)
        candidates = set(rec0.tolist()) | set(rec3.tolist()) | targets
        negatives = [i for i in candidates if i not in targets]
        if max_negatives_per_user > 0 and len(negatives) > max_negatives_per_user:
            negatives = random.sample(negatives, max_negatives_per_user)
        candidates = sorted(targets | set(negatives))
        f, y = feature_rows_for_user(
            user_id, candidates, targets, mask_items,
            user_a0, item_a0, user_a3, item_a3, group_info, candidate_k,
        )
        if f is not None:
            xs.append(f)
            ys.append(y)
        if n % 1000 == 0:
            print(f"Built gate samples for {n} users", flush=True)
    if not xs:
        raise RuntimeError("No gate samples were built.")
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


class DynamicGate(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, max(hidden_dim // 2, 8)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(max(hidden_dim // 2, 8), 1),
        )
    def forward(self, x):
        return torch.sigmoid(self.net(x)).squeeze(-1)


def fused_logit(x, alpha):
    return (1.0 - alpha) * x[:, 0] + alpha * x[:, 1]


def train_gate(x_train, y_train, x_dev, y_dev, args, device):
    model = DynamicGate(x_train.shape[1], args.hidden_dim, args.dropout).to(device)
    x_train_t = torch.from_numpy(x_train).to(device)
    y_train_t = torch.from_numpy(y_train).to(device)
    x_dev_t = torch.from_numpy(x_dev).to(device)
    y_dev_t = torch.from_numpy(y_dev).to(device)

    pos = float(np.sum(y_train))
    neg = float(len(y_train) - pos)
    pos_weight = neg / max(pos, 1.0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_state = None
    best_dev = float("inf")
    bad = 0
    order = np.arange(len(x_train))
    print(f"Gate samples: train={len(x_train)}, dev={len(x_dev)}, pos={int(pos)}, pos_weight={pos_weight:.3f}", flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        np.random.shuffle(order)
        total = 0.0
        seen = 0
        for start in range(0, len(order), args.train_batch_size):
            idx = order[start:start + args.train_batch_size]
            xb = x_train_t[idx]
            yb = y_train_t[idx]
            opt.zero_grad()
            alpha = model(xb)
            logits = fused_logit(xb, alpha)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            total += float(loss.detach().cpu()) * len(idx)
            seen += len(idx)

        model.eval()
        with torch.no_grad():
            alpha_dev = model(x_dev_t)
            dev_logits = fused_logit(x_dev_t, alpha_dev)
            dev_loss = float(loss_fn(dev_logits, y_dev_t).detach().cpu())
            alpha_mean = float(alpha_dev.mean().detach().cpu())
        print(f"Epoch {epoch:03d} | train_loss {total/max(seen,1):.6f} | dev_loss {dev_loss:.6f} | dev_alpha_mean {alpha_mean:.4f}", flush=True)

        if dev_loss < best_dev - 1e-6:
            best_dev = dev_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= args.patience:
            print(f"Early stop at epoch {epoch}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, {
        "best_dev_loss": best_dev,
        "epochs_ran": epoch,
        "pos_weight": pos_weight,
        "input_dim": int(x_train.shape[1]),
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
    }


def batch_features(user_ids, scores0, scores3, r0, r3, group_info, candidate_k):
    b, n_items = scores0.shape
    z0 = normalize_rows(scores0)
    z3 = normalize_rows(scores3)
    diff = z3 - z0
    absdiff = np.abs(diff)
    max_score = np.maximum(z0, z3)
    min_score = np.minimum(z0, z3)
    rdiff = r3 - r0
    top0 = (r0 < candidate_k / float(n_items)).astype(np.float32)
    top3 = (r3 < candidate_k / float(n_items)).astype(np.float32)
    both = top0 * top3
    item_pop = np.tile(group_info["item_pop_norm"][None, :], (b, 1)).astype(np.float32)
    user_act = np.asarray([group_info["user_act_norm"][int(u)] for u in user_ids], dtype=np.float32)[:, None]
    user_act = np.tile(user_act, (1, n_items)).astype(np.float32)
    g = group_info["item_group"]
    tail = np.tile((g == 0).astype(np.float32)[None, :], (b, 1))
    mid = np.tile((g == 1).astype(np.float32)[None, :], (b, 1))
    head = np.tile((g == 2).astype(np.float32)[None, :], (b, 1))
    return np.stack([
        z0, z3, diff, absdiff, max_score, min_score,
        r0, r3, rdiff,
        top0, top3, both,
        item_pop, user_act,
        tail, mid, head,
    ], axis=2).astype(np.float32)


def make_acc():
    return {"users": 0, "recall@10": 0.0, "recall@20": 0.0, "ndcg@10": 0.0, "ndcg@20": 0.0}


def ndcg(hits, n_targets, k):
    dcg = 0.0
    for rank, hit in enumerate(hits[:k]):
        if hit:
            dcg += 1.0 / math.log2(rank + 2.0)
    ideal = min(n_targets, k)
    idcg = sum(1.0 / math.log2(rank + 2.0) for rank in range(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def update_acc(acc, rec, targets):
    targets = as_int_set(targets)
    if not targets:
        return
    acc["users"] += 1
    for k in (10, 20):
        top = rec[:k]
        hits = [1 if int(i) in targets else 0 for i in top]
        acc[f"recall@{k}"] += sum(hits) / float(len(targets))
        acc[f"ndcg@{k}"] += ndcg(hits, len(targets), k)


def finalize_acc(acc):
    u = max(acc["users"], 1)
    return {k: (int(v) if k == "users" else v / u) for k, v in acc.items()}


def evaluate(user_ids, target_dict, mask_dict, user_a0, item_a0, user_a3, item_a3, gate, group_info, args, device):
    acc = {"A0": make_acc(), "A3": make_acc(), "Fixed_0.5": make_acc(), "DynamicGate": make_acc()}
    n_items = item_a0.shape[0]
    alpha_sum = 0.0
    alpha_count = 0
    gate.eval()

    for start in range(0, len(user_ids), args.eval_batch_size):
        users = [int(u) for u in user_ids[start:start + args.eval_batch_size]]
        scores0 = user_a0[np.asarray(users, dtype=np.int64)] @ item_a0.T
        scores3 = user_a3[np.asarray(users, dtype=np.int64)] @ item_a3.T
        for row, user_id in enumerate(users):
            mask = get_mask_array(mask_dict, user_id)
            apply_mask(scores0[row], mask)
            apply_mask(scores3[row], mask)
        fixed_scores = 0.5 * normalize_rows(scores0) + 0.5 * normalize_rows(scores3)
        r0 = rank_percent_batch(scores0)
        r3 = rank_percent_batch(scores3)
        feats = batch_features(users, safe_scores(scores0), safe_scores(scores3), r0, r3, group_info, args.candidate_k)
        flat = feats.reshape(-1, feats.shape[-1])
        gate_scores_flat = np.empty(flat.shape[0], dtype=np.float32)
        alpha_flat = np.empty(flat.shape[0], dtype=np.float32)
        with torch.no_grad():
            for cs in range(0, flat.shape[0], args.gate_chunk_size):
                chunk = flat[cs:cs + args.gate_chunk_size]
                x = torch.from_numpy(chunk).to(device)
                alpha = gate(x)
                logits = fused_logit(x, alpha)
                gate_scores_flat[cs:cs + len(chunk)] = logits.detach().cpu().numpy().astype(np.float32)
                alpha_flat[cs:cs + len(chunk)] = alpha.detach().cpu().numpy().astype(np.float32)
        gate_scores = gate_scores_flat.reshape(len(users), n_items)
        alpha_matrix = alpha_flat.reshape(len(users), n_items)
        alpha_sum += float(np.sum(alpha_matrix))
        alpha_count += int(alpha_matrix.size)
        for row, user_id in enumerate(users):
            mask = get_mask_array(mask_dict, user_id)
            apply_mask(fixed_scores[row], mask)
            apply_mask(gate_scores[row], mask)
        recs = {
            "A0": topk_indices(scores0, 20),
            "A3": topk_indices(scores3, 20),
            "Fixed_0.5": topk_indices(fixed_scores, 20),
            "DynamicGate": topk_indices(gate_scores, 20),
        }
        for row, user_id in enumerate(users):
            targets = target_dict.get(user_id)
            for name in acc:
                update_acc(acc[name], recs[name][row].tolist(), targets)
        print(f"Evaluated {min(start + args.eval_batch_size, len(user_ids))}/{len(user_ids)} users", flush=True)

    out = {name: finalize_acc(value) for name, value in acc.items()}
    out["dynamic_gate_alpha_mean_all_scored_items"] = alpha_sum / max(alpha_count, 1)
    return out


def relative_change(result, baseline):
    changes = {}
    for k in METRIC_KEYS:
        changes[k] = (result[k] - baseline[k]) / max(baseline[k], 1e-12) * 100.0
    return {
        "changes_percent": changes,
        "average_percent": float(np.mean(list(changes.values()))),
        "worst_percent": float(np.min(list(changes.values()))),
        "positive_count": int(sum(v > 0 for v in changes.values())),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("sports", "clothing", "baby"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--a0_path", required=True)
    parser.add_argument("--a3_path", required=True)
    parser.add_argument("--output_dir", default="formal_dynamic_gate_results")
    parser.add_argument("--candidate_k", type=int, default=100)
    parser.add_argument("--max_negatives_per_user", type=int, default=200)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--train_batch_size", type=int, default=4096)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--gate_chunk_size", type=int, default=200000)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    print("=" * 120)
    print("FORMAL COMPLEMENTARITY-AWARE USER-ITEM DYNAMIC GATE")
    print("=" * 120)
    print("dataset =", args.dataset)
    print("seed =", args.seed)
    print("device =", device)
    print("candidate_k =", args.candidate_k)

    user_a0, item_a0 = load_embeddings(args.a0_path)
    user_a3, item_a3 = load_embeddings(args.a3_path)
    if user_a0.shape != user_a3.shape or item_a0.shape != item_a3.shape:
        raise RuntimeError("A0/A3 embedding shapes differ.")

    (train_edges, _valid_edges, _test_edges,
     _train_user_items_dict, _train_mask_user_items_dict,
     valid_user_items_dict, valid_mask_user_items_dict,
     test_user_items_dict, test_mask_user_items_dict,
     num_users, num_items, _v_feat, _t_feat) = load_data(args.dataset)

    group_info = build_group_info(train_edges, num_users, num_items)
    print("degree thresholds from train: median={:.3f}, p90={:.3f}".format(group_info["median_degree"], group_info["p90_degree"]))

    valid_users = sorted(int(u) for u, items in valid_user_items_dict.items() if len(as_int_set(items)) > 0)
    test_users = sorted(int(u) for u, items in test_user_items_dict.items() if len(as_int_set(items)) > 0)
    rng = np.random.default_rng(args.seed)
    valid_arr = np.asarray(valid_users, dtype=np.int64)
    rng.shuffle(valid_arr)
    split = max(1, int(round(0.8 * len(valid_arr))))
    gate_train_users = valid_arr[:split].tolist()
    gate_dev_users = valid_arr[split:].tolist()
    if len(gate_dev_users) == 0:
        gate_dev_users = gate_train_users[-1:]
        gate_train_users = gate_train_users[:-1]
    print("valid users =", len(valid_users))
    print("gate train users =", len(gate_train_users))
    print("gate dev users =", len(gate_dev_users))
    print("test users =", len(test_users))

    print("\nBuilding gate train set...", flush=True)
    x_train, y_train = build_gate_dataset(gate_train_users, valid_user_items_dict, valid_mask_user_items_dict, user_a0, item_a0, user_a3, item_a3, group_info, args.candidate_k, args.max_negatives_per_user)
    print("\nBuilding gate dev set...", flush=True)
    x_dev, y_dev = build_gate_dataset(gate_dev_users, valid_user_items_dict, valid_mask_user_items_dict, user_a0, item_a0, user_a3, item_a3, group_info, args.candidate_k, args.max_negatives_per_user)
    print("x_train =", x_train.shape, "x_dev =", x_dev.shape)

    gate, gate_meta = train_gate(x_train, y_train, x_dev, y_dev, args, device)

    print("\nEvaluating TEST once...", flush=True)
    test_results = evaluate(test_users, test_user_items_dict, test_mask_user_items_dict, user_a0, item_a0, user_a3, item_a3, gate, group_info, args, device)
    comparisons = {
        "A3_vs_A0": relative_change(test_results["A3"], test_results["A0"]),
        "Fixed_0.5_vs_A0": relative_change(test_results["Fixed_0.5"], test_results["A0"]),
        "DynamicGate_vs_A0": relative_change(test_results["DynamicGate"], test_results["A0"]),
        "DynamicGate_vs_Fixed_0.5": relative_change(test_results["DynamicGate"], test_results["Fixed_0.5"]),
    }

    out_dir = Path(args.output_dir) / args.dataset / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "dynamic_gate_model.pt"
    torch.save({"model_state_dict": gate.state_dict(), "gate_meta": gate_meta, "args": vars(args)}, model_path)
    result = {
        "dataset": args.dataset,
        "seed": int(args.seed),
        "method": "Complementarity-aware user-item dynamic gate",
        "evaluation_protocol": "A0/A3 fixed; gate trained on validation split only; test evaluated once after gate selection",
        "feature_names": FEATURE_NAMES,
        "degree_thresholds_from_train": {"median": group_info["median_degree"], "p90": group_info["p90_degree"]},
        "gate_meta": gate_meta,
        "test_results": test_results,
        "comparisons": comparisons,
        "model_path": str(model_path),
    }
    result_path = out_dir / "dynamic_gate_results.json"
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 120)
    print("TEST RESULTS")
    print("=" * 120)
    for name in ("A0", "A3", "Fixed_0.5", "DynamicGate"):
        print(name, "=", test_results[name])
    print("\nCOMPARISONS")
    print(json.dumps(comparisons, ensure_ascii=False, indent=2))
    print("\nDYNAMIC_GATE_ALPHA_MEAN =", test_results["dynamic_gate_alpha_mean_all_scored_items"])
    print("RESULT_SAVED =", result_path)
    print("MODEL_SAVED =", model_path)


if __name__ == "__main__":
    main()
