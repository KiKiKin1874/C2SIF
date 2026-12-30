#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RACR-V1.1: Counterfactual Utility-Aware Selective Candidate Promotion.

A0 provides the protected backbone ranking. Candidate items come from
Top-K(A3) minus Top-20(A0). A two-head model predicts counterfactual benefit
and harm. Route-dev selects promotion boundary, risk coefficient, threshold,
and per-user budget. Test is evaluated once after selection.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from racr_v11_core import (
    FEATURE_NAMES,
    METRIC_KEYS,
    TwoHeadUtilityRouter,
    apply_feature_standardization,
    apply_mask,
    as_int_set,
    balanced_metric_score,
    build_candidate_features,
    build_group_info,
    candidate_items_a3_minus_a0,
    choose_best_grid_row,
    compute_feature_standardization,
    compute_ranking_metrics,
    get_mask_array,
    load_embeddings,
    normalize_vector,
    promote_candidates_at_boundary,
    rank_percentiles,
    select_candidates_by_net_utility,
    set_seed,
    topk_indices_1d,
)


def compute_binary_pos_weight(labels: np.ndarray, cap: float = 100.0) -> float:
    labels = np.asarray(labels, dtype=np.float32)
    positives = float(np.sum(labels > 0.5))
    negatives = float(len(labels) - positives)
    if positives <= 0.0:
        return 1.0
    return float(min(max(negatives / positives, 1.0), float(cap)))


def compute_two_head_loss(
    benefit_logits: torch.Tensor,
    harm_logits: torch.Tensor,
    benefit_targets: torch.Tensor,
    harm_targets: torch.Tensor,
    *,
    benefit_pos_weight: float,
    harm_pos_weight: float,
    exclusivity_weight: float,
) -> dict[str, torch.Tensor]:
    benefit_loss = F.binary_cross_entropy_with_logits(
        benefit_logits,
        benefit_targets,
        pos_weight=torch.as_tensor(benefit_pos_weight, device=benefit_logits.device),
    )
    harm_loss = F.binary_cross_entropy_with_logits(
        harm_logits,
        harm_targets,
        pos_weight=torch.as_tensor(harm_pos_weight, device=harm_logits.device),
    )
    p_benefit = torch.sigmoid(benefit_logits)
    p_harm = torch.sigmoid(harm_logits)
    exclusive_loss = (p_benefit * p_harm).mean()
    total = benefit_loss + harm_loss + float(exclusivity_weight) * exclusive_loss
    return {
        "total": total,
        "benefit": benefit_loss,
        "harm": harm_loss,
        "exclusive": exclusive_loss,
    }


class MetricAccumulator:
    def __init__(self, ks: Sequence[int] = (10, 20)) -> None:
        self.ks = tuple(int(k) for k in ks)
        self.users = 0
        self.sums = {f"recall@{k}": 0.0 for k in self.ks}
        self.sums.update({f"ndcg@{k}": 0.0 for k in self.ks})

    def add(self, ranking: Sequence[int], targets: Iterable[int]) -> None:
        if not as_int_set(targets):
            return
        values = compute_ranking_metrics(ranking, targets, self.ks)
        self.users += 1
        for key, value in values.items():
            self.sums[key] += float(value)

    def result(self) -> dict[str, float]:
        denom = max(self.users, 1)
        return {"users": int(self.users), **{key: value / denom for key, value in self.sums.items()}}


def _load_npz(path: str | Path) -> dict[str, np.ndarray]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def train_router(
    train_data: Mapping[str, np.ndarray],
    dev_data: Mapping[str, np.ndarray],
    *,
    seed: int,
    hidden_dim: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    epochs: int,
    batch_size: int,
    patience: int,
    exclusivity_weight: float,
    pos_weight_cap: float,
    device: torch.device,
) -> tuple[TwoHeadUtilityRouter, np.ndarray, np.ndarray, dict]:
    set_seed(seed)
    x_train = np.asarray(train_data["features"], dtype=np.float32)
    x_dev = np.asarray(dev_data["features"], dtype=np.float32)
    mean, std = compute_feature_standardization(x_train)
    x_train = apply_feature_standardization(x_train, mean, std)
    x_dev = apply_feature_standardization(x_dev, mean, std)

    yb_train = np.asarray(train_data["benefit_labels"], dtype=np.float32)
    yh_train = np.asarray(train_data["harm_labels"], dtype=np.float32)
    yb_dev = np.asarray(dev_data["benefit_labels"], dtype=np.float32)
    yh_dev = np.asarray(dev_data["harm_labels"], dtype=np.float32)

    benefit_pos_weight = compute_binary_pos_weight(yb_train, cap=pos_weight_cap)
    harm_pos_weight = compute_binary_pos_weight(yh_train, cap=pos_weight_cap)

    model = TwoHeadUtilityRouter(len(FEATURE_NAMES), hidden_dim=hidden_dim, dropout=dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    train_ds = TensorDataset(
        torch.from_numpy(x_train),
        torch.from_numpy(yb_train),
        torch.from_numpy(yh_train),
    )
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    train_loader = DataLoader(
        train_ds,
        batch_size=int(batch_size),
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    x_dev_t = torch.from_numpy(x_dev)
    yb_dev_t = torch.from_numpy(yb_dev)
    yh_dev_t = torch.from_numpy(yh_dev)

    best_state = None
    best_dev_loss = float("inf")
    bad_epochs = 0
    epochs_ran = 0

    print("TRAIN_ROWS =", len(x_train))
    print("DEV_ROWS =", len(x_dev))
    print("BENEFIT_POS_WEIGHT =", benefit_pos_weight)
    print("HARM_POS_WEIGHT =", harm_pos_weight)

    for epoch in range(1, int(epochs) + 1):
        epochs_ran = epoch
        model.train()
        running = 0.0
        seen = 0
        for x_batch, yb_batch, yh_batch in train_loader:
            x_batch = x_batch.to(device, non_blocking=True)
            yb_batch = yb_batch.to(device, non_blocking=True)
            yh_batch = yh_batch.to(device, non_blocking=True)
            optimizer.zero_grad()
            b_logit, h_logit = model(x_batch)
            losses = compute_two_head_loss(
                b_logit,
                h_logit,
                yb_batch,
                yh_batch,
                benefit_pos_weight=benefit_pos_weight,
                harm_pos_weight=harm_pos_weight,
                exclusivity_weight=exclusivity_weight,
            )
            losses["total"].backward()
            optimizer.step()
            running += float(losses["total"].detach().cpu()) * len(x_batch)
            seen += len(x_batch)

        model.eval()
        dev_total = 0.0
        dev_seen = 0
        with torch.no_grad():
            for start in range(0, len(x_dev), int(batch_size)):
                xb = x_dev_t[start : start + int(batch_size)].to(device)
                ybb = yb_dev_t[start : start + int(batch_size)].to(device)
                yhb = yh_dev_t[start : start + int(batch_size)].to(device)
                b_logit, h_logit = model(xb)
                losses = compute_two_head_loss(
                    b_logit,
                    h_logit,
                    ybb,
                    yhb,
                    benefit_pos_weight=benefit_pos_weight,
                    harm_pos_weight=harm_pos_weight,
                    exclusivity_weight=exclusivity_weight,
                )
                dev_total += float(losses["total"].detach().cpu()) * len(xb)
                dev_seen += len(xb)
        train_loss = running / max(seen, 1)
        dev_loss = dev_total / max(dev_seen, 1)
        print(f"Epoch {epoch:03d} | train_loss {train_loss:.6f} | dev_loss {dev_loss:.6f}", flush=True)

        if dev_loss < best_dev_loss - 1e-6:
            best_dev_loss = dev_loss
            best_state = copy.deepcopy({key: value.detach().cpu() for key, value in model.state_dict().items()})
            bad_epochs = 0
        else:
            bad_epochs += 1
        if bad_epochs >= int(patience):
            print("EARLY_STOP_EPOCH =", epoch)
            break

    if best_state is None:
        raise RuntimeError("No router checkpoint was selected")
    model.load_state_dict(best_state)
    model.to(device).eval()
    meta = {
        "input_dim": len(FEATURE_NAMES),
        "hidden_dim": int(hidden_dim),
        "dropout": float(dropout),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "epochs_ran": int(epochs_ran),
        "best_dev_loss": float(best_dev_loss),
        "benefit_pos_weight": float(benefit_pos_weight),
        "harm_pos_weight": float(harm_pos_weight),
        "exclusivity_weight": float(exclusivity_weight),
    }
    return model, mean, std, meta


def _predict_probabilities(
    model: TwoHeadUtilityRouter,
    features: np.ndarray,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    device: torch.device,
    batch_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    if len(features) == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    x = apply_feature_standardization(features, feature_mean, feature_std)
    benefit = []
    harm = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(x), int(batch_size)):
            xb = torch.from_numpy(x[start : start + int(batch_size)]).to(device)
            b_logit, h_logit = model(xb)
            benefit.append(torch.sigmoid(b_logit).cpu().numpy())
            harm.append(torch.sigmoid(h_logit).cpu().numpy())
    return np.concatenate(benefit).astype(np.float32), np.concatenate(harm).astype(np.float32)


def prepare_user_state(
    *,
    user_id: int,
    target_dict: Mapping[int, Iterable[int]],
    mask_dict: Mapping[int, Iterable[int]],
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    user_a3: np.ndarray,
    item_a3: np.ndarray,
    group_info: Mapping,
    candidate_k: int,
    protected_topk: int,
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
    top0_100 = set(topk_indices_1d(z0, candidate_k).tolist())
    candidates = candidate_items_a3_minus_a0(
        z0,
        z3,
        candidate_k=candidate_k,
        protected_topk=protected_topk,
    )
    return {
        "user_id": int(user_id),
        "targets": as_int_set(target_dict.get(int(user_id))),
        "z0": z0,
        "z3": z3,
        "rank0": rank0,
        "rank3": rank3,
        "base_top20": base_top20,
        "a3_top20": a3_top20,
        "static_top20": static_top20,
        "top0_100": top0_100,
        "candidates": candidates,
        "item_pop_norm": np.asarray(group_info["item_pop_norm"], dtype=np.float32),
        "user_activity_norm": float(group_info["user_act_norm"][int(user_id)]),
        "item_group": np.asarray(group_info["item_group"], dtype=np.int64),
    }


def predict_state_for_k(
    state: Mapping,
    promote_k: int,
    model: TwoHeadUtilityRouter,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    device: torch.device,
) -> dict:
    candidates = np.asarray(state["candidates"], dtype=np.int64)
    features = build_candidate_features(
        items=candidates,
        promote_k=int(promote_k),
        z0=state["z0"],
        z3=state["z3"],
        rank0_pct=state["rank0"],
        rank3_pct=state["rank3"],
        top0_100=state["top0_100"],
        item_pop_norm=state["item_pop_norm"],
        user_activity_norm=state["user_activity_norm"],
        item_group=state["item_group"],
    )
    p_benefit, p_harm = _predict_probabilities(model, features, feature_mean, feature_std, device)
    return {
        "items": candidates,
        "features": features,
        "p_benefit": p_benefit,
        "p_harm": p_harm,
    }


def build_grid(
    promotion_ks: Sequence[int],
    budgets: Sequence[int],
    thresholds: Sequence[float],
    harm_lambdas: Sequence[float],
) -> list[dict]:
    return [
        {
            "promote_k": int(k),
            "budget": int(b),
            "threshold": float(t),
            "harm_lambda": float(h),
        }
        for k, b, t, h in itertools.product(promotion_ks, budgets, thresholds, harm_lambdas)
    ]


def select_config_on_dev(
    *,
    user_ids: Sequence[int],
    target_dict: Mapping[int, Iterable[int]],
    mask_dict: Mapping[int, Iterable[int]],
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    user_a3: np.ndarray,
    item_a3: np.ndarray,
    group_info: Mapping,
    model: TwoHeadUtilityRouter,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    candidate_k: int,
    protected_topk: int,
    grid: Sequence[Mapping],
    device: torch.device,
) -> tuple[dict, list[dict]]:
    boxes = [MetricAccumulator() for _ in grid]
    promotion_totals = np.zeros(len(grid), dtype=np.float64)
    evaluated_users = 0
    grid_by_k: dict[int, list[int]] = {}
    for index, row in enumerate(grid):
        grid_by_k.setdefault(int(row["promote_k"]), []).append(index)

    for count, user_id in enumerate(user_ids, 1):
        state = prepare_user_state(
            user_id=int(user_id),
            target_dict=target_dict,
            mask_dict=mask_dict,
            user_a0=user_a0,
            item_a0=item_a0,
            user_a3=user_a3,
            item_a3=item_a3,
            group_info=group_info,
            candidate_k=candidate_k,
            protected_topk=protected_topk,
        )
        if not state["targets"]:
            continue
        evaluated_users += 1
        for promote_k, grid_indices in grid_by_k.items():
            prediction = predict_state_for_k(
                state,
                promote_k,
                model,
                feature_mean,
                feature_std,
                device,
            )
            for grid_index in grid_indices:
                cfg = grid[grid_index]
                selected, _q = select_candidates_by_net_utility(
                    prediction["items"],
                    prediction["p_benefit"],
                    prediction["p_harm"],
                    harm_lambda=cfg["harm_lambda"],
                    threshold=cfg["threshold"],
                    budget=cfg["budget"],
                )
                ranking = promote_candidates_at_boundary(
                    state["base_top20"],
                    selected,
                    promote_k=promote_k,
                    max_k=20,
                )
                boxes[grid_index].add(ranking, state["targets"])
                promotion_totals[grid_index] += len(selected)
        if count % 500 == 0:
            print(f"Route-dev users evaluated: {count}/{len(user_ids)}", flush=True)

    rows = []
    for index, cfg in enumerate(grid):
        metrics = boxes[index].result()
        row = {
            **dict(cfg),
            **metrics,
            "balanced_score": balanced_metric_score(metrics),
            "avg_promotions": float(promotion_totals[index] / max(evaluated_users, 1)),
        }
        rows.append(row)
    return choose_best_grid_row(rows), rows


def evaluate_selected_config(
    *,
    user_ids: Sequence[int],
    target_dict: Mapping[int, Iterable[int]],
    mask_dict: Mapping[int, Iterable[int]],
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    user_a3: np.ndarray,
    item_a3: np.ndarray,
    group_info: Mapping,
    model: TwoHeadUtilityRouter,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    candidate_k: int,
    protected_topk: int,
    config: Mapping,
    device: torch.device,
) -> tuple[dict, dict]:
    acc = {name: MetricAccumulator() for name in ["A0", "A3", "StaticFusion", "RACR_V11"]}
    promotions = 0
    candidate_rows = 0
    benefit_sum = 0.0
    harm_sum = 0.0
    users = 0

    for count, user_id in enumerate(user_ids, 1):
        state = prepare_user_state(
            user_id=int(user_id),
            target_dict=target_dict,
            mask_dict=mask_dict,
            user_a0=user_a0,
            item_a0=item_a0,
            user_a3=user_a3,
            item_a3=item_a3,
            group_info=group_info,
            candidate_k=candidate_k,
            protected_topk=protected_topk,
        )
        if not state["targets"]:
            continue
        prediction = predict_state_for_k(
            state,
            int(config["promote_k"]),
            model,
            feature_mean,
            feature_std,
            device,
        )
        selected, _q = select_candidates_by_net_utility(
            prediction["items"],
            prediction["p_benefit"],
            prediction["p_harm"],
            harm_lambda=float(config["harm_lambda"]),
            threshold=float(config["threshold"]),
            budget=int(config["budget"]),
        )
        racr_ranking = promote_candidates_at_boundary(
            state["base_top20"],
            selected,
            promote_k=int(config["promote_k"]),
            max_k=20,
        )
        acc["A0"].add(state["base_top20"], state["targets"])
        acc["A3"].add(state["a3_top20"], state["targets"])
        acc["StaticFusion"].add(state["static_top20"], state["targets"])
        acc["RACR_V11"].add(racr_ranking, state["targets"])
        users += 1
        promotions += len(selected)
        candidate_rows += len(prediction["items"])
        benefit_sum += float(np.sum(prediction["p_benefit"]))
        harm_sum += float(np.sum(prediction["p_harm"]))
        if count % 500 == 0:
            print(f"Evaluation users: {count}/{len(user_ids)}", flush=True)

    results = {name: box.result() for name, box in acc.items()}
    behavior = {
        "users": int(users),
        "avg_promotions_per_user": float(promotions / max(users, 1)),
        "candidate_selection_rate": float(promotions / max(candidate_rows, 1)),
        "candidate_benefit_probability_mean": float(benefit_sum / max(candidate_rows, 1)),
        "candidate_harm_probability_mean": float(harm_sum / max(candidate_rows, 1)),
    }
    return results, behavior


def relative_comparison(a: Mapping[str, float], b: Mapping[str, float]) -> dict:
    output = {}
    for key in METRIC_KEYS:
        base = float(b[key])
        delta = float(a[key]) - base
        output[key] = {
            "absolute_delta": delta,
            "relative_delta_percent": None if abs(base) < 1e-12 else delta / base * 100.0,
        }
    output["average_relative_delta_percent"] = float(
        np.mean([output[key]["relative_delta_percent"] for key in METRIC_KEYS])
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["sports", "clothing", "baby"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--a0_path", required=True)
    parser.add_argument("--a3_path", required=True)
    parser.add_argument("--data_dir", default="formal_racr_v11_data")
    parser.add_argument("--output_dir", default="formal_racr_v11_results")
    parser.add_argument("--candidate_k", type=int, default=100)
    parser.add_argument("--protected_topk", type=int, default=20)
    parser.add_argument("--promotion_ks", type=int, nargs="+", default=[10, 20])
    parser.add_argument("--budgets", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3, 0.4])
    parser.add_argument("--harm_lambdas", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0])
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--exclusivity_weight", type=float, default=0.10)
    parser.add_argument("--pos_weight_cap", type=float, default=100.0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    set_seed(args.seed)

    data_path = Path(args.data_dir) / args.dataset / f"seed{args.seed}"
    train_data = _load_npz(data_path / "route_train_counterfactual.npz")
    dev_data = _load_npz(data_path / "route_dev_counterfactual.npz")
    metadata = json.loads((data_path / "counterfactual_metadata.json").read_text(encoding="utf-8"))

    model, feature_mean, feature_std, model_meta = train_router(
        train_data,
        dev_data,
        seed=args.seed,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        exclusivity_weight=args.exclusivity_weight,
        pos_weight_cap=args.pos_weight_cap,
        device=device,
    )

    from MITRec.load_data import load_data

    user_a0, item_a0 = load_embeddings(args.a0_path)
    user_a3, item_a3 = load_embeddings(args.a3_path)
    (
        train_edges,
        _valid_edges,
        _test_edges,
        _train_user_items,
        _train_mask,
        valid_user_items,
        valid_mask,
        test_user_items,
        test_mask,
        num_users,
        num_items,
        _v_feat,
        _t_feat,
    ) = load_data(args.dataset)
    group_info = build_group_info(train_edges, num_users, num_items)

    grid = build_grid(args.promotion_ks, args.budgets, args.thresholds, args.harm_lambdas)
    selected, selection_table = select_config_on_dev(
        user_ids=metadata["route_dev_users"],
        target_dict=valid_user_items,
        mask_dict=valid_mask,
        user_a0=user_a0,
        item_a0=item_a0,
        user_a3=user_a3,
        item_a3=item_a3,
        group_info=group_info,
        model=model,
        feature_mean=feature_mean,
        feature_std=feature_std,
        candidate_k=args.candidate_k,
        protected_topk=args.protected_topk,
        grid=grid,
        device=device,
    )

    print("SELECTED_PROMOTE_K =", selected["promote_k"])
    print("SELECTED_BUDGET =", selected["budget"])
    print("SELECTED_THRESHOLD =", selected["threshold"])
    print("SELECTED_HARM_LAMBDA =", selected["harm_lambda"])
    print("SELECTED_DEV_BALANCED_SCORE =", selected["balanced_score"])

    test_users = sorted(int(u) for u, items in test_user_items.items() if len(as_int_set(items)) > 0)
    test_results, behavior = evaluate_selected_config(
        user_ids=test_users,
        target_dict=test_user_items,
        mask_dict=test_mask,
        user_a0=user_a0,
        item_a0=item_a0,
        user_a3=user_a3,
        item_a3=item_a3,
        group_info=group_info,
        model=model,
        feature_mean=feature_mean,
        feature_std=feature_std,
        candidate_k=args.candidate_k,
        protected_topk=args.protected_topk,
        config=selected,
        device=device,
    )

    comparisons = {
        "RACR_V11_vs_A0": relative_comparison(test_results["RACR_V11"], test_results["A0"]),
        "RACR_V11_vs_StaticFusion": relative_comparison(test_results["RACR_V11"], test_results["StaticFusion"]),
    }

    out_dir = Path(args.output_dir) / args.dataset / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "racr_v11_model.pt"
    result_path = out_dir / "racr_v11_results.json"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "feature_mean": feature_mean,
            "feature_std": feature_std,
            "feature_names": FEATURE_NAMES,
            "model_meta": model_meta,
            "selected_config": {key: selected[key] for key in ["promote_k", "budget", "threshold", "harm_lambda"]},
        },
        model_path,
    )
    payload = {
        "dataset": args.dataset,
        "seed": int(args.seed),
        "method": "RACR-V1.1 Counterfactual Utility-Aware Selective Candidate Promotion",
        "evaluation_protocol": "A0/A3 fixed; validation users split route-train/route-dev before counterfactual labeling; route-dev selects routing configuration; test evaluated once",
        "test_evaluation_count": 1,
        "candidate_definition": f"Top{args.candidate_k}(A3) minus Top{args.protected_topk}(A0)",
        "feature_names": FEATURE_NAMES,
        "model_meta": model_meta,
        "selected_config": selected,
        "selection_table": selection_table,
        "test_results": test_results,
        "routing_behavior": behavior,
        "comparisons": comparisons,
        "counterfactual_metadata": {
            "train_summary": metadata["train_summary"],
            "dev_summary": metadata["dev_summary"],
            "route_train_users": len(metadata["route_train_users"]),
            "route_dev_users": len(metadata["route_dev_users"]),
        },
        "degree_thresholds_from_train": {
            "median": float(group_info["median_degree"]),
            "p90": float(group_info["p90_degree"]),
        },
        "model_path": str(model_path),
    }
    result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("TEST RESULTS")
    for name, result in test_results.items():
        print(name, "=", result)
    print("RACR_V11_AVG_PROMOTIONS_PER_USER =", behavior["avg_promotions_per_user"])
    print("RACR_V11_SELECTION_RATE =", behavior["candidate_selection_rate"])
    print("RACR_V11_BENEFIT_PROB_MEAN =", behavior["candidate_benefit_probability_mean"])
    print("RACR_V11_HARM_PROB_MEAN =", behavior["candidate_harm_probability_mean"])
    print("RESULT_SAVED =", result_path)
    print("MODEL_SAVED =", model_path)


if __name__ == "__main__":
    main()
