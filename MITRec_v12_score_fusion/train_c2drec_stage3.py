#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
C²DRec Stage-3: shared/complementary low-rank representation decomposition.

The deployed student is a single embedding model:
    E_final = E_A0 + E_shared + E_complementary

Training-time roles:
  * shared branch learns the stable average knowledge of A0 and A3;
  * complementary branch learns only the teacher-specific residual on
    A0-dominant and A3-dominant samples;
  * consensus samples suppress unnecessary complementary residuals;
  * the two low-rank subspaces are regularized toward orthogonality.

This script reuses the deterministic data construction and validation evaluator
from train_c2drec_stage2.py. It never reads test targets.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# Ensure the sibling Stage-2 module is importable both in AutoDL and in tests.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import train_c2drec_stage2 as s2

METRICS = s2.METRICS
STATE_NAMES = s2.STATE_NAMES


def state_distribution(states: np.ndarray) -> dict:
    """Python-3.8-compatible state summary."""
    states = np.asarray(states, dtype=np.int64)
    total = max(int(states.size), 1)
    result = {}
    for state_id, name in enumerate(STATE_NAMES):
        result[name] = {
            "count": int(np.sum(states == state_id)),
            "rate": float(np.mean(states == state_id)),
        }
    result["total"] = total
    return result


def _orthogonal_bases(dim: int, rank: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    if rank <= 0:
        raise ValueError("rank must be positive")
    if 2 * rank > dim:
        raise ValueError("2 * rank must not exceed embedding dimension")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    matrix = torch.randn(dim, 2 * rank, generator=generator)
    q, _ = torch.linalg.qr(matrix, mode="reduced")
    shared = q[:, :rank].T.contiguous()
    complementary = q[:, rank:2 * rank].T.contiguous()
    return shared, complementary


class SharedComplementaryStudent(nn.Module):
    """Single deployable student with two training-time low-rank subspaces."""

    def __init__(self, user_base: np.ndarray, item_base: np.ndarray, rank: int = 16, seed: int = 42):
        super().__init__()
        user_tensor = torch.as_tensor(user_base, dtype=torch.float32)
        item_tensor = torch.as_tensor(item_base, dtype=torch.float32)
        if user_tensor.ndim != 2 or item_tensor.ndim != 2:
            raise ValueError("user_base and item_base must be rank-2 matrices")
        if user_tensor.shape[1] != item_tensor.shape[1]:
            raise ValueError("user/item embedding dimensions must match")

        dim = int(user_tensor.shape[1])
        shared_basis, comp_basis = _orthogonal_bases(dim, int(rank), int(seed))

        self.register_buffer("user_base", user_tensor)
        self.register_buffer("item_base", item_tensor)
        self.register_buffer("shared_basis_init", shared_basis.clone())
        self.register_buffer("comp_basis_init", comp_basis.clone())

        self.user_shared_code = nn.Parameter(torch.zeros(user_tensor.shape[0], rank))
        self.item_shared_code = nn.Parameter(torch.zeros(item_tensor.shape[0], rank))
        self.user_comp_code = nn.Parameter(torch.zeros(user_tensor.shape[0], rank))
        self.item_comp_code = nn.Parameter(torch.zeros(item_tensor.shape[0], rank))

        self.shared_basis = nn.Parameter(shared_basis)
        self.comp_basis = nn.Parameter(comp_basis)

    @staticmethod
    def _project(code: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
        return code @ basis

    def _selected_embeddings(
        self,
        users: torch.Tensor,
        positives: torch.Tensor,
        negatives: torch.Tensor,
        include_complementary: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        user_shared = self._project(self.user_shared_code[users], self.shared_basis)
        pos_shared = self._project(self.item_shared_code[positives], self.shared_basis)
        neg_shared = self._project(self.item_shared_code[negatives], self.shared_basis)

        user = self.user_base[users] + user_shared
        pos = self.item_base[positives] + pos_shared
        neg = self.item_base[negatives] + neg_shared

        if include_complementary:
            user = user + self._project(self.user_comp_code[users], self.comp_basis)
            pos = pos + self._project(self.item_comp_code[positives], self.comp_basis)
            neg = neg + self._project(self.item_comp_code[negatives], self.comp_basis)
        return user, pos, neg

    def shared_margin(
        self,
        users: torch.Tensor,
        positives: torch.Tensor,
        negatives: torch.Tensor,
    ) -> torch.Tensor:
        user, pos, neg = self._selected_embeddings(users, positives, negatives, False)
        return (user * pos).sum(dim=-1) - (user * neg).sum(dim=-1)

    def margin(
        self,
        users: torch.Tensor,
        positives: torch.Tensor,
        negatives: torch.Tensor,
    ) -> torch.Tensor:
        user, pos, neg = self._selected_embeddings(users, positives, negatives, True)
        return (user * pos).sum(dim=-1) - (user * neg).sum(dim=-1)

    def full_embeddings(self) -> tuple[torch.Tensor, torch.Tensor]:
        user = (
            self.user_base
            + self._project(self.user_shared_code, self.shared_basis)
            + self._project(self.user_comp_code, self.comp_basis)
        )
        item = (
            self.item_base
            + self._project(self.item_shared_code, self.shared_basis)
            + self._project(self.item_comp_code, self.comp_basis)
        )
        return user, item

    def selected_anchor(
        self,
        users: torch.Tensor,
        positives: torch.Tensor,
        negatives: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shared = (
            self.user_shared_code[users].pow(2).mean()
            + self.item_shared_code[positives].pow(2).mean()
            + self.item_shared_code[negatives].pow(2).mean()
        ) / 3.0
        comp = (
            self.user_comp_code[users].pow(2).mean()
            + self.item_comp_code[positives].pow(2).mean()
            + self.item_comp_code[negatives].pow(2).mean()
        ) / 3.0
        shared = shared + 0.01 * (self.shared_basis - self.shared_basis_init).pow(2).mean()
        comp = comp + 0.01 * (self.comp_basis - self.comp_basis_init).pow(2).mean()
        return shared, comp

    def subspace_orthogonality(self) -> torch.Tensor:
        shared = F.normalize(self.shared_basis, dim=1, eps=1e-8)
        comp = F.normalize(self.comp_basis, dim=1, eps=1e-8)
        return (shared @ comp.T).pow(2).mean()


def _balanced_group_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    states: torch.Tensor,
    state_ids: Sequence[int],
) -> torch.Tensor:
    losses = []
    for state_id in state_ids:
        mask = states == int(state_id)
        if bool(mask.any()):
            losses.append(F.smooth_l1_loss(prediction[mask], target[mask]))
    if losses:
        return torch.stack(losses).mean()
    return prediction.sum() * 0.0


def decomposition_kd_losses(
    shared_z: torch.Tensor,
    full_z: torch.Tensor,
    z0: torch.Tensor,
    z3: torch.Tensor,
    states: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Return shared, complementary, and consensus-suppression losses."""
    average_target = 0.5 * (z0 + z3)
    shared_kd = _balanced_group_loss(
        shared_z, average_target, states, (0, 1, 2)
    )

    predicted_residual = full_z - shared_z
    target_residual = torch.zeros_like(predicted_residual)
    target_residual = torch.where(states == 1, z0 - average_target, target_residual)
    target_residual = torch.where(states == 2, z3 - average_target, target_residual)
    complementary_kd = _balanced_group_loss(
        predicted_residual, target_residual, states, (1, 2)
    )

    consensus = states == 0
    if bool(consensus.any()):
        consensus_zero = F.smooth_l1_loss(
            predicted_residual[consensus], torch.zeros_like(predicted_residual[consensus])
        )
    else:
        consensus_zero = predicted_residual.sum() * 0.0

    return {
        "shared_kd": shared_kd,
        "complementary_kd": complementary_kd,
        "consensus_zero": consensus_zero,
    }


@torch.no_grad()
def evaluate_fixed_score_fusion(
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    user_a3: np.ndarray,
    item_a3: np.ndarray,
    valid_user_items_dict: Mapping[int, Iterable[int]],
    valid_mask_user_items_dict: Mapping[int, Iterable[int]],
    device: torch.device,
    batch_size: int,
) -> dict[str, float]:
    u0 = torch.as_tensor(user_a0, dtype=torch.float32, device=device)
    i0 = torch.as_tensor(item_a0, dtype=torch.float32, device=device)
    u3 = torch.as_tensor(user_a3, dtype=torch.float32, device=device)
    i3 = torch.as_tensor(item_a3, dtype=torch.float32, device=device)
    user_ids = [
        int(u) for u, items in valid_user_items_dict.items()
        if len(set(int(x) for x in items)) > 0
    ]
    sums = {key: 0.0 for key in METRICS}
    for start in range(0, len(user_ids), batch_size):
        batch_users = user_ids[start:start + batch_size]
        uid = torch.tensor(batch_users, dtype=torch.long, device=device)
        scores = 0.5 * ((u0[uid] @ i0.T) + (u3[uid] @ i3.T))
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
                sums["recall@{}".format(k)] += hits / max(len(targets), 1)
                sums["ndcg@{}".format(k)] += s2.ndcg_single_ranking(rec, targets, k)
    denom = max(len(user_ids), 1)
    metrics = {key: float(value / denom) for key, value in sums.items()}
    metrics["balanced_score"] = s2.balanced_score(metrics)
    metrics["users"] = len(user_ids)
    return metrics


@torch.no_grad()
def heldout_decomposition_diagnostics(
    model: SharedComplementaryStudent,
    dataset: TensorDataset,
    indices: np.ndarray,
    scale0: float,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    subset = torch.utils.data.Subset(dataset, indices.tolist())
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False)
    accum = {}
    for name in STATE_NAMES:
        accum[name] = {
            "count": 0,
            "positive_margin": 0,
            "full_error": 0.0,
            "shared_error": 0.0,
            "comp_error": 0.0,
            "comp_abs": 0.0,
        }
    model.eval()
    for users, pos, neg, z0, z3, states in loader:
        users = users.to(device)
        pos = pos.to(device)
        neg = neg.to(device)
        z0 = z0.to(device)
        z3 = z3.to(device)
        states = states.to(device)
        shared_z = model.shared_margin(users, pos, neg) / scale0
        full_margin = model.margin(users, pos, neg)
        full_z = full_margin / scale0
        average_target = 0.5 * (z0 + z3)
        final_target = average_target.clone()
        final_target = torch.where(states == 1, z0, final_target)
        final_target = torch.where(states == 2, z3, final_target)
        target_residual = final_target - average_target
        predicted_residual = full_z - shared_z
        for state_id, name in enumerate(STATE_NAMES):
            mask = states == state_id
            count = int(mask.sum().item())
            if count == 0:
                continue
            row = accum[name]
            row["count"] += count
            row["positive_margin"] += int((full_margin[mask] > 0).sum().item())
            row["full_error"] += float(torch.abs(full_z[mask] - final_target[mask]).sum().item())
            row["shared_error"] += float(torch.abs(shared_z[mask] - average_target[mask]).sum().item())
            row["comp_error"] += float(torch.abs(predicted_residual[mask] - target_residual[mask]).sum().item())
            row["comp_abs"] += float(torch.abs(predicted_residual[mask]).sum().item())
    result = {}
    for name, row in accum.items():
        count = row["count"]
        result[name] = {
            "count": count,
            "positive_margin_rate": None if count == 0 else row["positive_margin"] / count,
            "mean_abs_full_target_error": None if count == 0 else row["full_error"] / count,
            "mean_abs_shared_target_error": None if count == 0 else row["shared_error"] / count,
            "mean_abs_complementary_target_error": None if count == 0 else row["comp_error"] / count,
            "mean_abs_complementary_contribution": None if count == 0 else row["comp_abs"] / count,
        }
    shared = F.normalize(model.shared_basis, dim=1, eps=1e-8)
    comp = F.normalize(model.comp_basis, dim=1, eps=1e-8)
    cosines = torch.abs(shared @ comp.T)
    result["subspace"] = {
        "orthogonality_loss": float(model.subspace_orthogonality().cpu()),
        "mean_abs_cosine": float(cosines.mean().cpu()),
        "max_abs_cosine": float(cosines.max().cpu()),
    }
    return result


def train_decomposed_student(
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
    rank: int,
    shared_kd_weight: float,
    comp_kd_weight: float,
    consensus_zero_weight: float,
    orth_weight: float,
    shared_anchor_weight: float,
    comp_anchor_weight: float,
    patience: int,
    seed: int,
) -> tuple[SharedComplementaryStudent, dict[str, Any]]:
    s2.set_seed(seed)
    model = SharedComplementaryStudent(user_a0, item_a0, rank=rank, seed=seed).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        torch.utils.data.Subset(dataset, train_indices.tolist()),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    with torch.no_grad():
        initial_user, initial_item = model.full_embeddings()
        initial_metrics = s2.evaluate_embeddings(
            initial_user, initial_item,
            valid_user_items_dict, valid_mask_user_items_dict,
            device, eval_batch_size,
        )

    best_score = float(initial_metrics["balanced_score"])
    best_epoch = 0
    best_metrics = copy.deepcopy(initial_metrics)
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    patience_count = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        sums = {
            "total": 0.0,
            "bpr": 0.0,
            "shared_kd": 0.0,
            "comp_kd": 0.0,
            "consensus_zero": 0.0,
            "orth": 0.0,
            "shared_anchor": 0.0,
            "comp_anchor": 0.0,
        }
        batches = 0
        for users, pos, neg, z0, z3, states in loader:
            users = users.to(device)
            pos = pos.to(device)
            neg = neg.to(device)
            z0 = z0.to(device)
            z3 = z3.to(device)
            states = states.to(device)

            shared_margin = model.shared_margin(users, pos, neg)
            full_margin = model.margin(users, pos, neg)
            shared_z = shared_margin / scale0
            full_z = full_margin / scale0
            kd = decomposition_kd_losses(shared_z, full_z, z0, z3, states)
            bpr = F.softplus(-full_margin).mean()
            orth = model.subspace_orthogonality()
            shared_anchor, comp_anchor = model.selected_anchor(users, pos, neg)
            loss = (
                bpr
                + shared_kd_weight * kd["shared_kd"]
                + comp_kd_weight * kd["complementary_kd"]
                + consensus_zero_weight * kd["consensus_zero"]
                + orth_weight * orth
                + shared_anchor_weight * shared_anchor
                + comp_anchor_weight * comp_anchor
            )
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("non-finite Stage-3 loss at epoch {}".format(epoch))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            sums["total"] += float(loss.detach().cpu())
            sums["bpr"] += float(bpr.detach().cpu())
            sums["shared_kd"] += float(kd["shared_kd"].detach().cpu())
            sums["comp_kd"] += float(kd["complementary_kd"].detach().cpu())
            sums["consensus_zero"] += float(kd["consensus_zero"].detach().cpu())
            sums["orth"] += float(orth.detach().cpu())
            sums["shared_anchor"] += float(shared_anchor.detach().cpu())
            sums["comp_anchor"] += float(comp_anchor.detach().cpu())
            batches += 1

        model.eval()
        with torch.no_grad():
            user_emb, item_emb = model.full_embeddings()
            metrics = s2.evaluate_embeddings(
                user_emb, item_emb,
                valid_user_items_dict, valid_mask_user_items_dict,
                device, eval_batch_size,
            )
        row = {"epoch": epoch}
        for key, value in sums.items():
            row["train_{}".format(key)] = value / max(batches, 1)
        row.update(metrics)
        history.append(row)
        print("C2DREC_STAGE3_EPOCH = {}".format(json.dumps(row, ensure_ascii=False)), flush=True)

        score = float(metrics["balanced_score"])
        if score > best_score + 1e-12:
            best_score = score
            best_epoch = epoch
            best_metrics = copy.deepcopy(metrics)
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                break

    model.load_state_dict(best_state)
    diagnostics = heldout_decomposition_diagnostics(
        model, dataset, holdout_indices, scale0, device, batch_size
    )
    summary = {
        "method": "c2drec_shared_complementary",
        "initial_metrics": initial_metrics,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "heldout_state_diagnostics": diagnostics,
        "history": history,
    }
    return model, summary


def metric_delta(method: Mapping[str, float], baseline: Mapping[str, float]) -> dict[str, float]:
    result = {}
    for key in list(METRICS) + ["balanced_score"]:
        result[key] = float(method[key] - baseline[key])
    return result


def discover_stage2_result(project_root: Path, dataset: str, seed: int) -> Path:
    candidates = [
        project_root / "formal_c2drec_stage2b_results" / "kd02" / dataset / "seed{}".format(seed) / "c2drec_stage2_smoke.json",
        project_root / "formal_c2drec_stage2_results" / dataset / "seed{}".format(seed) / "c2drec_stage2_smoke.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find a Stage-2 result. Pass --stage2_result explicitly."
    )


def run_selftest() -> None:
    user = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    item = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    model = SharedComplementaryStudent(user, item, rank=1, seed=7)
    full_user, full_item = model.full_embeddings()
    assert torch.allclose(full_user, torch.from_numpy(user))
    assert torch.allclose(full_item, torch.from_numpy(item))
    assert float(model.subspace_orthogonality().detach()) < 1e-10

    shared_z = torch.tensor([0.9, 0.9, 0.9, 0.9], requires_grad=True)
    full_z = torch.tensor([0.9, 0.9, 0.9, 0.9], requires_grad=True)
    z0 = torch.tensor([1.0, 1.5, 0.4, -0.2])
    z3 = torch.tensor([1.0, 0.5, 1.4, -0.1])
    states = torch.tensor([0, 1, 2, 3])
    losses = decomposition_kd_losses(shared_z, full_z, z0, z3, states)
    total = losses["shared_kd"] + losses["complementary_kd"] + losses["consensus_zero"]
    total.backward()
    assert torch.isfinite(total)
    assert full_z.grad is not None

    distribution = state_distribution(np.array([0, 0, 1, 2, 3], dtype=np.int64))
    assert distribution["total"] == 5
    print("C2DREC_STAGE3_SELFTEST = PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("selftest", "smoke", "formal"), default="smoke")
    parser.add_argument("--dataset", choices=("sports", "clothing", "baby"), default="sports")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--stage2_result", default=None)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--shared_kd_weight", type=float, default=0.20)
    parser.add_argument("--comp_kd_weight", type=float, default=0.50)
    parser.add_argument("--consensus_zero_weight", type=float, default=0.10)
    parser.add_argument("--orth_weight", type=float, default=0.01)
    parser.add_argument("--shared_anchor_weight", type=float, default=1e-4)
    parser.add_argument("--comp_anchor_weight", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--output_dir", default="formal_c2drec_stage3_results")
    args = parser.parse_args()

    if args.mode == "selftest":
        run_selftest()
        return

    project_root = Path(args.project_root).resolve()
    stage2_path = Path(args.stage2_result).resolve() if args.stage2_result else discover_stage2_result(project_root, args.dataset, args.seed)
    with stage2_path.open("r", encoding="utf-8") as handle:
        stage2 = json.load(handle)
    if stage2.get("dataset") != args.dataset or int(stage2.get("seed")) != args.seed:
        raise ValueError("Stage-2 result dataset/seed does not match requested run")

    config2 = stage2["config"]
    max_samples = int(args.max_samples or config2["max_samples"])
    epochs = int(args.epochs or config2["epochs"])
    delta = float(config2["delta"])
    pool_size = int(config2["pool_size"])
    holdout_rate = float(config2["holdout_rate"])
    a0_path = stage2["a0_path"]
    a3_path = stage2["a3_path"]

    from MITRec.load_data import load_data
    from formal_dynamic_gate_fusion_v4_complementary import load_embeddings

    print("=" * 100)
    print("C²DRec Stage-3: Shared/Complementary Low-Rank Representation Decomposition")
    print("=" * 100)
    print("stage2_result =", str(stage2_path))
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

    loaded = load_data(args.dataset)
    train_edges = loaded[0]
    train_user_items_dict = loaded[3]
    valid_user_items_dict = loaded[5]
    valid_mask_user_items_dict = loaded[6]
    num_users = loaded[9]
    num_items = loaded[10]

    samples = s2.build_hard_union_samples(
        np.asarray(train_edges, dtype=np.int64),
        train_user_items_dict,
        num_users,
        num_items,
        user_a0,
        item_a0,
        user_a3,
        item_a3,
        max_samples=max_samples,
        pool_size=pool_size,
        chunk_size=512,
        seed=args.seed,
        delta=delta,
    )
    print("C2DREC_STAGE3_STATE_DISTRIBUTION =", json.dumps(state_distribution(samples.states), ensure_ascii=False), flush=True)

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
    holdout_count = max(1, int(round(len(dataset) * holdout_rate)))
    holdout_indices = order[:holdout_count]
    train_indices = order[holdout_count:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device =", device)

    static_metrics = evaluate_fixed_score_fusion(
        user_a0, item_a0, user_a3, item_a3,
        valid_user_items_dict, valid_mask_user_items_dict,
        device, args.eval_batch_size,
    )

    model, summary = train_decomposed_student(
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
        rank=args.rank,
        shared_kd_weight=args.shared_kd_weight,
        comp_kd_weight=args.comp_kd_weight,
        consensus_zero_weight=args.consensus_zero_weight,
        orth_weight=args.orth_weight,
        shared_anchor_weight=args.shared_anchor_weight,
        comp_anchor_weight=args.comp_anchor_weight,
        patience=args.patience,
        seed=args.seed,
    )

    metrics = summary["best_metrics"]
    a0_metrics = stage2["average_kd"]["initial_metrics"]
    avg_metrics = stage2["average_kd"]["best_metrics"]
    conditional_metrics = stage2["c2drec"]["best_metrics"]
    delta_a0 = metric_delta(metrics, a0_metrics)
    delta_avg = metric_delta(metrics, avg_metrics)
    delta_conditional = metric_delta(metrics, conditional_metrics)
    delta_static = metric_delta(metrics, static_metrics)

    baseline_a3_error = stage2["c2drec"]["heldout_state_diagnostics"]["a3_dominant"]["mean_abs_target_error"]
    stage3_a3_error = summary["heldout_state_diagnostics"]["a3_dominant"]["mean_abs_full_target_error"]
    checks = {
        "learned_checkpoint_after_epoch_zero": int(summary["best_epoch"]) > 0,
        "balanced_above_a0_initial": metrics["balanced_score"] > a0_metrics["balanced_score"] + 1e-12,
        "balanced_above_average_kd": metrics["balanced_score"] > avg_metrics["balanced_score"] + 1e-12,
        "balanced_above_conditional_kd": metrics["balanced_score"] > conditional_metrics["balanced_score"] + 1e-12,
        "at_least_three_metrics_not_below_conditional": sum(
            metrics[key] >= conditional_metrics[key] - 1e-12 for key in METRICS
        ) >= 3,
        "a3_dominant_error_improved": stage3_a3_error < baseline_a3_error,
    }
    decision = {
        "checks": checks,
        "passed_all": bool(all(checks.values())),
        "static_fusion_is_stretch_target": metrics["balanced_score"] >= static_metrics["balanced_score"],
        "interpretation": (
            "Pass supports the shared/complementary decomposition as the Stage-3 main-method prototype."
            if all(checks.values())
            else "Do not expand to other seeds yet; use branch diagnostics to identify whether shared or complementary learning failed."
        ),
    }

    config = {
        "rank": args.rank,
        "delta": delta,
        "pool_size": pool_size,
        "max_samples": max_samples,
        "epochs": epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "shared_kd_weight": args.shared_kd_weight,
        "comp_kd_weight": args.comp_kd_weight,
        "consensus_zero_weight": args.consensus_zero_weight,
        "orth_weight": args.orth_weight,
        "shared_anchor_weight": args.shared_anchor_weight,
        "comp_anchor_weight": args.comp_anchor_weight,
        "holdout_rate": holdout_rate,
    }
    result = {
        "mode": args.mode,
        "dataset": args.dataset,
        "seed": args.seed,
        "stage2_result": str(stage2_path),
        "a0_path": a0_path,
        "a3_path": a3_path,
        "config": config,
        "state_distribution": state_distribution(samples.states),
        "baselines": {
            "a0_initial": a0_metrics,
            "average_kd": avg_metrics,
            "conditional_kd": conditional_metrics,
            "fixed_0.5_score_fusion": static_metrics,
        },
        "stage3": summary,
        "stage3_minus_a0": delta_a0,
        "stage3_minus_average_kd": delta_avg,
        "stage3_minus_conditional_kd": delta_conditional,
        "stage3_minus_fixed_0.5": delta_static,
        "decision": decision,
    }

    out_dir = Path(args.output_dir) / args.dataset / "seed{}".format(args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "c2drec_stage3_{}.json".format(args.mode)
    model_path = out_dir / "c2drec_stage3_{}_student.pt".format(args.mode)
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    torch.save(
        {
            "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "user_base": user_a0,
            "item_base": item_a0,
            "config": config,
            "best_metrics": metrics,
        },
        model_path,
    )

    print("C2DREC_STAGE3_BASELINES =", json.dumps(result["baselines"], ensure_ascii=False), flush=True)
    print("C2DREC_STAGE3_BEST =", json.dumps(summary, ensure_ascii=False), flush=True)
    print("C2DREC_STAGE3_MINUS_A0 =", json.dumps(delta_a0, ensure_ascii=False), flush=True)
    print("C2DREC_STAGE3_MINUS_AVERAGE_KD =", json.dumps(delta_avg, ensure_ascii=False), flush=True)
    print("C2DREC_STAGE3_MINUS_CONDITIONAL_KD =", json.dumps(delta_conditional, ensure_ascii=False), flush=True)
    print("C2DREC_STAGE3_MINUS_FIXED_0.5 =", json.dumps(delta_static, ensure_ascii=False), flush=True)
    print("C2DREC_STAGE3_DECISION =", json.dumps(decision, ensure_ascii=False), flush=True)
    print("RESULT_SAVED =", str(result_path), flush=True)
    print("MODEL_SAVED =", str(model_path), flush=True)


if __name__ == "__main__":
    main()
