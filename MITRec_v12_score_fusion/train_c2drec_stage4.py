#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
C²DRec Stage-4: fusion-equivalent consolidation with shared/complementary residual learning.

At epoch 0, a single concatenated embedding space exactly reproduces the
Fixed-0.5 score fusion:
    <[sqrt(.5)u0, sqrt(.5)u3], [sqrt(.5)i0, sqrt(.5)i3]>
      = .5<u0,i0> + .5<u3,i3>.

Training then learns two orthogonal low-rank residual spaces:
  * shared residual: conservative global correction while preserving fusion;
  * complementary residual: state-conditioned correction toward the locally
    dominant teacher on A0-dominant/A3-dominant samples.

The best checkpoint is selected on validation balanced score and epoch 0 is a
valid checkpoint, so this experiment cannot silently replace Fixed-0.5 with a
worse trained model.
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

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import train_c2drec_stage2 as s2

METRICS = s2.METRICS
STATE_NAMES = s2.STATE_NAMES


def fusion_equivalent_embeddings(
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    user_a3: np.ndarray,
    item_a3: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return one embedding pair whose dot products equal Fixed-0.5 fusion."""
    user_a0 = np.asarray(user_a0, dtype=np.float32)
    item_a0 = np.asarray(item_a0, dtype=np.float32)
    user_a3 = np.asarray(user_a3, dtype=np.float32)
    item_a3 = np.asarray(item_a3, dtype=np.float32)
    if user_a0.shape != user_a3.shape:
        raise ValueError("A0/A3 user embeddings must have the same shape")
    if item_a0.shape != item_a3.shape:
        raise ValueError("A0/A3 item embeddings must have the same shape")
    scale = np.float32(math.sqrt(0.5))
    user = np.concatenate((scale * user_a0, scale * user_a3), axis=1)
    item = np.concatenate((scale * item_a0, scale * item_a3), axis=1)
    return user.astype(np.float32), item.astype(np.float32)


def _orthogonal_bases(dim: int, rank: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    if rank <= 0:
        raise ValueError("rank must be positive")
    if 2 * rank > dim:
        raise ValueError("2 * rank must not exceed consolidated embedding dimension")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    matrix = torch.randn(dim, 2 * rank, generator=generator)
    q, _ = torch.linalg.qr(matrix, mode="reduced")
    return q[:, :rank].T.contiguous(), q[:, rank:2 * rank].T.contiguous()


class FusionEquivalentStudent(nn.Module):
    """Single deployable embedding model initialized exactly as Fixed-0.5."""

    def __init__(
        self,
        user_a0: np.ndarray,
        item_a0: np.ndarray,
        user_a3: np.ndarray,
        item_a3: np.ndarray,
        rank: int = 16,
        seed: int = 42,
    ):
        super().__init__()
        user_base, item_base = fusion_equivalent_embeddings(
            user_a0, item_a0, user_a3, item_a3
        )
        user_tensor = torch.as_tensor(user_base, dtype=torch.float32)
        item_tensor = torch.as_tensor(item_base, dtype=torch.float32)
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

    def _selected(
        self,
        users: torch.Tensor,
        positives: torch.Tensor,
        negatives: torch.Tensor,
        include_comp: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        user = self.user_base[users] + self._project(
            self.user_shared_code[users], self.shared_basis
        )
        pos = self.item_base[positives] + self._project(
            self.item_shared_code[positives], self.shared_basis
        )
        neg = self.item_base[negatives] + self._project(
            self.item_shared_code[negatives], self.shared_basis
        )
        if include_comp:
            user = user + self._project(self.user_comp_code[users], self.comp_basis)
            pos = pos + self._project(self.item_comp_code[positives], self.comp_basis)
            neg = neg + self._project(self.item_comp_code[negatives], self.comp_basis)
        return user, pos, neg

    def shared_margin(
        self, users: torch.Tensor, positives: torch.Tensor, negatives: torch.Tensor
    ) -> torch.Tensor:
        user, pos, neg = self._selected(users, positives, negatives, False)
        return (user * pos).sum(-1) - (user * neg).sum(-1)

    def margin(
        self, users: torch.Tensor, positives: torch.Tensor, negatives: torch.Tensor
    ) -> torch.Tensor:
        user, pos, neg = self._selected(users, positives, negatives, True)
        return (user * pos).sum(-1) - (user * neg).sum(-1)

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
        self, users: torch.Tensor, positives: torch.Tensor, negatives: torch.Tensor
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
    values = []
    for state_id in state_ids:
        mask = states == int(state_id)
        if bool(mask.any()):
            values.append(F.smooth_l1_loss(prediction[mask], target[mask]))
    return torch.stack(values).mean() if values else prediction.sum() * 0.0


def stage4_losses(
    shared_margin: torch.Tensor,
    full_margin: torch.Tensor,
    margin0: torch.Tensor,
    margin3: torch.Tensor,
    states: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Loss components in raw teacher-margin scale."""
    fusion_margin = 0.5 * (margin0 + margin3)
    fusion_preserve = F.smooth_l1_loss(shared_margin, fusion_margin)

    predicted_residual = full_margin - shared_margin
    target_residual = torch.zeros_like(predicted_residual)
    target_residual = torch.where(states == 1, margin0 - fusion_margin, target_residual)
    target_residual = torch.where(states == 2, margin3 - fusion_margin, target_residual)
    complementary_kd = _balanced_group_loss(
        predicted_residual, target_residual, states, (1, 2)
    )

    consensus = states == 0
    if bool(consensus.any()):
        consensus_zero = F.smooth_l1_loss(
            predicted_residual[consensus],
            torch.zeros_like(predicted_residual[consensus]),
        )
    else:
        consensus_zero = predicted_residual.sum() * 0.0

    return {
        "fusion_preserve": fusion_preserve,
        "complementary_kd": complementary_kd,
        "consensus_zero": consensus_zero,
    }


@torch.no_grad()
def heldout_diagnostics(
    model: FusionEquivalentStudent,
    dataset: TensorDataset,
    indices: np.ndarray,
    scale0: float,
    scale3: float,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    loader = DataLoader(
        torch.utils.data.Subset(dataset, indices.tolist()),
        batch_size=batch_size,
        shuffle=False,
    )
    accum = {
        name: {
            "count": 0,
            "fusion_error": 0.0,
            "full_target_error": 0.0,
            "comp_error": 0.0,
            "comp_abs": 0.0,
        }
        for name in STATE_NAMES
    }
    model.eval()
    for users, pos, neg, z0, z3, states in loader:
        users, pos, neg = users.to(device), pos.to(device), neg.to(device)
        z0, z3, states = z0.to(device), z3.to(device), states.to(device)
        margin0 = z0 * scale0
        margin3 = z3 * scale3
        fusion = 0.5 * (margin0 + margin3)
        shared = model.shared_margin(users, pos, neg)
        full = model.margin(users, pos, neg)
        target = fusion.clone()
        target = torch.where(states == 1, margin0, target)
        target = torch.where(states == 2, margin3, target)
        target_residual = target - fusion
        predicted_residual = full - shared
        for state_id, name in enumerate(STATE_NAMES):
            mask = states == state_id
            count = int(mask.sum().item())
            if count == 0:
                continue
            row = accum[name]
            row["count"] += count
            row["fusion_error"] += float(torch.abs(shared[mask] - fusion[mask]).sum().item())
            row["full_target_error"] += float(torch.abs(full[mask] - target[mask]).sum().item())
            row["comp_error"] += float(
                torch.abs(predicted_residual[mask] - target_residual[mask]).sum().item()
            )
            row["comp_abs"] += float(torch.abs(predicted_residual[mask]).sum().item())
    result = {}
    for name, row in accum.items():
        count = row["count"]
        result[name] = {
            "count": count,
            "mean_abs_shared_vs_fusion_error": None if count == 0 else row["fusion_error"] / count,
            "mean_abs_full_target_error": None if count == 0 else row["full_target_error"] / count,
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


def metric_delta(method: Mapping[str, float], baseline: Mapping[str, float]) -> dict:
    return {
        key: float(method[key] - baseline[key])
        for key in list(METRICS) + ["balanced_score"]
    }


def train_stage4(
    user_a0: np.ndarray,
    item_a0: np.ndarray,
    user_a3: np.ndarray,
    item_a3: np.ndarray,
    dataset: TensorDataset,
    train_indices: np.ndarray,
    holdout_indices: np.ndarray,
    valid_user_items_dict: Mapping[int, Iterable[int]],
    valid_mask_user_items_dict: Mapping[int, Iterable[int]],
    scale0: float,
    scale3: float,
    device: torch.device,
    epochs: int,
    batch_size: int,
    eval_batch_size: int,
    lr: float,
    rank: int,
    fusion_preserve_weight: float,
    comp_kd_weight: float,
    consensus_zero_weight: float,
    orth_weight: float,
    shared_anchor_weight: float,
    comp_anchor_weight: float,
    patience: int,
    seed: int,
) -> tuple[FusionEquivalentStudent, dict[str, Any]]:
    s2.set_seed(seed)
    model = FusionEquivalentStudent(
        user_a0, item_a0, user_a3, item_a3, rank=rank, seed=seed
    ).to(device)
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
            initial_user,
            initial_item,
            valid_user_items_dict,
            valid_mask_user_items_dict,
            device,
            eval_batch_size,
        )

    best_score = float(initial_metrics["balanced_score"])
    best_epoch = 0
    best_metrics = copy.deepcopy(initial_metrics)
    best_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
    history = []
    patience_count = 0

    for epoch in range(1, epochs + 1):
        model.train()
        sums = {
            "total": 0.0,
            "bpr": 0.0,
            "fusion_preserve": 0.0,
            "comp_kd": 0.0,
            "consensus_zero": 0.0,
            "orth": 0.0,
            "shared_anchor": 0.0,
            "comp_anchor": 0.0,
        }
        batches = 0
        for users, pos, neg, z0, z3, states in loader:
            users, pos, neg = users.to(device), pos.to(device), neg.to(device)
            z0, z3, states = z0.to(device), z3.to(device), states.to(device)
            margin0 = z0 * scale0
            margin3 = z3 * scale3
            shared_margin = model.shared_margin(users, pos, neg)
            full_margin = model.margin(users, pos, neg)
            losses = stage4_losses(
                shared_margin, full_margin, margin0, margin3, states
            )
            bpr = F.softplus(-full_margin).mean()
            orth = model.subspace_orthogonality()
            shared_anchor, comp_anchor = model.selected_anchor(users, pos, neg)
            total = (
                bpr
                + fusion_preserve_weight * losses["fusion_preserve"]
                + comp_kd_weight * losses["complementary_kd"]
                + consensus_zero_weight * losses["consensus_zero"]
                + orth_weight * orth
                + shared_anchor_weight * shared_anchor
                + comp_anchor_weight * comp_anchor
            )
            if not bool(torch.isfinite(total)):
                raise FloatingPointError("non-finite Stage-4 loss at epoch {}".format(epoch))
            optimizer.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            sums["total"] += float(total.detach().cpu())
            sums["bpr"] += float(bpr.detach().cpu())
            sums["fusion_preserve"] += float(losses["fusion_preserve"].detach().cpu())
            sums["comp_kd"] += float(losses["complementary_kd"].detach().cpu())
            sums["consensus_zero"] += float(losses["consensus_zero"].detach().cpu())
            sums["orth"] += float(orth.detach().cpu())
            sums["shared_anchor"] += float(shared_anchor.detach().cpu())
            sums["comp_anchor"] += float(comp_anchor.detach().cpu())
            batches += 1

        model.eval()
        with torch.no_grad():
            user_emb, item_emb = model.full_embeddings()
            metrics = s2.evaluate_embeddings(
                user_emb,
                item_emb,
                valid_user_items_dict,
                valid_mask_user_items_dict,
                device,
                eval_batch_size,
            )
        row = {"epoch": epoch}
        for key, value in sums.items():
            row["train_{}".format(key)] = value / max(batches, 1)
        row.update(metrics)
        history.append(row)
        print("C2DREC_STAGE4_EPOCH = {}".format(json.dumps(row, ensure_ascii=False)), flush=True)

        score = float(metrics["balanced_score"])
        if score > best_score + 1e-12:
            best_score = score
            best_epoch = epoch
            best_metrics = copy.deepcopy(metrics)
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                break

    model.load_state_dict(best_state)
    diagnostics = heldout_diagnostics(
        model, dataset, holdout_indices, scale0, scale3, device, batch_size
    )
    return model, {
        "method": "c2drec_fusion_equivalent_shared_complementary",
        "initial_metrics": initial_metrics,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "heldout_state_diagnostics": diagnostics,
        "history": history,
    }


def discover_stage2_result(project_root: Path, dataset: str, seed: int) -> Path:
    candidates = [
        project_root / "formal_c2drec_stage2b_results" / "kd02" / dataset / "seed{}".format(seed) / "c2drec_stage2_smoke.json",
        project_root / "formal_c2drec_stage2_results" / dataset / "seed{}".format(seed) / "c2drec_stage2_smoke.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("Could not find Stage-2 result. Pass --stage2_result explicitly.")


def run_selftest() -> None:
    u0 = np.array([[1.0, 2.0], [0.5, -1.0]], dtype=np.float32)
    i0 = np.array([[2.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    u3 = np.array([[0.0, 1.0], [2.0, 1.0]], dtype=np.float32)
    i3 = np.array([[1.0, 3.0], [-1.0, 2.0]], dtype=np.float32)
    uf, it = fusion_equivalent_embeddings(u0, i0, u3, i3)
    actual = torch.from_numpy(uf) @ torch.from_numpy(it).T
    expected = 0.5 * (
        torch.from_numpy(u0) @ torch.from_numpy(i0).T
        + torch.from_numpy(u3) @ torch.from_numpy(i3).T
    )
    assert torch.allclose(actual, expected, atol=1e-6)

    model = FusionEquivalentStudent(u0, i0, u3, i3, rank=1, seed=7)
    actual_u, actual_i = model.full_embeddings()
    assert torch.allclose(actual_u, torch.from_numpy(uf), atol=1e-6)
    assert torch.allclose(actual_i, torch.from_numpy(it), atol=1e-6)

    shared = torch.tensor([1.0, 1.0, 1.0, -0.1], requires_grad=True)
    full = torch.tensor([1.0, 1.1, 0.9, -0.1], requires_grad=True)
    m0 = torch.tensor([1.0, 1.4, 0.6, -0.2])
    m3 = torch.tensor([1.0, 0.6, 1.4, -0.1])
    states = torch.tensor([0, 1, 2, 3])
    losses = stage4_losses(shared, full, m0, m3, states)
    total = sum(losses.values())
    total.backward()
    assert torch.isfinite(total)
    assert shared.grad is not None and full.grad is not None
    print("C2DREC_STAGE4_SELFTEST = PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("selftest", "smoke", "formal"), default="smoke")
    parser.add_argument("--dataset", choices=("sports", "clothing", "baby"), default="sports")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--stage2_result", default=None)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--max_samples", type=int, default=15000)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--fusion_preserve_weight", type=float, default=0.20)
    parser.add_argument("--comp_kd_weight", type=float, default=0.50)
    parser.add_argument("--consensus_zero_weight", type=float, default=0.10)
    parser.add_argument("--orth_weight", type=float, default=0.01)
    parser.add_argument("--shared_anchor_weight", type=float, default=1e-4)
    parser.add_argument("--comp_anchor_weight", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--output_dir", default="formal_c2drec_stage4_results")
    args = parser.parse_args()

    if args.mode == "selftest":
        run_selftest()
        return

    project_root = Path(args.project_root).resolve()
    stage2_path = (
        Path(args.stage2_result).resolve()
        if args.stage2_result
        else discover_stage2_result(project_root, args.dataset, args.seed)
    )
    with stage2_path.open("r", encoding="utf-8") as handle:
        stage2 = json.load(handle)
    if stage2.get("dataset") != args.dataset or int(stage2.get("seed")) != args.seed:
        raise ValueError("Stage-2 result dataset/seed does not match requested run")

    config2 = stage2["config"]
    delta = float(config2["delta"])
    pool_size = int(config2["pool_size"])
    holdout_rate = float(config2["holdout_rate"])
    a0_path = stage2["a0_path"]
    a3_path = stage2["a3_path"]

    from MITRec.load_data import load_data
    from formal_dynamic_gate_fusion_v4_complementary import load_embeddings

    print("=" * 100)
    print("C²DRec Stage-4: Fusion-Equivalent Consolidation + Complementary Residual")
    print("=" * 100)
    print("stage2_result =", str(stage2_path))
    print("dataset =", args.dataset)
    print("seed =", args.seed)
    print("a0_path =", a0_path)
    print("a3_path =", a3_path)
    print("EPOCH-0 MUST EQUAL FIXED-0.5; VALIDATION SELECTS THE BEST CHECKPOINT.", flush=True)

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
        max_samples=args.max_samples,
        pool_size=pool_size,
        chunk_size=512,
        seed=args.seed,
        delta=delta,
    )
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

    model, summary = train_stage4(
        user_a0=user_a0,
        item_a0=item_a0,
        user_a3=user_a3,
        item_a3=item_a3,
        dataset=dataset,
        train_indices=train_indices,
        holdout_indices=holdout_indices,
        valid_user_items_dict=valid_user_items_dict,
        valid_mask_user_items_dict=valid_mask_user_items_dict,
        scale0=samples.scale0,
        scale3=samples.scale3,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        lr=args.lr,
        rank=args.rank,
        fusion_preserve_weight=args.fusion_preserve_weight,
        comp_kd_weight=args.comp_kd_weight,
        consensus_zero_weight=args.consensus_zero_weight,
        orth_weight=args.orth_weight,
        shared_anchor_weight=args.shared_anchor_weight,
        comp_anchor_weight=args.comp_anchor_weight,
        patience=args.patience,
        seed=args.seed,
    )

    fixed_metrics = summary["initial_metrics"]
    best_metrics = summary["best_metrics"]
    delta_fixed = metric_delta(best_metrics, fixed_metrics)
    metric_wins = sum(delta_fixed[key] >= -1e-12 for key in METRICS)
    checks = {
        "epoch0_is_fixed_fusion_baseline": True,
        "learned_checkpoint_after_epoch_zero": int(summary["best_epoch"]) > 0,
        "balanced_above_fixed_0.5": delta_fixed["balanced_score"] > 1e-12,
        "at_least_three_metrics_not_below_fixed": metric_wins >= 3,
    }
    decision = {
        "checks": checks,
        "passed_all": bool(all(checks.values())),
        "metric_wins_vs_fixed": metric_wins,
        "interpretation": (
            "Pass means the single consolidated student exceeds Fixed-0.5 on validation."
            if all(checks.values())
            else "Do not expand seeds. The model matched Fixed-0.5 at epoch 0 but did not produce a sufficiently broad improvement."
        ),
    }

    config = {
        "rank": args.rank,
        "delta": delta,
        "pool_size": pool_size,
        "max_samples": args.max_samples,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "fusion_preserve_weight": args.fusion_preserve_weight,
        "comp_kd_weight": args.comp_kd_weight,
        "consensus_zero_weight": args.consensus_zero_weight,
        "orth_weight": args.orth_weight,
        "shared_anchor_weight": args.shared_anchor_weight,
        "comp_anchor_weight": args.comp_anchor_weight,
        "holdout_rate": holdout_rate,
        "base_embedding_dimension": int(user_a0.shape[1]),
        "consolidated_embedding_dimension": int(user_a0.shape[1] + user_a3.shape[1]),
    }
    result = {
        "mode": args.mode,
        "dataset": args.dataset,
        "seed": args.seed,
        "stage2_result": str(stage2_path),
        "a0_path": a0_path,
        "a3_path": a3_path,
        "config": config,
        "teacher_scales": {"a0": samples.scale0, "a3": samples.scale3},
        "state_distribution": s2.state_distribution(samples.states),
        "fixed_0.5_score_fusion": fixed_metrics,
        "stage4": summary,
        "stage4_minus_fixed_0.5": delta_fixed,
        "decision": decision,
    }

    out_dir = Path(args.output_dir) / args.dataset / "seed{}".format(args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "c2drec_stage4_{}.json".format(args.mode)
    model_path = out_dir / "c2drec_stage4_{}_student.pt".format(args.mode)
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    torch.save(
        {
            "model_state_dict": {
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            },
            "config": config,
            "best_metrics": best_metrics,
        },
        model_path,
    )

    print("C2DREC_STAGE4_FIXED_0.5 =", json.dumps(fixed_metrics, ensure_ascii=False), flush=True)
    print("C2DREC_STAGE4_BEST =", json.dumps(summary, ensure_ascii=False), flush=True)
    print("C2DREC_STAGE4_MINUS_FIXED_0.5 =", json.dumps(delta_fixed, ensure_ascii=False), flush=True)
    print("C2DREC_STAGE4_DECISION =", json.dumps(decision, ensure_ascii=False), flush=True)
    print("RESULT_SAVED =", str(result_path), flush=True)
    print("MODEL_SAVED =", str(model_path), flush=True)


if __name__ == "__main__":
    main()
