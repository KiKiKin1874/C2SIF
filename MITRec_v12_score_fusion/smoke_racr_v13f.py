#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fast route-train/route-dev smoke test for RACR-V1.3F."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from formal_racr_v13f import train_independent_frozen_router
from racr_v12_core import load_user_list_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="sports", choices=["sports", "clothing", "baby"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_dir", default="formal_racr_v12_data")
    parser.add_argument("--output_dir", default="smoke_racr_v13f_results")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    data_path = Path(args.data_dir) / args.dataset / f"seed{args.seed}"
    train_records = load_user_list_dataset(data_path / "route_train_user_lists.npz")
    dev_records = load_user_list_dataset(data_path / "route_dev_user_lists.npz")
    checkpoint_path = (
        Path(args.output_dir) / args.dataset / f"seed{args.seed}" / "racr_v13f_smoke_model.pt"
    )
    _, _, _, meta = train_independent_frozen_router(
        train_records,
        dev_records,
        seed=args.seed,
        hidden_dim=64,
        embedding_dim=32,
        dropout=0.10,
        lr=0.001,
        weight_decay=0.0001,
        warmup_epochs=1,
        gate_epochs=1,
        batch_size=args.batch_size,
        patience=1,
        margin=0.20,
        hard_loss_weight=0.20,
        gradient_clip=5.0,
        device=device,
        checkpoint_path=checkpoint_path,
    )
    print("SMOKE_BEST_RANK_CHECKPOINT =", meta["best_rank_checkpoint_row"])
    print("SMOKE_BEST_GATE_CHECKPOINT =", meta["best_gate_checkpoint_row"])
    print(
        "SMOKE_RANK_STATE_UNCHANGED_AFTER_GATE_TRAINING =",
        meta["rank_state_unchanged_after_gate_training"],
    )
    print("SMOKE_MODEL_SAVED =", checkpoint_path)


if __name__ == "__main__":
    main()
