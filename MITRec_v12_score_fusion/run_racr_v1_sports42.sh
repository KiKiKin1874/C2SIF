#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

mkdir -p formal_racr_v1_logs/sports

python formal_racr_v1.py \
  --dataset sports \
  --seed 42 \
  --a0_path formal_results/sports/seed42/A0/best_embeddings.npz \
  --a3_path formal_results/sports/seed42/A3/best_embeddings.npz \
  --output_dir formal_racr_v1_results \
  --candidate_k 100 \
  --negatives_per_positive 20 \
  --hidden_dim 64 \
  --dropout 0.10 \
  --initial_route_prob 0.10 \
  --route_budget 0.15 \
  --benefit_weight 1.0 \
  --protect_weight 2.0 \
  --sparse_weight 1.0 \
  --negative_benefit_weight 0.25 \
  --rank_margin 0.0 \
  --train_gamma 1.0 \
  --train_tau 1.0 \
  --gamma_candidates 0.25,0.5,0.75,1.0 \
  --tau_candidates 0.25,0.5,0.75,1.0 \
  --lr 0.001 \
  --weight_decay 0.0001 \
  --epochs 50 \
  --patience 5 \
  --train_batch_size 4096 \
  --eval_batch_size 8 \
  2>&1 | tee formal_racr_v1_logs/sports/seed42_racr_v1.log
