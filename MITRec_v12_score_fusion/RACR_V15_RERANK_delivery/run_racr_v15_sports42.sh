#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-smoke}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

case "$MODE" in
  smoke)
    EPOCHS=2
    PATIENCE=2
    OUT_DIR="smoke_racr_v15_rerank_results"
    LOG_DIR="smoke_racr_v15_rerank_logs/sports"
    ;;
  formal)
    EPOCHS=20
    PATIENCE=5
    OUT_DIR="formal_racr_v15_rerank_results"
    LOG_DIR="formal_racr_v15_rerank_logs/sports"
    ;;
  *)
    echo "Usage: bash run_racr_v15_sports42.sh [smoke|formal]" >&2
    exit 2
    ;;
esac

mkdir -p "$LOG_DIR"
python train_racr_v15_reranker.py \
  --dataset sports \
  --seed 42 \
  --stage1_dir formal_racr_v14_rank_pair05_list05_results \
  --topk 10 \
  --epochs "$EPOCHS" \
  --patience "$PATIENCE" \
  --hidden_dim 64 \
  --embedding_dim 32 \
  --dropout 0.10 \
  --lr 0.001 \
  --weight_decay 0.0001 \
  --batch_size 128 \
  --residual_weight 0.01 \
  --gradient_clip 5.0 \
  --output_dir "$OUT_DIR" \
  2>&1 | tee "$LOG_DIR/seed42_racr_v15_rerank.log"
