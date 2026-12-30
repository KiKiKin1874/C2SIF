#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
MODE="${1:-formal}"
if [[ "${MODE}" != "smoke" && "${MODE}" != "formal" ]]; then
  echo "Usage: bash run_racr_v14_rank_sports42.sh [smoke|formal]" >&2
  exit 2
fi

DATASET="sports"
SEED="42"
DATA_DIR="formal_racr_v12_data"

required=(
  "racr_v12_core.py"
  "racr_v13_core.py"
  "formal_racr_v13.py"
  "racr_v13f_core.py"
  "${DATA_DIR}/${DATASET}/seed${SEED}/route_train_user_lists.npz"
  "${DATA_DIR}/${DATASET}/seed${SEED}/route_dev_user_lists.npz"
)
for path in "${required[@]}"; do
  if [[ ! -f "${path}" ]]; then
    echo "ERROR: required file is missing: ${path}" >&2
    exit 1
  fi
done

if [[ "${MODE}" == "smoke" ]]; then
  OUTPUT_DIR="smoke_racr_v14_rank_results"
  LOG_DIR="smoke_racr_v14_rank_logs/sports"
  EPOCHS=2
else
  OUTPUT_DIR="formal_racr_v14_rank_results"
  LOG_DIR="formal_racr_v14_rank_logs/sports"
  EPOCHS=10
fi

mkdir -p "${LOG_DIR}" "${OUTPUT_DIR}/${DATASET}/seed${SEED}"

python train_racr_v14_rank.py \
  --dataset "${DATASET}" \
  --seed "${SEED}" \
  --data_dir "${DATA_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --epochs "${EPOCHS}" \
  --hidden_dim 64 \
  --embedding_dim 32 \
  --dropout 0.10 \
  --lr 0.001 \
  --weight_decay 0.0001 \
  --batch_size 128 \
  --positive_weight 20 \
  --margin 0.5 \
  --hard_negative_count 8 \
  --random_negative_count 8 \
  --bce_weight 1.0 \
  --pairwise_weight 1.0 \
  --listwise_weight 0.2 \
  --gradient_clip 5.0 \
  --device auto \
  2>&1 | tee "${LOG_DIR}/seed42_racr_v14_rank.log"

echo "RACR-V1.4-Rank Sports seed42 ${MODE} completed."
