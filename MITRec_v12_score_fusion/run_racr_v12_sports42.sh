#!/usr/bin/env bash
set -euo pipefail

DATASET="sports"
SEED="42"
A0_PATH="formal_results/${DATASET}/seed${SEED}/A0/best_embeddings.npz"
A3_PATH="formal_results/${DATASET}/seed${SEED}/A3/best_embeddings.npz"
DATA_ROOT="formal_racr_v12_data"
RESULT_ROOT="formal_racr_v12_results"
LOG_ROOT="formal_racr_v12_logs"
DIAG_LOG_ROOT="formal_racr_v12_diagnosis_logs"
CLOSED_ROOT="formal_racr_v12_closed_loop_results"
CLOSED_LOG_ROOT="formal_racr_v12_closed_loop_logs"
DATA_DIR="${DATA_ROOT}/${DATASET}/seed${SEED}"
RESULT_DIR="${RESULT_ROOT}/${DATASET}/seed${SEED}"
MODEL_PATH="${RESULT_DIR}/racr_v12_model.pt"
RESULT_JSON="${RESULT_DIR}/racr_v12_results.json"

mkdir -p \
  "${DATA_DIR}" \
  "${RESULT_DIR}" \
  "${LOG_ROOT}/${DATASET}" \
  "${DIAG_LOG_ROOT}/${DATASET}" \
  "${CLOSED_ROOT}/${DATASET}/seed${SEED}" \
  "${CLOSED_LOG_ROOT}/${DATASET}"

for path in "${A0_PATH}" "${A3_PATH}"; do
  if [[ ! -f "${path}" ]]; then
    echo "Missing required embedding file: ${path}" >&2
    exit 1
  fi
done

TRAIN_LISTS="${DATA_DIR}/route_train_user_lists.npz"
DEV_LISTS="${DATA_DIR}/route_dev_user_lists.npz"
METADATA="${DATA_DIR}/racr_v12_metadata.json"

if [[ -f "${TRAIN_LISTS}" && -f "${DEV_LISTS}" && -f "${METADATA}" ]]; then
  echo "RACR-V1.2 user-list data already exists; skipping generation."
else
  python build_racr_v12_user_lists.py \
    --dataset "${DATASET}" \
    --seed "${SEED}" \
    --a0_path "${A0_PATH}" \
    --a3_path "${A3_PATH}" \
    --output_dir "${DATA_ROOT}" \
    --candidate_k 100 \
    --protected_topk 20 \
    2>&1 | tee "${LOG_ROOT}/${DATASET}/seed${SEED}_build_lists.log"
fi

python formal_racr_v12.py \
  --dataset "${DATASET}" \
  --seed "${SEED}" \
  --a0_path "${A0_PATH}" \
  --a3_path "${A3_PATH}" \
  --data_dir "${DATA_ROOT}" \
  --output_dir "${RESULT_ROOT}" \
  --candidate_k 100 \
  --protected_topk 20 \
  --hidden_dim 64 \
  --embedding_dim 32 \
  --dropout 0.10 \
  --lr 0.001 \
  --weight_decay 0.0001 \
  --epochs 80 \
  --batch_size 128 \
  --patience 8 \
  --margin 0.20 \
  --margin_weight 0.20 \
  --gradient_clip 5.0 \
  2>&1 | tee "${LOG_ROOT}/${DATASET}/seed${SEED}_racr_v12.log"

python diagnose_racr_v12.py \
  --dataset "${DATASET}" \
  --seed "${SEED}" \
  --data_dir "${DATA_ROOT}" \
  --model_path "${MODEL_PATH}" \
  --result_json "${RESULT_JSON}" \
  --output_dir "${RESULT_ROOT}" \
  --batch_size 128 \
  2>&1 | tee "${DIAG_LOG_ROOT}/${DATASET}/seed${SEED}_diagnosis.log"

python racr_v12_closed_loop_analysis.py \
  --dataset "${DATASET}" \
  --seed "${SEED}" \
  --a0_path "${A0_PATH}" \
  --a3_path "${A3_PATH}" \
  --model_path "${MODEL_PATH}" \
  --result_json "${RESULT_JSON}" \
  --output_dir "${CLOSED_ROOT}" \
  --candidate_k 100 \
  --protected_topk 20 \
  2>&1 | tee "${CLOSED_LOG_ROOT}/${DATASET}/seed${SEED}_closed_loop.log"

echo "RACR-V1.2 Sports seed42 pipeline completed."
