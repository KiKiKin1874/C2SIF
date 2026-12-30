#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

DATASET="sports"
SEED="42"
A0_PATH="formal_results/sports/seed42/A0/best_embeddings.npz"
A3_PATH="formal_results/sports/seed42/A3/best_embeddings.npz"
DATA_DIR="formal_racr_v12_data"
RESULT_DIR="formal_racr_v13_results"
MODEL_PATH="${RESULT_DIR}/${DATASET}/seed${SEED}/racr_v13_model.pt"
RESULT_JSON="${RESULT_DIR}/${DATASET}/seed${SEED}/racr_v13_results.json"

required=(
  "${A0_PATH}"
  "${A3_PATH}"
  "${DATA_DIR}/${DATASET}/seed${SEED}/route_train_user_lists.npz"
  "${DATA_DIR}/${DATASET}/seed${SEED}/route_dev_user_lists.npz"
  "${DATA_DIR}/${DATASET}/seed${SEED}/racr_v12_metadata.json"
)
for path in "${required[@]}"; do
  if [[ ! -f "${path}" ]]; then
    echo "ERROR: required file is missing: ${path}" >&2
    echo "Run the RACR-V1.2 data-building stage first; V1.3 reuses those lists." >&2
    exit 1
  fi
done

mkdir -p \
  formal_racr_v13_logs/sports \
  formal_racr_v13_diagnosis_logs/sports \
  formal_racr_v13_closed_loop_logs/sports \
  formal_racr_v13_results/sports/seed42 \
  formal_racr_v13_closed_loop_results/sports/seed42

python formal_racr_v13.py \
  --dataset "${DATASET}" \
  --seed "${SEED}" \
  --a0_path "${A0_PATH}" \
  --a3_path "${A3_PATH}" \
  --data_dir "${DATA_DIR}" \
  --output_dir "${RESULT_DIR}" \
  --warmup_epochs 10 \
  --joint_epochs 60 \
  --batch_size 128 \
  --patience 8 \
  --device auto \
  2>&1 | tee formal_racr_v13_logs/sports/seed42_racr_v13.log

python diagnose_racr_v13.py \
  --dataset "${DATASET}" \
  --seed "${SEED}" \
  --data_dir "${DATA_DIR}" \
  --model_path "${MODEL_PATH}" \
  --result_json "${RESULT_JSON}" \
  --output_dir "${RESULT_DIR}" \
  --batch_size 128 \
  --device auto \
  2>&1 | tee formal_racr_v13_diagnosis_logs/sports/seed42_diagnosis.log

python racr_v13_closed_loop_analysis.py \
  --dataset "${DATASET}" \
  --seed "${SEED}" \
  --a0_path "${A0_PATH}" \
  --a3_path "${A3_PATH}" \
  --model_path "${MODEL_PATH}" \
  --result_json "${RESULT_JSON}" \
  --output_dir formal_racr_v13_closed_loop_results \
  --device auto \
  2>&1 | tee formal_racr_v13_closed_loop_logs/sports/seed42_closed_loop.log

echo "RACR-V1.3 Sports seed42 pipeline completed."
