#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
MODE="${1:-formal}"
if [[ "${MODE}" != "smoke" && "${MODE}" != "formal" ]]; then
  echo "Usage: bash run_racr_v13f_sports42.sh [smoke|formal]" >&2
  exit 2
fi

DATASET="sports"
SEED="42"
DATA_DIR="formal_racr_v12_data"

base_required=(
  "${DATA_DIR}/${DATASET}/seed${SEED}/route_train_user_lists.npz"
  "${DATA_DIR}/${DATASET}/seed${SEED}/route_dev_user_lists.npz"
  "racr_v12_core.py"
  "racr_v13_core.py"
  "formal_racr_v13.py"
)
for path in "${base_required[@]}"; do
  if [[ ! -f "${path}" ]]; then
    echo "ERROR: required file is missing: ${path}" >&2
    exit 1
  fi
done

if [[ "${MODE}" == "smoke" ]]; then
  mkdir -p smoke_racr_v13f_logs/sports
  python smoke_racr_v13f.py \
    --dataset "${DATASET}" \
    --seed "${SEED}" \
    --data_dir "${DATA_DIR}" \
    --output_dir smoke_racr_v13f_results \
    --batch_size 128 \
    --device auto \
    2>&1 | tee smoke_racr_v13f_logs/sports/seed42_smoke.log
  echo "RACR-V1.3F Sports seed42 smoke completed."
  exit 0
fi

A0_PATH="formal_results/sports/seed42/A0/best_embeddings.npz"
A3_PATH="formal_results/sports/seed42/A3/best_embeddings.npz"
RESULT_DIR="formal_racr_v13f_results"
MODEL_PATH="${RESULT_DIR}/${DATASET}/seed${SEED}/racr_v13f_model.pt"
RESULT_JSON="${RESULT_DIR}/${DATASET}/seed${SEED}/racr_v13f_results.json"

formal_required=(
  "${A0_PATH}"
  "${A3_PATH}"
  "${DATA_DIR}/${DATASET}/seed${SEED}/racr_v12_metadata.json"
  "diagnose_racr_v13.py"
  "racr_v13_closed_loop_analysis.py"
)
for path in "${formal_required[@]}"; do
  if [[ ! -f "${path}" ]]; then
    echo "ERROR: required file is missing: ${path}" >&2
    exit 1
  fi
done

mkdir -p \
  formal_racr_v13f_logs/sports \
  formal_racr_v13f_diagnosis_logs/sports \
  formal_racr_v13f_closed_loop_logs/sports \
  formal_racr_v13f_results/sports/seed42 \
  formal_racr_v13f_closed_loop_results/sports/seed42

python formal_racr_v13f.py \
  --dataset "${DATASET}" \
  --seed "${SEED}" \
  --a0_path "${A0_PATH}" \
  --a3_path "${A3_PATH}" \
  --data_dir "${DATA_DIR}" \
  --output_dir "${RESULT_DIR}" \
  --warmup_epochs 10 \
  --gate_epochs 60 \
  --batch_size 128 \
  --patience 8 \
  --device auto \
  2>&1 | tee formal_racr_v13f_logs/sports/seed42_racr_v13f.log

python diagnose_racr_v13f.py \
  --dataset "${DATASET}" \
  --seed "${SEED}" \
  --data_dir "${DATA_DIR}" \
  --model_path "${MODEL_PATH}" \
  --result_json "${RESULT_JSON}" \
  --output_dir "${RESULT_DIR}" \
  --batch_size 128 \
  --device auto \
  2>&1 | tee formal_racr_v13f_diagnosis_logs/sports/seed42_diagnosis.log

python racr_v13f_closed_loop_analysis.py \
  --dataset "${DATASET}" \
  --seed "${SEED}" \
  --a0_path "${A0_PATH}" \
  --a3_path "${A3_PATH}" \
  --model_path "${MODEL_PATH}" \
  --result_json "${RESULT_JSON}" \
  --output_dir formal_racr_v13f_closed_loop_results \
  --device auto \
  2>&1 | tee formal_racr_v13f_closed_loop_logs/sports/seed42_closed_loop.log

echo "RACR-V1.3F Sports seed42 formal pipeline completed."
