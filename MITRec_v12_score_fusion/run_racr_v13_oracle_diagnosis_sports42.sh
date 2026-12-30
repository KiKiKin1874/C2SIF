#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-dev}"
PYTHON_BIN="${PYTHON:-python}"

DATASET="sports"
SEED="42"
A0_PATH="formal_results/sports/seed42/A0/best_embeddings.npz"
A3_PATH="formal_results/sports/seed42/A3/best_embeddings.npz"
MODEL_PATH="formal_racr_v13_results/sports/seed42/racr_v13_model.pt"
RESULT_JSON="formal_racr_v13_results/sports/seed42/racr_v13_results.json"

require_file() {
  if [[ ! -f "$1" ]]; then
    echo "Missing required file: $1" >&2
    exit 1
  fi
}

require_file "$MODEL_PATH"
require_file "$RESULT_JSON"
require_file "formal_racr_v12_data/sports/seed42/route_train_user_lists.npz"
require_file "formal_racr_v12_data/sports/seed42/route_dev_user_lists.npz"
require_file "$A0_PATH"
require_file "$A3_PATH"

run_dev() {
  mkdir -p formal_racr_v13_oracle_diagnosis_logs/sports
  "$PYTHON_BIN" diagnose_racr_v13_oracle_rank.py \
    --dataset "$DATASET" \
    --seed "$SEED" \
    --model_path "$MODEL_PATH" \
    --result_json "$RESULT_JSON" \
    2>&1 | tee formal_racr_v13_oracle_diagnosis_logs/sports/seed42.log
}

run_test_oracle() {
  mkdir -p formal_racr_v13_test_oracle_diagnosis_logs/sports
  "$PYTHON_BIN" diagnose_racr_v13_test_oracle.py \
    --dataset "$DATASET" \
    --seed "$SEED" \
    --a0_path "$A0_PATH" \
    --a3_path "$A3_PATH" \
    --model_path "$MODEL_PATH" \
    --result_json "$RESULT_JSON" \
    2>&1 | tee formal_racr_v13_test_oracle_diagnosis_logs/sports/seed42.log
}

run_stage() {
  mkdir -p formal_racr_v13_stage_diagnosis_logs/sports
  "$PYTHON_BIN" diagnose_racr_v13_stage_training.py \
    --dataset "$DATASET" \
    --seed "$SEED" \
    2>&1 | tee formal_racr_v13_stage_diagnosis_logs/sports/seed42.log
}

case "$MODE" in
  dev)
    run_dev
    ;;
  test)
    run_test_oracle
    ;;
  stage)
    run_stage
    ;;
  all)
    run_dev
    run_test_oracle
    run_stage
    ;;
  *)
    echo "Usage: bash run_racr_v13_oracle_diagnosis_sports42.sh [dev|test|stage|all]" >&2
    exit 2
    ;;
esac
