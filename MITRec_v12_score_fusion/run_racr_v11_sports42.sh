#!/bin/bash
set -euo pipefail

cd /root/MITRec_v12_score_fusion

DATASET="sports"
SEED="42"
A0_PATH="formal_results/${DATASET}/seed${SEED}/A0/best_embeddings.npz"
A3_PATH="formal_results/${DATASET}/seed${SEED}/A3/best_embeddings.npz"
DATA_DIR="formal_racr_v11_data"
RESULT_DIR="formal_racr_v11_results"
LOG_DIR="formal_racr_v11_logs/${DATASET}"
CLOSED_DIR="formal_racr_v11_closed_loop_results"
CLOSED_LOG_DIR="formal_racr_v11_closed_loop_logs/${DATASET}"

mkdir -p "${LOG_DIR}" "${CLOSED_LOG_DIR}"

python -m py_compile \
  racr_v11_core.py \
  generate_counterfactual_labels.py \
  formal_racr_v11.py \
  racr_v11_closed_loop_analysis.py

pytest -q tests/test_racr_v11.py

TRAIN_LABELS="${DATA_DIR}/${DATASET}/seed${SEED}/route_train_counterfactual.npz"
DEV_LABELS="${DATA_DIR}/${DATASET}/seed${SEED}/route_dev_counterfactual.npz"
META="${DATA_DIR}/${DATASET}/seed${SEED}/counterfactual_metadata.json"

if [ ! -f "${TRAIN_LABELS}" ] || [ ! -f "${DEV_LABELS}" ] || [ ! -f "${META}" ]; then
  echo "=========================================="
  echo "Generate RACR-V1.1 counterfactual labels"
  echo "=========================================="
  python generate_counterfactual_labels.py \
    --dataset "${DATASET}" \
    --seed "${SEED}" \
    --a0_path "${A0_PATH}" \
    --a3_path "${A3_PATH}" \
    --output_dir "${DATA_DIR}" \
    --candidate_k 100 \
    --protected_topk 20 \
    --promotion_ks 10 20 \
    --neutral_per_user_per_k 10 \
    --batch_size 32 \
    2>&1 | tee "${LOG_DIR}/seed${SEED}_counterfactual_labels.log"
else
  echo "SKIP existing counterfactual labels: ${DATASET} seed${SEED}"
fi

echo "=========================================="
echo "Train and evaluate RACR-V1.1"
echo "=========================================="
python formal_racr_v11.py \
  --dataset "${DATASET}" \
  --seed "${SEED}" \
  --a0_path "${A0_PATH}" \
  --a3_path "${A3_PATH}" \
  --data_dir "${DATA_DIR}" \
  --output_dir "${RESULT_DIR}" \
  --candidate_k 100 \
  --protected_topk 20 \
  --promotion_ks 10 20 \
  --budgets 1 2 3 \
  --thresholds 0.0 0.1 0.2 0.3 0.4 \
  --harm_lambdas 0.5 1.0 1.5 2.0 \
  --hidden_dim 64 \
  --dropout 0.10 \
  --lr 0.001 \
  --weight_decay 0.0001 \
  --epochs 50 \
  --batch_size 2048 \
  --patience 5 \
  --exclusivity_weight 0.10 \
  --pos_weight_cap 100 \
  2>&1 | tee "${LOG_DIR}/seed${SEED}_racr_v11.log"

echo "=========================================="
echo "Run RACR-V1.1 closed-loop analysis"
echo "=========================================="
python racr_v11_closed_loop_analysis.py \
  --dataset "${DATASET}" \
  --seed "${SEED}" \
  --a0_path "${A0_PATH}" \
  --a3_path "${A3_PATH}" \
  --model_path "${RESULT_DIR}/${DATASET}/seed${SEED}/racr_v11_model.pt" \
  --result_json "${RESULT_DIR}/${DATASET}/seed${SEED}/racr_v11_results.json" \
  --output_dir "${CLOSED_DIR}" \
  --candidate_k 100 \
  --protected_topk 20 \
  2>&1 | tee "${CLOSED_LOG_DIR}/seed${SEED}_closed_loop.log"

echo "=========================================="
echo "RACR-V1.1 Sports seed42 finished"
echo "=========================================="
