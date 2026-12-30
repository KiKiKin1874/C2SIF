#!/bin/bash
set -e

cd /root/MITRec_v12_score_fusion

echo "=========================================="
echo "Start running remaining CalibratedGateV3"
echo "=========================================="

run_one () {
  dataset=$1
  seed=$2

  mkdir -p "formal_dynamic_gate_v3_logs/${dataset}"

  output="formal_dynamic_gate_v3_results/${dataset}/seed${seed}/calibrated_gate_v3_results.json"

  if [ -f "$output" ]; then
    echo "SKIP existing: ${dataset} seed${seed}"
    return
  fi

  echo
  echo "=========================================="
  echo "Running ${dataset} seed${seed}"
  echo "=========================================="

  python formal_dynamic_gate_fusion_v3_calibrated.py \
    --dataset "${dataset}" \
    --seed "${seed}" \
    --a0_path "formal_results/${dataset}/seed${seed}/A0/best_embeddings.npz" \
    --a3_path "formal_results/${dataset}/seed${seed}/A3/best_embeddings.npz" \
    --candidate_k 100 \
    --negatives_per_positive 20 \
    --hidden_dim 64 \
    --dropout 0.10 \
    --lr 0.001 \
    --weight_decay 0.0001 \
    --epochs 50 \
    --patience 5 \
    --eval_batch_size 16 \
    2>&1 | tee "formal_dynamic_gate_v3_logs/${dataset}/seed${seed}_dynamic_gate_v3.log"
}

run_one sports 2024
run_one sports 999

run_one clothing 2024
run_one clothing 999

run_one baby 2024
run_one baby 999

echo
echo "=========================================="
echo "All remaining V3 runs finished."
echo "=========================================="

find formal_dynamic_gate_v3_results \
  -name "calibrated_gate_v3_results.json" \
  -type f | sort

echo
echo "Total result files:"
find formal_dynamic_gate_v3_results \
  -name "calibrated_gate_v3_results.json" \
  -type f | wc -l
