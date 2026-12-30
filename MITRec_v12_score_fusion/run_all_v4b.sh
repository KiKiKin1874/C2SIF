#!/bin/bash
set -e
cd /root/MITRec_v12_score_fusion

echo "=========================================="
echo "Run all CAGate V4B experiments"
echo "=========================================="

run_one () {
  dataset=$1
  seed=$2

  mkdir -p "formal_dynamic_gate_v4b_logs/${dataset}"

  output="formal_dynamic_gate_v4b_results/${dataset}/seed${seed}/cagate_v4_results.json"

  if [ -f "$output" ]; then
    echo "SKIP existing: ${dataset} seed${seed}"
    return
  fi

  echo
  echo "=========================================="
  echo "Running V4B: ${dataset} seed${seed}"
  echo "=========================================="

  python formal_dynamic_gate_fusion_v4_complementary.py \
    --dataset "${dataset}" \
    --seed "${seed}" \
    --a0_path "formal_results/${dataset}/seed${seed}/A0/best_embeddings.npz" \
    --a3_path "formal_results/${dataset}/seed${seed}/A3/best_embeddings.npz" \
    --output_dir formal_dynamic_gate_v4b_results \
    --candidate_k 100 \
    --negatives_per_positive 20 \
    --hidden_dim 64 \
    --dropout 0.10 \
    --alpha_scale 0.20 \
    --alpha_reg 0.02 \
    --preference_beta 5.00 \
    --negative_preference_weight 0.00 \
    --rank_margin 0.0 \
    --lr 0.001 \
    --weight_decay 0.0001 \
    --epochs 50 \
    --patience 5 \
    --eval_batch_size 16 \
    2>&1 | tee "formal_dynamic_gate_v4b_logs/${dataset}/seed${seed}_v4b.log"
}

run_one sports 42
run_one sports 2024
run_one sports 999

run_one clothing 42
run_one clothing 2024
run_one clothing 999

run_one baby 42
run_one baby 2024
run_one baby 999

echo
echo "=========================================="
echo "All V4B runs finished."
echo "=========================================="

find formal_dynamic_gate_v4b_results -name "cagate_v4_results.json" | sort
echo "Total result files:"
find formal_dynamic_gate_v4b_results -name "cagate_v4_results.json" | wc -l
