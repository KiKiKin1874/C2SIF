#!/bin/bash
set -e
cd /root/MITRec_v12_score_fusion

echo "=========================================="
echo "Run all V4B closed-loop analyses"
echo "=========================================="

run_one () {
  dataset=$1
  seed=$2

  mkdir -p "formal_gate_closed_loop_v4b_logs/${dataset}"

  output="formal_gate_closed_loop_v4b_results/${dataset}/seed${seed}/closed_loop_analysis.json"

  if [ -f "$output" ]; then
    echo "SKIP existing closed-loop: ${dataset} seed${seed}"
    return
  fi

  echo
  echo "=========================================="
  echo "Closed-loop V4B: ${dataset} seed${seed}"
  echo "=========================================="

  python gate_closed_loop_analysis.py \
    --dataset "${dataset}" \
    --seed "${seed}" \
    --a0_path "formal_results/${dataset}/seed${seed}/A0/best_embeddings.npz" \
    --a3_path "formal_results/${dataset}/seed${seed}/A3/best_embeddings.npz" \
    --model_path "formal_dynamic_gate_v4b_results/${dataset}/seed${seed}/cagate_v4_model.pt" \
    --result_json "formal_dynamic_gate_v4b_results/${dataset}/seed${seed}/cagate_v4_results.json" \
    --output_dir formal_gate_closed_loop_v4b_results \
    --eval_batch_size 8 \
    2>&1 | tee "formal_gate_closed_loop_v4b_logs/${dataset}/seed${seed}_v4b_closed_loop.log"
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
echo "All V4B closed-loop analyses finished."
echo "=========================================="

find formal_gate_closed_loop_v4b_results -name "closed_loop_analysis.json" | sort
echo "Total closed-loop files:"
find formal_gate_closed_loop_v4b_results -name "closed_loop_analysis.json" | wc -l
