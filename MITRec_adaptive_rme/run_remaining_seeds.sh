#!/usr/bin/env bash

set -o pipefail
cd /root/autodl-tmp

mkdir -p run_logs saved_results

run_experiment() {
    dataset="$1"
    seed="$2"
    logfile="run_logs/${dataset}_seed${seed}_adaptive_RME_final.log"

    echo "============================================================"
    echo "开始实验：dataset=${dataset}, seed=${seed}"
    echo "开始时间：$(date)"
    echo "日志文件：${logfile}"
    echo "============================================================"

    python main.py \
        --gpu 0 \
        --seed "${seed}" \
        --dataset "${dataset}" \
        --result_dir results \
        --method MITRec 2>&1 | tee "${logfile}"

    status=${PIPESTATUS[0]}

    if [ "${status}" -ne 0 ]; then
        echo "实验失败：dataset=${dataset}, seed=${seed}, exit=${status}"
        exit "${status}"
    fi

    cp "${logfile}" saved_results/

    echo "实验完成：dataset=${dataset}, seed=${seed}"
    echo "完成时间：$(date)"
}

run_experiment sports 2024
run_experiment sports 3407
run_experiment clothing 2024
run_experiment clothing 3407

echo "============================================================"
echo "剩余四组实验全部完成：$(date)"
echo "============================================================"
