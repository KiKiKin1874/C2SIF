#!/usr/bin/env bash

set -o pipefail
cd /root/MITRec_baseline

mkdir -p run_logs saved_results results

run_experiment() {
    dataset="$1"
    seed="$2"
    logfile="run_logs/${dataset}_seed${seed}_baseline_raw.log"

    # 日志中已有最终结果，说明该实验已完成，直接跳过
    if [ -f "$logfile" ] && \
       grep -q "early_stop_test_results_dict" "$logfile"; then
        echo "已完成，跳过：dataset=${dataset}, seed=${seed}"
        return 0
    fi

    # 保存被中断的旧日志，避免覆盖
    if [ -f "$logfile" ]; then
        backup="${logfile%.log}_interrupted_$(date +%Y%m%d_%H%M%S).log"
        mv "$logfile" "$backup"
        echo "已保存中断日志：$backup"
    fi

    echo "============================================================"
    echo "开始原版 MITRec：dataset=${dataset}, seed=${seed}"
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

    if [ "$status" -ne 0 ]; then
        echo "实验中断或失败：dataset=${dataset}, seed=${seed}, exit=${status}"
        exit "$status"
    fi

    cp "$logfile" saved_results/

    echo "实验完成：dataset=${dataset}, seed=${seed}"
    echo "完成时间：$(date)"
}

run_experiment sports 999
run_experiment sports 2024
run_experiment sports 3407

run_experiment clothing 999
run_experiment clothing 2024
run_experiment clothing 3407

echo "============================================================"
echo "原版 MITRec 剩余实验全部完成：$(date)"
echo "============================================================"
