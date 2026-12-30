# RACR-V1.3 Oracle & Rank-stage 诊断包

本诊断包基于现有 RACR-V1.3，不修改以下原文件：

```text
racr_v13_core.py
formal_racr_v13.py
diagnose_racr_v13.py
racr_v13_closed_loop_analysis.py
formal_racr_v13_results/
formal_racr_v12_data/
```

目标是回答三个问题：

1. 当前主要误差来自 Gate 还是 Rank？
2. 候选标签是否过于稀疏或存在大量近似最优候选？
3. Rank warm-up 是否在联合训练阶段发生负迁移？

## 文件

```text
racr_v13_oracle_diagnostics_core.py
diagnose_racr_v13_oracle_rank.py
diagnose_racr_v13_test_oracle.py
diagnose_racr_v13_stage_training.py
run_racr_v13_oracle_diagnosis_sports42.sh
tests/test_racr_v13_oracle_diagnostics_core.py
```

## 四种策略

```text
learned_gate_learned_rank
oracle_gate_learned_rank
learned_gate_oracle_rank
oracle_gate_oracle_rank
```

- Oracle Gate：仅当用户存在正效用候选时介入。
- Oracle Rank：选择正效用最大的候选。
- route-dev Oracle 使用 V1.2 已保存的反事实效用标签。
- test Oracle 使用测试标签计算候选提升后的四指标增益，只能作为理论诊断，不能作为正式模型结果。

对于 Learned Gate + Oracle Rank，如果 Gate 对一个无正效用候选的用户误报，Oracle Rank 会返回 NO_OP。该组合衡量“候选选择完美且不会执行已知有害动作”时的上界。

## 1. 解压

```bash
cd /root/MITRec_v12_score_fusion
unzip -o RACR_V13_oracle_rank_diagnosis.zip
```

## 2. 代码检查

AutoDL 若尚未安装 pytest：

```bash
python -m pip install pytest
```

运行：

```bash
python -m pytest -q tests/test_racr_v13_oracle_diagnostics_core.py

python -m py_compile \
  racr_v13_oracle_diagnostics_core.py \
  diagnose_racr_v13_oracle_rank.py \
  diagnose_racr_v13_test_oracle.py \
  diagnose_racr_v13_stage_training.py

bash -n run_racr_v13_oracle_diagnosis_sports42.sh
```

预期单元测试：

```text
3 passed
```

## 3. 先运行 route-dev Oracle 分解

这一步不重新训练：

```bash
bash run_racr_v13_oracle_diagnosis_sports42.sh dev
```

提取结果：

```bash
grep -E \
"CURRENT_GATE_DIAGNOSTICS|CURRENT_CANDIDATE_RANKING_DIAGNOSTICS|LABEL_LEARNABILITY|POLICY_|ORACLE_DECOMPOSITION|RESULT_SAVED" \
formal_racr_v13_oracle_diagnosis_logs/sports/seed42.log
```

最关键的比较：

```text
oracle_gate_gain_over_learned
oracle_rank_gain_over_learned
full_oracle_gain_over_learned
```

若 `oracle_rank_gain_over_learned` 明显更大，说明 V1.4 应集中修复 Rank。

## 4. 运行测试标签 Oracle 闭环

```bash
bash run_racr_v13_oracle_diagnosis_sports42.sh test
```

提取结果：

```bash
grep -E \
"TEST_BASELINES|TEST_POLICY_|TEST_ORACLE_DECOMPOSITION|TEST_LABEL_LEARNABILITY|TEST_GROUP_|RESULT_SAVED" \
formal_racr_v13_test_oracle_diagnosis_logs/sports/seed42.log
```

注意：任何包含 Oracle 的测试结果都使用了测试标签，只能用于验证候选空间、Gate/Rank 上界和闭环方向。

## 5. 重新训练一次并比较 warm-up 与 joint

原 V1.3 只记录 warm-up 损失，没有保存 warm-up Rank 指标。本脚本按相同默认参数重新训练 Sports seed42，并在每个 epoch 计算 route-dev Rank 指标：

```bash
bash run_racr_v13_oracle_diagnosis_sports42.sh stage
```

提取结果：

```bash
grep -E \
"BEST_WARMUP_RANK|FINAL_WARMUP_RANK|BEST_JOINT_RANK|RANK_DELTA_JOINT_MINUS_WARMUP|NEGATIVE_TRANSFER_DETECTED|RESULT_SAVED" \
formal_racr_v13_stage_diagnosis_logs/sports/seed42.log
```

判断：

- `candidate_mrr` 和 `candidate_top10` 同时下降：共享编码器存在明显负迁移；
- warm-up 与 joint 都很差：当前特征/目标/损失不足以学会候选排序；
- joint 明显优于 warm-up：共享训练不是主要问题，应改 Rank 目标或候选特征。

## 输出目录

```text
formal_racr_v13_oracle_diagnosis_results/
formal_racr_v13_test_oracle_diagnosis_results/
formal_racr_v13_stage_diagnosis_results/
```

先运行 `dev`，把输出发回；根据分解结果再决定是否立即运行 `test` 和 `stage`。
