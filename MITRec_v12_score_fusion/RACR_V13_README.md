# RACR-V1.3 AutoDL 使用说明

RACR-V1.3 将 V1.2 的统一动作 Softmax 拆成两个联合训练任务：

1. Gate：判断当前用户是否需要介入；
2. Rank：仅在真实介入用户上学习选择哪个 A3 补充候选。

## 前置文件

本版本直接复用 V1.2 的用户列表：

```text
formal_racr_v12_data/sports/seed42/route_train_user_lists.npz
formal_racr_v12_data/sports/seed42/route_dev_user_lists.npz
formal_racr_v12_data/sports/seed42/racr_v12_metadata.json
```

还需要：

```text
formal_results/sports/seed42/A0/best_embeddings.npz
formal_results/sports/seed42/A3/best_embeddings.npz
racr_v12_core.py
MITRec/load_data.py
```

## 1. 解压

```bash
cd /root/MITRec_v12_score_fusion
unzip -o RACR_V13_delivery.zip
```

## 2. 本地检查

```bash
python -m py_compile \
  racr_v13_core.py \
  formal_racr_v13.py \
  diagnose_racr_v13.py \
  racr_v13_closed_loop_analysis.py

bash -n run_racr_v13_sports42.sh
pytest -q tests/test_racr_v13.py
```

## 3. 运行 Sports seed42

```bash
chmod +x run_racr_v13_sports42.sh
bash run_racr_v13_sports42.sh
```

流程包括：Rank warm-up 10 轮、联合训练、route-dev checkpoint 选择、介入率分位阈值选择、测试集一次评估、分层诊断和闭环分析。

## 4. 提取主结果

```bash
grep -E \
"SELECTED_GATE_THRESHOLD|SELECTED_TARGET_INTERVENTION_RATE|GATE_DIAGNOSTICS|CANDIDATE_RANKING_DIAGNOSTICS|A0 =|A3 =|StaticFusion =|RACR_V13 =|RACR_V13_AVG_PROMOTIONS_PER_USER|RACR_V13_INTERVENTION_USER_RATE|RESULT_SAVED|MODEL_SAVED" \
formal_racr_v13_logs/sports/seed42_racr_v13.log
```

## 5. 提取分层诊断

```bash
grep -E \
"LABEL_BALANCE|GATE_DIAGNOSTICS|CANDIDATE_RANKING_DIAGNOSTICS|TASK_SCORE|SELECTED_THRESHOLD_DIAGNOSTICS|SELECTED_ACTION_COUNTS|RESULT_SAVED" \
formal_racr_v13_diagnosis_logs/sports/seed42_diagnosis.log
```

## 6. 提取闭环结果

```bash
grep -E \
"group_tail =|group_mid =|group_head =|hittype_a0_only_hit =|hittype_a3_only_hit =|RESULT_SAVED" \
formal_racr_v13_closed_loop_logs/sports/seed42_closed_loop.log
```

## 第一轮判断

重点检查：

- Gate ROC-AUC、AP；
- Candidate Top-1/5/10、MRR；
- 介入率是否在 5%–25%；
- RACR-V1.3 是否至少追平 Static Fusion；
- A0-only 与 A3-only 是否同时得到保护。

本轮只运行 Sports seed42。未通过前不要运行其他 8 组。
