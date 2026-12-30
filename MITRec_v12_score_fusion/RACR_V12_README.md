# RACR-V1.2：NO_OP 感知的 Listwise 反事实路由

RACR-V1.2 将每个用户的路由建模为一个动作选择问题：

```text
NO_OP：完全保留 A0 Top-20
PROMOTE(i)：从 Top100(A3)-Top20(A0) 中选择一个候选，将其提升到 A0 Top-10 边界
```

固定配置：

```text
candidate_k = 100
protected_topk = 20
promote_k = 10
budget = 1
```

本版本使用已有 A0/A3 embedding 做快速机制验证，不修改 MITRec 主模型，也不会覆盖 RACR-V1、V1.1、CAGate-V4B 或 Oracle 结果。

## 文件

```text
racr_v12_core.py
build_racr_v12_user_lists.py
formal_racr_v12.py
racr_v12_closed_loop_analysis.py
diagnose_racr_v12.py
run_racr_v12_sports42.sh
tests/test_racr_v12.py
```

## 1. 上传与解压

把 `RACR_V12_delivery.zip` 上传到：

```text
/root/MITRec_v12_score_fusion/
```

执行：

```bash
cd /root/MITRec_v12_score_fusion
unzip -o RACR_V12_delivery.zip
```

## 2. 运行静态检查

```bash
cd /root/MITRec_v12_score_fusion

python -m py_compile \
  racr_v12_core.py \
  build_racr_v12_user_lists.py \
  formal_racr_v12.py \
  racr_v12_closed_loop_analysis.py \
  diagnose_racr_v12.py

bash -n run_racr_v12_sports42.sh

pytest -q tests/test_racr_v12.py
```

交付包本地验证应显示：

```text
20 passed
```

## 3. 运行 Sports seed42

```bash
cd /root/MITRec_v12_score_fusion
chmod +x run_racr_v12_sports42.sh
bash run_racr_v12_sports42.sh
```

流水线依次执行：

1. 构建 route-train 和 route-dev 用户动作列表；
2. 训练 Listwise 路由器；
3. 在 route-dev 上选择唯一参数 `no_op_bias`；
4. 对 test 只评估一次；
5. 输出 route-dev 诊断；
6. 输出 Tail/Mid/Head 与 A0-only/A3-only 闭环分析。

首次运行需要构建完整候选列表，耗时和磁盘占用会高于 RACR-V1.1。若以下三个文件均已存在，运行脚本会自动跳过列表生成：

```text
formal_racr_v12_data/sports/seed42/route_train_user_lists.npz
formal_racr_v12_data/sports/seed42/route_dev_user_lists.npz
formal_racr_v12_data/sports/seed42/racr_v12_metadata.json
```

## 4. 提取主结果

```bash
cd /root/MITRec_v12_score_fusion

grep -E \
"SELECTED_NO_OP_BIAS|A0 =|A3 =|StaticFusion =|RACR_V12 =|RACR_V12_AVG_PROMOTIONS_PER_USER|RACR_V12_INTERVENTION_USER_RATE|RESULT_SAVED|MODEL_SAVED" \
formal_racr_v12_logs/sports/seed42_racr_v12.log
```

结果文件：

```text
formal_racr_v12_results/sports/seed42/racr_v12_results.json
formal_racr_v12_results/sports/seed42/racr_v12_model.pt
```

## 5. 提取路由诊断

```bash
grep -E \
"LABEL_BALANCE|SELECTED_BIAS_DIAGNOSTICS|SELECTED_ACTION_COUNTS|RESULT_SAVED" \
formal_racr_v12_diagnosis_logs/sports/seed42_diagnosis.log
```

重点关注：

```text
intervention_user_precision
intervention_user_recall
intervention_user_f1
noop_accuracy
positive_user_candidate_top1_accuracy
candidate_selection_precision
intervention_rate
random_candidate_top1_baseline
candidate_top1_lift_over_random
```

诊断文件：

```text
formal_racr_v12_results/sports/seed42/racr_v12_diagnosis.json
```

## 6. 提取闭环结果

```bash
grep -E \
"group_tail =|group_mid =|group_head =|hittype_a0_only_hit =|hittype_a3_only_hit =|RESULT_SAVED" \
formal_racr_v12_closed_loop_logs/sports/seed42_closed_loop.log
```

闭环文件：

```text
formal_racr_v12_closed_loop_results/sports/seed42/racr_v12_closed_loop.json
```

## 7. 第一阶段通过标准

只有 Sports seed42 满足大部分条件，才运行其余 8 组：

| 检查项 | 目标 |
|---|---:|
| 四指标几何平均 | 不低于 Static Fusion |
| Recall@10 或 NDCG@10 | 至少一项超过 Static Fusion |
| A0-only Hit@20 | 不低于 Static Fusion |
| A3-only Hit@20 | 不低于 Static Fusion |
| 平均每用户提升数 | 不超过 0.25 |
| 介入用户率 | 与 Oracle 约 15% 的机会率基本一致 |
| 候选 Top-1 | 明显高于随机候选选择 |

## 8. 结果解释顺序

若主指标仍未超过 Static Fusion，不要直接调参。先按以下顺序判断：

1. `intervention_user_recall` 低：模型没有识别出需要介入的用户；
2. 介入召回正常但 `positive_user_candidate_top1_accuracy` 低：候选排序失败；
3. route-dev 指标好而 test 差：存在分布偏移；
4. 两层诊断都接近随机：现有无标签特征不足以预测反事实动作。

## 9. Oracle 使用警告

Oracle 脚本故意使用测试标签选择候选，只能用于证明候选空间上界，不能作为正式模型结果、论文主表结果或可部署方法结果。
