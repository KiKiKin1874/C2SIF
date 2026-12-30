# RACR-V1.3F：独立编码器 + 冻结 Rank 消融实验

## 研究目的

RACR-V1.3 的阶段诊断显示，Rank warm-up 到联合训练后出现轻度负迁移：

- Top-1：2.860% → 2.656%
- Top-5：12.462% → 11.134%
- Top-10：22.472% → 21.859%
- MRR：0.09951 → 0.09617

V1.3F 只验证一个问题：消除 Gate 对 Rank 的梯度干扰后，是否能稳定保留最佳 warm-up 排序能力。

## 与 V1.3 相同的内容

- 复用 `formal_racr_v12_data/` 中的 route-train 与 route-dev 列表；
- candidate_k=100；
- protected_topk=20；
- promote_k=10；
- budget=1；
- Rank listwise utility loss；
- hard-negative margin=0.20；
- hard loss weight=0.20；
- Gate 完整正样本权重；
- route-dev 介入率阈值搜索；
- Sports seed42 首轮验证。

## V1.3F 唯一机制变化

```text
候选特征
  ├── Rank Encoder → Rank Head
  └── Gate Encoder → Gate Head
```

训练流程：

```text
阶段一：只训练 Rank Encoder + Rank Head
        ↓
按 route-dev Candidate MRR 选择最佳 Rank checkpoint
        ↓
恢复并冻结最佳 Rank
        ↓
阶段二：只训练 Gate Encoder + Gate Head
        ↓
验证 Gate 训练前后 Rank 参数完全一致
```

原来的 V1.3 文件和结果不会被覆盖。

---

## 一、上传和解压

将 `RACR_V13F_delivery.zip` 上传到：

```bash
/root/MITRec_v12_score_fusion
```

执行：

```bash
cd /root/MITRec_v12_score_fusion
unzip -o RACR_V13F_delivery.zip
cp -r RACR_V13F_delivery/* ./
```

确认新文件：

```bash
ls racr_v13f_core.py
ls formal_racr_v13f.py
ls diagnose_racr_v13f.py
ls racr_v13f_closed_loop_analysis.py
ls smoke_racr_v13f.py
```

## 二、运行单元测试

```bash
python -m pytest -q tests/test_racr_v13f.py
```

预期：

```text
3 passed
```

如果环境没有 pytest：

```bash
python -m pip install pytest
```

## 三、先运行快速冒烟实验

冒烟实验只读取 route-train 和 route-dev，不读取 A0/A3 测试 embedding，不运行 35,598 用户正式测试，也不运行闭环分析。

```bash
bash run_racr_v13f_sports42.sh smoke
```

提取结果：

```bash
grep -E \
"SMOKE_BEST_RANK_CHECKPOINT|SMOKE_BEST_GATE_CHECKPOINT|SMOKE_RANK_STATE_UNCHANGED_AFTER_GATE_TRAINING|SMOKE_MODEL_SAVED" \
smoke_racr_v13f_logs/sports/seed42_smoke.log
```

必须看到：

```text
SMOKE_RANK_STATE_UNCHANGED_AFTER_GATE_TRAINING = True
```

若不是 `True`，不要运行正式实验。

## 四、运行 Sports seed42 正式实验

```bash
bash run_racr_v13f_sports42.sh formal
```

该命令依次完成：

1. 10 epoch Rank warm-up；
2. 选择最佳 Rank checkpoint；
3. 冻结 Rank；
4. 最多 60 epoch Gate-only 训练；
5. route-dev 阈值搜索；
6. Sports seed42 测试；
7. Gate/Rank 诊断；
8. 闭环分组分析。

所有 V1.3F 输出使用独立目录：

```text
formal_racr_v13f_results/
formal_racr_v13f_logs/
formal_racr_v13f_diagnosis_logs/
formal_racr_v13f_closed_loop_results/
formal_racr_v13f_closed_loop_logs/
```

## 五、提取关键结果

### 训练与总体结果

```bash
grep -E \
"BEST_RANK_CHECKPOINT|BEST_GATE_CHECKPOINT|RANK_STATE_UNCHANGED_AFTER_GATE_TRAINING|SELECTED_GATE_THRESHOLD|SELECTED_TARGET_INTERVENTION_RATE|GATE_DIAGNOSTICS|CANDIDATE_RANKING_DIAGNOSTICS|A0 =|A3 =|StaticFusion =|RACR_V13F =|RACR_V13F_INTERVENTION_USER_RATE|RESULT_SAVED" \
formal_racr_v13f_logs/sports/seed42_racr_v13f.log
```

### 候选动作质量

```bash
grep -E \
"LABEL_BALANCE|BEST_RANK_CHECKPOINT|BEST_GATE_CHECKPOINT|RANK_STATE_UNCHANGED_AFTER_GATE_TRAINING|GATE_DIAGNOSTICS|CANDIDATE_RANKING_DIAGNOSTICS|TASK_SCORE|SELECTED_THRESHOLD_DIAGNOSTICS|RESULT_SAVED" \
formal_racr_v13f_diagnosis_logs/sports/seed42_diagnosis.log
```

### 闭环结果

```bash
grep -E \
"group_tail =|group_mid =|group_head =|hittype_a0_only_hit =|hittype_a3_only_hit =|RESULT_SAVED" \
formal_racr_v13f_closed_loop_logs/sports/seed42_closed_loop.log
```

## 六、自动比较 V1.3 与 V1.3F

确保原 V1.3 结果仍在默认目录，然后运行：

```bash
python compare_racr_v13_v13f.py
```

重点看：

```text
rank.top1_accuracy.delta
rank.top5_accuracy.delta
rank.top10_accuracy.delta
rank.mrr.delta
gate.average_precision.delta
test 四项指标 delta
freeze.rank_state_unchanged_after_gate_training
```

## 七、验收标准

V1.3F 的首要目标不是立即超过 Static Fusion，而是验证负迁移是否消失。

最低标准：

```text
RANK_STATE_UNCHANGED_AFTER_GATE_TRAINING = True
Candidate Top-1  ≥ 2.86% 左右
Candidate Top-5  ≥ 12.46% 左右
Candidate Top-10 ≥ 22.47% 左右
Candidate MRR    ≥ 0.0995 左右
```

考虑训练随机性，允许非常小的波动，但不应再次退回 V1.3 joint 水平。

### 如何决策

- Rank 恢复到 warm-up 水平，但最终推荐仍接近 A0：负迁移修复成立，继续开发 V1.4 强 Rank 损失。
- Rank 未恢复：检查最佳 Rank checkpoint 选择和数据可复现性，不进入 V1.4。
- Gate 指标显著下降：独立 Gate 表示可能需要更多训练，但不要修改 Rank。
- Rank 与 Gate 均正常、最终结果改善：保留 V1.3F 作为独立编码器消融基线。
