# RACR-V1.4-Rank：候选排序强化实验

本包只验证 Rank，不训练 Gate、不读取测试 embedding、不运行测试集和闭环分析。
它保留 RACR-V1.3F 的独立编码器结构，只将 Rank 损失改为：

```text
L_rank = 1.0 * Candidate Weighted BCE
       + 1.0 * Multi-negative Pairwise Loss
       + 0.2 * Utility Listwise Loss
```

固定参数：

```text
positive_weight  = 20
hard negatives   = 8
random negatives = 8
pairwise margin  = 0.5
rank epochs      = 10
```

## 不会修改的文件

```text
racr_v12_core.py
racr_v13_core.py
formal_racr_v13.py
racr_v13f_core.py
formal_racr_v13f.py
此前所有模型与结果
```

## 1. 上传和解压

将 `RACR_V14_RANK_delivery.zip` 上传到：

```bash
/root/MITRec_v12_score_fusion
```

执行：

```bash
cd /root/MITRec_v12_score_fusion
unzip -o RACR_V14_RANK_delivery.zip
cp -r RACR_V14_RANK_delivery/* ./
```

## 2. 单元测试

```bash
python -m pytest -q tests/test_racr_v14_rank.py
```

预期：

```text
6 passed
```

## 3. 两轮冒烟实验

```bash
bash run_racr_v14_rank_sports42.sh smoke
```

提取结果：

```bash
grep -E \
"V14_RANK_BEST_CHECKPOINT|V14_GATE_STATE_UNCHANGED_DURING_RANK_TRAINING|V13F_RANK_REFERENCE|V14_RANK_FINAL|V14_MINUS_V13F|V14_RANK_ACCEPTANCE|RESULT_SAVED|MODEL_SAVED" \
smoke_racr_v14_rank_logs/sports/seed42_racr_v14_rank.log
```

必须确认：

```text
V14_GATE_STATE_UNCHANGED_DURING_RANK_TRAINING = True
```

冒烟阶段只有 2 个 epoch，不按验收门槛判断模型优劣。

## 4. 十轮正式 Rank 实验

```bash
bash run_racr_v14_rank_sports42.sh formal
```

提取每轮走势：

```bash
grep "V14_RANK_EPOCH" \
formal_racr_v14_rank_logs/sports/seed42_racr_v14_rank.log
```

提取最终结果：

```bash
grep -E \
"V14_RANK_BEST_CHECKPOINT|V14_GATE_STATE_UNCHANGED_DURING_RANK_TRAINING|V13F_RANK_REFERENCE|V14_RANK_FINAL|V14_MINUS_V13F|V14_RANK_ACCEPTANCE|RESULT_SAVED|MODEL_SAVED" \
formal_racr_v14_rank_logs/sports/seed42_racr_v14_rank.log
```

## 5. 第一轮验收标准

```text
Top-1  >= 0.04
Top-5  >= 0.16
Top-10 >= 0.28
MRR    >= 0.12
```

程序会输出：

```text
V14_RANK_ACCEPTANCE = {..., 'passed_all': True/False}
```

只有 Rank 明显提升后，才把这个 Rank checkpoint 接入 V1.3F 的 Gate-only 阶段并运行正式测试闭环。
