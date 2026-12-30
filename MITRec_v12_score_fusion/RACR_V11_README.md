# RACR-V1.1 使用说明

## 方法核心

RACR-V1.1 不再对 A0/A3 做普通加权融合。A0 是受保护主干，A3 只提供 `Top100(A3) - Top20(A0)` 补充候选。模型学习候选提升后的反事实收益与损害，并在验证集上选择 Top-K 边界、介入预算、阈值和风险系数。

## 文件

- `racr_v11_core.py`：核心排序、特征、效用和双头路由模块。
- `generate_counterfactual_labels.py`：生成 route-train / route-dev 反事实标签。
- `formal_racr_v11.py`：训练、验证集选参和一次测试评估。
- `racr_v11_closed_loop_analysis.py`：Tail/Mid/Head、A0-only/A3-only 闭环分析。
- `run_racr_v11_sports42.sh`：Sports seed42 一键运行。
- `tests/test_racr_v11.py`：单元与小规模训练测试。

## 安装到现有项目

将 ZIP 上传至：

```text
/root/MITRec_v12_score_fusion/
```

执行：

```bash
cd /root/MITRec_v12_score_fusion
unzip -o RACR_V11_delivery.zip
```

## 先检查代码

```bash
python -m py_compile \
  racr_v11_core.py \
  generate_counterfactual_labels.py \
  formal_racr_v11.py \
  racr_v11_closed_loop_analysis.py

bash -n run_racr_v11_sports42.sh
pytest -q tests/test_racr_v11.py
```

## 运行 Sports seed42

```bash
chmod +x run_racr_v11_sports42.sh
bash run_racr_v11_sports42.sh
```

首次运行会先生成反事实标签，耗时会明显长于普通门控训练。再次运行时，如果标签文件存在，会自动跳过标签生成。

## 提取主结果

```bash
cd /root/MITRec_v12_score_fusion

grep -E \
"SELECTED_PROMOTE_K|SELECTED_BUDGET|SELECTED_THRESHOLD|SELECTED_HARM_LAMBDA|A0 =|A3 =|StaticFusion =|RACR_V11 =|RACR_V11_AVG_PROMOTIONS_PER_USER|RACR_V11_SELECTION_RATE|RESULT_SAVED|MODEL_SAVED" \
formal_racr_v11_logs/sports/seed42_racr_v11.log
```

## 提取闭环结果

```bash
grep -E \
"group_tail =|group_mid =|group_head =|hittype_a0_only_hit =|hittype_a3_only_hit =|RESULT_SAVED" \
formal_racr_v11_closed_loop_logs/sports/seed42_closed_loop.log
```

## 结果目录

```text
formal_racr_v11_data/sports/seed42/
formal_racr_v11_results/sports/seed42/
formal_racr_v11_closed_loop_results/sports/seed42/
formal_racr_v11_logs/sports/
formal_racr_v11_closed_loop_logs/sports/
```

## 第一轮判断标准

- RACR_V11 四指标平衡分数尽量不低于 Static Fusion。
- A3-only Hit@20 应相对 Static 为正。
- A0-only Hit@20 损失应不超过 0.5 个百分点。
- Tail/Mid 至少一组为正。
- Head 损失应不超过 0.1 个百分点。
- 平均每用户提升候选数不超过 3。

未达到这些标准时，不运行其余八组，也不直接把该版本写成正式主方法。
