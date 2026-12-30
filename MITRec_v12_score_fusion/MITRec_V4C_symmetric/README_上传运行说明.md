# CAGate-V4C 对称门控实验包

## 这次修改了什么

V4C 不重写你现有的 V4B 数据与评估流程，而是在原 `formal_dynamic_gate_fusion_v4_complementary.py` 基础上，仅替换门控训练函数。

原有损失继续保留：

- pairwise ranking loss；
- 静态融合锚定正则；
- V4B 的互补偏好 MSE 监督。

新增对称方向约束：

- A0 侧正样本要求 `alpha <= 0.40`；
- A3 侧正样本要求 `alpha >= 0.60`；
- 两侧分别求平均，再以 `0.5 / 0.5` 组合；
- 默认 `direction_beta = 0.10`；
- 默认把原锚定正则降为 `alpha_reg = 0.01`。

其中 `alpha` 仍表示 A3 专家的权重。

## 上传位置

把压缩包上传到：

```bash
~/MITRec_v12_score_fusion
```

然后执行：

```bash
cd ~/MITRec_v12_score_fusion
unzip -o MITRec_V4C_symmetric.zip
cp -r MITRec_V4C_symmetric/* ./
```

不要删除或覆盖你原来的：

```text
formal_dynamic_gate_fusion_v4_complementary.py
gate_closed_loop_analysis.py
formal_gate_closed_loop_v4b_logs/
```

V4C 会继承第一个脚本的完整 V4B 流程，并从旧闭环日志中自动读取每组实验使用的 A0/A3 embedding 路径。

## 第一步：运行代码测试

```bash
python -m pytest -q tests/test_v4c_losses.py
```

预期：

```text
4 passed
```

## 第二步：只跑 Sports seed42 冒烟实验

```bash
python run_v4c_all.py --mode smoke
```

冒烟模式只运行：

```text
sports + seed42 + 3 epochs + 5 negatives/positive
```

它会依次完成：

1. V4C 门控训练；
2. 保存模型和整体指标；
3. 运行 closed-loop analysis；
4. 保存训练与闭环日志。

重点查看训练日志：

```bash
grep -E "V4C direction config|Epoch|RESULT_SAVED|MODEL_SAVED" \
formal_dynamic_gate_v4c_logs/sports/seed42_v4c_train.log
```

关注每轮的：

```text
A0dir
A3dir
A0margin
A3margin
```

## 第三步：检查冒烟闭环结果

```bash
python summarize_v4c_closed_loop.py --allow_partial
```

输出：

```text
v4c_closed_loop_summary.csv
v4c_closed_loop_summary.md
```

冒烟实验只用于检查代码和方向变化，不用于论文结论。

## 第四步：运行完整 9 组正式实验

确认冒烟模式无报错后执行：

```bash
python run_v4c_all.py --mode formal
```

正式模式运行：

```text
sports / clothing / baby
seed 42 / 2024 / 999
50 epochs
patience = 5
20 negatives per positive
```

输出目录：

```text
formal_dynamic_gate_v4c_results/
formal_dynamic_gate_v4c_logs/
formal_gate_closed_loop_v4c_results/
formal_gate_closed_loop_v4c_logs/
```

注意：为了兼容原 V4B 脚本，模型内部文件名仍是：

```text
cagate_v4_model.pt
cagate_v4_results.json
```

但它们位于全新的 `formal_dynamic_gate_v4c_results` 目录，不会覆盖 V4B。

## 第五步：生成正式汇总

```bash
python summarize_v4c_closed_loop.py
```

脚本会自动读取 9 组 V4C 结果，并在存在 V4B 结果时同时输出 V4C 相对 V4B 的变化。

## 如果自动找不到 A0/A3 embedding

默认从下面的旧日志读取：

```text
formal_gate_closed_loop_v4b_logs/{dataset}/seed{seed}_v4b_closed_loop.log
```

若日志不存在，可直接指定路径模板：

```bash
python run_v4c_all.py --mode smoke \
  --a0_template '你的路径/{dataset}/seed{seed}/A0文件.npz' \
  --a3_template '你的路径/{dataset}/seed{seed}/A3文件.npz'
```

模板中可以使用：

```text
{dataset}
{seed}
```

## 如果你的 V4B 训练脚本改过文件名

例如文件名是：

```text
formal_dynamic_gate_fusion_v4b.py
```

执行：

```bash
python run_v4c_all.py --mode smoke \
  --base_module formal_dynamic_gate_fusion_v4b
```

不要写 `.py` 后缀。

## 第一轮验收标准

完整 9 组完成后，优先判断：

```text
A0-only alpha < 0.5：至少 6/9
A3-only alpha > 0.5：至少 8/9
A0-only Hit@20 delta：平均收窄到 -1 pp 以内
A3-only Hit@20 delta：尽量保持为正
Head delta：接近 0 或转正
```

如果 A0 方向仍然不足，但 A3 仍保持 8/9 或 9/9，只做单变量调节：

```bash
python run_v4c_all.py --mode formal --direction_beta 0.20
```

或者增强 A0 侧：

```bash
python run_v4c_all.py --mode formal \
  --direction_a0_weight 0.70 \
  --direction_a3_weight 0.30
```

不要同时改变多个参数，否则无法判断是哪项起作用。
