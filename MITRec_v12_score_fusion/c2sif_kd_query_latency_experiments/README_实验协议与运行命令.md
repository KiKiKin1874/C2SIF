# C²SIF：知识蒸馏基线与查询变换端到端延迟

本包包含两项相互独立的补充实验。

## A. Sampled Score Distillation

### 实验目的

直接比较：

- Exact Fusion；
- 冻结的C²SIF Score-Optimal表示；
- 允许迭代训练的同维度知识蒸馏学生。

学生是一个transductive双塔嵌入模型，每名用户和物品各有一个k维向量，部署后的查询与物品表示尺寸和C²SIF相同。

### 冻结候选

1. `score_mse`
   - 1000 steps
   - batch 16384
   - SparseAdam，lr=0.03
   - 仅采样教师分数MSE

2. `score_plus_pairwise`
   - 1000 steps
   - batch 16384
   - SparseAdam，lr=0.03
   - 50%教师分数MSE + 50%成对分数差MSE

### 协议

- datasets：Sports、Baby、Clothing
- model seeds：42、999、2024
- dimensions：288、320、384，与冻结C²SIF一致
- 训练不使用推荐标签
- validation targets只用于在两个锁定候选间选择
- test targets在冻结前不使用
- validation结束后只保留获胜候选的3个checkpoint
- final test需要显式传入冻结manifest SHA256
- final test后禁止调参

### 验证与冻结

```bash
python run_c2sif_sampled_score_distillation.py \
  --mode validate \
  --project_root . \
  --datasets sports,baby,clothing \
  --seeds 42,999,2024 \
  --device cuda \
  --cpu_threads 16 \
  --eval_batch_size 128 \
  --training_seed_base 20260802 \
  --log_every 100 \
  --validation_output \
  formal_c2sif_kd_results/sampled_score_kd_validation_selection.json \
  --frozen_manifest \
  formal_c2sif_kd_results/sampled_score_kd_frozen_manifest.json \
  --checkpoint_root \
  formal_c2sif_kd_results/selected_checkpoints
```

### 冻结测试

先记录验证阶段输出的`FROZEN_MANIFEST_SHA256`，再运行：

```bash
python run_c2sif_sampled_score_distillation.py \
  --mode test \
  --project_root . \
  --device cuda \
  --cpu_threads 16 \
  --eval_batch_size 128 \
  --frozen_manifest \
  formal_c2sif_kd_results/sampled_score_kd_frozen_manifest.json \
  --expected_manifest_sha256 <FROZEN_MANIFEST_SHA256> \
  --test_output \
  formal_c2sif_kd_results/sampled_score_kd_final_test.json
```

## B. Query-transform-aware latency

### 实验目的

将原来的Faiss `index.search` 计时拆成：

- Exact查询已预物化 + search；
- Exact查询由A0/A3拼接 + search；
- C²SIF查询已预物化 + search；
- Exact-D到C²SIF-k投影；
- 投影 + search；
- A0/A3拼接 + 投影 + search。

FP32与SQ8均执行。另提供统一NumPy实现的Fixed Dual、Exact Single、C²SIF预物化和C²SIF在线投影dense score+Top-20参照。

### 协议

- datasets：Sports、Baby、Clothing
- seeds：42、999、2024
- batch：1、64、256、1024
- CPU/BLAS/Faiss线程：16
- Faiss warmup=10，repeats=30
- dense reference warmup=2，repeats=5
- Top-K=20
- 不使用推荐标签或目标
- 索引构建、数据读取、mask、模型forward和主机/设备传输不计入
- 投影仅计入名称包含`projection`的scope

### 正式命令

```bash
python benchmark_c2sif_query_transform_latency.py \
  --mode benchmark \
  --project_root . \
  --datasets sports,baby,clothing \
  --seeds 42,999,2024 \
  --batch_sizes 1,64,256,1024 \
  --topk 20 \
  --threads 16 \
  --factorization_device cuda \
  --faiss_warmup 10 \
  --faiss_repeats 30 \
  --dense_warmup 2 \
  --dense_repeats 5 \
  --scalar_final_result \
  formal_c2sif_pq_results/c2sif_scalar_quantization_final_test.json \
  --expected_scalar_final_sha256 \
  f80e42cb9db87673af23b0c8f7f6eb47ef4b7c6cf92315856f8b182e9161561c \
  --output \
  formal_c2sif_latency_results/query_transform_end_to_end_latency.json
```

## 解释边界

KD结果回答“允许训练的学生是否能在同维度下达到相同推荐质量和排序保真度”。它不等同于神经网络蒸馏的全部可能设计，但比纯文字讨论更直接。

查询延迟结果应区分：

- 用户向量离线预物化；
- 在线产生Exact查询后再投影；
- 从A0/A3教师查询开始的完整拼接与投影。

若batch=1下在线投影抵消搜索收益，应在论文中明确将C²SIF定位于预物化查询或批量查询场景。
