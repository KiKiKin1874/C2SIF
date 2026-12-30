# C2SIF: Cross-domain Two-Stage Score Fusion for Recommendation

论文《...》的实验代码与数据仓库。

## 目录结构

- `MITRec_v12_score_fusion/` — **主版本**：C2SIF 分数融合方法（论文主实验 + M=3 扩展实验）
  - `formal_results/` — 正式实验结果（clothing / sports / baby，多 seed）
  - `formal_m3_teachers/` — M=3 教师嵌入
  - `formal_c2sif_final_results/` — C2SIF 最终结果与部署嵌入
  - `formal_m3_extension_final_lock.json` — M=3 扩展最终锁定校验
- `MITRec_baseline*/` — 基线版本
- `MITRec_v2` ~ `MITRec_v11_ablation/` — 历史迭代版本（仅供追溯）
- `mitrec_diagnosis/` — 诊断脚本

## 数据与检查点

完整实验数据（.pt 检查点、.npz 嵌入等，约 2.3GB）见 [Releases](../../releases)：
下载 `C2SIF_paper_slim.tar.gz.part-00` 与 `.part-01` 后合并：

```bash
cat C2SIF_paper_slim.tar.gz.part-* > C2SIF_paper_slim.tar.gz
tar -xzf C2SIF_paper_slim.tar.gz
```
