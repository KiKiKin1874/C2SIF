# PCAEF-V1：流行度与置信度感知的非对称安全融合

## 研究目的

RACR 的离散候选提升需要同时正确识别用户和唯一候选，实际学习难度过高。PCAEF-V1 回到强基线 Fixed-0.5 Fusion，以低幅度连续残差进行安全校正。

第一轮仅回答：在完全沿用 V4B 数据和评估协议的情况下，非对称风险约束能否稳定超过 Fixed-0.5 Fusion。

## 唯一改动

保留 V4B：

- A0/A3 embedding；
- 17 维用户—物品特征；
- pairwise 数据；
- ResidualDynamicGate 架构；
- validation gamma calibration；
- test 与 closed-loop 协议。

替换训练目标：

1. Head 样本更强地锚定到 alpha=0.5；
2. A0/A3 同时进入候选集时更强锚定；
3. 专家偏好监督按排名分歧置信度加权；
4. Head 的偏好监督降权；
5. A0 明显更优的正样本禁止无证据提高 A3 权重。

alpha 始终是 A3 权重，模型范围仍为 0.3–0.7。

## 第一轮固定参数

- alpha_scale = 0.20
- alpha_reg = 0.05
- preference_beta = 0.25
- head_anchor_boost = 4.0
- consensus_anchor_boost = 2.0
- head_preference_weight = 0.25
- rank_conf_scale = 0.10
- a0_protect_beta = 0.20

本轮不搜索参数。

## 停止条件

Sports seed42 若未满足以下至少两项，不扩展到其他 seed/数据集：

- 四指标平衡分数高于 Fixed-0.5；
- Recall@10 或 NDCG@10 高于 Fixed-0.5；
- Head 不再出现系统性负收益；
- A0-only 退化明显小于 V4B；
- Tail/Mid 的正收益保留。
