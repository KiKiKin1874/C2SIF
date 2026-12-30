# coding=utf-8
import torch
import numpy as np
import torch.nn.functional as F

def compute_info_bpr_loss(a_embeddings, b_embeddings, pos_edges, num_negs=300, reduction='mean', hard_negs=None):

    if isinstance(pos_edges, list):
        pos_edges = np.array(pos_edges)

    device = a_embeddings.device

    a_indices = pos_edges[:, 0]
    b_indices = pos_edges[:, 1]

    if isinstance(pos_edges, torch.Tensor):
        num_pos_edges = pos_edges.size(0)
    else:
        num_pos_edges = len(pos_edges)


    if hard_negs is None:
        num_b = b_embeddings.size(0)
        neg_b_indices = torch.randint(0, num_b, [num_pos_edges, num_negs]).to(device)
    else:
        a_hard_negs = hard_negs[b_indices]
        neg_b_columns = torch.randint(0, hard_negs.size(1), [num_pos_edges, num_negs]).to(device)
        # neg_b_columns are column indices (matrix)
        # retrieve the hard negatives via neg_b_columns from a_hard_negs
        neg_b_rows = torch.arange(num_pos_edges).unsqueeze(1).expand(-1, num_negs).to(device)
        neg_b_indices = a_hard_negs[neg_b_rows, neg_b_columns]



    embedded_a = a_embeddings[a_indices]
    embedded_b = b_embeddings[b_indices]
    embedded_neg_b = b_embeddings[neg_b_indices]
    

    embedded_combined_b = torch.cat([embedded_b.unsqueeze(1), embedded_neg_b], 1)

    logits = (embedded_combined_b @ embedded_a.unsqueeze(-1)).squeeze(-1)

    info_bpr_loss = F.cross_entropy(logits, torch.zeros([num_pos_edges], dtype=torch.int64).to(device), reduction=reduction)

    return info_bpr_loss


def compute_bpr_loss(a_embeddings, b_embeddings, pos_edges, reduction='mean'):
    """
    bpr is a special case of info_bpr, where num_negs=1
    """
    return compute_info_bpr_loss(a_embeddings, b_embeddings, pos_edges, num_negs=1, reduction=reduction)

    
def compute_l2_loss(params):
    """
    Compute l2 loss for a list of parameters/tensors
    """
    l2_loss = 0.0
    for param in params:
        l2_loss += param.pow(2).sum() * 0.5
    return l2_loss
    

def compute_boundary_calibrated_info_bpr_loss(
        a_embeddings,
        b_embeddings,
        pos_edges,
        num_negs=300,
        reduction="mean",
        hard_negs=None,
        boundary_strength=0.0,
        boundary_temperature=1.0):
    """
    Boundary-Calibrated InfoBPR，简称 BCI。

    基础部分与原始 InfoBPR 完全一致：
      正样本是第 0 类，其余为随机负样本，
      对 [positive + negatives] 执行交叉熵。

    新增部分：
      根据正样本与最难负样本之间的 margin，
      对接近排序边界的正交互样本给予更高权重。

    该权重是样本级权重，因此 num_negs=1、4、5
    都可以使用同一个公式。

    参数
    ----
    boundary_strength:
        0 时严格退化为原始 InfoBPR。
        建议在训练过程中从 0 平滑增长到 0.75。

    boundary_temperature:
        控制边界区域宽度，默认 1.0。
    """

    if isinstance(pos_edges, list):
        pos_edges = np.array(pos_edges)

    device = a_embeddings.device

    a_indices = pos_edges[:, 0]
    b_indices = pos_edges[:, 1]

    if isinstance(pos_edges, torch.Tensor):
        num_pos_edges = pos_edges.size(0)
    else:
        num_pos_edges = len(pos_edges)

    if hard_negs is None:
        num_b = b_embeddings.size(0)

        neg_b_indices = torch.randint(
            0,
            num_b,
            [num_pos_edges, num_negs],
            device=device
        )
    else:
        a_hard_negs = hard_negs[b_indices]

        neg_b_columns = torch.randint(
            0,
            hard_negs.size(1),
            [num_pos_edges, num_negs],
            device=device
        )

        neg_b_rows = torch.arange(
            num_pos_edges,
            device=device
        ).unsqueeze(1).expand(
            -1,
            num_negs
        )

        neg_b_indices = a_hard_negs[
            neg_b_rows,
            neg_b_columns
        ]

    embedded_a = a_embeddings[a_indices]
    embedded_b = b_embeddings[b_indices]
    embedded_neg_b = b_embeddings[neg_b_indices]

    embedded_combined_b = torch.cat(
        [
            embedded_b.unsqueeze(1),
            embedded_neg_b
        ],
        dim=1
    )

    logits = (
        embedded_combined_b
        @ embedded_a.unsqueeze(-1)
    ).squeeze(-1)

    # 原始 InfoBPR 的逐样本交叉熵。
    base_losses = F.cross_entropy(
        logits,
        torch.zeros(
            num_pos_edges,
            dtype=torch.int64,
            device=device
        ),
        reduction="none"
    )

    # boundary_strength=0 时严格保持原始损失。
    if boundary_strength <= 0.0:
        calibrated_losses = base_losses
    else:
        positive_scores = logits[:, 0]

        hardest_negative_scores = (
            logits[:, 1:]
            .max(dim=1)
            .values
        )

        # margin > 0：正样本高于最难负样本；
        # margin ≈ 0：处在最影响 Top-K 的排序边界；
        # margin << 0：可能是极难样本或假负例。
        ranking_margin = (
            positive_scores
            - hardest_negative_scores
        )

        with torch.no_grad():
            abs_margin = ranking_margin.abs()

            # 使用当前 batch 的中位绝对 margin 进行稳健归一化，
            # 避免三个数据集评分尺度不同。
            robust_scale = torch.median(
                abs_margin
            ).clamp_min(1e-3)

            normalized_distance = (
                abs_margin
                / robust_scale
            )

            temperature = max(
                float(boundary_temperature),
                1e-6
            )

            # 在 margin=0 附近权重最大；
            # 对特别容易或极端困难的样本自动衰减。
            boundary_relevance = torch.exp(
                -0.5
                * (
                    normalized_distance
                    / temperature
                ).pow(2)
            )

            raw_weights = (
                1.0
                + float(boundary_strength)
                * boundary_relevance
            )

            # 保持平均权重为 1，避免改变整体损失规模。
            sample_weights = (
                raw_weights
                / raw_weights.mean().clamp_min(1e-6)
            )

        calibrated_losses = (
            base_losses
            * sample_weights
        )

    if reduction == "none":
        return calibrated_losses

    if reduction == "sum":
        return calibrated_losses.sum()

    if reduction == "mean":
        return calibrated_losses.mean()

    raise ValueError(
        "reduction 必须是 none、sum 或 mean，"
        f"当前为：{reduction}"
    )
