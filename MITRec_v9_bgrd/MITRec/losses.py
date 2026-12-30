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
    

def compute_behavior_guided_relational_distill_loss(
        teacher_user_embeddings,
        teacher_item_embeddings,
        student_embedding_pairs,
        pos_edges,
        num_negs=8,
        temperature=2.0,
        reduction="sum"):
    """
    Behavior-Guided Relational Distillation，简称 BGRD。

    教师：
        ID/行为图分支 emb_h。

    学生：
        文本图分支 t_h；
        视觉图分支 v_h。

    对每条正交互构建：
        [正物品 + num_negs 个随机候选物品]

    蒸馏候选集合内的相对排序分布，而不是直接强制
    文本、视觉特征与行为特征完全相同。

    参数
    ----
    student_embedding_pairs:
        [(student_user_h, student_item_h), ...]

    reduction:
        none、mean 或 sum。
    """

    if isinstance(pos_edges, list):
        pos_edges = np.asarray(
            pos_edges,
            dtype=np.int64
        )

    device = teacher_user_embeddings.device

    if isinstance(pos_edges, torch.Tensor):
        a_indices = pos_edges[:, 0].long()
        b_indices = pos_edges[:, 1].long()
        num_pos_edges = pos_edges.size(0)
    else:
        a_indices = torch.as_tensor(
            pos_edges[:, 0],
            dtype=torch.long,
            device=device
        )

        b_indices = torch.as_tensor(
            pos_edges[:, 1],
            dtype=torch.long,
            device=device
        )

        num_pos_edges = len(pos_edges)

    a_indices = a_indices.to(device)
    b_indices = b_indices.to(device)

    num_items = teacher_item_embeddings.size(0)

    neg_b_indices = torch.randint(
        low=0,
        high=num_items,
        size=(
            num_pos_edges,
            int(num_negs)
        ),
        device=device
    )

    # 至少排除当前正物品，避免正物品同时出现在负候选中。
    positive_matrix = b_indices.unsqueeze(1)

    collision_mask = (
        neg_b_indices
        == positive_matrix
    )

    while collision_mask.any():
        replacement_count = int(
            collision_mask.sum().item()
        )

        neg_b_indices[
            collision_mask
        ] = torch.randint(
            low=0,
            high=num_items,
            size=(replacement_count,),
            device=device
        )

        collision_mask = (
            neg_b_indices
            == positive_matrix
        )

    def build_relational_logits(
            user_embeddings,
            item_embeddings):
        selected_user_h = user_embeddings[
            a_indices
        ]

        positive_item_h = item_embeddings[
            b_indices
        ]

        negative_item_h = item_embeddings[
            neg_b_indices
        ]

        positive_scores = (
            selected_user_h
            * positive_item_h
        ).sum(
            dim=-1,
            keepdim=True
        )

        negative_scores = (
            selected_user_h.unsqueeze(1)
            * negative_item_h
        ).sum(
            dim=-1
        )

        candidate_logits = torch.cat(
            [
                positive_scores,
                negative_scores
            ],
            dim=1
        )

        # 逐样本标准化，只蒸馏候选间相对关系，
        # 减少各模态表示范数差异造成的影响。
        centered_logits = (
            candidate_logits
            - candidate_logits.mean(
                dim=1,
                keepdim=True
            )
        )

        logit_scale = torch.sqrt(
            centered_logits.pow(2).mean(
                dim=1,
                keepdim=True
            )
            + 1e-6
        )

        standardized_logits = (
            centered_logits
            / logit_scale
        )

        return standardized_logits

    with torch.no_grad():
        teacher_logits = build_relational_logits(
            teacher_user_embeddings.detach(),
            teacher_item_embeddings.detach()
        )

        teacher_probabilities = F.softmax(
            teacher_logits
            / float(temperature),
            dim=1
        )

    student_losses = []

    for (
        student_user_embeddings,
        student_item_embeddings
    ) in student_embedding_pairs:

        if (
            student_user_embeddings is None
            or student_item_embeddings is None
        ):
            continue

        student_logits = build_relational_logits(
            student_user_embeddings,
            student_item_embeddings
        )

        student_log_probabilities = F.log_softmax(
            student_logits
            / float(temperature),
            dim=1
        )

        per_sample_loss = F.kl_div(
            student_log_probabilities,
            teacher_probabilities,
            reduction="none"
        ).sum(
            dim=1
        )

        # 标准知识蒸馏中的温度补偿。
        per_sample_loss = (
            per_sample_loss
            * float(temperature) ** 2
        )

        student_losses.append(
            per_sample_loss
        )

    if not student_losses:
        zero_loss = torch.zeros(
            num_pos_edges,
            device=device,
            dtype=teacher_user_embeddings.dtype
        )

        if reduction == "none":
            return zero_loss
        return zero_loss.sum()

    relational_losses = torch.stack(
        student_losses,
        dim=0
    ).mean(
        dim=0
    )

    if reduction == "none":
        return relational_losses

    if reduction == "mean":
        return relational_losses.mean()

    if reduction == "sum":
        return relational_losses.sum()

    raise ValueError(
        "reduction 必须是 none、mean 或 sum，"
        f"当前值为：{reduction}"
    )
