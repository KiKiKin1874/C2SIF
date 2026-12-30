import torch
import torch.nn as nn
from torch_scatter import scatter_mean
from MITRec.layers.common import MyLinear, MyMLP, get_activation
from MITRec.layers.mgdcf import MGDCF
import torch.nn.functional as F
import numpy as np


class TuckerFusion(nn.Module):
    def __init__(self, t_dim, v_dim, core_dim=64):
        super().__init__()

        self.core = nn.Parameter(torch.randn(core_dim, core_dim) * 0.02)

        self.t_proj = nn.Linear(t_dim, core_dim)
        self.v_proj = nn.Linear(v_dim, core_dim)

        self.attn = nn.Sequential(
            nn.Linear(t_dim + v_dim, 2),
            nn.Softmax(dim=-1)
        )

    def forward(self, t_feat, v_feat):
        attn_weights = self.attn(torch.cat([t_feat, v_feat], dim=-1))

        t_proj = self.t_proj(t_feat)
        v_proj = self.v_proj(v_feat)

        t_weighted = attn_weights[:, 0].unsqueeze(-1) * t_proj
        v_weighted = attn_weights[:, 1].unsqueeze(-1) * v_proj

        fused = torch.einsum('bi,bj,ij->b', t_weighted, v_weighted, self.core)

        return fused.unsqueeze(-1)


class Transformer(nn.Module):
    def __init__(self,
                 in_units,
                 att_units,
                 out_units,
                 ff_units_list,
                 num_heads=2,
                 num_layers=2,
                 drop_rate=0.0,
                 att_h_drop_rate=0.0,
                 att_drop_rate=0.0,
                 ff_drop_rate=0.0,
                 output_activation=None,
                 output_drop_rate=0.0,
                 output_ln=False,
                 att_residual=True,
                 ff_residual=True,
                 ln=True,
                 ) -> None:
        super().__init__()

        self.num_layers = num_layers
        self.num_heads = num_heads
        self.att_residual = att_residual
        self.ff_residual = ff_residual

        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            layer = nn.ModuleDict({
                'q_linear': MyLinear(in_units, att_units),
                'k_linear': MyLinear(in_units, att_units),

                'ln1': nn.LayerNorm(att_units) if ln else None,
                'ln2': nn.LayerNorm(out_units) if ln else None,

                'attn_dropout': nn.Dropout(att_drop_rate),
                'h_dropout': nn.Dropout(att_h_drop_rate)
            })
            self.layers.append(layer)

        if len(ff_units_list) == 0:
            self.ff = None
        else:
            self.ff = MyMLP(
                out_units,
                ff_units_list,
                activation="prelu",
                drop_rate=drop_rate,
                bn=True,
                output_activation="prelu",
                output_drop_rate=0.0,
                output_bn=True
            )

        self.output_activation = get_activation(output_activation)
        self.output_dropout = nn.Dropout(ff_drop_rate)
        self.output_ln = nn.LayerNorm(ff_units_list[-1]) if output_ln and len(ff_units_list) > 0 else None

    def forward(self, q, k, return_all=False):
        batch_size = q.size(0)
        att_outputs = []
        sim_logits_all = []
        V = k

        for i, layer in enumerate(self.layers):
            Q = layer['q_linear'](q)
            K = layer['k_linear'](k)

            head_dim = Q.size(-1) // self.num_heads

            Q_ = torch.cat(Q.split(head_dim, dim=-1), dim=0)
            K_ = torch.cat(K.split(head_dim, dim=-1), dim=0)
            V_ = torch.cat(V.split(V.size(-1) // self.num_heads, dim=-1), dim=0)

            sim = (Q_ @ K_.transpose(-2, -1)) / (head_dim ** 0.5)
            sim_logits = sim

            sim = F.softmax(sim, dim=-1)
            sim = layer['attn_dropout'](sim)

            att_h = (sim @ V_).split(batch_size, dim=0)
            att_h = torch.cat(att_h, dim=-1)

            if self.att_residual:
                att_h = att_h * 0.1 + q * 0.9

            if layer['ln1'] is not None:
                att_h = layer['ln1'](att_h)

            att_h = layer['h_dropout'](att_h)

            q = att_h
            att_outputs.append(att_h)
            sim_logits_all.append(sim_logits)

        if self.ff is None:
            ff_h = att_h
        else:
            ff_h = self.ff(att_h.squeeze(1)).unsqueeze(1)

            if self.ff_residual:
                ff_h = ff_h + att_h

            if self.output_ln is not None:
                ff_h = self.output_ln(ff_h)

            ff_h = self.output_activation(ff_h)
            ff_h = self.output_dropout(ff_h)

        if return_all:
            return ff_h, att_outputs, sim_logits_all
        else:
            return ff_h


class MMMLP(nn.Module):
    def __init__(self,
                 feat_drop_rate,
                 item_v_in_channels=None,
                 item_v_hidden_channels_list=None,
                 item_t_in_channels=None,
                 item_t_hidden_channels_list=None,
                 item_hidden_channels_list=None,
                 *args, **kwargs):
        super().__init__()

        self.user_input_dropout = nn.Dropout(p=feat_drop_rate)
        self.item_input_dropout = nn.Dropout(p=feat_drop_rate)

        self.item_v_mlp = MyMLP(
            item_v_in_channels,
            item_v_hidden_channels_list,
            activation="prelu",
            drop_rate=feat_drop_rate,
            bn=True,
            output_activation="prelu",
            output_drop_rate=feat_drop_rate,
            output_bn=True
        )

        self.item_v_input_dropout = nn.Dropout(p=feat_drop_rate)

        self.item_t_mlp = MyMLP(
            item_t_in_channels,
            item_t_hidden_channels_list,
            activation="prelu",
            drop_rate=feat_drop_rate,
            bn=True,
            output_activation="prelu",
            output_drop_rate=feat_drop_rate,
            output_bn=True
        )

        self.item_t_input_dropout = nn.Dropout(p=feat_drop_rate)

        item_v_out_channels = item_v_hidden_channels_list[-1] if len(
            item_v_hidden_channels_list) > 0 else item_v_in_channels

        item_t_out_channels = item_t_hidden_channels_list[-1] if len(
            item_t_hidden_channels_list) > 0 else item_t_in_channels

        self.item_mlp = MyMLP(
            item_v_out_channels + item_t_out_channels,
            item_hidden_channels_list,
            activation="prelu",
            drop_rate=feat_drop_rate,
            bn=True,
            output_activation="prelu",
            output_drop_rate=0.0,
            output_bn=True
        )

    def forward(self, item_v_feat, item_t_feat):
        item_v_h = self.item_v_input_dropout(item_v_feat)
        item_v_h = self.item_v_mlp(item_v_h)

        item_t_h = self.item_t_input_dropout(item_t_feat)
        item_t_h = self.item_t_mlp(item_t_h)

        item_h = torch.cat([item_v_h, item_t_h], dim=-1)
        item_h = self.item_mlp(item_h)

        return item_h


class MITRec(nn.Module):
    def __init__(self,
                 k_e,
                 k_t,
                 k_v,
                 alpha,
                 beta,
                 input_feat_drop_rate,
                 feat_drop_rate,
                 user_x_drop_rate,
                 item_x_drop_rate,
                 edge_drop_rate,
                 z_drop_rate,
                 user_in_channels=None,
                 user_hidden_channels_list=None,
                 item_v_in_channels=None,
                 item_v_hidden_channels_list=None,
                 item_t_in_channels=None,
                 item_t_hidden_channels_list=None,
                 bn=True,
                 num_clusters=0,
                 num_samples=0,
                 memory_seed=0,
                 use_dual=False,
                 *args, **kwargs):

        super().__init__()

        self.emb_mgdcf = MGDCF(k_e, alpha, beta, 0.0, edge_drop_rate, 0.0) if k_e >= 0 else None
        self.t_mgdcf = MGDCF(k_t, alpha, beta, 0.0, edge_drop_rate, 0.0) if k_t >= 0 else None
        self.v_mgdcf = MGDCF(k_v, alpha, beta, 0.0, edge_drop_rate, 0.0) if k_v >= 0 else None

        self.z_dropout = nn.Dropout(z_drop_rate)

        if user_hidden_channels_list is not None:
            raise Exception("User hidden channels list should be None.")

        self.user_gnn_input_dropout = nn.Dropout(user_x_drop_rate)
        self.item_gnn_input_dropout = nn.Dropout(item_x_drop_rate)

        self.use_dual = use_dual
        self.num_samples = num_samples

        # 独立控制随机 memory sampling，避免受到 Dropout、
        # DataLoader 或其他随机操作的影响。
        if isinstance(memory_seed, (list, tuple)):
            memory_seed = memory_seed[0]

        self.memory_seed = int(memory_seed)
        self._memory_generator = None

        self.emb_transformer = Transformer(
            user_in_channels,
            16,
            user_in_channels,
            ff_units_list=[],
            att_residual=True,
            ff_residual=False,
            drop_rate=0.0,
            ln=False
        )

        self.t_transformer = Transformer(
            item_t_in_channels,
            4,
            item_t_in_channels,
            ff_units_list=item_t_hidden_channels_list,
            att_residual=True,
            ff_residual=False,
            att_h_drop_rate=input_feat_drop_rate,
            drop_rate=feat_drop_rate,
            ln=False
        )

        self.v_transformer = Transformer(
            item_v_in_channels,
            4,
            item_v_in_channels,
            ff_units_list=item_v_hidden_channels_list,
            att_residual=True,
            ff_residual=False,
            att_h_drop_rate=input_feat_drop_rate,
            drop_rate=feat_drop_rate,
            ln=False
        )

        self.z_transformer = Transformer(
            user_in_channels,
            4,
            user_in_channels,
            ff_units_list=[],
            att_residual=True,
            ff_residual=False,
            att_h_drop_rate=0.0,
            drop_rate=feat_drop_rate,
            ln=False
        )

        self.t_memory = nn.parameter.Parameter(
            torch.randn([1, num_clusters, item_t_in_channels]) / np.sqrt(item_t_in_channels),
            requires_grad=False
        )

        self.v_memory = nn.parameter.Parameter(
            torch.randn([1, num_clusters, item_v_in_channels]) / np.sqrt(item_v_in_channels),
            requires_grad=False
        )

        self.z_memory = nn.parameter.Parameter(
            torch.randn([1, num_clusters, user_in_channels]) / np.sqrt(user_in_channels),
            requires_grad=False
        )

        self.t_ff = nn.Sequential(
            MyMLP(
                item_t_in_channels,
                item_t_hidden_channels_list,
                activation="prelu",
                drop_rate=feat_drop_rate,
                bn=True,
                output_activation="prelu",
                output_drop_rate=0.0,
                output_bn=True,
            )
        )

        self.v_ff = nn.Sequential(
            MyMLP(
                item_v_in_channels,
                item_v_hidden_channels_list,
                activation="prelu",
                drop_rate=feat_drop_rate,
                bn=True,
                output_activation="prelu",
                output_drop_rate=0.0,
                output_bn=True
            )
        )

        self.input_feat_dropout = nn.Dropout(input_feat_drop_rate)
        self.ema_alpha = 0.1

        t_dim = item_t_hidden_channels_list[-1] if item_t_hidden_channels_list else item_t_in_channels
        v_dim = item_v_hidden_channels_list[-1] if item_v_hidden_channels_list else item_v_in_channels

        self.tucker_fusion = TuckerFusion(
            t_dim=t_dim,
            v_dim=v_dim,
            core_dim=64
        )

        # ============================================================
        # R2-MITRec V2
        # 1. Reliability-Adaptive Modality Fusion
        # 2. Similarity-Guided Memory Retrieval
        # 3. Confidence-Aware Residual Memory Gate
        # ============================================================

        # 为每个节点自适应分配 ID、文本和视觉模态权重。
        self.modality_gate = nn.Sequential(
            nn.Linear(user_in_channels * 3, user_in_channels),
            nn.PReLU(),
            nn.Linear(user_in_channels, 3)
        )

        # 初始为三个模态等权，保证模型起点接近原来的求和方式。
        nn.init.zeros_(self.modality_gate[-1].weight)
        nn.init.zeros_(self.modality_gate[-1].bias)

        # 从 num_samples * 4 个候选物品中选择最相关的 memory。
        self.retrieve_pool_factor = 4
        self.retrieve_chunk_size = 1024
        self.retrieve_temperature = 0.15

        self.memory_value_proj = nn.Linear(
            user_in_channels,
            user_in_channels,
            bias=False
        )
        nn.init.eye_(self.memory_value_proj.weight)

        # 融合 Transformer memory 和相似度加权 memory。
        self.memory_mix_logit = nn.Parameter(torch.tensor(0.0))

        # 输入包括：
        # 原表示、memory 表示、绝对差异、逐维乘积、
        # memory 置信度和原/memory 一致性。
        self.memory_gate = nn.Sequential(
            nn.Linear(
                user_in_channels * 4 + 2,
                user_in_channels
            ),
            nn.PReLU(),
            nn.Dropout(0.10),
            nn.Linear(user_in_channels, 1),
            nn.Sigmoid()
        )

        # 初始 gate = 0.25 × 0.4 = 0.10。
        # gate 可以下降到接近 0，避免 Clothing 中噪声 memory 的干扰。
        nn.init.zeros_(self.memory_gate[-2].weight)
        nn.init.constant_(
            self.memory_gate[-2].bias,
            -0.4054651
        )
        self.max_memory_gate = 0.25

    def _similarity_guided_memory(self, query_h, item_h):
        """从随机候选池中筛选与当前节点最相关的 top-k 物品。"""

        num_nodes = query_h.size(0)
        num_items = item_h.size(0)
        feat_dim = item_h.size(-1)

        k = max(
            1,
            min(int(self.num_samples), num_items)
        )

        pool_size = min(
            num_items,
            max(
                k,
                k * int(self.retrieve_pool_factor)
            )
        )

        # 兼容之前加入的独立 memory generator。
        generator = getattr(
            self,
            "_memory_generator",
            None
        )

        if generator is None and hasattr(self, "memory_seed"):
            generator = torch.Generator(
                device=query_h.device
            )
            generator.manual_seed(
                int(self.memory_seed)
            )
            self._memory_generator = generator

        memory_chunks = []
        similarity_chunks = []

        for start in range(
            0,
            num_nodes,
            self.retrieve_chunk_size
        ):
            end = min(
                start + self.retrieve_chunk_size,
                num_nodes
            )

            query_chunk = query_h[start:end]
            batch_size = query_chunk.size(0)

            randint_kwargs = {
                "device": query_h.device
            }

            if generator is not None:
                randint_kwargs["generator"] = generator

            candidate_index = torch.randint(
                0,
                num_items,
                (batch_size, pool_size),
                **randint_kwargs
            )

            candidate_h = item_h[candidate_index]

            query_norm = F.normalize(
                query_chunk,
                p=2,
                dim=-1,
                eps=1e-8
            )

            candidate_norm = F.normalize(
                candidate_h,
                p=2,
                dim=-1,
                eps=1e-8
            )

            similarity = torch.sum(
                query_norm.unsqueeze(1)
                * candidate_norm,
                dim=-1
            )

            top_similarity, top_position = torch.topk(
                similarity,
                k=k,
                dim=1
            )

            gather_index = top_position.unsqueeze(-1).expand(
                -1,
                -1,
                feat_dim
            )

            top_memory = torch.gather(
                candidate_h,
                1,
                gather_index
            )

            memory_chunks.append(top_memory)
            similarity_chunks.append(top_similarity)

        selected_memory = torch.cat(
            memory_chunks,
            dim=0
        )

        selected_similarity = torch.cat(
            similarity_chunks,
            dim=0
        )

        return selected_memory, selected_similarity

    def forward(self, g, user_embeddings, item_v_feat, item_t_feat, item_embeddings=None, return_all=False):

        item_v_feat = self.input_feat_dropout(item_v_feat)
        item_t_feat = self.input_feat_dropout(item_t_feat)

        encoded_t = self.t_ff(item_t_feat)
        encoded_v = self.v_ff(item_v_feat)

        # MIT 0.8：保留当前最稳定的 MIT 标量兼容性信号缩放。
        tucker_fused = 0.8 * self.tucker_fusion(encoded_t, encoded_v)

        num_users = user_embeddings.size(0)
        user_h = user_embeddings

        if self.emb_mgdcf is not None:
            emb_h = self.emb_mgdcf(
                g,
                torch.cat([
                    self.user_gnn_input_dropout(user_h),
                    torch.zeros_like(encoded_t) if item_embeddings is None else self.item_gnn_input_dropout(
                        item_embeddings)
                ], dim=0)
            )
        else:
            emb_h = None

        if self.t_mgdcf is not None:
            t_h = self.t_mgdcf(
                g,
                torch.cat([
                    torch.zeros_like(user_h),
                    self.item_gnn_input_dropout(encoded_t),
                ], dim=0)
            )
        else:
            t_h = None

        if self.v_mgdcf is not None:
            v_h = self.v_mgdcf(
                g,
                torch.cat([
                    torch.zeros_like(user_h),
                    self.item_gnn_input_dropout(encoded_v),
                ], dim=0)
            )
        else:
            v_h = None

        tucker_fused_padded = torch.cat([
            torch.zeros(num_users, tucker_fused.shape[-1], device=tucker_fused.device),
            tucker_fused
        ], dim=0)

        # Reliability-Adaptive Modality Fusion。
        # 初始化时与原三分支求和基本等价；
        # 训练后每个节点可获得不同的模态权重。
        modality_branches = [emb_h, t_h, v_h]

        if all(h is not None for h in modality_branches):
            modality_logits = self.modality_gate(
                torch.cat(
                    modality_branches,
                    dim=-1
                )
            )

            modality_weight = F.softmax(
                modality_logits,
                dim=-1
            ).unsqueeze(-1)

            modality_stack = torch.stack(
                modality_branches,
                dim=1
            )

            combined_h = (
                modality_stack * modality_weight
            ).sum(dim=1)

            # 乘以分支数，使初始表示尺度接近原来的直接求和。
            combined_h = (
                combined_h
                * len(modality_branches)
            )

            combined_h = (
                combined_h
                + tucker_fused_padded
            )
        else:
            combined_h = None

            for h in [
                emb_h,
                t_h,
                v_h,
                tucker_fused_padded
            ]:
                if h is not None:
                    combined_h = (
                        h if combined_h is None
                        else combined_h + h
                    )

        combined_h = self.z_dropout(combined_h)

        emb_h = self.z_dropout(emb_h) if emb_h is not None else None
        t_h = self.z_dropout(t_h) if t_h is not None else None
        v_h = self.z_dropout(v_h) if v_h is not None else None

        num_items = item_v_feat.size(0)
        item_h = combined_h[num_users:]

        # 从较大的随机候选池中，按余弦相似度筛选 top-k。
        selected_memory, selected_similarity = \
            self._similarity_guided_memory(
                combined_h,
                item_h
            )

        # 相关性加权汇总。
        retrieval_weight = F.softmax(
            selected_similarity
            / self.retrieve_temperature,
            dim=1
        )

        retrieved_summary = torch.sum(
            retrieval_weight.unsqueeze(-1)
            * selected_memory,
            dim=1
        )

        # Transformer 建模 self 与相关 memory 的交互。
        memory = torch.cat(
            [
                combined_h.unsqueeze(1),
                selected_memory
            ],
            dim=1
        )

        z_memory_h = self.z_transformer(
            memory,
            memory
        )

        transformer_memory_h = z_memory_h[:, 0]

        retrieval_memory_h = self.memory_value_proj(
            retrieved_summary
        )

        memory_mix = torch.sigmoid(
            self.memory_mix_logit
        )

        memory_enhanced_h = (
            memory_mix * transformer_memory_h
            + (1.0 - memory_mix)
            * retrieval_memory_h
        )

        memory_confidence = (
            selected_similarity.mean(
                dim=1,
                keepdim=True
            )
        )

        memory_agreement = F.cosine_similarity(
            combined_h,
            memory_enhanced_h,
            dim=-1,
            eps=1e-8
        ).unsqueeze(-1)

        gate_input = torch.cat(
            [
                combined_h,
                memory_enhanced_h,
                torch.abs(
                    combined_h
                    - memory_enhanced_h
                ),
                combined_h
                * memory_enhanced_h,
                memory_confidence,
                memory_agreement
            ],
            dim=-1
        )

        memory_gate = (
            self.max_memory_gate
            * self.memory_gate(gate_input)
        )

        combined_h = (
            combined_h
            + memory_gate
            * (
                memory_enhanced_h
                - combined_h
            )
        )

        if return_all:
            return combined_h, emb_h, t_h, v_h, encoded_t, encoded_v, z_memory_h
        else:
            return combined_h