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
        # Adaptive RME: Reliability-aware Residual Memory Enhancement
        # ------------------------------------------------------------
        # 将固定比例 zres 0.1 升级为自适应门控残差记忆增强。
        # 初始时 gate = 0.10，等价于当前最佳固定版。
        # 训练后每个用户/物品节点可以自适应吸收 memory 信息。
        # ============================================================
        # ============================================================
        # ZTRG: Zero-floor Type-aware Reliability Gate
        # ------------------------------------------------------------
        # gate 可下降到 0，完全关闭不可靠 memory。
        # 同时加入余弦一致性、范数比例和节点类型偏置。
        # ============================================================
        self.memory_gate = nn.Sequential(
            nn.Linear(
                user_in_channels * 3 + 2,
                user_in_channels
            ),
            nn.PReLU(),
            nn.Dropout(0.10),
            nn.Linear(
                user_in_channels,
                1
            )
        )

        # sigmoid(-0.4054651) ≈ 0.4；
        # 0.25 × 0.4 ≈ 0.10。
        # 因此初始注入强度仍约为 0.10。
        nn.init.zeros_(
            self.memory_gate[-1].weight
        )
        nn.init.constant_(
            self.memory_gate[-1].bias,
            -0.4054651
        )

        self.max_memory_gate = 0.25

        # 用户节点与物品节点可学习不同的 memory 倾向。
        self.user_memory_gate_bias = nn.Parameter(
            torch.tensor(0.0)
        )
        self.item_memory_gate_bias = nn.Parameter(
            torch.tensor(0.0)
        )

        self.last_memory_gate = None

        # 统一消融实验开关
        self.ablation_tucker_scale = 0.8
        self.ablation_memory_mode = "ztrg"


        # ============================================================
        # A5: semantic prototype enhancement
        # ============================================================
        self.tail_prototype_enabled = False
        self.tail_prototype_strength = 0.0

        self.register_buffer(
            "tail_proto_gate",
            torch.empty(0, dtype=torch.float32)
        )
        self.register_buffer(
            "tail_proto_t_indices",
            torch.empty(0, 0, dtype=torch.long)
        )
        self.register_buffer(
            "tail_proto_t_weights",
            torch.empty(0, 0, dtype=torch.float32)
        )
        self.register_buffer(
            "tail_proto_v_indices",
            torch.empty(0, 0, dtype=torch.long)
        )
        self.register_buffer(
            "tail_proto_v_weights",
            torch.empty(0, 0, dtype=torch.float32)
        )


    def configure_tail_prototype(
            self,
            tail_gate,
            t_neighbor_indices,
            t_neighbor_weights,
            v_neighbor_indices,
            v_neighbor_weights,
            strength=0.10):
        if tail_gate.dim() != 1:
            raise ValueError("tail_gate must have shape [num_items].")

        expected_items = tail_gate.size(0)

        tensors = [
            t_neighbor_indices,
            t_neighbor_weights,
            v_neighbor_indices,
            v_neighbor_weights,
        ]

        for tensor in tensors:
            if tensor.size(0) != expected_items:
                raise ValueError(
                    "All prototype tensors must share num_items."
                )

        if t_neighbor_indices.shape != t_neighbor_weights.shape:
            raise ValueError(
                "Text neighbor indices/weights shape mismatch."
            )

        if v_neighbor_indices.shape != v_neighbor_weights.shape:
            raise ValueError(
                "Visual neighbor indices/weights shape mismatch."
            )

        self.tail_proto_gate = tail_gate.to(
            dtype=torch.float32
        )
        self.tail_proto_t_indices = t_neighbor_indices.to(
            dtype=torch.long
        )
        self.tail_proto_t_weights = t_neighbor_weights.to(
            dtype=torch.float32
        )
        self.tail_proto_v_indices = v_neighbor_indices.to(
            dtype=torch.long
        )
        self.tail_proto_v_weights = v_neighbor_weights.to(
            dtype=torch.float32
        )

        self.tail_prototype_strength = float(strength)
        self.tail_prototype_enabled = (
            self.tail_prototype_strength > 0.0
            and bool((self.tail_proto_gate > 0).any().item())
        )

        print(
            "TAIL_PROTOTYPE_CONFIG:",
            "enabled =",
            self.tail_prototype_enabled,
            "strength =",
            self.tail_prototype_strength,
            "tail_items =",
            int((self.tail_proto_gate > 0).sum().item()),
            "text_k =",
            int(self.tail_proto_t_indices.size(1)),
            "visual_k =",
            int(self.tail_proto_v_indices.size(1))
        )

    def _apply_tail_prototype(
            self,
            branch_h,
            num_users,
            neighbor_indices,
            neighbor_weights):
        if (
            not self.tail_prototype_enabled
            or branch_h is None
        ):
            return branch_h

        item_branch_h = branch_h[num_users:]

        if item_branch_h.size(0) != self.tail_proto_gate.size(0):
            raise RuntimeError(
                "Prototype item count does not match branch item count."
            )

        neighbor_h = item_branch_h[neighbor_indices]
        prototype_h = (
            neighbor_h
            * neighbor_weights.unsqueeze(-1)
        ).sum(dim=1)

        prototype_delta = (
            prototype_h
            - item_branch_h
        )

        base_norm = torch.norm(
            item_branch_h,
            p=2,
            dim=-1,
            keepdim=True
        ).clamp_min(1e-6)

        delta_norm = torch.norm(
            prototype_delta,
            p=2,
            dim=-1,
            keepdim=True
        ).clamp_min(1e-6)

        delta_scale = torch.clamp(
            base_norm / delta_norm,
            max=1.0
        )

        stable_delta = (
            prototype_delta
            * delta_scale
        )

        item_gate = (
            self.tail_proto_gate.unsqueeze(-1)
            * self.tail_prototype_strength
        )

        enhanced_item_h = (
            item_branch_h
            + item_gate * stable_delta
        )

        return torch.cat(
            [
                branch_h[:num_users],
                enhanced_item_h
            ],
            dim=0
        )

    def forward(self, g, user_embeddings, item_v_feat, item_t_feat, item_embeddings=None, return_all=False):

        item_v_feat = self.input_feat_dropout(item_v_feat)
        item_t_feat = self.input_feat_dropout(item_t_feat)

        encoded_t = self.t_ff(item_t_feat)
        encoded_v = self.v_ff(item_v_feat)

        # 受控消融：
        # 1.0 为原始 MITRec；
        # 0.8 为此前增强版本。
        tucker_fused = (
            self.ablation_tucker_scale
            * self.tucker_fusion(
                encoded_t,
                encoded_v
            )
        )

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

        # A5 injects semantic prototypes after graph propagation.
        if self.tail_prototype_enabled:
            t_h = self._apply_tail_prototype(
                t_h,
                num_users,
                self.tail_proto_t_indices,
                self.tail_proto_t_weights
            )

            v_h = self._apply_tail_prototype(
                v_h,
                num_users,
                self.tail_proto_v_indices,
                self.tail_proto_v_weights
            )

        tucker_fused_padded = torch.cat([
            torch.zeros(num_users, tucker_fused.shape[-1], device=tucker_fused.device),
            tucker_fused
        ], dim=0)

        combined_h = None
        for h in [emb_h, t_h, v_h, tucker_fused_padded]:
            if h is not None:
                combined_h = h if combined_h is None else combined_h + h

        combined_h = self.z_dropout(combined_h)

        emb_h = self.z_dropout(emb_h) if emb_h is not None else None
        t_h = self.z_dropout(t_h) if t_h is not None else None
        v_h = self.z_dropout(v_h) if v_h is not None else None

        num_items = item_v_feat.size(0)
        item_h = combined_h[num_users:]

        # memory_index 在 combined_h 所在设备上生成，避免 CPU/GPU device 不一致。
        # 第一次执行 forward 时，在当前设备创建独立随机生成器。
        if self._memory_generator is None:
            self._memory_generator = torch.Generator(
                device=combined_h.device
            )
            self._memory_generator.manual_seed(self.memory_seed)

        memory_index = torch.randint(
            0,
            num_items,
            [combined_h.size(0), self.num_samples],
            device=combined_h.device,
            generator=self._memory_generator
        )

        memory = item_h[memory_index]
        memory = torch.concat([combined_h.unsqueeze(1), memory], dim=1)

        z_memory_h = self.z_transformer(memory, memory)
        memory_enhanced_h = z_memory_h[:, 0]

        # ============================================================
        # 受控 memory 消融
        # ------------------------------------------------------------
        # replace:
        #   原始 MITRec 方式，直接采用 Transformer 输出。
        #
        # ztrg:
        #   使用可靠性感知的门控残差融合。
        # ============================================================
        if self.ablation_memory_mode == "replace":
            combined_h = memory_enhanced_h
            self.last_memory_gate = None

        elif self.ablation_memory_mode == "ztrg":
            memory_delta = (
                memory_enhanced_h
                - combined_h
            )

            base_norm = torch.norm(
                combined_h,
                p=2,
                dim=-1,
                keepdim=True
            ).clamp_min(1e-6)

            memory_norm = torch.norm(
                memory_enhanced_h,
                p=2,
                dim=-1,
                keepdim=True
            ).clamp_min(1e-6)

            delta_norm = torch.norm(
                memory_delta,
                p=2,
                dim=-1,
                keepdim=True
            ).clamp_min(1e-6)

            cosine_reliability = F.cosine_similarity(
                combined_h,
                memory_enhanced_h,
                dim=-1,
                eps=1e-8
            ).unsqueeze(-1)

            log_norm_ratio = torch.log(
                memory_norm / base_norm
            ).clamp(
                min=-2.0,
                max=2.0
            )

            gate_input = torch.cat(
                [
                    combined_h,
                    memory_enhanced_h,
                    torch.abs(memory_delta),
                    cosine_reliability,
                    log_norm_ratio
                ],
                dim=-1
            )

            gate_logit = self.memory_gate(
                gate_input
            )

            node_type_bias = torch.cat(
                [
                    self.user_memory_gate_bias
                    .view(1, 1)
                    .expand(num_users, 1),

                    self.item_memory_gate_bias
                    .view(1, 1)
                    .expand(num_items, 1)
                ],
                dim=0
            )

            memory_gate = (
                self.max_memory_gate
                * torch.sigmoid(
                    gate_logit
                    + node_type_bias
                )
            )

            delta_scale = torch.clamp(
                base_norm / delta_norm,
                max=1.0
            )

            stable_memory_delta = (
                memory_delta
                * delta_scale
            )

            combined_h = (
                combined_h
                + memory_gate
                * stable_memory_delta
            )

            self.last_memory_gate = (
                memory_gate.detach()
            )

        else:
            raise ValueError(
                "ablation_memory_mode 必须为 "
                "'replace' 或 'ztrg'，"
                f"当前为：{self.ablation_memory_mode}"
            )

        if return_all:
            return combined_h, emb_h, t_h, v_h, encoded_t, encoded_v, z_memory_h
        else:
            return combined_h