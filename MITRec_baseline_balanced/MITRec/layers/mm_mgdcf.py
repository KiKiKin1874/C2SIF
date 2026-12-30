import torch
import torch.nn as nn
from MITRec.layers.common import MyMLP
from MITRec.layers.mgdcf import MGDCF

class AttentionModule(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)
    
    def forward(self, x):
        scores = self.linear(x)  # [batch, seq, 1]
        attention_weights = torch.softmax(scores, dim=1)
        weighted_x = x * attention_weights
        return torch.sum(weighted_x, dim=1)  # [batch, feat_dim]

class TuckerFusion(nn.Module):
    def __init__(self, modes_dims, core_dims):
        super().__init__()
        self.factors = nn.ModuleList([
            nn.Linear(in_dim, core_dims[i], bias=False) 
            for i, in_dim in enumerate(modes_dims)
        ])
        self.core = nn.Parameter(torch.randn(core_dims))
        self.attn = AttentionModule(sum(core_dims))
        nn.init.xavier_normal_(self.core) 

    def forward(self, tensors):
        projected = [factor(x) for factor, x in zip(self.factors, tensors)]
        combined = torch.cat(projected, dim=-1)
        attn_weights = self.attn(combined).unsqueeze(-1)  # [batch, 1]
        
        fused = torch.einsum('abc,ai,bj->ij', self.core, projected[0], projected[1])
        return fused * attn_weights  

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
            item_v_in_channels, item_v_hidden_channels_list,
            activation="prelu", drop_rate=feat_drop_rate, bn=True,
            output_activation="prelu", output_drop_rate=feat_drop_rate, output_bn=True)
        self.item_v_input_dropout = nn.Dropout(p=feat_drop_rate)
        
        self.item_t_mlp = MyMLP(
            item_t_in_channels, item_t_hidden_channels_list,
            activation="prelu", drop_rate=feat_drop_rate, bn=True,
            output_activation="prelu", output_drop_rate=feat_drop_rate, output_bn=True)
        self.item_t_input_dropout = nn.Dropout(p=feat_drop_rate)

        item_v_out = item_v_hidden_channels_list[-1] if len(item_v_hidden_channels_list) > 0 else item_v_in_channels
        item_t_out = item_t_hidden_channels_list[-1] if len(item_t_hidden_channels_list) > 0 else item_t_in_channels
        
        self.tucker_fusion = TuckerFusion(
            modes_dims=[item_v_out, item_t_out],
            core_dims=[64, 64]  
        )
        self.fusion_proj = nn.Linear(64*64, item_v_out + item_t_out)  
        
        self.item_mlp = MyMLP(
            item_v_out + item_t_out, item_hidden_channels_list,
            activation="prelu", drop_rate=feat_drop_rate, bn=True,
            output_activation="prelu", output_drop_rate=0.0, output_bn=True)

    def forward(self, item_v_feat, item_t_feat):
        item_v_h = self.item_v_input_dropout(item_v_feat)
        item_v_h = self.item_v_mlp(item_v_h)
        item_t_h = self.item_t_input_dropout(item_t_feat)
        item_t_h = self.item_t_mlp(item_t_h)
        
        fused = self.tucker_fusion([item_v_h, item_t_h])
        fused = fused.view(fused.size(0), -1)  
        fused = self.fusion_proj(fused)  
        
        item_h = self.item_mlp(fused)
        return item_h

class MMMGDCF(nn.Module):
    def __init__(self,
                 k_e, k_t, k_v, alpha, beta,
                 input_feat_drop_rate, feat_drop_rate,
                 user_x_drop_rate, item_x_drop_rate,
                 edge_drop_rate, z_drop_rate,
                 user_in_channels=None, user_hidden_channels_list=None,
                 item_v_in_channels=None, item_v_hidden_channels_list=None,
                 item_t_in_channels=None, item_t_hidden_channels_list=None,
                 bn=True, use_dual=False, *args, **kwargs):
        super().__init__()

        self.emb_mgdcf = MGDCF(k_e, alpha, beta, 0.0, edge_drop_rate, 0.0) if k_e >= 0 else None
        self.t_mgdcf = MGDCF(k_t, alpha, beta, 0.0, edge_drop_rate, 0.0) if k_t >= 0 else None
        self.v_mgdcf = MGDCF(k_v, alpha, beta, 0.0, edge_drop_rate, 0.0) if k_v >= 0 else None
        
        self.z_dropout = nn.Dropout(z_drop_rate)
        self.user_gnn_input_dropout = nn.Dropout(user_x_drop_rate)
        self.item_gnn_input_dropout = nn.Dropout(item_x_drop_rate)
        
        self.t_mlp = nn.Sequential(
            nn.Dropout(input_feat_drop_rate),
            MyMLP(item_t_in_channels, item_t_hidden_channels_list,
                  activation="prelu", drop_rate=feat_drop_rate, bn=bn,
                  output_activation="prelu", output_drop_rate=0.0, output_bn=bn)
        )
        self.v_mlp = nn.Sequential(
            nn.Dropout(input_feat_drop_rate),
            MyMLP(item_v_in_channels, item_v_hidden_channels_list,
                  activation="prelu", drop_rate=feat_drop_rate, bn=True,
                  output_activation="prelu", output_drop_rate=0.0, output_bn=bn)
        )
        
        self.tucker_fusion = TuckerFusion(
            modes_dims=[user_emb_dim, t_h_dim, v_h_dim],  
            core_dims=[64, 64, 64]
        )

    def forward(self, g, user_embeddings, item_v_feat, item_t_feat,
                item_embeddings=None, item_item_g=None, return_all=False):
        encoded_t = self.t_mlp(item_t_feat)
        encoded_v = self.v_mlp(item_v_feat)
        num_users = user_embeddings.size(0)
        user_h = user_embeddings
        
        if self.t_mgdcf is not None:
            t_input = torch.cat([
                torch.zeros_like(user_h),
                self.item_gnn_input_dropout(encoded_t)
            ], dim=0)
            t_h = self.t_mgdcf(g, t_input)
        else:
            t_h = None

        if self.v_mgdcf is not None:
            v_input = torch.cat([
                torch.zeros_like(user_h),
                self.item_gnn_input_dropout(encoded_v)
            ], dim=0)
            v_h = self.v_mgdcf(g, v_input)
        else:
            v_h = None

        
        combined_h = self.tucker_fusion([emb_h, t_h, v_h])
        combined_h = self.z_dropout(combined_h)
        
        if return_all:
            return (combined_h, emb_h, t_h, v_h, encoded_t, encoded_v)
        else:
            return combined_h