"""
Causal Structure Learning (CSL) Module (Sparse Mode)
"""
import torch
import torch.nn as nn
from typing import Tuple, List
from ..config import AppConfig
from ..utils.constraints import get_dynamic_sparse_edges

class SparseMultiHeadCausalAttention(nn.Module):
    """
    Sparse Multi-Head Spatio-Temporal Causal Attention
    """
    def __init__(self, config: AppConfig):
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.n_heads = config.u
        self.d_h = config.d_h_csl
        self.k_max = config.k_max
        
        self.W_q = nn.Linear(self.d_model, self.n_heads * self.d_h)
        self.W_k = nn.Linear(self.d_model, self.n_heads * self.d_h)
        self.W_v = nn.Linear(self.d_model, self.n_heads * self.d_h)
        self.W_o = nn.Linear(self.n_heads * self.d_h, self.d_model)
        
    def forward(self, x: torch.Tensor, edge_indices: List[torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        B, T, N, _ = x.shape
        device = x.device
        
        Q = self.W_q(x).view(B, T, N, self.n_heads, self.d_h)
        K = self.W_k(x).view(B, T, N, self.n_heads, self.d_h)
        V = self.W_v(x).view(B, T, N, self.n_heads, self.d_h)
        
        out = torch.zeros(B, T, N, self.n_heads * self.d_h, device=device)
        attn_scores_list = []
        
        for t in range(T):
            edge_index = edge_indices[t]
            if edge_index.shape[1] == 0:
                attn_scores_list.append(torch.zeros(B, 0, self.k_max + 1, device=device))
                continue
                
            src, dst = edge_index[0], edge_index[1]
            E_t = src.shape[0]
            
            Q_dst = Q[:, t, dst, :, :] 
            K_valid = min(self.k_max + 1, t + 1)
            valid_ks_tensor = torch.arange(0, K_valid, device=device, dtype=torch.long)
            t_sources = (t - valid_ks_tensor).to(torch.long)
            indices = valid_ks_tensor
            
            K_subset = K.index_select(1, t_sources)
            K_gathered = K_subset[:, :, src, :, :]
            
            Q_dst_expanded = Q_dst.unsqueeze(1)
            
            if E_t > 5000: # Threshold can be tuned
                scores_valid_list = []
                chunk_size = 2000
                for i in range(0, E_t, chunk_size):
                    end = min(i + chunk_size, E_t)
                    # Q_dst_expanded: [B, 1, E_chunk, H, D]
                    q_chunk = Q_dst_expanded[:, :, i:end, :, :]
                    # K_gathered: [B, K, E_chunk, H, D]
                    k_chunk = K_gathered[:, :, i:end, :, :]
                    scores_chunk = (q_chunk * k_chunk).sum(dim=-1) / (self.d_h ** 0.5)
                    scores_valid_list.append(scores_chunk)
                scores_valid = torch.cat(scores_valid_list, dim=2)
            else:
                scores_valid = (Q_dst_expanded * K_gathered).sum(dim=-1) / (self.d_h ** 0.5)
            
            scores_stacked = torch.full((B, self.k_max + 1, E_t, self.n_heads), float('-inf'), device=device)
            scores_stacked[:, indices] = scores_valid
            
            scores_perm = scores_stacked.permute(0, 3, 2, 1) # [B, H, E, K]
            
            scores_max_k, _ = scores_perm.max(dim=-1)
            max_per_dst = torch.full((B, self.n_heads, N), float('-inf'), device=device)
            dst_expanded = dst.view(1, 1, -1).expand(B, self.n_heads, -1)
            max_per_dst = max_per_dst.scatter_reduce(2, dst_expanded, scores_max_k, reduce='amax', include_self=True)
            max_per_edge = torch.gather(max_per_dst, 2, dst_expanded)
            
            scores_exp = torch.exp(scores_perm - max_per_edge.unsqueeze(-1))
            scores_exp_sum_k = scores_exp.sum(dim=-1)
            
            denom = torch.zeros(B, self.n_heads, N, device=device)
            denom = denom.scatter_add(2, dst_expanded, scores_exp_sum_k)
            denom_edges = torch.gather(denom, 2, dst_expanded)
            
            attn_weights = scores_exp / (denom_edges.unsqueeze(-1) + 1e-8)
            attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
            attn_scores_list.append(attn_weights.mean(dim=1))
            
            V_subset = V.index_select(1, t_sources)
            V_gathered = V_subset[:, :, src, :, :]
            attn_valid = attn_weights.permute(0, 3, 2, 1)[:, :K_valid]
            
            weighted_V_sum = (attn_valid.unsqueeze(-1) * V_gathered).sum(dim=1)
            weighted_V_sum = weighted_V_sum.permute(0, 2, 1, 3)
            
            dst_idx = dst.view(1, 1, -1, 1).expand(B, self.n_heads, -1, self.d_h)
            out_t = torch.zeros(B, self.n_heads, N, self.d_h, device=device)
            out_t = out_t.scatter_add(2, dst_idx, weighted_V_sum)
            out[:, t, :, :] = out_t.permute(0, 2, 1, 3).reshape(B, N, -1)
            
        return self.W_o(out), attn_scores_list

class SparseGraphConvolution(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        x_src = x[:, src, :]
        B, N, D = x.shape
        out = torch.zeros(B, N, D, device=x.device)
        dst_idx = dst.view(1, -1, 1).expand(B, -1, D)
        out = out.scatter_add(1, dst_idx, x_src)
        return self.linear(out)

class TemporalGRU(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, N, d_in = x.shape
        x = x.permute(0, 2, 1, 3).contiguous().view(B * N, T, d_in)
        out, _ = self.gru(x)
        return out.view(B, N, T, self.hidden_dim).permute(0, 2, 1, 3).contiguous()

class SparseCSLModule(nn.Module):
    def __init__(self, config: AppConfig):
        super().__init__()
        self.config = config
        
        self.input_proj = nn.Linear(config.d_zh, config.d_model)
        self.attention = SparseMultiHeadCausalAttention(config)
        self.temporal_gru = TemporalGRU(config.d_model, config.d_g)
        
        self.graph_conv_j = SparseGraphConvolution(config.d_g, config.d_j)
        self.graph_conv_c = SparseGraphConvolution(config.d_g, config.d_c)
        
        self.fusion = nn.Sequential(
            nn.Linear(config.d_j + config.d_c, config.d_f),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_f, config.d_f)
        )
        
        self.causal_head = nn.Sequential(
            nn.Linear(4 * config.d_f + config.k_max + 1, config.d_f),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_f, config.k_max + 1)
        )
        
        self.dropout = nn.Dropout(config.dropout)
        self.layer_norm = nn.LayerNorm(config.d_model)

    def forward(self, Z_h: torch.Tensor, mask: torch.Tensor, topology: torch.Tensor = None, 
                distance: torch.Tensor = None, velocity_max: torch.Tensor = None):
        B, T, N, _ = Z_h.shape
        device = Z_h.device
        
        edge_indices = []
        lag_masks = []
        
        is_static_mask = False
        mask_rep = None
        if mask is not None:
            mask_rep = mask.any(dim=0) if B > 1 else mask[0]
            is_static_mask = bool(torch.all(mask_rep == mask_rep[0:1])) if T > 1 else True
        else:
            is_static_mask = True
            
        if self.config.use_physical_constraints:
            if is_static_mask:
                mask_t_rep = mask_rep[0] if mask_rep is not None else None
                edge_index_common, lag_mask_common = get_dynamic_sparse_edges(
                    topology, mask_t_rep, distance, velocity_max,
                    self.config.delta_t, self.config.k_max
                )
                edge_indices = [edge_index_common] * T
                lag_masks = [lag_mask_common] * T
            else:
                for t in range(T):
                    mask_t_rep = mask_rep[t] if mask_rep is not None else None
                    edge_index_t, lag_mask_t = get_dynamic_sparse_edges(
                        topology, mask_t_rep, distance, velocity_max,
                        self.config.delta_t, self.config.k_max
                    )
                    edge_indices.append(edge_index_t)
                    lag_masks.append(lag_mask_t)
        else:
             # Free exploration mode: fully connected graph + allow all lag times (no k_min limit)
             src = torch.arange(N, device=device).repeat_interleave(N) 
             dst = torch.arange(N, device=device).repeat(N) 
             edge_index_common = torch.stack([src, dst], dim=0) 
             
             # Allow all time steps (all True)
             lag_mask_common = torch.ones(N * N, self.config.k_max + 1, dtype=torch.bool, device=device)
             
             edge_indices = [edge_index_common] * T
             lag_masks = [lag_mask_common] * T

        x = self.dropout(self.input_proj(Z_h))
        x_attn, attn_weights = self.attention(x, edge_indices)
        x = self.layer_norm(x + x_attn)
        x_gru = self.temporal_gru(x)
        
        B_causal_list = []
        for t in range(T):
            edge_index = edge_indices[t]
            lag_mask = lag_masks[t]
            src, dst = edge_index[0], edge_index[1]
            E_t = src.shape[0]
            
            if E_t > 0:
                x_gru_t = x_gru[:, t, :, :]
                x_j = self.graph_conv_j(x_gru_t, edge_index)
                x_c = self.graph_conv_c(x_gru_t, edge_index)
                
                x_fusion = self.fusion(torch.cat([x_j, x_c], dim=-1))
                x_i = x_fusion[:, dst, :]
                x_j_feat = x_fusion[:, src, :]
                attn_prior = attn_weights[t]
                if lag_mask is not None:
                    attn_prior = attn_prior * lag_mask.unsqueeze(0).expand(B, -1, -1).float()
                
                pair_features = torch.cat([x_i, x_j_feat, x_i - x_j_feat, x_i * x_j_feat, attn_prior], dim=-1)
                
                # Replace original B_edge calculation
                logits = self.causal_head(pair_features) 
                
                if self.training: 
                    # Gumbel-Sigmoid differentiable binarization
                    u = torch.rand_like(logits) 
                    gumbel_noise = -torch.log(-torch.log(u + 1e-8) + 1e-8) 
                    B_edge = torch.sigmoid((logits + gumbel_noise) / self.config.gumbel_temperature) 
                else: 
                    B_edge = (logits > 0).float() 
                    
                if lag_mask is not None: 
                    B_edge = B_edge * lag_mask.unsqueeze(0).expand(B, -1, -1).float() 
                
                # Force self-loops in contemporaneous graph (k=0) to be 0
                self_loop_mask = (src == dst) 
                if self_loop_mask.any(): 
                    B_edge[:, self_loop_mask, 0] = 0.0

                B_causal_list.append(B_edge)
            else:
                B_causal_list.append(torch.zeros(B, 0, self.config.k_max + 1, device=device))
                
        return B_causal_list, attn_weights, edge_indices
