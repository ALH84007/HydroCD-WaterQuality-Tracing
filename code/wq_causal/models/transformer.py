"""
Transformer Predictor Module
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from torch.utils.checkpoint import checkpoint
from typing import Optional, List
from functools import partial

from ..config import AppConfig

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).unsqueeze(2)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1), :, :]

class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=False)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, src_mask: torch.Tensor = None, src_key_padding_mask: torch.Tensor = None) -> torch.Tensor:
        attn_out, _ = self.self_attn(
            x, x, x, 
            attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask
        )
        x = self.norm1(x + self.dropout(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        return x

class TransformerPredictor(nn.Module):
    def __init__(self, config: AppConfig, d_zh: int, d_zf: int):
        super().__init__()
        self.config = config
        qs = list(config.quantiles)
        if len(qs) < 1:
            raise ValueError("quantiles must be a non-empty list")
        for i in range(len(qs) - 1):
            if not (qs[i] < qs[i + 1]):
                raise ValueError("quantiles must be strictly increasing")
        for q in qs:
            if not (0.0 < float(q) < 1.0):
                raise ValueError("quantiles must be in (0, 1)")
        
        self.d_zh = d_zh
        self.d_zf = d_zf
        self.d_model = config.d_model
        self.t_in = config.t_in
        self.t_out = config.t_out
        
        self.input_proj_h = nn.Linear(d_zh, self.d_model)
        self.input_proj_f = nn.Linear(d_zf, self.d_model)
        
        self.norm_h = nn.LayerNorm(self.d_model)
        self.norm_f = nn.LayerNorm(self.d_model)
        
        self.pos_encoding = PositionalEncoding(self.d_model, max_len=self.t_in + self.t_out)
        
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(self.d_model, config.h_m, config.d_ff, config.dropout)
            for _ in range(config.r)
        ])
        
        self.output_proj = nn.Linear(self.d_model, config.o * len(config.quantiles))
        self.dropout = nn.Dropout(config.dropout)
        
        # Check if we should use gradient checkpointing
        self.use_checkpointing = getattr(config, 'use_gradient_checkpointing', False)

    def forward(self, Z_h: torch.Tensor, Z_f: torch.Tensor, mask_h: torch.Tensor, mask_f: torch.Tensor) -> torch.Tensor:
        B, T_in, N, _ = Z_h.shape
        T_out = Z_f.shape[1]
        
        x_h = self.norm_h(self.input_proj_h(Z_h))
        x_f = self.norm_f(self.input_proj_f(Z_f))
        
        x = torch.cat([x_h, x_f], dim=1)
        x = self.pos_encoding(x)
        x = self.dropout(x)
        
        T_total = T_in + T_out
        x = x.permute(1, 0, 2, 3).contiguous().view(T_total, B * N, self.d_model)
        
        mask_combined = torch.cat([mask_h, mask_f], dim=1)
        mask_flat = mask_combined.permute(0, 2, 1).reshape(B * N, T_total)
        key_padding_mask = (mask_flat == 0)
        
        device = x.device
        src_mask = torch.triu(torch.ones(T_total, T_total, device=device, dtype=torch.bool), diagonal=1)
        
        if key_padding_mask.numel() > 0:
            key_padding_mask[:, 0] = False
        
        for layer in self.encoder_layers:
            # Apply transformer with or without checkpointing
            if self.use_checkpointing and self.training:
                # We need to wrap the transformer forward call for checkpointing
                # But checkpointing doesn't support kwargs out of the box in older PyTorch versions
                custom_forward = partial(layer, src_mask=src_mask, src_key_padding_mask=key_padding_mask)
                x = checkpoint(custom_forward, x, use_reentrant=False)
            else:
                x = layer(x, src_mask=src_mask, src_key_padding_mask=key_padding_mask)
        
        x = x.view(T_total, B, N, self.d_model).permute(1, 0, 2, 3).contiguous()
        x_future = x[:, T_in:, :, :]
        
        output = self.output_proj(x_future)
        n_quantiles = len(self.config.quantiles)
        output = output.view(B, T_out, N, self.config.o, n_quantiles)
        if self.config.enforce_quantile_monotonicity and n_quantiles > 1:
            qs = [float(q) for q in self.config.quantiles]
            pivot_idx = min(range(n_quantiles), key=lambda i: abs(qs[i] - 0.5))
            pivot = output[..., pivot_idx : pivot_idx + 1]
            left_params = output[..., :pivot_idx]
            right_params = output[..., pivot_idx + 1 :]
            if pivot_idx > 0:
                left_gaps = F.softplus(left_params.flip(-1))
                left = (pivot - torch.cumsum(left_gaps, dim=-1)).flip(-1)
            else:
                left = left_params
            if pivot_idx + 1 < n_quantiles:
                right_gaps = F.softplus(right_params)
                right = pivot + torch.cumsum(right_gaps, dim=-1)
            else:
                right = right_params
            output = torch.cat([left, pivot, right], dim=-1)
        
        return {'output': output, 'hidden_states': x}
