"""
Loss Functions Module
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict
from ..config import AppConfig
from ..utils.helpers import pinball_loss
from ..models.hydrocd import compute_baseline_prediction

class HydroCDLoss(nn.Module):
    """HydroCD Loss Function"""
    
    def __init__(self, config: AppConfig):
        super().__init__()
        self.config = config
        
        self.lambda_recon = config.lambda_recon
        self.lambda_sparse = config.lambda_sparse
        self.lambda_cross = config.lambda_cross
        self.quantiles = config.quantiles
    
    def forward(self, predictions: Dict, batch: Dict, stage: str = 'stage1') -> Dict:
        device = batch['targets_h'].device
        B_causal = predictions.get('B_causal', [])
        edge_indices = predictions.get('edge_indices', [])
        Z_h = predictions.get('Z_h', None)
        delta_0 = predictions.get('delta_0', 0.5)

        losses = {
            'reconstruction': torch.zeros(1, device=device).squeeze(),
            'sparse': torch.zeros(1, device=device).squeeze(),
            'acyclic': torch.zeros(1, device=device).squeeze(),
            'prediction': torch.zeros(1, device=device).squeeze(),
            'crossing': torch.zeros(1, device=device).squeeze(),
        }

        # --- Causal Structure Learning Losses (Stage 1 & Joint) ---
        if stage in ('stage1', 'joint'):
            targets = batch['targets_h']
            masks = batch['masks_h']
            B, T_in, N, O = targets.shape

            # 1. Reconstruction Loss
            X_base = predictions.get('X_base', None)
            if X_base is None and Z_h is not None:
                X_base = compute_baseline_prediction(
                    Z_h, masks, B_causal, edge_indices, 
                    target_dim=O, delta_0=delta_0
                )
            
            if X_base is not None:
                mask_expanded = masks.unsqueeze(-1).float()
                targets_safe = torch.nan_to_num(targets, nan=0.0)
                
                targets_masked = targets_safe.masked_fill(~masks.unsqueeze(-1), 0.0)
                X_recon_masked = X_base.masked_fill(~masks.unsqueeze(-1), 0.0)
                
                diff = targets_masked - X_recon_masked
                num_valid = mask_expanded.sum() * O
                losses['reconstruction'] = (diff ** 2).sum() / (num_valid + 1e-8)
            
            # 2. Causal Sparse Loss
            if len(B_causal) > 0:
                losses['sparse'] = sum([torch.sum(torch.abs(b)) for b in B_causal]) / (sum([b.numel() for b in B_causal]) + 1e-8)
            
            # 3. Acyclic Loss
            if len(B_causal) > 0 and len(edge_indices) > 0:
                h_all = []
                for B_edge_t, edge_index_t in zip(B_causal, edge_indices):
                    if B_edge_t.numel() == 0 or B_edge_t.dim() != 3 or B_edge_t.shape[-1] < 1:
                        continue
                    src = edge_index_t[0]
                    dst = edge_index_t[1]
                    flat_idx = (src * N + dst).to(torch.long)
                    flat_idx_exp = flat_idx.view(1, -1).expand(B, -1)
                    B0 = B_edge_t[:, :, 0]
                    B_dense_flat = torch.zeros(B, N * N, device=device, dtype=B0.dtype)
                    B_dense_flat.scatter_add_(1, flat_idx_exp, B0)
                    B_dense = B_dense_flat.view(B, N, N)
                    B_dense_clamped = torch.clamp(B_dense, min=-10.0, max=10.0)
                    mat_exp = torch.matrix_exp(B_dense_clamped * B_dense_clamped)
                    h_vals = torch.diagonal(mat_exp, dim1=-2, dim2=-1).sum(dim=-1) - N
                    h_all.append(h_vals)
                if len(h_all) > 0:
                    losses['acyclic'] = torch.cat(h_all, dim=0).mean()

        # --- Prediction Losses (Stage 2 & Joint) ---
        if stage in ('stage2', 'joint'):
            targets = batch['targets_f']
            masks = batch['masks_f']
            Y_pred = predictions.get('Y_pred')
            
            if Y_pred is not None:
                # Mask out invalid targets
                mask_expanded = masks.unsqueeze(-1).float()
                targets_safe = torch.nan_to_num(targets, nan=0.0)
                mask_o = masks.unsqueeze(-1).expand_as(targets_safe).bool()
                
                L_pred = torch.zeros(1, device=device).squeeze()
                for i, q in enumerate(self.quantiles):
                    q_pred = Y_pred[..., i]
                    L_pred += pinball_loss(targets_safe, q_pred, q, mask=mask_o)
                losses['prediction'] = L_pred / len(self.quantiles)
                
                # Crossing Penalty
                L_cross = torch.zeros(1, device=device).squeeze()
                if len(self.quantiles) > 1:
                    for i in range(len(self.quantiles) - 1):
                        diff = Y_pred[..., i] - Y_pred[..., i+1]
                        violation = F.relu(diff).masked_fill(~mask_o, 0.0)
                        L_cross += violation.sum() / (mask_o.float().sum() + 1e-8)
                losses['crossing'] = L_cross

        # --- Combine Total Loss ---
        total_loss = torch.zeros(1, device=device).squeeze()
        if stage == 'stage1':
            total_loss = self.lambda_recon * losses['reconstruction'] + self.lambda_sparse * losses['sparse']
        elif stage == 'stage2':
            total_loss = losses['prediction'] + self.lambda_cross * losses['crossing']
        elif stage == 'joint':
            total_loss = (self.lambda_recon * losses['reconstruction'] + 
                          self.lambda_sparse * losses['sparse'] + 
                          losses['prediction'] + 
                          self.lambda_cross * losses['crossing'])
            
        losses['total'] = total_loss
        return losses
