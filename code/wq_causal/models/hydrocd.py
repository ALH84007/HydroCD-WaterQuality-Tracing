"""
HydroCD Model
"""
import torch
import torch.nn as nn
from typing import Dict, List

from ..config import AppConfig
from .csl import SparseCSLModule
from .transformer import TransformerPredictor


def compute_baseline_prediction(
    Z_h: torch.Tensor,
    masks_h: torch.Tensor,
    B_causal: List[torch.Tensor],
    edge_indices: List[torch.Tensor],
    target_dim: int,
    delta_0: float = 0.5,
) -> torch.Tensor:
    O = target_dim
    X_history = Z_h[:, :, :, :O]
    B_batch, T_in, N, _ = X_history.shape
    device = X_history.device

    if B_causal is None or edge_indices is None:
        mask_expanded = masks_h.unsqueeze(-1).float()
        X_masked = X_history * mask_expanded
        mask_sum = mask_expanded.sum(dim=1)
        X_base = X_masked.sum(dim=1) / (mask_sum + 1e-8)
        return X_base.unsqueeze(1).expand(-1, T_in, -1, -1)

    if len(B_causal) == 0 or len(edge_indices) == 0:
        empty_b = torch.zeros(B_batch, 0, 1, device=device, dtype=X_history.dtype)
        empty_ei = torch.zeros(2, 0, device=device, dtype=torch.long)
        B_causal = [empty_b for _ in range(T_in)]
        edge_indices = [empty_ei for _ in range(T_in)]
    if len(B_causal) != T_in or len(edge_indices) != T_in:
        raise ValueError("B_causal and edge_indices must have length T_in")
    X_base = torch.zeros(B_batch, T_in, N, O, device=device)

    for t in range(T_in):
        if t > 0:
            X_local = X_history[:, t - 1, :, :]
        else:
            X_local = torch.zeros(B_batch, N, O, device=device)

        X_causal = torch.zeros(B_batch, N, O, device=device)
        W_sum = torch.zeros(B_batch, N, 1, device=device)

        B_edge_t = B_causal[t]
        edge_index_t = edge_indices[t]

        if B_edge_t.shape[1] > 0:
            src, dst = edge_index_t[0], edge_index_t[1]
            K_len = int(B_edge_t.shape[-1])
            K_valid = min(K_len, t + 1)
            if K_valid > 0:
                valid_ks = torch.arange(0, K_valid, device=device, dtype=torch.long)
                t_sources = (t - valid_ks).to(torch.long)
                X_subset = X_history.index_select(1, t_sources)
                X_source = X_subset[:, :, src, :]
                B_sub = B_edge_t.index_select(2, valid_ks).permute(0, 2, 1).unsqueeze(-1)

                src_valid = masks_h.index_select(1, t_sources)[:, :, src].to(dtype=X_history.dtype)
                src_valid = src_valid.unsqueeze(-1)
                message = (B_sub * X_source * src_valid).sum(dim=1)
                w_message = (B_sub * src_valid).sum(dim=1)

                dst_idx = dst.view(1, -1, 1).expand(B_batch, -1, O)
                X_causal = X_causal.scatter_add(1, dst_idx, message)

                dst_idx_w = dst.view(1, -1, 1).expand(B_batch, -1, 1)
                W_sum = W_sum.scatter_add(1, dst_idx_w, w_message)

        eps = 1e-8
        X_causal = X_causal / (W_sum + delta_0 + eps)

        X_base[:, t, :, :] = delta_0 * X_local + (1 - delta_0) * X_causal
        mask_t = masks_h[:, t, :].unsqueeze(-1).float()
        X_base[:, t, :, :] = X_base[:, t, :, :] * mask_t

    return X_base


class HydroCDModel(nn.Module):
    def __init__(
        self,
        config: AppConfig,
        topology_matrix: torch.Tensor = None,
        distance_matrix: torch.Tensor = None,
        velocity_matrix: torch.Tensor = None,
    ):
        super().__init__()
        self.config = config

        self.csl = SparseCSLModule(config)

        self.register_buffer("topology_matrix", topology_matrix)
        self.register_buffer("distance_matrix", distance_matrix)
        self.register_buffer("velocity_matrix", velocity_matrix)

        self.Z_psi_h = nn.Parameter(torch.randn(1, 1, 1, config.d_zh) * 0.01)
        self.Z_psi_f = nn.Parameter(torch.randn(1, 1, 1, config.d_zf) * 0.01)

        self.id_embedding = nn.Embedding(config.n_max or 100, config.d_id)

        self.geo_embedding_mlp = nn.Linear(config.d_geo, config.d_geo)

        self.time_embedding_mlp = nn.Sequential(
            nn.Linear(config.time_feature_dim, config.d_time),
            nn.ReLU(),
            nn.Linear(config.d_time, config.d_time),
        )

        expected_d_zh = config.o + config.m + config.d_geo + config.d_id + config.d_time
        expected_d_zf = config.n + config.d_geo + config.d_id + config.d_time
        if expected_d_zh != config.d_zh:
            raise ValueError(f"config.d_zh mismatch: expected {expected_d_zh}, got {config.d_zh}")
        if expected_d_zf != config.d_zf:
            raise ValueError(f"config.d_zf mismatch: expected {expected_d_zf}, got {config.d_zf}")

        predictor_input_dim = config.d_zh + config.o

        self.predictor = TransformerPredictor(
            config,
            d_zh=predictor_input_dim,
            d_zf=config.d_zf,
        )

        self._delta_0_logit = nn.Parameter(torch.tensor(0.0))

    @property
    def delta_0(self):
        return torch.sigmoid(self._delta_0_logit)

    def _build_features_impl(
        self,
        targets_h,
        history_covars,
        masks_h,
        time_features_h,
        future_covars,
        masks_f,
        time_features_f,
        geo_embeddings,
    ):
        B, T_in, N, O = targets_h.shape
        T_out = future_covars.shape[1]
        device = targets_h.device

        node_ids = torch.arange(N, device=device)
        id_emb = self.id_embedding(node_ids).unsqueeze(0).expand(B, -1, -1)

        time_emb_h = self.time_embedding_mlp(time_features_h)
        time_emb_f = self.time_embedding_mlp(time_features_f)

        if time_emb_h.dim() == 3:
            time_emb_h = time_emb_h.unsqueeze(2).expand(-1, -1, N, -1)
            time_emb_f = time_emb_f.unsqueeze(2).expand(-1, -1, N, -1)

        geo_emb = self.geo_embedding_mlp(geo_embeddings)
        geo_h = geo_emb.unsqueeze(1).expand(B, T_in, -1, -1)
        geo_f = geo_emb.unsqueeze(1).expand(B, T_out, -1, -1)

        id_h = id_emb.unsqueeze(1).expand(-1, T_in, -1, -1)
        id_f = id_emb.unsqueeze(1).expand(-1, T_out, -1, -1)

        Z_h = torch.cat([targets_h, history_covars, geo_h, id_h, time_emb_h], dim=-1)
        Z_f = torch.cat([future_covars, geo_f, id_f, time_emb_f], dim=-1)

        mask_h_expanded = masks_h.unsqueeze(-1).type_as(Z_h)
        mask_f_expanded = masks_f.unsqueeze(-1).type_as(Z_f)
        Z_psi_h_expanded = self.Z_psi_h.expand(B, T_in, N, -1)
        Z_psi_f_expanded = self.Z_psi_f.expand(B, T_out, N, -1)

        Z_h = Z_h * mask_h_expanded + Z_psi_h_expanded * (1 - mask_h_expanded)
        Z_f = Z_f * mask_f_expanded + Z_psi_f_expanded * (1 - mask_f_expanded)

        return Z_h, Z_f

    def forward(self, batch: Dict[str, torch.Tensor], stage: str = "stage2"):
        device = next(self.parameters()).device

        def _to_device(x):
            if isinstance(x, torch.Tensor) and x.device != device:
                return x.to(device)
            return x

        targets_h = _to_device(batch["targets_h"])
        history_covars = _to_device(batch["history_covars"])
        masks_h = _to_device(batch["masks_h"])
        time_features_h = _to_device(batch["time_features_h"])
        future_covars = _to_device(batch["future_covars"])
        masks_f = _to_device(batch["masks_f"])
        time_features_f = _to_device(batch["time_features_f"])
        geo_embeddings = _to_device(batch["geo_embeddings"])

        raw_topology = batch.get("topology")
        if raw_topology is None or raw_topology.numel() == 0:
            raw_topology = self.topology_matrix
        elif raw_topology.dim() == 3:
            raw_topology = raw_topology[0]

        raw_distance = batch.get("distance")
        if raw_distance is None or raw_distance.numel() == 0:
            raw_distance = self.distance_matrix
        elif raw_distance.dim() == 3:
            raw_distance = raw_distance[0]

        raw_velocity_max = batch.get("velocity_max")
        if raw_velocity_max is None or raw_velocity_max.numel() == 0:
            raw_velocity_max = self.velocity_matrix
        elif raw_velocity_max.dim() == 3:
            raw_velocity_max = raw_velocity_max[0]

        if stage == "stage1":
            Z_h, Z_f = self._build_features_impl(
                targets_h,
                history_covars,
                masks_h,
                time_features_h,
                future_covars,
                masks_f,
                time_features_f,
                geo_embeddings,
            )

            B_causal, attn_weights, edge_indices = self.csl(
                Z_h,
                masks_h,
                topology=raw_topology,
                distance=raw_distance,
                velocity_max=raw_velocity_max,
            )

            X_base = compute_baseline_prediction(
                Z_h,
                masks_h,
                B_causal,
                edge_indices,
                target_dim=self.config.o,
                delta_0=self.delta_0,
            )
            Y_pred = None
        else:
            # Stage 2 performs online dynamic-graph inference with a frozen stage-1 generator.
            with torch.no_grad():
                Z_h, Z_f = self._build_features_impl(
                    targets_h,
                    history_covars,
                    masks_h,
                    time_features_h,
                    future_covars,
                    masks_f,
                    time_features_f,
                    geo_embeddings,
                )

                B_causal, attn_weights, edge_indices = self.csl(
                    Z_h,
                    masks_h,
                    topology=raw_topology,
                    distance=raw_distance,
                    velocity_max=raw_velocity_max,
                )

                X_base = compute_baseline_prediction(
                    Z_h,
                    masks_h,
                    B_causal,
                    edge_indices,
                    target_dim=self.config.o,
                    delta_0=self.delta_0,
                )

            Z_h_augmented = torch.cat([Z_h, X_base], dim=-1)
            pred_out = self.predictor(Z_h_augmented, Z_f, masks_h, masks_f)
            Y_pred = pred_out["output"]

        return {
            "Y_pred": Y_pred,
            "B_causal": B_causal,
            "attn_weights": attn_weights,
            "edge_indices": edge_indices,
            "Z_h": Z_h,
            "delta_0": self.delta_0,
            "X_base": X_base,
        }
