import torch
import torch.nn as nn
from typing import Dict

from ..config import AppConfig
from .transformer import TransformerPredictor


class NoCausalTransformerModel(nn.Module):
    def __init__(
        self,
        config: AppConfig,
        use_future_covars: bool = True,
        use_history_covars: bool = True,
        use_time_features: bool = True,
        use_only_history_and_geo: bool = False,
    ):
        super().__init__()
        self.config = config
        if bool(use_only_history_and_geo):
            self.use_future_covars = False
            self.use_history_covars = False
            self.use_time_features = False
        else:
            self.use_future_covars = bool(use_future_covars)
            self.use_history_covars = bool(use_history_covars)
            self.use_time_features = bool(use_time_features)

        self.csl = nn.Identity()

        self.Z_psi_h = nn.Parameter(torch.randn(1, 1, 1, config.d_zh) * 0.01)
        self.Z_psi_f = nn.Parameter(torch.randn(1, 1, 1, config.d_zf) * 0.01)

        self.id_embedding = nn.Embedding(config.n_max or 100, config.d_id)
        self.geo_embedding_mlp = nn.Linear(config.d_geo, config.d_geo)
        self.time_embedding_mlp = nn.Sequential(
            nn.Linear(config.time_feature_dim, config.d_time),
            nn.ReLU(),
            nn.Linear(config.d_time, config.d_time),
        )

        self.predictor = TransformerPredictor(config, d_zh=config.d_zh, d_zf=config.d_zf)

        self._delta_0_logit = nn.Parameter(torch.tensor(0.0))

    @property
    def delta_0(self) -> torch.Tensor:
        return torch.sigmoid(self._delta_0_logit)

    def _build_features_impl(
        self,
        targets_h: torch.Tensor,
        history_covars: torch.Tensor,
        masks_h: torch.Tensor,
        time_features_h: torch.Tensor,
        future_covars: torch.Tensor,
        masks_f: torch.Tensor,
        time_features_f: torch.Tensor,
        geo_embeddings: torch.Tensor,
    ):
        B, T_in, N, _ = targets_h.shape
        T_out = future_covars.shape[1]
        device = targets_h.device

        if not self.use_history_covars:
            history_covars = torch.zeros_like(history_covars)
        if not self.use_future_covars:
            future_covars = torch.zeros_like(future_covars)
        if not self.use_time_features:
            time_features_h = torch.zeros_like(time_features_h)
            time_features_f = torch.zeros_like(time_features_f)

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

    def forward(self, batch: Dict[str, torch.Tensor], stage: str = "stage2") -> Dict[str, torch.Tensor]:
        device = next(self.parameters()).device

        targets_h = batch["targets_h"].to(device)
        history_covars = batch["history_covars"].to(device)
        masks_h = batch["masks_h"].to(device)
        time_features_h = batch["time_features_h"].to(device)
        future_covars = batch["future_covars"].to(device)
        masks_f = batch["masks_f"].to(device)
        time_features_f = batch["time_features_f"].to(device)
        geo_embeddings = batch["geo_embeddings"].to(device)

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

        Y_pred = None
        if stage != "stage1":
            pred_out = self.predictor(Z_h, Z_f, masks_h, masks_f)
            Y_pred = pred_out["output"]

        return {
            "Y_pred": Y_pred,
            "B_causal": [],
            "S": None,
            "S_binary": None,
            "attn_weights": None,
            "edge_indices": [],
            "Z_h": Z_h,
            "delta_0": self.delta_0,
            "X_base": None,
        }
