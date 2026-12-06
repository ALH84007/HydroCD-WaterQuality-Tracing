import torch
import torch.nn as nn
from typing import Dict, Optional

from ..config import AppConfig


class LSTMBaselineModel(nn.Module):
    def __init__(
        self,
        config: AppConfig,
        hidden_size: Optional[int] = None,
        num_layers: int = 2,
        use_future_covars: bool = True,
        use_history_covars: bool = True,
        use_time_features: bool = True,
    ):
        super().__init__()
        self.config = config
        self.hidden_size = int(hidden_size or config.d_model)
        self.num_layers = int(num_layers)
        self.use_future_covars = bool(use_future_covars)
        self.use_history_covars = bool(use_history_covars)
        self.use_time_features = bool(use_time_features)
        self.num_quantiles = len(config.quantiles)

        self.id_embedding = nn.Embedding(max(int(config.n_max), 1), int(config.d_id))

        hist_input_dim = int(config.o + config.d_geo + config.d_id + 1)
        fut_input_dim = int(config.d_geo + config.d_id)
        if self.use_history_covars:
            hist_input_dim += int(config.m)
        if self.use_future_covars:
            fut_input_dim += int(config.n)
        if self.use_time_features:
            hist_input_dim += int(config.time_feature_dim)
            fut_input_dim += int(config.time_feature_dim)

        lstm_dropout = float(config.dropout) if self.num_layers > 1 else 0.0
        self.encoder = nn.LSTM(
            input_size=hist_input_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=lstm_dropout,
            batch_first=True,
        )
        self.decoder = nn.LSTM(
            input_size=fut_input_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=lstm_dropout,
            batch_first=True,
        )
        self.output_head = nn.Sequential(
            nn.LayerNorm(self.hidden_size),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Dropout(float(config.dropout)),
            nn.Linear(self.hidden_size, int(config.o) * self.num_quantiles),
        )

        self._delta_0_logit = nn.Parameter(torch.tensor(0.0))

    @property
    def delta_0(self) -> torch.Tensor:
        return torch.sigmoid(self._delta_0_logit)

    def _expand_time_features(self, time_features: torch.Tensor, n_nodes: int) -> torch.Tensor:
        if time_features.dim() == 3:
            return time_features.unsqueeze(2).expand(-1, -1, n_nodes, -1)
        return time_features

    def _build_history_inputs(
        self,
        targets_h: torch.Tensor,
        history_covars: torch.Tensor,
        masks_h: torch.Tensor,
        time_features_h: torch.Tensor,
        geo_embeddings: torch.Tensor,
        node_emb: torch.Tensor,
    ) -> torch.Tensor:
        bsz, t_in, n_nodes, _ = targets_h.shape
        pieces = [
            targets_h * masks_h.unsqueeze(-1).float(),
            masks_h.unsqueeze(-1).float(),
        ]
        if self.use_history_covars and history_covars.numel() > 0:
            pieces.append(history_covars)
        if self.use_time_features and time_features_h.numel() > 0:
            pieces.append(self._expand_time_features(time_features_h, n_nodes))
        pieces.append(geo_embeddings.unsqueeze(1).expand(bsz, t_in, n_nodes, -1))
        pieces.append(node_emb.unsqueeze(1).expand(bsz, t_in, n_nodes, -1))
        history_inputs = torch.cat(pieces, dim=-1)
        return history_inputs.permute(0, 2, 1, 3).contiguous().view(bsz * n_nodes, t_in, -1)

    def _build_future_inputs(
        self,
        future_covars: torch.Tensor,
        time_features_f: torch.Tensor,
        geo_embeddings: torch.Tensor,
        node_emb: torch.Tensor,
    ) -> torch.Tensor:
        bsz, t_out, n_nodes, _ = future_covars.shape
        pieces = []
        if self.use_future_covars and future_covars.numel() > 0:
            pieces.append(future_covars)
        if self.use_time_features and time_features_f.numel() > 0:
            pieces.append(self._expand_time_features(time_features_f, n_nodes))
        pieces.append(geo_embeddings.unsqueeze(1).expand(bsz, t_out, n_nodes, -1))
        pieces.append(node_emb.unsqueeze(1).expand(bsz, t_out, n_nodes, -1))
        future_inputs = torch.cat(pieces, dim=-1)
        return future_inputs.permute(0, 2, 1, 3).contiguous().view(bsz * n_nodes, t_out, -1)

    def forward(self, batch: Dict[str, torch.Tensor], stage: str = "stage2") -> Dict[str, torch.Tensor]:
        device = next(self.parameters()).device

        targets_h = batch["targets_h"].to(device)
        history_covars = batch["history_covars"].to(device)
        masks_h = batch["masks_h"].to(device)
        time_features_h = batch["time_features_h"].to(device)
        future_covars = batch["future_covars"].to(device)
        time_features_f = batch["time_features_f"].to(device)
        geo_embeddings = batch["geo_embeddings"].to(device)

        bsz, _, n_nodes, _ = targets_h.shape
        node_ids = torch.arange(n_nodes, device=device).unsqueeze(0).expand(bsz, -1)
        node_emb = self.id_embedding(node_ids)

        hist_inputs = self._build_history_inputs(
            targets_h=targets_h,
            history_covars=history_covars,
            masks_h=masks_h,
            time_features_h=time_features_h,
            geo_embeddings=geo_embeddings,
            node_emb=node_emb,
        )
        _, state = self.encoder(hist_inputs)

        y_pred = None
        if stage != "stage1":
            fut_inputs = self._build_future_inputs(
                future_covars=future_covars,
                time_features_f=time_features_f,
                geo_embeddings=geo_embeddings,
                node_emb=node_emb,
            )
            decoder_out, _ = self.decoder(fut_inputs, state)
            logits = self.output_head(decoder_out)
            y_pred = logits.view(bsz, n_nodes, self.config.t_out, self.config.o, self.num_quantiles)
            y_pred = y_pred.permute(0, 2, 1, 3, 4).contiguous()

        return {
            "Y_pred": y_pred,
            "B_causal": [],
            "S": None,
            "S_binary": None,
            "attn_weights": None,
            "edge_indices": [],
            "Z_h": None,
            "delta_0": self.delta_0,
            "X_base": None,
        }
