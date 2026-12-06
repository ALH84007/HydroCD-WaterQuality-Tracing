"""
Joint finetuning variant of HydroCD.

This model keeps the original stage1/stage2 behavior intact while adding a
"joint" stage that allows gradients to flow through the online causal graph
generator during predictive finetuning.
"""
from __future__ import annotations

from typing import Dict

import torch

from .hydrocd import HydroCDModel, compute_baseline_prediction


class JointHydroCDModel(HydroCDModel):
    """HydroCD variant with a gradient-enabled joint predictive stage."""

    def forward(self, batch: Dict[str, torch.Tensor], stage: str = "stage2"):
        if stage != "joint":
            return super().forward(batch, stage=stage)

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

        # Unlike the base stage2 path, keep graph inference inside autograd so
        # the causal module can be jointly tuned with the predictor.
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
