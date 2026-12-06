"""
Batch KGE evaluation for key 6-step/24-step experiments.

This script does not retrain models. It loads existing checkpoints, runs
inference on the test split, and computes KGE (plus r/alpha/beta) on:
- overall
- per-variable
- per-step
- per-node (and per-node mean across variables)
for both normalized and original scales.
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

# Add project root to path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from wq_causal.data import create_dataloaders
from wq_causal.models.nocausal_transformer import NoCausalTransformerModel
from wq_causal.utils.evaluate import denormalize_batch, load_model as load_hydro_model
from wq_causal.utils.experiment import get_processor, load_experiment_state, unwrap_dataset


@dataclass
class ExperimentSpec:
    name: str
    checkpoint_relpath: str
    model_type: str  # "hydrocd" | "nocausal"
    group: str  # "6step" | "24step"


DEFAULT_EXPERIMENTS: List[ExperimentSpec] = [
    ExperimentSpec(
        name="6step_staged_seed42",
        checkpoint_relpath="experiments/20260330_052703/checkpoints/best_model.pth",
        model_type="hydrocd",
        group="6step",
    ),
    ExperimentSpec(
        name="6step_staged_seed52",
        checkpoint_relpath="experiments_robust/20260330_052703__seed52/checkpoints/best_model.pth",
        model_type="hydrocd",
        group="6step",
    ),
    ExperimentSpec(
        name="6step_staged_seed62",
        checkpoint_relpath="experiments_robust/20260330_052703__seed62/checkpoints/best_model.pth",
        model_type="hydrocd",
        group="6step",
    ),
    ExperimentSpec(
        name="6step_staged_seed72",
        checkpoint_relpath="experiments_robust/20260330_052703__seed72/checkpoints/best_model.pth",
        model_type="hydrocd",
        group="6step",
    ),
    ExperimentSpec(
        name="6step_staged_sparse02",
        checkpoint_relpath="experiments_robust/20260330_052703__sparse02/checkpoints/best_model.pth",
        model_type="hydrocd",
        group="6step",
    ),
    ExperimentSpec(
        name="6step_staged_sparse005",
        checkpoint_relpath="experiments_robust/20260330_052703__sparse005/checkpoints/best_model.pth",
        model_type="hydrocd",
        group="6step",
    ),
    ExperimentSpec(
        name="6step_staged_temp03",
        checkpoint_relpath="experiments_robust/20260330_052703__temp03/checkpoints/best_model.pth",
        model_type="hydrocd",
        group="6step",
    ),
    ExperimentSpec(
        name="6step_staged_temp07",
        checkpoint_relpath="experiments_robust/20260330_052703__temp07/checkpoints/best_model.pth",
        model_type="hydrocd",
        group="6step",
    ),
    ExperimentSpec(
        name="6step_nocausal",
        checkpoint_relpath="experiments_contrast/20260413_182303_nocausal/nocausal/checkpoints/best_model.pth",
        model_type="nocausal",
        group="6step",
    ),
    ExperimentSpec(
        name="6step_end2end",
        checkpoint_relpath="experiments_end2end/20260330_052703__e2e__e2e_matchcfg_e150/checkpoints/best_model.pth",
        model_type="hydrocd",
        group="6step",
    ),
    ExperimentSpec(
        name="24step_staged",
        checkpoint_relpath="experiments_24step/hydrocd_24step_independent/checkpoints/best_model.pth",
        model_type="hydrocd",
        group="24step",
    ),
    ExperimentSpec(
        name="24step_end2end",
        checkpoint_relpath="experiments_end2end_24step/hydrocd_24step_independent__e2e__e2e_24step_independent/checkpoints/best_model.pth",
        model_type="hydrocd",
        group="24step",
    ),
    ExperimentSpec(
        name="24step_nocausal",
        checkpoint_relpath="experiments_contrast_24step/nocausal_24step_independent/nocausal/checkpoints/best_model.pth",
        model_type="nocausal",
        group="24step",
    ),
]


def _convert_json(obj: Any) -> Any:
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().numpy().tolist()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)


def _infer_use_future_covars(exp_dir: str) -> bool:
    root_dir = os.path.dirname(exp_dir)
    run_config_path = os.path.join(root_dir, "run_config.json")
    if os.path.exists(run_config_path):
        try:
            with open(run_config_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            return bool(payload.get("args", {}).get("use_future_covars", False))
        except Exception:
            return False
    return False


def _load_nocausal_model(checkpoint_path: str, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config, _, exp_dir = load_experiment_state(
        checkpoint_path=checkpoint_path, checkpoint_config=checkpoint.get("config", None)
    )
    use_future_covars = _infer_use_future_covars(exp_dir)
    model = NoCausalTransformerModel(
        config,
        use_only_history_and_geo=not bool(use_future_covars),
    )
    state = checkpoint.get("model_state", None) or checkpoint.get("model_state_dict", None)
    if state is None:
        raise KeyError("Checkpoint missing model_state/model_state_dict")
    model.load_state_dict(state, strict=bool(config.strict_checkpoint_loading))
    model = model.to(device)
    model.eval()
    return model, config, exp_dir


def _load_norm_params(test_loader, config) -> Tuple[Optional[Dict[str, Any]], str]:
    dataset = unwrap_dataset(test_loader)
    processor = getattr(dataset, "processor", None)
    if processor is not None:
        try:
            cache_path = processor._get_cache_path()
            cache_base = os.path.basename(cache_path)
            norm_base = cache_base.replace("dataset_cache_", "norm_params_")
            processed_dir = (
                getattr(getattr(processor, "config", None), "processed_data_dir", None)
                or config.processed_data_dir
            )
            norm_path = os.path.join(processed_dir, norm_base)
            if os.path.exists(norm_path):
                return torch.load(norm_path, map_location="cpu"), norm_path
        except Exception:
            pass
    if hasattr(dataset, "norm_params"):
        return dataset.norm_params, "dataset.norm_params"
    return None, "none"


def _load_station_basin_lookup() -> Dict[int, str]:
    station_info_path = Path(project_root) / "data" / "real" / "stations_info.csv"
    df = pd.read_csv(station_info_path, usecols=["station_id", "basin_id"])
    df["station_id"] = pd.to_numeric(df["station_id"], errors="coerce")
    df = df.dropna(subset=["station_id"]).copy()
    df["station_id"] = df["station_id"].astype(int)
    df["basin_id"] = df["basin_id"].astype(str)
    return dict(zip(df["station_id"], df["basin_id"]))


def _has_strict_basin_outputs(payload: Dict[str, Any]) -> bool:
    for scope in ("normalized", "original"):
        block = payload.get(scope, {})
        if "basin_kge" not in block or "basin_per_variable_kge" not in block:
            return False
    return True


class KGEAccumulator:
    def __init__(self, device: torch.device, n_vars: int, n_steps: int, n_nodes: int):
        self.device = device
        self.n_vars = n_vars
        self.n_steps = n_steps
        self.n_nodes = n_nodes
        self.eps = 1e-8

        # Per-variable aggregates
        self.var_count = torch.zeros(n_vars, device=device)
        self.var_sum_p = torch.zeros(n_vars, device=device)
        self.var_sum_o = torch.zeros(n_vars, device=device)
        self.var_sum_pp = torch.zeros(n_vars, device=device)
        self.var_sum_oo = torch.zeros(n_vars, device=device)
        self.var_sum_po = torch.zeros(n_vars, device=device)

        # Per-step (overall across variables)
        self.step_count = torch.zeros(n_steps, device=device)
        self.step_sum_p = torch.zeros(n_steps, device=device)
        self.step_sum_o = torch.zeros(n_steps, device=device)
        self.step_sum_pp = torch.zeros(n_steps, device=device)
        self.step_sum_oo = torch.zeros(n_steps, device=device)
        self.step_sum_po = torch.zeros(n_steps, device=device)

        # Per-node per-variable
        self.node_count = torch.zeros(n_nodes, n_vars, device=device)
        self.node_sum_p = torch.zeros(n_nodes, n_vars, device=device)
        self.node_sum_o = torch.zeros(n_nodes, n_vars, device=device)
        self.node_sum_pp = torch.zeros(n_nodes, n_vars, device=device)
        self.node_sum_oo = torch.zeros(n_nodes, n_vars, device=device)
        self.node_sum_po = torch.zeros(n_nodes, n_vars, device=device)

    def update(self, preds: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> None:
        # preds/targets: [B, T, N, O], mask: [B, T, N]
        mask4 = mask.unsqueeze(-1).float()
        p = preds * mask4
        o = targets * mask4

        # Variable-level
        self.var_count += mask4.sum(dim=(0, 1, 2))
        self.var_sum_p += p.sum(dim=(0, 1, 2))
        self.var_sum_o += o.sum(dim=(0, 1, 2))
        self.var_sum_pp += (p * preds).sum(dim=(0, 1, 2))
        self.var_sum_oo += (o * targets).sum(dim=(0, 1, 2))
        self.var_sum_po += (p * targets).sum(dim=(0, 1, 2))

        # Step-level (aggregate over N and O)
        self.step_count += (mask.sum(dim=(0, 2)) * self.n_vars)
        self.step_sum_p += p.sum(dim=(0, 2, 3))
        self.step_sum_o += o.sum(dim=(0, 2, 3))
        self.step_sum_pp += (p * preds).sum(dim=(0, 2, 3))
        self.step_sum_oo += (o * targets).sum(dim=(0, 2, 3))
        self.step_sum_po += (p * targets).sum(dim=(0, 2, 3))

        # Node-level
        self.node_count += mask4.sum(dim=(0, 1))
        self.node_sum_p += p.sum(dim=(0, 1))
        self.node_sum_o += o.sum(dim=(0, 1))
        self.node_sum_pp += (p * preds).sum(dim=(0, 1))
        self.node_sum_oo += (o * targets).sum(dim=(0, 1))
        self.node_sum_po += (p * targets).sum(dim=(0, 1))

    def _calc_from_agg(
        self,
        count: torch.Tensor,
        sum_p: torch.Tensor,
        sum_o: torch.Tensor,
        sum_pp: torch.Tensor,
        sum_oo: torch.Tensor,
        sum_po: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        count_safe = torch.clamp(count, min=self.eps)
        mean_p = sum_p / count_safe
        mean_o = sum_o / count_safe
        var_p = torch.clamp(sum_pp / count_safe - mean_p * mean_p, min=0.0)
        var_o = torch.clamp(sum_oo / count_safe - mean_o * mean_o, min=0.0)
        std_p = torch.sqrt(var_p)
        std_o = torch.sqrt(var_o)
        cov = sum_po / count_safe - mean_p * mean_o

        valid = (count > 1.0) & (std_o > self.eps)
        r = torch.full_like(mean_p, float("nan"))
        alpha = torch.full_like(mean_p, float("nan"))
        beta = torch.full_like(mean_p, float("nan"))
        kge = torch.full_like(mean_p, float("nan"))

        if valid.any():
            r_val = cov[valid] / (std_p[valid] * std_o[valid] + self.eps)
            r_val = torch.clamp(r_val, min=-1.0, max=1.0)
            alpha_val = std_p[valid] / (std_o[valid] + self.eps)
            beta_val = mean_p[valid] / (mean_o[valid] + self.eps)
            kge_val = 1.0 - torch.sqrt((r_val - 1.0) ** 2 + (alpha_val - 1.0) ** 2 + (beta_val - 1.0) ** 2)

            r[valid] = r_val
            alpha[valid] = alpha_val
            beta[valid] = beta_val
            kge[valid] = kge_val
        return kge, r, alpha, beta

    @staticmethod
    def _nanmean_last_dim(x: torch.Tensor) -> torch.Tensor:
        valid = ~torch.isnan(x)
        denom = valid.sum(dim=-1)
        num = torch.where(valid, x, torch.zeros_like(x)).sum(dim=-1)
        out = num / torch.clamp(denom, min=1)
        out = out.to(x.dtype)
        out[denom == 0] = float("nan")
        return out

    def finalize(self, target_vars: List[str]) -> Dict[str, Any]:
        var_kge, var_r, var_alpha, var_beta = self._calc_from_agg(
            self.var_count, self.var_sum_p, self.var_sum_o, self.var_sum_pp, self.var_sum_oo, self.var_sum_po
        )
        step_kge, step_r, step_alpha, step_beta = self._calc_from_agg(
            self.step_count, self.step_sum_p, self.step_sum_o, self.step_sum_pp, self.step_sum_oo, self.step_sum_po
        )
        node_kge, node_r, node_alpha, node_beta = self._calc_from_agg(
            self.node_count, self.node_sum_p, self.node_sum_o, self.node_sum_pp, self.node_sum_oo, self.node_sum_po
        )

        global_kge = torch.nanmean(var_kge).item() if (~torch.isnan(var_kge)).any() else float("nan")
        global_r = torch.nanmean(var_r).item() if (~torch.isnan(var_r)).any() else float("nan")
        global_alpha = torch.nanmean(var_alpha).item() if (~torch.isnan(var_alpha)).any() else float("nan")
        global_beta = torch.nanmean(var_beta).item() if (~torch.isnan(var_beta)).any() else float("nan")

        node_kge_mean = self._nanmean_last_dim(node_kge)

        return {
            "kge": float(global_kge),
            "kge_r": float(global_r),
            "kge_alpha": float(global_alpha),
            "kge_beta": float(global_beta),
            "per_variable_kge": dict(zip(target_vars, var_kge.detach().cpu().numpy().tolist())),
            "per_variable_kge_r": dict(zip(target_vars, var_r.detach().cpu().numpy().tolist())),
            "per_variable_kge_alpha": dict(zip(target_vars, var_alpha.detach().cpu().numpy().tolist())),
            "per_variable_kge_beta": dict(zip(target_vars, var_beta.detach().cpu().numpy().tolist())),
            "per_step_kge": step_kge.detach().cpu().numpy().tolist(),
            "per_step_kge_r": step_r.detach().cpu().numpy().tolist(),
            "per_step_kge_alpha": step_alpha.detach().cpu().numpy().tolist(),
            "per_step_kge_beta": step_beta.detach().cpu().numpy().tolist(),
            "per_node_kge": node_kge.detach().cpu().numpy().tolist(),
            "per_node_kge_mean": node_kge_mean.detach().cpu().numpy().tolist(),
            "per_node_kge_r": node_r.detach().cpu().numpy().tolist(),
            "per_node_kge_alpha": node_alpha.detach().cpu().numpy().tolist(),
            "per_node_kge_beta": node_beta.detach().cpu().numpy().tolist(),
        }


def _attach_basin_outputs(
    payload: Dict[str, Any],
    acc: KGEAccumulator,
    target_vars: List[str],
    station_ids: List[int],
    station_basin_lookup: Dict[int, str],
) -> None:
    basin_labels = [station_basin_lookup.get(int(sid), "UNKNOWN") for sid in station_ids]
    basin_ids = sorted(set(basin_labels))
    basin_to_idx = {bid: idx for idx, bid in enumerate(basin_ids)}
    basin_index = torch.tensor([basin_to_idx[bid] for bid in basin_labels], dtype=torch.long, device=acc.device)
    n_basins = len(basin_ids)
    n_vars = len(target_vars)

    def _agg_by_basin(node_tensor: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((n_basins, n_vars), dtype=node_tensor.dtype, device=acc.device)
        out.index_add_(0, basin_index, node_tensor)
        return out

    basin_count = _agg_by_basin(acc.node_count)
    basin_sum_p = _agg_by_basin(acc.node_sum_p)
    basin_sum_o = _agg_by_basin(acc.node_sum_o)
    basin_sum_pp = _agg_by_basin(acc.node_sum_pp)
    basin_sum_oo = _agg_by_basin(acc.node_sum_oo)
    basin_sum_po = _agg_by_basin(acc.node_sum_po)

    basin_var_kge, basin_var_r, basin_var_alpha, basin_var_beta = acc._calc_from_agg(
        basin_count, basin_sum_p, basin_sum_o, basin_sum_pp, basin_sum_oo, basin_sum_po
    )
    basin_kge, basin_r, basin_alpha, basin_beta = acc._calc_from_agg(
        basin_count.sum(dim=1),
        basin_sum_p.sum(dim=1),
        basin_sum_o.sum(dim=1),
        basin_sum_pp.sum(dim=1),
        basin_sum_oo.sum(dim=1),
        basin_sum_po.sum(dim=1),
    )

    node_kge, _, _, _ = acc._calc_from_agg(
        acc.node_count, acc.node_sum_p, acc.node_sum_o, acc.node_sum_pp, acc.node_sum_oo, acc.node_sum_po
    )
    node_kge = node_kge.detach().cpu().numpy()
    node_kge_mean = np.nanmean(node_kge, axis=1)
    basin_station_rows: Dict[str, List[float]] = {bid: [] for bid in basin_ids}
    basin_station_rows_per_var: Dict[str, Dict[str, List[float]]] = {
        bid: {var: [] for var in target_vars} for bid in basin_ids
    }
    for basin_id, value in zip(basin_labels, node_kge_mean.tolist()):
        if np.isfinite(value):
            basin_station_rows[basin_id].append(float(value))
    for i, basin_id in enumerate(basin_labels):
        for j, var in enumerate(target_vars):
            value = node_kge[i, j]
            if np.isfinite(value):
                basin_station_rows_per_var[basin_id][var].append(float(value))

    payload["basin_ids"] = basin_ids
    payload["basin_station_count"] = {
        basin_id: int(sum(1 for x in basin_labels if x == basin_id)) for basin_id in basin_ids
    }
    payload["basin_valid_points"] = {
        basin_id: float(basin_count[idx].sum().item()) for idx, basin_id in enumerate(basin_ids)
    }
    payload["basin_kge"] = {basin_id: float(basin_kge[idx].item()) for idx, basin_id in enumerate(basin_ids)}
    payload["basin_kge_r"] = {basin_id: float(basin_r[idx].item()) for idx, basin_id in enumerate(basin_ids)}
    payload["basin_kge_alpha"] = {basin_id: float(basin_alpha[idx].item()) for idx, basin_id in enumerate(basin_ids)}
    payload["basin_kge_beta"] = {basin_id: float(basin_beta[idx].item()) for idx, basin_id in enumerate(basin_ids)}
    payload["basin_mean_station_kge"] = {
        basin_id: float(np.mean(values)) if values else float("nan")
        for basin_id, values in basin_station_rows.items()
    }
    payload["basin_median_station_kge"] = {
        basin_id: float(np.median(values)) if values else float("nan")
        for basin_id, values in basin_station_rows.items()
    }
    payload["basin_mean_station_per_variable_kge"] = {
        basin_id: {
            var: float(np.mean(values)) if values else float("nan")
            for var, values in per_var.items()
        }
        for basin_id, per_var in basin_station_rows_per_var.items()
    }
    payload["basin_median_station_per_variable_kge"] = {
        basin_id: {
            var: float(np.median(values)) if values else float("nan")
            for var, values in per_var.items()
        }
        for basin_id, per_var in basin_station_rows_per_var.items()
    }
    payload["basin_per_variable_count"] = {
        basin_id: {
            target_vars[j]: float(basin_count[idx, j].item())
            for j in range(n_vars)
        }
        for idx, basin_id in enumerate(basin_ids)
    }
    payload["basin_per_variable_kge"] = {
        basin_id: {
            target_vars[j]: float(basin_var_kge[idx, j].item())
            for j in range(n_vars)
        }
        for idx, basin_id in enumerate(basin_ids)
    }
    payload["basin_per_variable_kge_r"] = {
        basin_id: {
            target_vars[j]: float(basin_var_r[idx, j].item())
            for j in range(n_vars)
        }
        for idx, basin_id in enumerate(basin_ids)
    }
    payload["basin_per_variable_kge_alpha"] = {
        basin_id: {
            target_vars[j]: float(basin_var_alpha[idx, j].item())
            for j in range(n_vars)
        }
        for idx, basin_id in enumerate(basin_ids)
    }
    payload["basin_per_variable_kge_beta"] = {
        basin_id: {
            target_vars[j]: float(basin_var_beta[idx, j].item())
            for j in range(n_vars)
        }
        for idx, basin_id in enumerate(basin_ids)
    }


def _run_kge_eval(
    model: torch.nn.Module,
    test_loader,
    config,
    device: torch.device,
    norm_params: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    dataset = unwrap_dataset(test_loader)
    station_ids = list(getattr(dataset, "station_ids", []))
    n_nodes = int(len(station_ids)) if station_ids else int(getattr(config, "n_max", 0) or 0)
    station_basin_lookup = _load_station_basin_lookup()

    acc_norm = KGEAccumulator(
        device=device, n_vars=int(config.o), n_steps=int(config.t_out), n_nodes=n_nodes
    )
    acc_orig = KGEAccumulator(
        device=device, n_vars=int(config.o), n_steps=int(config.t_out), n_nodes=n_nodes
    )

    with torch.inference_mode():
        for batch in tqdm(test_loader, desc="KGE evaluating"):
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device)

            outputs = model(batch, stage="stage2")
            y_pred_q = outputs["Y_pred"]  # [B, T, N, O, Q]
            targets = batch["targets_f"]  # [B, T, N, O]
            masks = batch["masks_f"]  # [B, T, N]

            qs = [float(q) for q in config.quantiles]
            median_idx = min(range(len(qs)), key=lambda i: abs(qs[i] - 0.5))
            y_pred = y_pred_q[:, :, :, :, median_idx]  # [B, T, N, O]

            # Normalized KGE
            acc_norm.update(y_pred, targets, masks)

            # Original-scale KGE
            if norm_params is not None:
                y_pred_o = denormalize_batch(y_pred, norm_params, device)
                targets_o = denormalize_batch(targets, norm_params, device)
                acc_orig.update(y_pred_o, targets_o, masks)
            else:
                acc_orig.update(y_pred, targets, masks)

    normalized = acc_norm.finalize(config.target_variables)
    original = acc_orig.finalize(config.target_variables)
    _attach_basin_outputs(normalized, acc_norm, config.target_variables, station_ids, station_basin_lookup)
    _attach_basin_outputs(original, acc_orig, config.target_variables, station_ids, station_basin_lookup)

    return {
        "normalized": normalized,
        "original": original,
        "n_nodes": int(n_nodes),
        "station_ids": [int(x) for x in station_ids] if station_ids else [],
    }


def _write_summary_md(output_path: Path, rows: List[Dict[str, Any]]) -> None:
    lines: List[str] = []
    lines.append("# KGE Summary (6-step and 24-step)")
    lines.append("")
    lines.append("| Experiment | Group | Model | t_out | KGE(orig) | r | alpha | beta |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['group']} | {r['model_type']} | {r['t_out']} | "
            f"{r['kge']:.6f} | {r['kge_r']:.6f} | {r['kge_alpha']:.6f} | {r['kge_beta']:.6f} |"
        )
    lines.append("")
    lines.append("- `KGE(orig)` is computed on de-normalized scale.")
    lines.append("- `r/alpha/beta` are KGE decomposition terms.")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Batch evaluate KGE for selected experiments.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--group", choices=["all", "6step", "24step"], default="all")
    parser.add_argument("--force_recompute", action="store_true")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(project_root, "kge_reports"),
        help="Directory for cross-experiment KGE summary.",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = [
        s for s in DEFAULT_EXPERIMENTS if args.group == "all" or s.group == args.group
    ]
    summary_rows: List[Dict[str, Any]] = []
    exp_results: Dict[str, Any] = {}

    for spec in selected:
        ckpt_path = os.path.abspath(os.path.join(project_root, spec.checkpoint_relpath))
        per_exp_path = Path(ckpt_path).resolve().parents[1] / "evaluation_kge.json"

        if per_exp_path.exists() and not args.force_recompute:
            existing = json.loads(per_exp_path.read_text(encoding="utf-8"))
            if _has_strict_basin_outputs(existing):
                print("\n" + "=" * 72)
                print(f"[KGE] {spec.name}")
                print(f"[KGE] existing complete result found, skip: {per_exp_path}")
                print("=" * 72)
                exp_results[spec.name] = existing
                summary_rows.append(
                    {
                        "name": spec.name,
                        "group": spec.group,
                        "model_type": spec.model_type,
                        "t_out": int(existing.get("meta", {}).get("t_out", 6 if spec.group == "6step" else 24)),
                        "kge": float(existing["original"]["kge"]),
                        "kge_r": float(existing["original"]["kge_r"]),
                        "kge_alpha": float(existing["original"]["kge_alpha"]),
                        "kge_beta": float(existing["original"]["kge_beta"]),
                    }
                )
                continue

        print("\n" + "=" * 72)
        print(f"[KGE] {spec.name}")
        print(f"[KGE] checkpoint: {ckpt_path}")
        print("=" * 72)

        if not os.path.exists(ckpt_path):
            print(f"[WARN] checkpoint missing, skip: {ckpt_path}")
            continue

        if spec.model_type == "nocausal":
            model, config, exp_dir = _load_nocausal_model(ckpt_path, device=device)
            config.device = str(device)
            config.eval_batch_size = int(args.batch_size)
            config.num_workers = int(args.num_workers)
            _, split_manifest, _ = load_experiment_state(exp_dir=exp_dir)
            _, _, test_loader = create_dataloaders(config, split_spec=split_manifest)
        else:
            config, split_manifest, exp_dir = load_experiment_state(checkpoint_path=ckpt_path)
            config.device = str(device)
            config.eval_batch_size = int(args.batch_size)
            config.num_workers = int(args.num_workers)
            _, _, test_loader = create_dataloaders(config, split_spec=split_manifest)
            model = load_hydro_model(ckpt_path, device, test_loader=test_loader, config=config)

        try:
            processor = get_processor(test_loader)
            if processor is not None:
                print(f"Using dataset cache: {processor._get_cache_path()}")
            print(
                f"Dataset dims: Tin{config.t_in} Tout{config.t_out} "
                f"O{config.o} M{config.m} N{config.n} Nmax{config.n_max}"
            )
        except Exception as e:
            print(f"[WARN] failed to report cache info: {e}")

        norm_params, norm_source = _load_norm_params(test_loader, config)
        print(f"Normalization params source: {norm_source}")

        kge_res = _run_kge_eval(model, test_loader, config, device, norm_params)
        kge_res["meta"] = {
            "experiment_name": spec.name,
            "group": spec.group,
            "model_type": spec.model_type,
            "checkpoint": ckpt_path,
            "exp_dir": exp_dir,
            "t_in": int(config.t_in),
            "t_out": int(config.t_out),
            "batch_size": int(args.batch_size),
            "device": str(device),
        }

        exp_results[spec.name] = kge_res
        summary_rows.append(
            {
                "name": spec.name,
                "group": spec.group,
                "model_type": spec.model_type,
                "t_out": int(config.t_out),
                "kge": float(kge_res["original"]["kge"]),
                "kge_r": float(kge_res["original"]["kge_r"]),
                "kge_alpha": float(kge_res["original"]["kge_alpha"]),
                "kge_beta": float(kge_res["original"]["kge_beta"]),
            }
        )

        # Save per-experiment KGE file next to checkpoint experiment directory.
        per_exp_path = Path(exp_dir) / "evaluation_kge.json"
        with open(per_exp_path, "w", encoding="utf-8") as f:
            json.dump(kge_res, f, indent=2, default=_convert_json)
        print(f"[KGE] saved: {per_exp_path}")

    # Cross-experiment summary outputs
    summary_json = out_dir / "kge_summary_all_experiments.json"
    summary_md = out_dir / "kge_summary_all_experiments.md"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(
            {"summary_rows": summary_rows, "experiments": exp_results},
            f,
            indent=2,
            default=_convert_json,
        )
    _write_summary_md(summary_md, summary_rows)

    print("\n" + "=" * 72)
    print("[KGE] Finished.")
    print(f"[KGE] summary json: {summary_json}")
    print(f"[KGE] summary md:   {summary_md}")
    print("=" * 72)


if __name__ == "__main__":
    main()
