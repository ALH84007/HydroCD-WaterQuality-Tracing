"""
Evaluation script (Optimized: Streaming metric calculation to avoid OOM).
"""
import os
import sys
import torch
import numpy as np
import json
from typing import Dict, List, Tuple, Optional, Any, Union
from tqdm import tqdm
import pandas as pd
from datetime import timedelta
from itertools import chain

# ==============================================================================
# GLOBAL EVALUATION CONFIGURATION
# Set these variables here to run the script directly without command-line args.
# ==============================================================================

EXPLICIT_CHECKPOINT = os.path.join("..", "..", "experiments", "20260330_052703", "checkpoints", "best_model.pth")

# ==============================================================================

# Add project root to path
# Current file is in wq_causal/utils/evaluate.py
# Need to go up two levels to project root
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from wq_causal.config import AppConfig
from wq_causal.data import create_dataloaders
from wq_causal.models.hydrocd import HydroCDModel
from wq_causal.utils.experiment import apply_config_dict, get_processor, get_station_ids, load_experiment_state, unwrap_dataset


class MetricAccumulator:
    """Metric accumulator for streaming evaluation."""
    
    def __init__(self, device: torch.device, n_vars: int, n_steps: int, target_vars: List[str], n_nodes: int = 0):
        self.device = device
        self.n_vars = n_vars
        self.n_steps = n_steps
        self.target_vars = target_vars
        self.n_nodes = n_nodes
        
        self.count = 0
        self.total_mae = 0.0
        self.total_mse = 0.0
        
        # Accumulators for R2/NSE calculation (computed independently per variable)
        # sum_y: Sum of observed values
        # sum_sq_y: Sum of squared observed values
        # sum_sq_diff: Sum of squared prediction errors (i.e., var_mse)
        # Statistical correction: Must calculate ss_tot and ss_res per variable, then average,
        # to avoid bias from different variable magnitudes.
        self.var_sum_y = torch.zeros(n_vars, device=device)
        self.var_sum_sq_y = torch.zeros(n_vars, device=device)
        
        # MAPE accumulation
        self.total_mape = 0.0
        self.mape_count = 0.0 # Number of samples excluding y=0
        
        # Per variable statistics
        self.var_mae = torch.zeros(n_vars, device=device)
        self.var_mse = torch.zeros(n_vars, device=device)
        self.var_mape = torch.zeros(n_vars, device=device) # Sum of SMAPE per variable
        self.var_count = torch.zeros(n_vars, device=device) # mask sum per var
        
        # Per step statistics
        self.step_mae = torch.zeros(n_steps, device=device)
        self.step_mse = torch.zeros(n_steps, device=device)
        self.step_mape = torch.zeros(n_steps, device=device) # Sum of SMAPE per step
        self.step_count = torch.zeros(n_steps, device=device) # mask sum per step
        
        # Per node statistics
        if self.n_nodes > 0:
            self.node_mae = torch.zeros(n_nodes, n_vars, device=device)
            self.node_mse = torch.zeros(n_nodes, n_vars, device=device)
            self.node_mape = torch.zeros(n_nodes, n_vars, device=device)
            self.node_count = torch.zeros(n_nodes, n_vars, device=device)
            # Add accumulators for R2
            self.node_sum_y = torch.zeros(n_nodes, n_vars, device=device)
            self.node_sum_sq_y = torch.zeros(n_nodes, n_vars, device=device)
        
        # PICP / MPIW
        self.picp_num = 0.0
        self.picp_denom = 0.0
        self.mpiw_sum = 0.0
        self.mpiw_count = 0.0

    def update(self, preds: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, 
               y_low: Optional[torch.Tensor] = None, y_high: Optional[torch.Tensor] = None) -> None:
        """
        Update metrics.
        
        Args:
            preds: Predictions [B, T, N, O]
            targets: Targets [B, T, N, O]
            mask: Mask [B, T, N]
            y_low: Lower bound for PICP [B, T, N, O]
            y_high: Upper bound for PICP [B, T, N, O]
        """
        # Ensure mask dimension [B, T, N, 1]
        mask_expanded = mask.unsqueeze(-1).float()
        
        # Calculate errors
        diff = preds - targets
        abs_diff = torch.abs(diff)
        sq_diff = diff ** 2
        
        # Apply mask
        abs_diff = abs_diff * mask_expanded
        sq_diff = sq_diff * mask_expanded
        
        # Global statistics
        # mask_expanded: [B, T, N, 1]
        num_valid_nodes = mask_expanded.sum().item()
        num_valid_elements = num_valid_nodes * self.n_vars
        
        if num_valid_nodes > 0:
            self.count += num_valid_elements # Update count to be total elements
            self.total_mae += abs_diff.sum().item()
            self.total_mse += sq_diff.sum().item()
            
            # R2/NSE auxiliary statistics
            # targets: [B, T, N, O] -> masked
            targets_masked = targets * mask_expanded
            # Accumulate per variable: [B, T, N, O] -> sum over B, T, N -> [O]
            self.var_sum_y += targets_masked.sum(dim=(0, 1, 2))
            self.var_sum_sq_y += (targets_masked ** 2).sum(dim=(0, 1, 2))
            
            # MAPE calculation (Improved to SMAPE, more robust to small values)
            # smape = |diff| / ((|target| + |pred|) / 2 + epsilon)
            # This is stable for 0 and very small values, range [0, 2]
            
            denominator = (torch.abs(targets) + torch.abs(preds)) / 2.0 + 1e-5
            smape = torch.abs(diff) / denominator
            smape = smape * mask_expanded # Only count valid points
            
            self.total_mape += smape.sum().item()
            # Count all valid points, no need to exclude 0 as epsilon is added
            self.mape_count += num_valid_elements
            
            # Per variable statistics [B, T, N, O] -> sum over B, T, N
            self.var_mae += abs_diff.sum(dim=(0, 1, 2))
            self.var_mse += sq_diff.sum(dim=(0, 1, 2))
            self.var_mape += smape.sum(dim=(0, 1, 2))
            self.var_count += num_valid_nodes # Each var has num_valid_nodes samples
            
            # Per step statistics [B, T, N, O] -> sum over B, N, O
            self.step_mae += abs_diff.sum(dim=(0, 2, 3))
            self.step_mse += sq_diff.sum(dim=(0, 2, 3))
            self.step_mape += smape.sum(dim=(0, 2, 3))
            # count per step: mask [B, T, N] -> sum over B, N -> [T]
            self.step_count += mask.sum(dim=(0, 2)) * self.n_vars
            
            if hasattr(self, 'node_mae'):
                self.node_mae += abs_diff.sum(dim=(0, 1))
                self.node_mse += sq_diff.sum(dim=(0, 1))
                self.node_mape += smape.sum(dim=(0, 1))
                
                valid_counts = mask_expanded.sum(dim=(0, 1)).squeeze(-1) # [N]
                valid_counts = valid_counts.unsqueeze(-1) # [N, 1]
                
                self.node_count += valid_counts
                
                self.node_sum_y += targets_masked.sum(dim=(0, 1))
                self.node_sum_sq_y += (targets_masked ** 2).sum(dim=(0, 1))
            
        # PICP / MPIW
        if y_low is not None and y_high is not None:
            # Coverage: (y_low <= y_true <= y_high)
            covered = (targets >= y_low) & (targets <= y_high)
            covered = covered.float() * mask_expanded
            
            self.picp_num += covered.sum().item()
            self.picp_denom += num_valid_elements # Use total elements
            
            # Interval width
            width = (y_high - y_low) * mask_expanded
            self.mpiw_sum += width.sum().item()
            self.mpiw_count += num_valid_elements

    def get_results(self, prefix: str = "") -> Dict[str, Any]:
        res = {}
        if self.count > 0:
            res[f'{prefix}mae'] = self.total_mae / self.count
            res[f'{prefix}rmse'] = np.sqrt(self.total_mse / self.count)
            
            # MAPE / SMAPE
            if self.mape_count > 0:
                res[f'{prefix}smape'] = self.total_mape / self.mape_count
            
            # R2 / NSE (Average after computing per variable)
            # var_count: [O]
            # var_y_bar = sum_y / count
            # ss_tot = sum_sq_y - (sum_y^2)/count
            
            var_count = self.var_count + 1e-8
            var_ss_tot = self.var_sum_sq_y - (self.var_sum_y ** 2) / var_count
            var_ss_res = self.var_mse
            
            # R2 is only meaningful when var_ss_tot > 0
            # If a variable is constant (ss_tot = 0), R2 = -inf or nan, exclude it.
            valid_var_mask = var_ss_tot > 1e-8
            
            if valid_var_mask.any():
                var_r2 = 1 - (var_ss_res / (var_ss_tot + 1e-8))
                # Only average valid variables
                # Use valid_var_mask to filter
                mean_r2 = var_r2[valid_var_mask].mean().item()
                res[f'{prefix}r2'] = mean_r2
                res[f'{prefix}nse'] = mean_r2
            else:
                # All variables have 0 variance (constant targets)
                # If prediction error is also 0, then perfect fit.
                if self.total_mse < 1e-8:
                    res[f'{prefix}r2'] = 1.0
                    res[f'{prefix}nse'] = 1.0
                else:
                    # Do not force 1.0 if error exists! 
                    # Return NaN to indicate "Undefined R2 due to constant target"
                    res[f'{prefix}r2'] = float('nan')
                    res[f'{prefix}nse'] = float('nan')
            
            # Per Variable
            per_var_mae = (self.var_mae / (self.var_count + 1e-8)).cpu().numpy()
            per_var_rmse = torch.sqrt(self.var_mse / (self.var_count + 1e-8)).cpu().numpy()
            per_var_smape = (self.var_mape / (self.var_count + 1e-8)).cpu().numpy()
            
            # If r2/nse computed per variable, they are already available as var_r2 in memory if we wanted them
            # Let's recompute them here to return as dict
            if valid_var_mask.any():
                var_r2_all = 1 - (var_ss_res / (var_ss_tot + 1e-8))
                # Set invalid R2 to NaN
                var_r2_all[~valid_var_mask] = float('nan')
                per_var_r2 = var_r2_all.cpu().numpy()
            else:
                per_var_r2 = np.full(self.n_vars, float('nan'))
            
            res[f'{prefix}per_variable_mae'] = dict(zip(self.target_vars, per_var_mae))
            res[f'{prefix}per_variable_rmse'] = dict(zip(self.target_vars, per_var_rmse))
            res[f'{prefix}per_variable_smape'] = dict(zip(self.target_vars, per_var_smape))
            res[f'{prefix}per_variable_r2'] = dict(zip(self.target_vars, per_var_r2))
            
            # Per Step
            per_step_mae = (self.step_mae / (self.step_count + 1e-8)).cpu().numpy().tolist()
            per_step_rmse = torch.sqrt(self.step_mse / (self.step_count + 1e-8)).cpu().numpy().tolist()
            per_step_smape = (self.step_mape / (self.step_count + 1e-8)).cpu().numpy().tolist()
            
            res[f'{prefix}per_step_mae'] = per_step_mae
            res[f'{prefix}per_step_rmse'] = per_step_rmse
            res[f'{prefix}per_step_smape'] = per_step_smape
            
            # Per Node
            if hasattr(self, 'node_mae'):
                # [N, O]
                per_node_count = self.node_count + 1e-8
                per_node_mae = (self.node_mae / per_node_count).cpu().numpy()
                per_node_rmse = torch.sqrt(self.node_mse / per_node_count).cpu().numpy()
                per_node_smape = (self.node_mape / per_node_count).cpu().numpy()
                
                res[f'{prefix}per_node_mae'] = per_node_mae
                res[f'{prefix}per_node_rmse'] = per_node_rmse
                res[f'{prefix}per_node_smape'] = per_node_smape
            
            # PICP / MPIW
            if self.picp_denom > 0:
                res[f'{prefix}picp_80'] = self.picp_num / self.picp_denom
                res[f'{prefix}mpiw_80'] = self.mpiw_sum / self.mpiw_count
                
        return res


def load_model(
    checkpoint_path: str,
    device: torch.device,
    test_loader=None,
    config: Optional[AppConfig] = None,
) -> HydroCDModel:
    """Load model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if config is None:
        config, _, _ = load_experiment_state(checkpoint_path=checkpoint_path, checkpoint_config=checkpoint.get("config", None))
    elif checkpoint.get("config", None):
        apply_config_dict(config, checkpoint.get("config", None))
    
    config.device = str(device)
    
    # Get physical constraint matrices (if any)
    topology_matrix = None
    distance_matrix = None
    velocity_matrix = None
    
    if test_loader is not None:
        try:
            ckpt_station_ids = checkpoint.get('station_ids', None)
            current_station_ids = get_station_ids(test_loader)
            
            if ckpt_station_ids is not None and current_station_ids is not None:
                if list(ckpt_station_ids) != list(current_station_ids):
                    print("CRITICAL WARNING: Station ID mismatch between checkpoint and current dataset!")
                    print(f"Checkpoint IDs (first 5): {list(ckpt_station_ids)[:5]}")
                    print(f"Current IDs (first 5): {list(current_station_ids)[:5]}")
                    print("This will cause invalid causal graph interpretation. Please re-train or ensure data consistency.")
                else:
                    print("Station ID alignment verified.")
            elif ckpt_station_ids is None:
                print("Warning: Checkpoint does not contain station_ids. Cannot verify alignment.")
            
            processor = get_processor(test_loader)
            if processor is not None:
                topology_matrix, distance_matrix, velocity_matrix = processor.get_matrices()
        except Exception as e:
            print(f"Warning: Failed to load physical matrices or verify stations from loader: {e}")
            
    model = HydroCDModel(
        config=config,
        topology_matrix=topology_matrix,
        distance_matrix=distance_matrix,
        velocity_matrix=velocity_matrix
    )
    
    state = checkpoint.get('model_state', None)
    if state is None:
        state = checkpoint.get('model_state_dict', None)
    if state is None:
        raise KeyError("Checkpoint missing model_state/model_state_dict")
    model.load_state_dict(state, strict=bool(config.strict_checkpoint_loading))
    model = model.to(device)
    model.eval()
    
    return model


def denormalize_batch(tensor: torch.Tensor, norm_params: Dict[str, Any], device: torch.device) -> torch.Tensor:
    """Denormalize a single batch."""
    if 'target_mean' not in norm_params or 'target_std' not in norm_params:
        return tensor
        
    mean = norm_params['target_mean'].to(device)
    std = norm_params['target_std'].to(device)
    
    # tensor: [B, T, N, O, Q] or [B, T, N, O]
    # mean/std: [O]
    
    if tensor.dim() == 5: # [B, T, N, O, Q]
        # view: [1, 1, 1, O, 1]
        mean = mean.view(1, 1, 1, -1, 1)
        std = std.view(1, 1, 1, -1, 1)
    elif tensor.dim() == 4: # [B, T, N, O]
        # view: [1, 1, 1, O]
        mean = mean.view(1, 1, 1, -1)
        std = std.view(1, 1, 1, -1)
        
    return tensor * std + mean


def evaluate_model(model: HydroCDModel, test_loader: Any, device: torch.device, 
                   norm_params: Optional[Dict[str, Any]] = None, config: Optional[AppConfig] = None) -> Dict[str, Any]:
    """Evaluate model (streaming)."""
    if config is None:
        config = AppConfig()
        
    model.eval()
    
    n_nodes = 0
    try:
        dataset = unwrap_dataset(test_loader)
        if hasattr(dataset, 'station_ids'):
            n_nodes = int(len(dataset.station_ids))
    except Exception:
        n_nodes = 0

    loader_iter = iter(test_loader)
    first_batch = None
    try:
        first_batch = next(loader_iter)
    except StopIteration:
        first_batch = None

    if n_nodes <= 0 and isinstance(first_batch, dict):
        masks0 = first_batch.get("masks_f")
        targets0 = first_batch.get("targets_f")
        if isinstance(masks0, torch.Tensor) and masks0.dim() == 3:
            n_nodes = int(masks0.shape[2])
        elif isinstance(targets0, torch.Tensor) and targets0.dim() == 4:
            n_nodes = int(targets0.shape[2])

    if n_nodes <= 0 and int(getattr(config, "n_max", 0) or 0) > 0:
        n_nodes = int(config.n_max)

    acc_norm = MetricAccumulator(device, config.o, config.t_out, config.target_variables, n_nodes=n_nodes)
    acc_orig = MetricAccumulator(device, config.o, config.t_out, config.target_variables, n_nodes=n_nodes)
    
    n_samples = 0
    valid_predictions = 0
    
    # Track quantile crossing
    crossing_violations = 0.0
    total_quantile_comparisons = 0.0
    
    with torch.inference_mode():
        batch_stream = test_loader if first_batch is None else chain([first_batch], loader_iter)
        for batch in tqdm(batch_stream, desc='Evaluating'):
            # Move all Tensors to device
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device)
            
            predictions = model(batch, stage='stage2')
            
            Y_pred = predictions['Y_pred']  # [B, T_out, N, O, Q]
            targets = batch['targets_f']  # [B, T_out, N, O]
            masks = batch['masks_f']  # [B, T_out, N]
            
            batch_size = targets.shape[0]
            n_samples += batch_size
            valid_predictions += masks.sum().item()
            
            # Check quantile crossing
            # For quantiles [q1, q2, ..., qk] where q1 < q2 < ... < qk
            # We check if pred[..., i] > pred[..., i+1]
            num_q = Y_pred.shape[-1]
            if num_q > 1:
                denom_per_pair = masks.unsqueeze(-1).float().sum().item() * Y_pred.shape[3]
                for q_idx in range(num_q - 1):
                    violation = (Y_pred[..., q_idx] > Y_pred[..., q_idx + 1]).float()
                    violation = violation * masks.unsqueeze(-1).float()
                    
                    crossing_violations += violation.sum().item()
                    total_quantile_comparisons += denom_per_pair

            qs = [float(q) for q in config.quantiles]
            median_idx = min(range(len(qs)), key=lambda i: abs(qs[i] - 0.5))
            Y_pred_median = Y_pred[:, :, :, :, median_idx]
            
            # PICP preparation (Normalized)
            y_low, y_high = None, None
            q_low_idx = min(range(len(qs)), key=lambda i: abs(qs[i] - 0.1))
            q_high_idx = min(range(len(qs)), key=lambda i: abs(qs[i] - 0.9))
            if abs(qs[q_low_idx] - 0.1) <= 1e-6 and abs(qs[q_high_idx] - 0.9) <= 1e-6:
                y_low = Y_pred[:, :, :, :, q_low_idx]
                y_high = Y_pred[:, :, :, :, q_high_idx]
            
            # 1. Update Normalized Metrics
            acc_norm.update(Y_pred_median, targets, masks, y_low, y_high)
            
            # 2. Update Original Metrics
            if norm_params is not None:
                # Denormalize
                Y_pred_median_orig = denormalize_batch(Y_pred_median, norm_params, device)
                targets_orig = denormalize_batch(targets, norm_params, device)
                
                # Denormalize intervals (for PICP/MPIW @ Original Scale)
                # Note: PICP (coverage) is dimensionless, should be same. MPIW (width) changes.
                y_low_orig = denormalize_batch(y_low, norm_params, device) if y_low is not None else None
                y_high_orig = denormalize_batch(y_high, norm_params, device) if y_high is not None else None
                
                acc_orig.update(Y_pred_median_orig, targets_orig, masks, y_low_orig, y_high_orig)
            else:
                # If no normalization parameters, Original = Normalized
                acc_orig.update(Y_pred_median, targets, masks, y_low, y_high)
    
    # Get results
    results_norm = acc_norm.get_results(prefix="normalized_")
    results_orig = acc_orig.get_results(prefix="")
    
    # Merge
    results = {**results_norm, **results_orig}
    for k, v in list(results_norm.items()):
        if k.startswith("normalized_"):
            legacy_key = "_normalized" + k[len("normalized_"):]
            results.setdefault(legacy_key, v)
    results['n_samples'] = n_samples
    results['valid_predictions'] = valid_predictions
    
    # Add quantile crossing results
    if total_quantile_comparisons > 0:
        crossing_rate = crossing_violations / total_quantile_comparisons
        results['quantile_crossing_violations'] = crossing_violations
        results['total_quantile_comparisons'] = total_quantile_comparisons
        results['quantile_crossing_rate'] = crossing_rate
        
    # Calculate Basin-level Metrics (Original Scale)
    if hasattr(acc_orig, 'node_mae') and config.stations_info_file:
        try:
            stations_info_path = config.stations_info_file
            if os.path.exists(stations_info_path):
                # Load station info
                df_stations = pd.read_csv(stations_info_path)
                col_map = {c.lower(): c for c in df_stations.columns}
                id_col = col_map.get('station_id') or col_map.get('id')
                basin_col = col_map.get('basin_id') or col_map.get('basin')
                
                if id_col and basin_col:
                    # Map: station_id -> basin
                    df_stations[id_col] = df_stations[id_col].astype(str)
                    station_to_basin = dict(zip(df_stations[id_col], df_stations[basin_col]))
                    
                    dataset = unwrap_dataset(test_loader)
                    dataset_station_ids = dataset.station_ids
                    
                    basin_to_indices: Dict[Any, List[int]] = {}
                    for i, sid in enumerate(dataset_station_ids):
                        basin = station_to_basin.get(str(sid), 'Unknown')
                        if basin not in basin_to_indices:
                            basin_to_indices[basin] = []
                        basin_to_indices[basin].append(i)
                    
                    eps = 1e-8
                    import re
                    for basin, idxs in basin_to_indices.items():
                        if not idxs:
                            continue
                        idx = torch.tensor(idxs, device=acc_orig.device, dtype=torch.long)
                        
                        basin_count = acc_orig.node_count.index_select(0, idx).sum(dim=0) + eps
                        basin_mae_sum = acc_orig.node_mae.index_select(0, idx).sum(dim=0)
                        basin_mse_sum = acc_orig.node_mse.index_select(0, idx).sum(dim=0)
                        basin_smape_sum = acc_orig.node_mape.index_select(0, idx).sum(dim=0)
                        
                        basin_sum_y = acc_orig.node_sum_y.index_select(0, idx).sum(dim=0)
                        basin_sum_sq_y = acc_orig.node_sum_sq_y.index_select(0, idx).sum(dim=0)
                        
                        basin_ss_tot = basin_sum_sq_y - (basin_sum_y ** 2) / basin_count
                        basin_ss_res = basin_mse_sum
                        
                        basin_r2_tensor = 1 - (basin_ss_res / (basin_ss_tot + eps))
                        invalid_mask = basin_ss_tot < eps
                        basin_r2_tensor[invalid_mask] = float('nan')
                        perfect_mask = invalid_mask & (basin_ss_res < eps)
                        basin_r2_tensor[perfect_mask] = 1.0
                        
                        valid_r2 = basin_r2_tensor[~torch.isnan(basin_r2_tensor)]
                        basin_r2 = valid_r2.mean().item() if valid_r2.numel() > 0 else float('nan')
                        
                        total_count = basin_count.sum().item()
                        basin_key = re.sub(r'[^0-9A-Za-z_-]+', '_', str(basin))
                        results[f'basin_{basin_key}_mae'] = (basin_mae_sum.sum().item() / total_count)
                        results[f'basin_{basin_key}_rmse'] = float(np.sqrt(basin_mse_sum.sum().item() / total_count))
                        results[f'basin_{basin_key}_smape'] = (basin_smape_sum.sum().item() / total_count)
                        results[f'basin_{basin_key}_r2'] = basin_r2
                        results[f'basin_{basin_key}_count'] = len(idxs)
                        results[f'basin_{basin_key}_valid_points'] = int(round(total_count))
                        
                        target_vars = acc_orig.target_vars
                        basin_mae_var = (basin_mae_sum / basin_count).detach().cpu().numpy()
                        basin_rmse_var = torch.sqrt(basin_mse_sum / basin_count).detach().cpu().numpy()
                        basin_smape_var = (basin_smape_sum / basin_count).detach().cpu().numpy()
                        basin_r2_var = basin_r2_tensor.detach().cpu().numpy()
                        basin_count_var = basin_count.detach().cpu().numpy()
                        
                        results[f'basin_{basin_key}_per_variable_mae'] = dict(zip(target_vars, basin_mae_var))
                        results[f'basin_{basin_key}_per_variable_rmse'] = dict(zip(target_vars, basin_rmse_var))
                        results[f'basin_{basin_key}_per_variable_smape'] = dict(zip(target_vars, basin_smape_var))
                        results[f'basin_{basin_key}_per_variable_r2'] = dict(zip(target_vars, basin_r2_var))
                        results[f'basin_{basin_key}_per_variable_count'] = dict(zip(target_vars, basin_count_var))
                            
        except Exception as e:
            print(f"Warning: Failed to calculate basin metrics: {e}")
    
    return results


def main():
    """Main function."""
    import argparse

    parser = argparse.ArgumentParser(description='Evaluate HydroCD model')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size for evaluation')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to use')
    args = parser.parse_args()
    
    # Fallback if neither arg nor explicit variable is set
    checkpoint_path = args.checkpoint if args.checkpoint else EXPLICIT_CHECKPOINT
    
    if checkpoint_path is None:
        print("Error: Checkpoint path must be provided via --checkpoint or EXPLICIT_CHECKPOINT variable in code.")
        print("Example usage: python evaluate.py --checkpoint experiments/2024.../checkpoints/best_model.pth")
        return
    
    print("Loading data...")
    config, split_manifest, _ = load_experiment_state(checkpoint_path=checkpoint_path)
    config.eval_batch_size = args.batch_size
    config.device = args.device
    config.num_workers = 0 
    
    _, _, test_loader = create_dataloaders(config, split_spec=split_manifest)
    try:
        processor = get_processor(test_loader)
        if processor is not None:
            cache_path = processor._get_cache_path()
            print(f"Using dataset cache: {cache_path}")
        print(f"Dataset dims: Tin{config.t_in} Tout{config.t_out} O{config.o} M{config.m} N{config.n} Nmax{config.n_max}")
    except Exception as e:
        print(f"Warning: Failed to report dataset cache info: {e}")
    
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    if os.path.exists(checkpoint_path):
        print(f"Loading model from {checkpoint_path}...")
        model = load_model(checkpoint_path, device, test_loader=test_loader, config=config)
    else:
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        return

    print("\nEvaluating model...")

    # Get norm_params from test_loader.dataset
    dataset = unwrap_dataset(test_loader)
    norm_params = None
    norm_source = "none"
    processor = getattr(dataset, 'processor', None)
    if processor is not None:
        try:
            cache_path = processor._get_cache_path()
            cache_base = os.path.basename(cache_path)
            norm_base = cache_base.replace("dataset_cache_", "norm_params_")
            processed_dir = getattr(getattr(processor, "config", None), "processed_data_dir", None) or config.processed_data_dir
            norm_path = os.path.join(processed_dir, norm_base)
            if os.path.exists(norm_path):
                norm_params = torch.load(norm_path, map_location="cpu")
                norm_source = norm_path
        except Exception:
            norm_params = None
    if norm_params is None and hasattr(dataset, 'norm_params'):
        norm_params = dataset.norm_params
        norm_source = "dataset.norm_params"
    print(f"Normalization params source: {norm_source}")
    
    # Note: In streaming evaluation, we don't need to move norm_params to CPU, as denormalize_batch handles device
    # But for safety, keep as Tensor (CPU or GPU)
    
    metrics = evaluate_model(model, test_loader, device, norm_params=norm_params, config=config)
    
    print("\n" + "=" * 50)
    print("Evaluation Results")
    print("=" * 50)
    print(f"Overall MAE (Original):  {metrics.get('mae', 0.0):.4f}")
    print(f"Overall RMSE (Original): {metrics.get('rmse', 0.0):.4f}")
    print(f"Overall SMAPE (Original): {metrics.get('smape', 0.0):.4f}")
    print(f"Overall R2 (Original):   {metrics.get('r2', 0.0):.4f}")
    print(f"Overall NSE (Original):  {metrics.get('nse', 0.0):.4f}")
    
    print(f"Overall MAE (Normalized):  {metrics.get('normalized_mae', 0.0):.4f}")
    print(f"Overall RMSE (Normalized): {metrics.get('normalized_rmse', 0.0):.4f}")
    print(f"Overall R2 (Normalized):   {metrics.get('normalized_r2', 0.0):.4f}")
    
    if 'picp_80' in metrics:
        print(f"PICP (80%): {metrics['picp_80']:.4f}")
        print(f"MPIW (80%): {metrics['mpiw_80']:.4f}")
    if 'normalized_picp_80' in metrics:
        print(f"PICP (80%, Normalized): {metrics['normalized_picp_80']:.4f}")
        print(f"MPIW (80%, Normalized): {metrics['normalized_mpiw_80']:.4f}")
        
    if 'quantile_crossing_rate' in metrics:
        print(f"Quantile Crossing Rate: {metrics['quantile_crossing_rate']:.4%} ({int(metrics['quantile_crossing_violations'])} / {int(metrics['total_quantile_comparisons'])})")
    
    print(f"\nTotal samples: {metrics['n_samples']}")
    print(f"Valid predictions: {metrics['valid_predictions']}")
    
    # Save detailed results to JSON
    # Convert tensor/numpy to float
    def convert(o):
        if isinstance(o, (np.integer, int)):
            return int(o)
        if isinstance(o, (np.floating, float, np.float32, np.float64)):
            return float(o)
        if isinstance(o, (np.ndarray, torch.Tensor)):
            if isinstance(o, torch.Tensor):
                o = o.cpu().detach().numpy()
            return o.tolist()
        if hasattr(o, 'item'): # Handle numpy scalars like float32
            return o.item()
        return str(o)
        
    # Get directory of checkpoint (experiments/timestamp/checkpoints)
    # Up two levels to experiments/timestamp
    ckpt_dir = os.path.dirname(os.path.abspath(checkpoint_path))
    exp_dir = os.path.dirname(ckpt_dir)
    
    # If checkpoint is not in standard structure, save to current directory
    if os.path.basename(ckpt_dir) != 'checkpoints':
        save_dir = '.'
    else:
        save_dir = exp_dir
        
    res_path = os.path.join(save_dir, 'evaluation_results.json')
    with open(res_path, 'w') as f:
        json.dump(metrics, f, indent=2, default=convert)
    print(f"\nDetailed results saved to {res_path}")

    # ================== Visualization ==================
    # Initialize visualizer, save to experiments/timestamp/plots
    plot_dir = os.path.join(save_dir, 'plots')
    from wq_causal.utils.visualizer import Visualizer
    visualizer = Visualizer(save_dir=plot_dir)
    
    # 1. Simple plot of a Batch (Smoke Test)
    print("\nGenerating sample plots (Smoke Test)...")
    try:
        # Get a batch
        batch = next(iter(test_loader))
        # Move to device
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(device)
        
        # Predict
        with torch.inference_mode():
            outputs = model(batch, stage='stage2')
            Y_pred = outputs['Y_pred'] # [B, T_out, N, O, Q]
            targets = batch['targets_f'] # [B, T_out, N, O]
            
            # Denormalize
            if norm_params is not None:
                Y_pred = denormalize_batch(Y_pred, norm_params, device)
                targets = denormalize_batch(targets, norm_params, device)
            
            # Convert to numpy
            Y_pred_np = Y_pred.cpu().numpy()
            targets_np = targets.cpu().numpy()
            
            # Get station ID list
            ds = unwrap_dataset(test_loader)
            station_ids = ds.station_ids
            target_vars = config.target_variables
            
            # Randomly select 1 station to plot
            import random
            N_stations = len(station_ids)
            if N_stations > 0:
                n = random.randint(0, N_stations - 1)
                sid = station_ids[n]
                
                # Generate timestamp (only for this sample)
                timestamps = None
                if 'timestamp' in batch:
                    try:
                        start_time_str = batch['timestamp'][0] 
                        start_time = pd.to_datetime(start_time_str)
                        T = targets_np.shape[1]
                        timestamps = [start_time + timedelta(hours=i*config.delta_t) for i in range(T)]
                    except: pass
                
                for i, var_name in enumerate(target_vars):
                    # Plot first sample B=0
                    t_plot = targets_np[0, :, n, i]
                    p_plot = Y_pred_np[0, :, n, i, :]
                    
                    visualizer.plot_time_series(
                        targets=t_plot,
                        preds=p_plot,
                        station_ids=[sid],
                        var_name=f"{var_name}_Sample",
                        quantiles=config.quantiles,
                        timestamps=timestamps
                    )
        
        print(f"Sample plots saved to {plot_dir}")
        print("For full test set analysis and detailed plots, please run 'python wq_causal/utils/analyze.py'")

    except Exception as e:
        print(f"Error generating sample plots: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
