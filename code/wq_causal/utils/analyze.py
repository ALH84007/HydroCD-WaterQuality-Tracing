"""Pure graph-structure export entry for test/full data scopes."""
import os
import sys
import torch
import numpy as np
import pandas as pd
import json
from tqdm import tqdm
from typing import Dict, List, Optional, Any
from torch.utils.data import DataLoader

# ==============================================================================
# GLOBAL ANALYSIS CONFIGURATION
# Set these variables here to run the script directly without command-line args.
# ==============================================================================

# 1. Checkpoint Path (Relative or Absolute)
# Default points to the latest mentioned experiment
EXPLICIT_CHECKPOINT = os.path.join("..", "..", "experiments", "20260330_052703", "checkpoints", "best_model.pth")

# ==============================================================================

# Add project root to path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from wq_causal.data import DataProcessor, WaterQualityDataset, create_dataloaders
from wq_causal.config import AppConfig
from wq_causal.utils.experiment import get_processor, load_experiment_state, unwrap_dataset

# Reuse functions from evaluate.py to avoid reinvention
try:
    # Try importing from the same directory
    from evaluate import load_model
except ImportError:
    # If run as a package, try relative import
    try:
        from .evaluate import load_model
    except ImportError:
        print("Error: Could not import from evaluate.py. Make sure evaluate.py is in the same directory.")
        sys.exit(1)


def build_analysis_loader(
    config: AppConfig,
    split_manifest: Optional[Dict[str, Any]],
    batch_size: int,
    data_scope: str,
) -> Any:
    """Build the analysis loader for either test-only or full-data structure extraction."""
    data_scope = str(data_scope).strip().lower()
    if data_scope == "test":
        _, _, analysis_loader = create_dataloaders(config, split_spec=split_manifest)
        return analysis_loader
    if data_scope != "full":
        raise ValueError(f"Unsupported data_scope: {data_scope}")

    processor = DataProcessor(config)
    dims = processor.process()
    config.update_dims(**dims)
    full_dataset = WaterQualityDataset(processor)

    train_ts_end_idx = None
    if split_manifest is not None:
        train_indices = [int(i) for i in split_manifest.get("train_indices", [])]
        if train_indices:
            last_train_sample_idx = int(train_indices[-1])
            t_pred_start_idx_last = int(config.t_in) + last_train_sample_idx
            train_ts_end_idx = t_pred_start_idx_last + int(config.t_out)

    processor.apply_normalization(train_ratio=float(config.train_ratio), train_ts_end_idx=train_ts_end_idx)

    return DataLoader(
        full_dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=0,
        pin_memory=bool(getattr(config, "pin_memory", False)),
        persistent_workers=False,
    )


def _make_output_dirs(output_dir: str) -> Dict[str, str]:
    """Create and return the directory layout for pure structure-analysis exports."""
    dir_map = {
        "topology": os.path.join(output_dir, "20_structure", "topology"),
        "appendix": os.path.join(output_dir, "90_appendix"),
        "matrices": os.path.join(output_dir, "20_structure", "matrices"),
    }
    for path in dir_map.values():
        os.makedirs(path, exist_ok=True)
    return dir_map


def _write_analysis_report(
    report_path: str,
    avg_causal_matrix: np.ndarray,
    station_ids: List[str],
    base_bypass_summary: Optional[Dict[str, Any]],
    fmt_ratio: Any,
) -> None:
    """Write a lightweight text summary of the exported structure results."""
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=== HydroCD Graph Structure Analysis Report ===\n\n")

        if base_bypass_summary is not None:
            f.write("0. Base vs Bypass Summary (Aggregated):\n")
            f.write(f"  Base edges: {base_bypass_summary['base_edge_count']}, ratio: {fmt_ratio(base_bypass_summary['base_edge_ratio'])}\n")
            f.write(f"  Bypass edges: {base_bypass_summary['bypass_edge_count']}, ratio: {fmt_ratio(base_bypass_summary['bypass_edge_ratio'])}\n")
            f.write(f"  Base weight(|w| sum): {base_bypass_summary['base_weight_sum']:.6f}, ratio: {fmt_ratio(base_bypass_summary['base_weight_ratio'])}\n")
            f.write(f"  Bypass weight(|w| sum): {base_bypass_summary['bypass_weight_sum']:.6f}, ratio: {fmt_ratio(base_bypass_summary['bypass_weight_ratio'])}\n\n")

        f.write("1. Top Critical Causal Paths:\n")
        flat_indices = np.argsort(avg_causal_matrix.flatten())[::-1]
        for idx in flat_indices[:15]:
            row, col = divmod(idx, len(station_ids))
            weight = avg_causal_matrix[row, col]
            if weight > 0.05:
                src, dst = station_ids[row], station_ids[col]
                f.write(f"  {src} --> {dst} : Strength {weight:.4f}\n")


def _save_matrix_csv(matrix: np.ndarray, row_names: List[str], col_names: List[str], file_path: str) -> None:
    """Save a matrix to CSV without importing heavy visualization dependencies."""
    df = pd.DataFrame(matrix, index=row_names, columns=col_names)
    df.to_csv(file_path, encoding="utf-8")


def run_structure_analysis(
    model: torch.nn.Module,
    analysis_loader: Any,
    output_dir: str,
    device: torch.device,
    limit: Optional[int] = None,
    config: Optional[AppConfig] = None,
) -> None:
    """Export graph-structure artifacts for a chosen data scope."""
    if config is None:
        config = AppConfig()


    def _fmt_ratio(value: Optional[float]) -> str:
        return "N/A" if value is None else f"{float(value):.4f}"

    print(f"Starting graph-structure analysis. Results will be saved to {output_dir}")
    ds = unwrap_dataset(analysis_loader)
    if not hasattr(ds, "station_ids") or not getattr(ds, "station_ids", None):
        raise RuntimeError(
            "Formal analysis requires real station_ids from the dataset. "
            "Fallback synthetic IDs are no longer allowed."
        )
    station_ids = ds.station_ids

    # Ensure station_ids are strings
    station_ids = [str(s) for s in station_ids]

    print("Collecting structure statistics for all stations...")

    # 1. Prepare output directories
    dirs = _make_output_dirs(output_dir)
    dir_topology = dirs["topology"]
    dir_appendix = dirs["appendix"]
    dir_matrices = dirs["matrices"]

    # 2. Inference Loop (Data Collection)

    # Accumulate average causal graph [N, N]
    avg_causal_matrix = None
    avg_base_causal_matrix = None
    avg_bypass_causal_matrix = None

    base_edge_lag_sum = {}
    bypass_edge_lag_sum = {}
    base_edge_count = {}
    bypass_edge_count = {}
    avg_lag_matrix = None # [N, N, K]
    
    batch_count = 0
    total_samples = 0

    m = model.module if hasattr(model, "module") else model
    model.eval()
    with torch.no_grad():
        for batch in tqdm(analysis_loader, desc="Analyzing graph structure"):
            # Move to GPU
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device)

            topo_adj = None
            topo_adj_np = None

            # Forward pass (Stage 2)
            # Note: hydrocd forward returns B_causal
            out = model(batch, stage='stage2')

            # --- Extract Causal Graph (B_causal) ---
            B_causal = out['B_causal']
            edge_indices = out.get('edge_indices', None)

            if isinstance(B_causal, list):
                # Sparse mode: B_causal is a list of [B, E, K]
                N = len(station_ids)
                # Y_pred shape: [B, T_out, N, O, Q] or [B, T, N]
                # Y_pred might be T_out long in Transformer, but B_causal is T_in long
                # We take B_causal's batch size
                current_batch_size = B_causal[0].shape[0] if B_causal else 0
                if current_batch_size == 0: continue

                influence_batch = torch.zeros(current_batch_size, N, N, device=device)
                influence_base_batch = torch.zeros(current_batch_size, N, N, device=device)
                influence_bypass_batch = torch.zeros(current_batch_size, N, N, device=device)
                
                if edge_indices is None:
                    print("Warning: edge_indices is None in sparse mode; skipping causal aggregation for this batch.")
                    continue
                else:
                    topo_adj = getattr(m, 'topology_matrix', None)
                    if topo_adj is not None and topo_adj.is_sparse:
                        topo_adj = topo_adj.to_dense()
                    topo_adj_np = topo_adj.detach().cpu().numpy() if topo_adj is not None else None
                    batch_K = B_causal[0].shape[-1] if B_causal else 0
                    lag_accum_flat = torch.zeros(N * N, batch_K, device=device) if batch_K > 0 else None
                    # Iterate over each time step
                    for t, (b_val, edge_idx) in enumerate(zip(B_causal, edge_indices)):
                        # b_val: [B, E, K] -> sum over K -> [B, E]
                        if b_val.numel() > 0:
                            edge_strength = b_val.abs().sum(dim=-1) # [B, E]
                            lag_sum = b_val.abs().sum(dim=0).detach().cpu().numpy() # [E, K]
                            
                            src, dst = edge_idx[0], edge_idx[1] # src -> dst
                            src_np = src.detach().cpu().numpy()
                            dst_np = dst.detach().cpu().numpy()
                            
                            flat_idx = src * N + dst # [E]
                            flat_idx = flat_idx.view(1, -1).expand(current_batch_size, -1) # [B, E]
                            
                            influence_batch.view(current_batch_size, -1).scatter_add_(1, flat_idx, edge_strength)

                            if lag_accum_flat is not None:
                                flat_idx_1d = (src * N + dst).to(torch.long) # [E]
                                idx_expand = flat_idx_1d.view(-1, 1).expand(-1, batch_K) # [E, K]
                                lag_accum_flat.scatter_add_(0, idx_expand, b_val.abs().sum(dim=0))

                            if topo_adj is not None:
                                base_mask_np = (topo_adj_np[src_np, dst_np] > 0)
                                base_mask = torch.from_numpy(base_mask_np).to(device)
                                if base_mask.any():
                                    base_flat = (src[base_mask] * N + dst[base_mask]).view(1, -1).expand(current_batch_size, -1)
                                    influence_base_batch.view(current_batch_size, -1).scatter_add_(1, base_flat, edge_strength[:, base_mask])
                                bypass_mask = ~base_mask
                                if bypass_mask.any():
                                    bypass_flat = (src[bypass_mask] * N + dst[bypass_mask]).view(1, -1).expand(current_batch_size, -1)
                                    influence_bypass_batch.view(current_batch_size, -1).scatter_add_(1, bypass_flat, edge_strength[:, bypass_mask])

                                K = lag_sum.shape[1]
                                for e_i in range(lag_sum.shape[0]):
                                    k = (int(src_np[e_i]), int(dst_np[e_i]))
                                    if base_mask_np[e_i]:
                                        if k not in base_edge_lag_sum:
                                            base_edge_lag_sum[k] = np.zeros(K, dtype=np.float64)
                                            base_edge_count[k] = 0.0
                                        base_edge_lag_sum[k] += lag_sum[e_i]
                                        base_edge_count[k] += float(current_batch_size)
                                    else:
                                        if k not in bypass_edge_lag_sum:
                                            bypass_edge_lag_sum[k] = np.zeros(K, dtype=np.float64)
                                            bypass_edge_count[k] = 0.0
                                        bypass_edge_lag_sum[k] += lag_sum[e_i]
                                        bypass_edge_count[k] += float(current_batch_size)
                                    
                    # Average over time steps
                    if len(B_causal) > 0:
                        influence_batch = influence_batch / len(B_causal)
                        influence_base_batch = influence_base_batch / len(B_causal)
                        influence_bypass_batch = influence_bypass_batch / len(B_causal)
                        if lag_accum_flat is not None:
                            lag_accum_flat = lag_accum_flat / len(B_causal)
            else:
                raise RuntimeError("Unsupported B_causal format. Expected list output from SparseCSLModule.")

            current_sum = influence_batch.sum(dim=0).cpu().numpy() # [N, N]
            current_base_sum = influence_base_batch.sum(dim=0).cpu().numpy() if isinstance(B_causal, list) else None
            current_bypass_sum = influence_bypass_batch.sum(dim=0).cpu().numpy() if isinstance(B_causal, list) else None
            
            if isinstance(B_causal, list) and len(B_causal) > 0 and lag_accum_flat is not None:
                current_lag_sum = lag_accum_flat.view(N, N, -1).cpu().numpy()
                if avg_lag_matrix is None:
                    avg_lag_matrix = current_lag_sum
                else:
                    avg_lag_matrix += current_lag_sum

            if avg_causal_matrix is None:
                avg_causal_matrix = current_sum
            else:
                avg_causal_matrix += current_sum

            if current_base_sum is not None:
                if avg_base_causal_matrix is None:
                    avg_base_causal_matrix = current_base_sum
                else:
                    avg_base_causal_matrix += current_base_sum

            if current_bypass_sum is not None:
                if avg_bypass_causal_matrix is None:
                    avg_bypass_causal_matrix = current_bypass_sum
                else:
                    avg_bypass_causal_matrix += current_bypass_sum
            
            total_samples += influence_batch.shape[0]

            batch_count += 1
            
            # Limit analysis batches
            if limit is not None and batch_count >= limit:
                print(f"Reached limit of {limit} batches. Stopping analysis.")
                break

    # 3. Data Aggregation and Processing
    if total_samples <= 0 or avg_causal_matrix is None:
        print("Warning: No samples analyzed. Skipping post-processing.")
        return

    # Average Causal Matrix
    avg_causal_matrix /= total_samples
    if avg_base_causal_matrix is not None:
        avg_base_causal_matrix /= total_samples
    if avg_bypass_causal_matrix is not None:
        avg_bypass_causal_matrix /= total_samples
    if avg_lag_matrix is not None:
        avg_lag_matrix /= total_samples

    def _write_edge_lag_profile(edge_lag_sum, edge_count, out_name):
        if not edge_lag_sum:
            return
        keys = list(edge_lag_sum.keys())
        K = len(next(iter(edge_lag_sum.values())))
        denom_total = float(total_samples * config.t_in) if total_samples > 0 else 0.0
        out_path = os.path.join(dir_topology, out_name)
        with open(out_path, "w", encoding="utf-8") as f:
            header = ["src_id", "dst_id", "count", "presence_ratio"] + [f"lag_{k}" for k in range(K)]
            f.write(",".join(header) + "\n")
            for (src_i, dst_i) in keys:
                cnt = float(edge_count.get((src_i, dst_i), 0.0))
                ratio = (cnt / denom_total) if denom_total > 0 else 0.0
                mean_lag = edge_lag_sum[(src_i, dst_i)] / (cnt if cnt > 0 else 1.0)
                src_id = str(station_ids[src_i])
                dst_id = str(station_ids[dst_i])
                row = [src_id, dst_id, f"{cnt:.0f}", f"{ratio:.6f}"] + [f"{x:.6f}" for x in mean_lag.tolist()]
                f.write(",".join(row) + "\n")

    _write_edge_lag_profile(base_edge_lag_sum, base_edge_count, "base_edge_lag_profile.csv")
    _write_edge_lag_profile(bypass_edge_lag_sum, bypass_edge_count, "bypass_edge_lag_profile.csv")

    def _write_lag_distribution(edge_lag_sum: Dict[Any, np.ndarray], out_csv: str) -> None:
        if not edge_lag_sum:
            return
        k_count = len(next(iter(edge_lag_sum.values())))
        total = np.zeros(k_count, dtype=np.float64)
        for values in edge_lag_sum.values():
            total += values
        denom = float(total_samples * config.t_in) if total_samples > 0 else 1.0
        avg = total / (denom if denom > 0 else 1.0)
        out_path = os.path.join(dir_topology, out_csv)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("lag,value\n")
            for k in range(k_count):
                f.write(f"{k},{avg[k]:.8f}\n")

    _write_lag_distribution(base_edge_lag_sum, "base_lag_distribution.csv")
    _write_lag_distribution(bypass_edge_lag_sum, "bypass_lag_distribution.csv")

    base_bypass_summary = None
    if avg_base_causal_matrix is not None and avg_bypass_causal_matrix is not None:
        base_abs_sum = float(np.abs(avg_base_causal_matrix).sum())
        bypass_abs_sum = float(np.abs(avg_bypass_causal_matrix).sum())
        total_abs_sum = base_abs_sum + bypass_abs_sum
        base_edge_nnz = int(np.count_nonzero(avg_base_causal_matrix))
        bypass_edge_nnz = int(np.count_nonzero(avg_bypass_causal_matrix))
        total_edge_nnz = base_edge_nnz + bypass_edge_nnz
        base_bypass_summary = {
            "base_edge_count": base_edge_nnz,
            "bypass_edge_count": bypass_edge_nnz,
            "base_edge_ratio": (base_edge_nnz / total_edge_nnz) if total_edge_nnz > 0 else None,
            "bypass_edge_ratio": (bypass_edge_nnz / total_edge_nnz) if total_edge_nnz > 0 else None,
            "base_weight_sum": base_abs_sum,
            "bypass_weight_sum": bypass_abs_sum,
            "base_weight_ratio": (base_abs_sum / total_abs_sum) if total_abs_sum > 0 else None,
            "bypass_weight_ratio": (bypass_abs_sum / total_abs_sum) if total_abs_sum > 0 else None
        }
        try:
            with open(os.path.join(dir_topology, "base_bypass_summary.json"), "w", encoding="utf-8") as f:
                json.dump(base_bypass_summary, f, indent=2)
        except Exception as e:
            print(f"Warning: Failed to save base_bypass_summary.json: {e}")
        print("\n=== Base vs Bypass Summary (Aggregated) ===")
        print(f"Edges: base={base_edge_nnz}, bypass={bypass_edge_nnz}, "
              f"base_ratio={_fmt_ratio(base_bypass_summary['base_edge_ratio'])}, bypass_ratio={_fmt_ratio(base_bypass_summary['bypass_edge_ratio'])}")
        print(f"Weights(|w| sum): base={base_abs_sum:.6f}, bypass={bypass_abs_sum:.6f}, "
              f"base_ratio={_fmt_ratio(base_bypass_summary['base_weight_ratio'])}, bypass_ratio={_fmt_ratio(base_bypass_summary['bypass_weight_ratio'])}")
    
    np.fill_diagonal(avg_causal_matrix, 0)
    if avg_base_causal_matrix is not None:
        np.fill_diagonal(avg_base_causal_matrix, 0)
    if avg_bypass_causal_matrix is not None:
        np.fill_diagonal(avg_bypass_causal_matrix, 0)

    _save_matrix_csv(avg_causal_matrix, station_ids, station_ids, os.path.join(dir_matrices, "global_causal_matrix.csv"))
    if avg_base_causal_matrix is not None:
        _save_matrix_csv(
            avg_base_causal_matrix,
            station_ids,
            station_ids,
            os.path.join(dir_matrices, "global_causal_matrix_base.csv"),
        )
    if avg_bypass_causal_matrix is not None:
        _save_matrix_csv(
            avg_bypass_causal_matrix,
            station_ids,
            station_ids,
            os.path.join(dir_matrices, "global_causal_matrix_bypass.csv"),
        )

    _write_analysis_report(
        report_path=os.path.join(dir_appendix, "analysis_report.txt"),
        avg_causal_matrix=avg_causal_matrix,
        station_ids=station_ids,
        base_bypass_summary=base_bypass_summary,
        fmt_ratio=_fmt_ratio,
    )

    print(f"Graph-structure export completed. Check results in '{output_dir}'")


def _default_output_dir(experiment_dir: str, data_scope: str) -> str:
    """Keep test/full structure exports separate while preserving the historical layout."""
    return os.path.join(experiment_dir, "analysis" if data_scope == "test" else "analysis_full")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Pure graph-structure export for test/full data scopes"
    )
    parser.add_argument('--checkpoint', type=str, default=None, help='Model checkpoint path')
    parser.add_argument(
        '--output_dir',
        type=str,
        default=None,
        help='Output directory (default: analysis for test scope, analysis_full for full scope)',
    )
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='Device to use')
    parser.add_argument('--batch_size', type=int, default=1, help='Batch size (default: 1 for detailed analysis)')
    parser.add_argument('--limit', type=int, default=None, help='Limit number of batches to analyze')
    parser.add_argument('--top_k_edges', type=int, default=0, help='Deprecated; kept for CLI compatibility and ignored')
    parser.add_argument('--data_scope', type=str, default='test', choices=['test', 'full'],
                        help='Shared structure-analysis input scope: test or full')
    parser.add_argument('--structure_only', action='store_true',
                        help='Deprecated; analyze.py now always exports structure only')
    parser.add_argument('--skip_dynamic_graphs', action='store_true',
                        help='Deprecated; analyze.py no longer renders visual outputs')
    parser.add_argument('--skip_lag_graphs', action='store_true',
                        help='Deprecated; analyze.py no longer renders visual outputs')
    parser.add_argument('--skip_time_series', action='store_true',
                        help='Deprecated; analyze.py no longer renders visual outputs')
    parser.add_argument(
        '--allow_direction_warning',
        action='store_true',
        help='Deprecated; kept for CLI compatibility and ignored'
    )
    args = parser.parse_args()

    ignored_flags = []
    if args.top_k_edges:
        ignored_flags.append("--top_k_edges")
    if args.structure_only:
        ignored_flags.append("--structure_only")
    if args.skip_dynamic_graphs:
        ignored_flags.append("--skip_dynamic_graphs")
    if args.skip_lag_graphs:
        ignored_flags.append("--skip_lag_graphs")
    if args.skip_time_series:
        ignored_flags.append("--skip_time_series")
    if args.allow_direction_warning:
        ignored_flags.append("--allow_direction_warning")
    if ignored_flags:
        print(
            "Ignoring deprecated visualization-related flags in analyze.py: "
            + ", ".join(ignored_flags)
        )


    checkpoint_path = args.checkpoint if args.checkpoint else EXPLICIT_CHECKPOINT
    
    if checkpoint_path is None:
        print("Error: Checkpoint path must be provided via --checkpoint or EXPLICIT_CHECKPOINT variable in code.")
        print("Example usage: python analyze.py --checkpoint experiments/2024.../checkpoints/best_model.pth")
        return
        
    print(f"Using checkpoint: {checkpoint_path}")
    
    # Prefer CUDA
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    ckpt_dir = os.path.dirname(os.path.abspath(checkpoint_path))
    exp_dir = os.path.dirname(ckpt_dir) if os.path.basename(ckpt_dir) == 'checkpoints' else ckpt_dir

    if args.output_dir is None:
        args.output_dir = _default_output_dir(exp_dir, args.data_scope)
            
    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    print("Loading data...")
    config, split_manifest, _ = load_experiment_state(checkpoint_path=checkpoint_path)
    config.eval_batch_size = args.batch_size
    config.analyze_batch_size = args.batch_size
    config.device = args.device
    config.num_workers = 0

    analysis_loader = build_analysis_loader(
        config=config,
        split_manifest=split_manifest,
        batch_size=int(args.batch_size),
        data_scope=args.data_scope,
    )
    try:
        processor = get_processor(analysis_loader)
        if processor is not None:
            cache_path = processor._get_cache_path()
            print(f"Using dataset cache: {cache_path}")
        print(f"Dataset dims: Tin{config.t_in} Tout{config.t_out} O{config.o} M{config.m} N{config.n} Nmax{config.n_max}")
    except Exception as e:
        print(f"Warning: Failed to report dataset cache info: {e}")

    # Load model
    print(f"Loading model from {checkpoint_path}...")
    model = load_model(checkpoint_path, device, test_loader=analysis_loader, config=config)

    run_structure_analysis(
        model,
        analysis_loader,
        args.output_dir,
        device,
        limit=args.limit,
        config=config,
    )


if __name__ == '__main__':
    main()
