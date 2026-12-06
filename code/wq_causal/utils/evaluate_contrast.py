import json
import os
import sys
from typing import Any, Optional

import numpy as np
import torch

EXPLICIT_CHECKPOINT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 
    "..", "..", "experiments_contrast", "20260413_182303_nocausal", "nocausal", "checkpoints", "best_model.pth"
)

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from wq_causal.data import create_dataloaders
from wq_causal.models.nocausal_transformer import NoCausalTransformerModel
from wq_causal.utils.evaluate import evaluate_model
from wq_causal.utils.experiment import get_processor, load_experiment_state, unwrap_dataset


def _infer_use_future_covars(exp_dir: str, explicit_flag: Optional[bool]) -> bool:
    if explicit_flag is not None:
        return bool(explicit_flag)
    root_dir = os.path.dirname(exp_dir)
    run_config_path = os.path.join(root_dir, "run_config.json")
    if os.path.exists(run_config_path):
        try:
            with open(run_config_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            return bool(payload.get("args", {}).get("use_future_covars", False))
        except Exception:
            pass
    return False


def _load_norm_params(test_loader, config):
    dataset = unwrap_dataset(test_loader)
    processor = getattr(dataset, "processor", None)
    if processor is not None:
        try:
            cache_path = processor._get_cache_path()
            cache_base = os.path.basename(cache_path)
            norm_base = cache_base.replace("dataset_cache_", "norm_params_")
            processed_dir = getattr(getattr(processor, "config", None), "processed_data_dir", None) or config.processed_data_dir
            norm_path = os.path.join(processed_dir, norm_base)
            if os.path.exists(norm_path):
                return torch.load(norm_path, map_location="cpu"), norm_path
        except Exception:
            pass
    if hasattr(dataset, "norm_params"):
        return dataset.norm_params, "dataset.norm_params"
    return None, "none"


def _convert(o: Any):
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, (np.floating, float, np.float32, np.float64)):
        return float(o)
    if isinstance(o, (np.ndarray, torch.Tensor)):
        if isinstance(o, torch.Tensor):
            o = o.cpu().detach().numpy()
        return o.tolist()
    if hasattr(o, "item"):
        return o.item()
    return str(o)


def load_nocausal_model(checkpoint_path: str, device: torch.device, use_future_covars: bool):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config, _, exp_dir = load_experiment_state(checkpoint_path=checkpoint_path, checkpoint_config=checkpoint.get("config", None))
    model = NoCausalTransformerModel(
        config,
        use_only_history_and_geo=not bool(use_future_covars),
    )
    state = checkpoint.get("model_state", None)
    if state is None:
        state = checkpoint.get("model_state_dict", None)
    if state is None:
        raise KeyError("Checkpoint missing model_state/model_state_dict")
    model.load_state_dict(state, strict=bool(config.strict_checkpoint_loading))
    model = model.to(device)
    model.eval()
    return model, config, exp_dir


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate NoCausal contrast model")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use_future_covars", dest="use_future_covars", action="store_true")
    parser.add_argument("--no_future_covars", dest="use_future_covars", action="store_false")
    parser.set_defaults(use_future_covars=None)
    args = parser.parse_args()

    checkpoint_path = args.checkpoint if args.checkpoint else EXPLICIT_CHECKPOINT
    if checkpoint_path is None:
        print("Error: Checkpoint path must be provided.")
        return
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        return

    device = torch.device(args.device)
    print("Loading checkpoint...")
    _, config, exp_dir = None, None, None
    model, config, exp_dir = load_nocausal_model(
        checkpoint_path,
        device=device,
        use_future_covars=_infer_use_future_covars(os.path.dirname(os.path.dirname(checkpoint_path)), args.use_future_covars),
    )
    config.device = args.device
    config.eval_batch_size = int(args.batch_size)
    config.num_workers = 0

    print("Loading data...")
    _, split_manifest, _ = load_experiment_state(exp_dir=exp_dir)
    _, _, test_loader = create_dataloaders(config, split_spec=split_manifest)
    try:
        processor = get_processor(test_loader)
        if processor is not None:
            print(f"Using dataset cache: {processor._get_cache_path()}")
        print(f"Dataset dims: Tin{config.t_in} Tout{config.t_out} O{config.o} M{config.m} N{config.n} Nmax{config.n_max}")
    except Exception as e:
        print(f"Warning: Failed to report dataset cache info: {e}")

    norm_params, norm_source = _load_norm_params(test_loader, config)
    print(f"Using device: {device}")
    print(f"Normalization params source: {norm_source}")
    print("Evaluating model...")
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

    res_path = os.path.join(exp_dir, "evaluation_results.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=_convert)
    print(f"\nDetailed results saved to {res_path}")


if __name__ == "__main__":
    main()
