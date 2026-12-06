"""Train both HydroCD stages on a deterministic synthetic three-station network."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))

from wq_causal import AppConfig, HydroCDModel, Trainer
from wq_causal.data import DataProcessor, WaterQualityDataset

EXTRACTOR = ROOT / "code/0511_ana/06_causal_attribution/06.6_extract_ulr_decomposition.py"


def load_extractor():
    spec = importlib.util.spec_from_file_location("paper_extractor", EXTRACTOR)
    module = importlib.util.module_from_spec(spec)
    # The preserved script adds its former project path; keep this package first.
    original_paths = sys.path.copy()
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = original_paths
    return module


def synthetic_dataset(directory):
    config = AppConfig(
        data_dir=str(directory), target_variables=["IMN", "NH_N"], history_covariates=[],
        future_covariates=[], t_in=8, t_out=2, k_max=3, n_max=3, o=2, m=0, n=0,
        d_model=24, d_ff=32, r=1, h_m=2, device="cpu", train_batch_size=4,
        use_gradient_checkpointing=False, pin_memory=False, accumulation_steps=1,
    )
    processor = DataProcessor(config)
    processor.timestamps = list(pd.date_range("2001-01-01", periods=48, freq="4h"))
    processor.station_ids = [1, 2, 3]
    t = torch.arange(48.0)[:, None]
    station = torch.arange(3.0)[None, :]
    pulse = torch.exp(-((t - (25 + station * 2)) / 4) ** 2)
    processor.wq_tensor = torch.stack([
        2 + station * .5 + torch.sin((t - station) / 3) + 4 * pulse,
        .4 + station * .2 + .1 * torch.cos(t / 5) + 2 * pulse,
    ], dim=-1)
    processor.wq_mask = torch.ones(48, 3, dtype=torch.bool)
    processor.wq_mask[15:17, 1] = False
    processor.avail_tensor = torch.ones_like(processor.wq_mask)
    processor.time_feat_tensor = torch.zeros(48, config.time_feature_dim)
    processor.geo_embeddings = torch.linspace(0, 1, config.n_max * config.d_geo).reshape(3, 5)
    config.start_tm = str(processor.timestamps[0])
    config.end_tm = str(processor.timestamps[-1])
    Path(config.processed_data_dir).mkdir()
    train_samples = 26
    train_end = train_samples - 1 + config.t_in + config.t_out
    expected_means = processor.wq_tensor[:train_end][processor.wq_mask[:train_end]].mean(dim=0)
    processor.apply_normalization(train_ts_end_idx=train_end)
    torch.testing.assert_close(processor.norm_params["target_mean"], expected_means)
    assert tuple(processor.norm_params["target_std"].shape) == (2,)
    return WaterQualityDataset(processor), train_samples


def run_demo():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    extractor = load_extractor()
    with TemporaryDirectory(prefix="hydrocd_synthetic_") as directory:
        dataset, train_samples = synthetic_dataset(Path(directory))
        config = dataset.config
        train = DataLoader(Subset(dataset, range(train_samples)), batch_size=4)
        validation = DataLoader(Subset(dataset, range(train_samples, train_samples + 6)), batch_size=4)
        test = DataLoader(Subset(dataset, range(train_samples + 6, len(dataset))), batch_size=4)
        topology = torch.tensor([[0., 1., 0.], [0., 0., 1.], [0., 0., 0.]])
        model = HydroCDModel(config, topology, topology * 15, topology * 2)
        trainer = Trainer(config, model, train, validation, test, device=torch.device("cpu"))
        trainer.train_stage1(n_epochs=1)
        structure = {name: value.clone() for name, value in model.csl.state_dict().items()}
        trainer.train_stage2(n_epochs=1)
        assert all(torch.equal(value, model.csl.state_dict()[name]) for name, value in structure.items())
        model.eval()
        with torch.inference_mode():
            batch = extractor.unsqueeze_batch(dataset[train_samples])
            prediction = model(batch, stage="stage2")
            quantiles = prediction["Y_pred"]
            assert list(quantiles.shape) == [1, 2, 3, 2, 3]
            assert bool(torch.isfinite(quantiles).all())
            assert bool((torch.diff(quantiles, dim=-1) >= 0).all())
            pieces = extractor.compute_ul_components(
                prediction["Z_h"], batch["masks_h"], prediction["B_causal"],
                prediction["edge_indices"], prediction["delta_0"], config.o,
            )
            row = pd.Series({"station_id_str": "3", "variable_str": "NH_N", "sample_idx": train_samples,
                             "event_ts": dataset.processor.timestamps[train_samples + config.t_in - 1]})
            onset = extractor.extract_event_ulr_from_precomputed(
                row, dataset, batch, prediction, pieces, {"3": 2}, {"NH_N": 1}, torch.device("cpu"))
        shares = {key: onset[f"{key.lower()}_share_pos"] for key in "LUR"}
        assert math.isclose(sum(shares.values()), 1.)
        return {"stage1_validation_loss": trainer.history["stage1_val_loss"][0],
                "stage2_validation_loss": trainer.history["stage2_val_loss"][0],
                "frozen_csl_tensors": len(structure), "quantile_shape": list(quantiles.shape),
                "synthetic_event_support": shares, "synthetic_train_window_samples": train_samples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    args = parser.parse_args()
    result = json.dumps(run_demo(), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)
