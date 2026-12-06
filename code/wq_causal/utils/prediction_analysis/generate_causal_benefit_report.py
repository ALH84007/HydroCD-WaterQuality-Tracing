from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.gridspec import GridSpec

try:
    import torch
except Exception:
    torch = None


current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    from wq_causal.config import AppConfig
    from wq_causal.data import create_dataloaders
    from wq_causal.models.hydrocd import HydroCDModel
    from wq_causal.utils.evaluate import denormalize_batch
    from wq_causal.utils.analysis_paths import benefit_report_dir
    from wq_causal.utils.experiment import get_processor, load_experiment_state, unwrap_dataset
except Exception:
    AppConfig = None
    create_dataloaders = None
    HydroCDModel = Any
    denormalize_batch = None
    benefit_report_dir = None
    get_processor = None
    load_experiment_state = None
    unwrap_dataset = None


DEFAULT_CAUSAL_EVAL = r"experiments\20260330_052703\evaluation_results.json"
DEFAULT_CAUSAL_CKPT = r"experiments\20260330_052703\checkpoints\best_model.pth"
DEFAULT_BASELINE_EVAL = (
    r"experiments_contrast\20260413_182303_nocausal\nocausal\evaluation_results.json"
)
DEFAULT_BASELINE_CKPT = (
    r"experiments_contrast\20260413_182303_nocausal\nocausal\checkpoints\best_model.pth"
)
DEFAULT_OUTPUT_DIR = r"experiments\20260330_052703\analysis\10_benefit\causal_benefit_report"
HIGHER_BETTER_METRICS = {
    "r2",
    "nse",
    "picp_80",
    "normalized_r2",
    "normalized_nse",
    "normalized_picp_80",
}
PRIMARY_METRIC_ORDER = ["mae", "rmse", "smape", "r2"]
GLOBAL_METRIC_ORDER = ["mae", "rmse", "smape", "r2", "normalized_mae", "normalized_rmse", "normalized_smape", "normalized_r2"]
VARIABLE_ORDER = ["TEM", "PH", "DO", "CON", "NTU", "IMN", "NH_N", "TP", "TN"]


def _read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: str, payload: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _infer_experiment_dir_from_eval(eval_path: str) -> str:
    return os.path.dirname(os.path.abspath(eval_path))


def _safe_float(x: Any) -> float:
    try:
        y = float(x)
    except Exception:
        return float("nan")
    if math.isfinite(y):
        return y
    return float("nan")


def _metric_higher_better(metric: str) -> bool:
    return metric in HIGHER_BETTER_METRICS or metric.endswith("r2") or metric.endswith("nse") or metric.endswith("picp_80")


def _benefit_gain(metric: str, causal: float, baseline: float) -> float:
    c = _safe_float(causal)
    b = _safe_float(baseline)
    if _metric_higher_better(metric):
        return c - b
    return b - c


def _benefit_percent(metric: str, causal: float, baseline: float, eps: float = 1e-12) -> float:
    gain = _benefit_gain(metric, causal, baseline)
    denom = max(abs(_safe_float(baseline)), eps)
    return 100.0 * gain / denom


def _metric_key(payload: Dict[str, Any], preferred: str, legacy: str) -> str:
    if preferred in payload:
        return preferred
    if legacy in payload:
        return legacy
    raise KeyError(f"Missing metric key: {preferred} / {legacy}")


def _load_station_ids(checkpoint_path: str) -> List[int]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    return [int(x) for x in checkpoint.get("station_ids", [])]


def _load_station_info(config: Optional[AppConfig] = None) -> pd.DataFrame:
    cfg = config or AppConfig()
    info = pd.read_csv(cfg.stations_info_file)
    info["station_id"] = info["station_id"].astype(int)
    return info


def _mean_rows(values: Sequence[Sequence[float]]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    return arr.mean(axis=1)


def _basin_ids_from_eval(payload: Dict[str, Any]) -> List[str]:
    basin_ids = []
    pattern = re.compile(r"^basin_(H\d+)_mae$")
    for key in payload.keys():
        match = pattern.match(key)
        if match:
            basin_ids.append(match.group(1))
    return sorted(set(basin_ids))


def _station_gain_frame(
    causal_eval: Dict[str, Any],
    baseline_eval: Dict[str, Any],
    causal_ckpt: str,
    baseline_ckpt: str,
    station_info: pd.DataFrame,
) -> pd.DataFrame:
    causal_ids = _load_station_ids(causal_ckpt)
    baseline_ids = _load_station_ids(baseline_ckpt)
    if causal_ids != baseline_ids:
        raise ValueError("station_ids between causal and baseline checkpoints are not aligned")

    rows: Dict[str, Any] = {"station_id": causal_ids}
    for metric in ("mae", "rmse", "smape"):
        c = np.asarray(causal_eval[f"per_node_{metric}"], dtype=np.float64)
        b = np.asarray(baseline_eval[f"per_node_{metric}"], dtype=np.float64)
        rows[f"causal_{metric}_mean"] = c.mean(axis=1)
        rows[f"baseline_{metric}_mean"] = b.mean(axis=1)
        rows[f"gain_{metric}_mean"] = b.mean(axis=1) - c.mean(axis=1)

    for metric, pref, legacy in (
        ("normalized_mae", "normalized_per_node_mae", "_normalizedper_node_mae"),
        ("normalized_rmse", "normalized_per_node_rmse", "_normalizedper_node_rmse"),
        ("normalized_smape", "normalized_per_node_smape", "_normalizedper_node_smape"),
    ):
        ck = _metric_key(causal_eval, pref, legacy)
        bk = _metric_key(baseline_eval, pref, legacy)
        c = np.asarray(causal_eval[ck], dtype=np.float64)
        b = np.asarray(baseline_eval[bk], dtype=np.float64)
        rows[f"causal_{metric}_mean"] = c.mean(axis=1)
        rows[f"baseline_{metric}_mean"] = b.mean(axis=1)
        rows[f"gain_{metric}_mean"] = b.mean(axis=1) - c.mean(axis=1)

    df = pd.DataFrame(rows)
    df = df.merge(station_info, on="station_id", how="left")
    df["benefit_station_raw"] = (df["gain_mae_mean"] > 0.0) & (df["gain_rmse_mean"] > 0.0)
    df["benefit_station_norm"] = (df["gain_normalized_mae_mean"] > 0.0) & (
        df["gain_normalized_rmse_mean"] > 0.0
    )
    return df


def _station_variable_gain_frame(
    causal_eval: Dict[str, Any],
    baseline_eval: Dict[str, Any],
    station_ids: Sequence[int],
    variables: Sequence[str],
    station_info: pd.DataFrame,
) -> pd.DataFrame:
    frames = []
    for metric in ("mae", "rmse", "smape"):
        c = np.asarray(causal_eval[f"per_node_{metric}"], dtype=np.float64)
        b = np.asarray(baseline_eval[f"per_node_{metric}"], dtype=np.float64)
        gain = b - c
        part = pd.DataFrame(gain, columns=[f"gain_{metric}" for _ in variables])
        part["station_id"] = list(station_ids)
        part = part.melt(id_vars=["station_id"], value_name="gain")
        part["metric"] = metric
        part["variable"] = np.tile(list(variables), len(station_ids))
        part = part[["station_id", "metric", "variable", "gain"]]
        frames.append(part)
    out = pd.concat(frames, ignore_index=True)
    out = out.merge(station_info, on="station_id", how="left")
    out["benefit"] = out["gain"] > 0.0
    return out


def _overall_metric_table(causal_eval: Dict[str, Any], baseline_eval: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for metric in (
        "mae",
        "rmse",
        "smape",
        "r2",
        "nse",
        "picp_80",
        "mpiw_80",
        "normalized_mae",
        "normalized_rmse",
        "normalized_smape",
        "normalized_r2",
        "normalized_nse",
        "normalized_picp_80",
        "normalized_mpiw_80",
    ):
        if metric not in causal_eval or metric not in baseline_eval:
            continue
        c = _safe_float(causal_eval[metric])
        b = _safe_float(baseline_eval[metric])
        higher_better = metric.endswith("r2") or metric.endswith("nse") or metric.endswith("picp_80")
        better = "causal" if ((c > b) if higher_better else (c < b)) else "baseline"
        rows.append(
            {
                "metric": metric,
                "causal": c,
                "baseline": b,
                "delta_causal_minus_baseline": c - b,
                "better": better,
            }
        )
    return pd.DataFrame(rows)


def _per_variable_metric_table(
    causal_eval: Dict[str, Any],
    baseline_eval: Dict[str, Any],
    variables: Sequence[str],
) -> pd.DataFrame:
    rows = []
    for metric in ("mae", "rmse", "smape", "r2"):
        ck = f"per_variable_{metric}"
        for var in variables:
            c = _safe_float(causal_eval[ck][var])
            b = _safe_float(baseline_eval[ck][var])
            higher_better = metric == "r2"
            better = "causal" if ((c > b) if higher_better else (c < b)) else "baseline"
            rows.append(
                {
                    "metric": metric,
                    "variable": var,
                    "causal": c,
                    "baseline": b,
                    "delta_causal_minus_baseline": c - b,
                    "better": better,
                }
            )
    return pd.DataFrame(rows)


def _per_basin_metric_table(
    causal_eval: Dict[str, Any],
    baseline_eval: Dict[str, Any],
    basin_ids: Sequence[str],
) -> pd.DataFrame:
    rows = []
    for basin in basin_ids:
        for metric in ("mae", "rmse", "smape", "r2"):
            key = f"basin_{basin}_{metric}"
            if key not in causal_eval or key not in baseline_eval:
                continue
            c = _safe_float(causal_eval[key])
            b = _safe_float(baseline_eval[key])
            higher_better = metric == "r2"
            better = "causal" if ((c > b) if higher_better else (c < b)) else "baseline"
            rows.append(
                {
                    "basin_id": basin,
                    "metric": metric,
                    "causal": c,
                    "baseline": b,
                    "delta_causal_minus_baseline": c - b,
                    "better": better,
                    "station_count": int(causal_eval.get(f"basin_{basin}_count", 0)),
                    "valid_points": int(causal_eval.get(f"basin_{basin}_valid_points", 0)),
                }
            )
    return pd.DataFrame(rows)


def _per_basin_variable_metric_table(
    causal_eval: Dict[str, Any],
    baseline_eval: Dict[str, Any],
    basin_ids: Sequence[str],
    variables: Sequence[str],
) -> pd.DataFrame:
    rows = []
    for basin in basin_ids:
        for metric in ("mae", "rmse", "smape", "r2"):
            key = f"basin_{basin}_per_variable_{metric}"
            if key not in causal_eval or key not in baseline_eval:
                continue
            for var in variables:
                c = _safe_float(causal_eval[key][var])
                b = _safe_float(baseline_eval[key][var])
                higher_better = metric == "r2"
                better = "causal" if ((c > b) if higher_better else (c < b)) else "baseline"
                rows.append(
                    {
                        "basin_id": basin,
                        "metric": metric,
                        "variable": var,
                        "causal": c,
                        "baseline": b,
                        "delta_causal_minus_baseline": c - b,
                        "better": better,
                    }
                )
    return pd.DataFrame(rows)


def _feature_group_summary(
    station_gain_df: pd.DataFrame,
    group_col: str,
    min_count: int = 1,
) -> pd.DataFrame:
    grouped = (
        station_gain_df.groupby(group_col, dropna=False)
        .agg(
            station_count=("station_id", "count"),
            benefit_station_count=("benefit_station_norm", "sum"),
            avg_gain_normalized_mae=("gain_normalized_mae_mean", "mean"),
            median_gain_normalized_mae=("gain_normalized_mae_mean", "median"),
            avg_gain_normalized_rmse=("gain_normalized_rmse_mean", "mean"),
            median_gain_normalized_rmse=("gain_normalized_rmse_mean", "median"),
        )
        .reset_index()
    )
    grouped["benefit_station_ratio"] = grouped["benefit_station_count"] / grouped["station_count"]
    grouped = grouped[grouped["station_count"] >= int(min_count)].copy()
    grouped = grouped.sort_values(
        ["avg_gain_normalized_mae", "benefit_station_ratio", "station_count"],
        ascending=[False, False, False],
    )
    return grouped


def _resolve_water_quality_class_path(config: AppConfig) -> str:
    path = str(config.water_quality_file)
    if os.path.exists(path):
        return path
    csv_path = os.path.splitext(path)[0] + ".csv"
    if os.path.exists(csv_path):
        return csv_path
    raise FileNotFoundError(f"Water quality file not found: {path} / {csv_path}")


def _water_quality_regime_from_class(dominant_class: Any) -> str:
    val = _safe_float(dominant_class)
    if not math.isfinite(val):
        return "Unknown"
    val = int(round(val))
    if val <= 2:
        return "I-II"
    if val == 3:
        return "III"
    if val <= 5:
        return "IV-V"
    return "Inferior V"


def _load_station_water_quality_class_summary(config: AppConfig) -> pd.DataFrame:
    path = _resolve_water_quality_class_path(config)
    if str(path).lower().endswith(".parquet"):
        wq = pd.read_parquet(path, columns=["station_id", "water_quality_class"])
    else:
        wq = pd.read_csv(path, usecols=["station_id", "water_quality_class"])
    wq["station_id"] = pd.to_numeric(wq["station_id"], errors="coerce")
    wq["water_quality_class"] = pd.to_numeric(wq["water_quality_class"], errors="coerce")
    wq = wq.dropna(subset=["station_id", "water_quality_class"]).copy()
    wq["station_id"] = wq["station_id"].astype(int)
    wq["water_quality_class"] = wq["water_quality_class"].round().astype(int)

    rows = []
    for station_id, group in wq.groupby("station_id", dropna=False):
        counts = (
            group["water_quality_class"]
            .value_counts()
            .rename_axis("class")
            .reset_index(name="count")
            .sort_values(["count", "class"], ascending=[False, True])
        )
        dominant_class = int(counts.iloc[0]["class"])
        rows.append(
            {
                "station_id": int(station_id),
                "wq_n_obs": int(len(group)),
                "dominant_water_quality_class": dominant_class,
                "dominant_water_quality_regime": _water_quality_regime_from_class(dominant_class),
                "dominant_class_share": float(counts.iloc[0]["count"] / len(group)),
                "mean_water_quality_class": float(group["water_quality_class"].mean()),
                "bad_ge_4_ratio": float((group["water_quality_class"] >= 4).mean()),
                "bad_ge_5_ratio": float((group["water_quality_class"] >= 5).mean()),
            }
        )
    return pd.DataFrame(rows)


def _water_quality_group_summary(
    station_gain_df: pd.DataFrame,
    group_col: str,
    min_count: int = 1,
) -> pd.DataFrame:
    grouped = (
        station_gain_df.groupby(group_col, dropna=False)
        .agg(
            station_count=("station_id", "count"),
            benefit_station_count_raw=("benefit_station_raw", "sum"),
            benefit_station_count_norm=("benefit_station_norm", "sum"),
            avg_gain_mae=("gain_mae_mean", "mean"),
            median_gain_mae=("gain_mae_mean", "median"),
            avg_gain_rmse=("gain_rmse_mean", "mean"),
            median_gain_rmse=("gain_rmse_mean", "median"),
            avg_gain_normalized_mae=("gain_normalized_mae_mean", "mean"),
            median_gain_normalized_mae=("gain_normalized_mae_mean", "median"),
            avg_gain_normalized_rmse=("gain_normalized_rmse_mean", "mean"),
            median_gain_normalized_rmse=("gain_normalized_rmse_mean", "median"),
            avg_mean_water_quality_class=("mean_water_quality_class", "mean"),
            avg_bad_ge_4_ratio=("bad_ge_4_ratio", "mean"),
            avg_bad_ge_5_ratio=("bad_ge_5_ratio", "mean"),
        )
        .reset_index()
    )
    grouped["benefit_station_ratio_raw"] = grouped["benefit_station_count_raw"] / grouped["station_count"]
    grouped["benefit_station_ratio_norm"] = grouped["benefit_station_count_norm"] / grouped["station_count"]
    grouped = grouped[grouped["station_count"] >= int(min_count)].copy()
    return grouped.sort_values(
        ["avg_gain_normalized_mae", "benefit_station_ratio_norm", "station_count"],
        ascending=[False, False, False],
    )


def _water_quality_basin_summary(
    station_gain_df: pd.DataFrame,
    grade_col: str = "dominant_water_quality_regime",
    min_count: int = 5,
) -> pd.DataFrame:
    grouped = (
        station_gain_df.groupby(["basin_id", "basin", grade_col], dropna=False)
        .agg(
            station_count=("station_id", "count"),
            benefit_station_count_raw=("benefit_station_raw", "sum"),
            benefit_station_count_norm=("benefit_station_norm", "sum"),
            avg_gain_mae=("gain_mae_mean", "mean"),
            avg_gain_rmse=("gain_rmse_mean", "mean"),
            avg_gain_normalized_mae=("gain_normalized_mae_mean", "mean"),
            avg_gain_normalized_rmse=("gain_normalized_rmse_mean", "mean"),
            avg_mean_water_quality_class=("mean_water_quality_class", "mean"),
            avg_bad_ge_4_ratio=("bad_ge_4_ratio", "mean"),
        )
        .reset_index()
    )
    grouped["benefit_station_ratio_raw"] = grouped["benefit_station_count_raw"] / grouped["station_count"]
    grouped["benefit_station_ratio_norm"] = grouped["benefit_station_count_norm"] / grouped["station_count"]
    grouped = grouped[grouped["station_count"] >= int(min_count)].copy()
    basin_order = _canonical_basin_order(grouped["basin_id"].astype(str).tolist())
    grouped["basin_id"] = pd.Categorical(grouped["basin_id"].astype(str), categories=basin_order, ordered=True)
    regime_order = ["I-II", "III", "IV-V", "Inferior V", "Unknown"]
    if grade_col in grouped.columns:
        grouped[grade_col] = pd.Categorical(grouped[grade_col].astype(str), categories=regime_order, ordered=True)
    return grouped.sort_values(["basin_id", grade_col, "station_count"]).reset_index(drop=True)


def _quantile_bin_summary(
    station_gain_df: pd.DataFrame,
    feature_col: str,
    q: int = 4,
) -> pd.DataFrame:
    df = station_gain_df[["station_id", feature_col, "gain_normalized_mae_mean", "gain_normalized_rmse_mean", "benefit_station_norm"]].copy()
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[feature_col])
    if df.empty:
        return pd.DataFrame()
    try:
        df["bin"] = pd.qcut(df[feature_col], q=q, duplicates="drop")
    except Exception:
        return pd.DataFrame()
    out = (
        df.groupby("bin", dropna=False, observed=False)
        .agg(
            station_count=("station_id", "count"),
            avg_gain_normalized_mae=("gain_normalized_mae_mean", "mean"),
            median_gain_normalized_mae=("gain_normalized_mae_mean", "median"),
            avg_gain_normalized_rmse=("gain_normalized_rmse_mean", "mean"),
            benefit_station_ratio=("benefit_station_norm", "mean"),
            feature_min=(feature_col, "min"),
            feature_max=(feature_col, "max"),
            feature_median=(feature_col, "median"),
        )
        .reset_index()
    )
    out["feature"] = feature_col
    return out


def _numeric_feature_correlation(station_gain_df: pd.DataFrame, feature_cols: Sequence[str]) -> pd.DataFrame:
    rows = []
    for col in feature_cols:
        df = station_gain_df[[col, "gain_normalized_mae_mean", "gain_normalized_rmse_mean", "benefit_station_norm"]].copy()
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        if len(df) < 5:
            continue
        rho_mae, p_mae = spearmanr(df[col], df["gain_normalized_mae_mean"])
        rho_rmse, p_rmse = spearmanr(df[col], df["gain_normalized_rmse_mean"])
        rho_benefit, p_benefit = spearmanr(df[col], df["benefit_station_norm"].astype(float))
        rows.append(
            {
                "feature": col,
                "n": int(len(df)),
                "spearman_r_gain_normalized_mae": _safe_float(rho_mae),
                "p_gain_normalized_mae": _safe_float(p_mae),
                "spearman_r_gain_normalized_rmse": _safe_float(rho_rmse),
                "p_gain_normalized_rmse": _safe_float(p_rmse),
                "spearman_r_benefit_station_norm": _safe_float(rho_benefit),
                "p_benefit_station_norm": _safe_float(p_benefit),
            }
        )
    return pd.DataFrame(rows).sort_values("p_gain_normalized_mae", ascending=True)


def _load_norm_params(test_loader: Any, config: AppConfig) -> Dict[str, Any]:
    dataset = unwrap_dataset(test_loader)
    processor = getattr(dataset, "processor", None)
    if processor is not None:
        cache_path = processor._get_cache_path()
        cache_base = os.path.basename(cache_path)
        norm_base = cache_base.replace("dataset_cache_", "norm_params_")
        norm_path = os.path.join(config.processed_data_dir, norm_base)
        if os.path.exists(norm_path):
            return torch.load(norm_path, map_location="cpu")
    if hasattr(dataset, "norm_params") and dataset.norm_params:
        return dataset.norm_params
    raise FileNotFoundError("Normalization parameters not found")


def _load_hydro_model(checkpoint_path: str, device: torch.device) -> Tuple[HydroCDModel, AppConfig, Any]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config, split_manifest, exp_dir = load_experiment_state(
        checkpoint_path=checkpoint_path, checkpoint_config=checkpoint.get("config", None)
    )
    config.device = str(device)
    config.eval_batch_size = int(getattr(config, "eval_batch_size", 4) or 4)
    config.num_workers = 0
    _, _, test_loader = create_dataloaders(config, split_spec=split_manifest)
    processor = get_processor(test_loader)
    if processor is None:
        raise RuntimeError("Failed to resolve processor from test loader")
    topology_matrix, distance_matrix, velocity_matrix = processor.get_matrices()
    model = HydroCDModel(
        config=config,
        topology_matrix=topology_matrix,
        distance_matrix=distance_matrix,
        velocity_matrix=velocity_matrix,
    )
    state = checkpoint.get("model_state", None) or checkpoint.get("model_state_dict", None)
    if state is None:
        raise KeyError("Checkpoint missing model_state/model_state_dict")
    model.load_state_dict(state, strict=bool(config.strict_checkpoint_loading))
    model = model.to(device)
    model.eval()
    return model, config, test_loader


def _history_reconstruction_analysis(
    checkpoint_path: str,
    station_info: pd.DataFrame,
    device: torch.device,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    model, config, test_loader = _load_hydro_model(checkpoint_path, device=device)
    norm_params = _load_norm_params(test_loader, config)
    station_ids = list(unwrap_dataset(test_loader).station_ids)
    n_nodes = len(station_ids)
    target_vars = list(config.target_variables)

    total_abs = 0.0
    total_sq = 0.0
    total_smape = 0.0
    total_count = 0.0

    var_abs = np.zeros(config.o, dtype=np.float64)
    var_sq = np.zeros(config.o, dtype=np.float64)
    var_smape = np.zeros(config.o, dtype=np.float64)
    var_count = np.zeros(config.o, dtype=np.float64)
    var_sum_y = np.zeros(config.o, dtype=np.float64)
    var_sum_y2 = np.zeros(config.o, dtype=np.float64)

    node_abs = np.zeros((n_nodes, config.o), dtype=np.float64)
    node_sq = np.zeros((n_nodes, config.o), dtype=np.float64)
    node_smape = np.zeros((n_nodes, config.o), dtype=np.float64)
    node_count = np.zeros((n_nodes, config.o), dtype=np.float64)
    node_sum_y = np.zeros((n_nodes, config.o), dtype=np.float64)
    node_sum_y2 = np.zeros((n_nodes, config.o), dtype=np.float64)

    with torch.inference_mode():
        for batch_idx, batch in enumerate(test_loader, start=1):
            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            out = model(batch, stage="stage1")
            x_base = out["X_base"]
            targets_h = batch["targets_h"]
            masks_h = batch["masks_h"]

            x_base = denormalize_batch(x_base, norm_params, device)
            targets_h = denormalize_batch(targets_h, norm_params, device)
            mask = masks_h.unsqueeze(-1).float()

            diff = x_base - targets_h
            abs_diff = (diff.abs() * mask).detach().cpu().numpy()
            sq_diff = ((diff ** 2) * mask).detach().cpu().numpy()
            target_np = targets_h.detach().cpu().numpy()
            mask_np = mask.detach().cpu().numpy()
            x_np = x_base.detach().cpu().numpy()

            smape = np.abs(target_np - x_np) / ((np.abs(target_np) + np.abs(x_np)) / 2.0 + 1e-5)
            smape = smape * mask_np

            total_abs += abs_diff.sum()
            total_sq += sq_diff.sum()
            total_smape += smape.sum()
            total_count += mask_np.sum() * config.o

            var_abs += abs_diff.sum(axis=(0, 1, 2))
            var_sq += sq_diff.sum(axis=(0, 1, 2))
            var_smape += smape.sum(axis=(0, 1, 2))
            valid_nodes = mask_np.sum(axis=(0, 1, 2))
            var_count += valid_nodes

            targets_masked = target_np * mask_np
            var_sum_y += targets_masked.sum(axis=(0, 1, 2))
            var_sum_y2 += (targets_masked ** 2).sum(axis=(0, 1, 2))

            node_abs += abs_diff.sum(axis=(0, 1))
            node_sq += sq_diff.sum(axis=(0, 1))
            node_smape += smape.sum(axis=(0, 1))
            counts = mask_np.sum(axis=(0, 1))
            node_count += counts
            node_sum_y += targets_masked.sum(axis=(0, 1))
            node_sum_y2 += (targets_masked ** 2).sum(axis=(0, 1))

            if batch_idx % 50 == 0:
                print(f"[x_base] processed {batch_idx} batches")

    eps = 1e-8
    global_mae = total_abs / (total_count + eps)
    global_rmse = math.sqrt(total_sq / (total_count + eps))
    global_smape = total_smape / (total_count + eps)
    ss_tot = var_sum_y2 - (var_sum_y ** 2) / (var_count + eps)
    ss_res = var_sq
    r2_vec = 1.0 - (ss_res / (ss_tot + eps))
    r2_vec[ss_tot <= eps] = np.nan
    global_r2 = float(np.nanmean(r2_vec))

    per_variable = pd.DataFrame(
        {
            "variable": target_vars,
            "x_base_mae": var_abs / (var_count + eps),
            "x_base_rmse": np.sqrt(var_sq / (var_count + eps)),
            "x_base_smape": var_smape / (var_count + eps),
            "x_base_r2": r2_vec,
        }
    )

    node_mae = node_abs / (node_count + eps)
    node_rmse = np.sqrt(node_sq / (node_count + eps))
    node_smape_df = node_smape / (node_count + eps)
    node_ss_tot = node_sum_y2 - (node_sum_y ** 2) / (node_count + eps)
    node_r2 = 1.0 - (node_sq / (node_ss_tot + eps))
    node_r2[node_ss_tot <= eps] = np.nan

    finite_counts = np.isfinite(node_r2).sum(axis=1)
    node_r2_sum = np.nansum(node_r2, axis=1)
    node_r2_mean = np.divide(
        node_r2_sum,
        finite_counts,
        out=np.full(node_r2_sum.shape, np.nan, dtype=np.float64),
        where=finite_counts > 0,
    )

    node_df = pd.DataFrame(
        {
            "station_id": station_ids,
            "x_base_mae_mean": node_mae.mean(axis=1),
            "x_base_rmse_mean": node_rmse.mean(axis=1),
            "x_base_smape_mean": node_smape_df.mean(axis=1),
            "x_base_r2_mean": node_r2_mean,
        }
    )
    for idx, var in enumerate(target_vars):
        node_df[f"x_base_r2_{var}"] = node_r2[:, idx]
        node_df[f"x_base_mae_{var}"] = node_mae[:, idx]
        node_df[f"x_base_rmse_{var}"] = node_rmse[:, idx]
    node_df = node_df.merge(station_info, on="station_id", how="left")

    station_meta = station_info[["station_id", "basin_id", "basin"]].drop_duplicates()
    basin_rows = []
    for basin_id, basin_name in station_meta[["basin_id", "basin"]].drop_duplicates().itertuples(index=False):
        basin_station_ids = station_meta.loc[station_meta["basin_id"] == basin_id, "station_id"].astype(int).tolist()
        idxs = [station_ids.index(int(sid)) for sid in basin_station_ids if int(sid) in station_ids]
        if not idxs:
            continue
        basin_abs = node_abs[idxs].sum(axis=0)
        basin_sq = node_sq[idxs].sum(axis=0)
        basin_smape = node_smape[idxs].sum(axis=0)
        basin_count = node_count[idxs].sum(axis=0)
        basin_sum_y = node_sum_y[idxs].sum(axis=0)
        basin_sum_y2 = node_sum_y2[idxs].sum(axis=0)

        basin_ss_tot = basin_sum_y2 - (basin_sum_y ** 2) / (basin_count + eps)
        basin_r2_vec = 1.0 - (basin_sq / (basin_ss_tot + eps))
        basin_r2_vec[basin_ss_tot <= eps] = np.nan

        total_var_count = basin_count.sum()
        basin_rows.append(
            {
                "basin_id": basin_id,
                "basin": basin_name,
                "station_count": len(idxs),
                "x_base_mae_mean": basin_abs.sum() / (total_var_count + eps),
                "x_base_rmse_mean": math.sqrt(basin_sq.sum() / (total_var_count + eps)),
                "x_base_smape_mean": basin_smape.sum() / (total_var_count + eps),
                "x_base_r2_mean": float(np.nanmean(basin_r2_vec)),
            }
        )
    basin_df = pd.DataFrame(basin_rows).sort_values("x_base_r2_mean", ascending=False)

    overall = {
        "x_base_global_mae": global_mae,
        "x_base_global_rmse": global_rmse,
        "x_base_global_smape": global_smape,
        "x_base_global_r2": global_r2,
    }
    return per_variable, basin_df, node_df, overall


def _merge_x_base_with_gain(
    station_gain_df: pd.DataFrame,
    x_base_station_df: pd.DataFrame,
) -> pd.DataFrame:
    df = station_gain_df.merge(
        x_base_station_df[
            ["station_id", "x_base_mae_mean", "x_base_rmse_mean", "x_base_smape_mean", "x_base_r2_mean"]
        ],
        on="station_id",
        how="left",
    )
    return df


def _x_base_gain_relation(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pairs = [
        ("x_base_r2_mean", "gain_normalized_mae_mean"),
        ("x_base_r2_mean", "gain_normalized_rmse_mean"),
        ("x_base_r2_mean", "gain_mae_mean"),
        ("x_base_r2_mean", "gain_rmse_mean"),
        ("x_base_mae_mean", "gain_normalized_mae_mean"),
        ("x_base_mae_mean", "gain_mae_mean"),
        ("x_base_rmse_mean", "gain_normalized_rmse_mean"),
        ("x_base_rmse_mean", "gain_rmse_mean"),
    ]
    for x_col, y_col in pairs:
        sub = df[[x_col, y_col]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(sub) < 5:
            continue
        rho, p = spearmanr(sub[x_col], sub[y_col])
        rows.append(
            {
                "x_feature": x_col,
                "y_gain": y_col,
                "spearman_r": _safe_float(rho),
                "p_value": _safe_float(p),
                "n": int(len(sub)),
            }
        )
    return pd.DataFrame(rows)


def _x_base_station_variable_long(
    x_base_station_df: pd.DataFrame,
    variables: Sequence[str],
) -> pd.DataFrame:
    frames = []
    base_cols = ["station_id"]
    if "basin_id" in x_base_station_df.columns:
        base_cols.append("basin_id")
    if "basin" in x_base_station_df.columns:
        base_cols.append("basin")
    for var in variables:
        r2_col = f"x_base_r2_{var}"
        mae_col = f"x_base_mae_{var}"
        rmse_col = f"x_base_rmse_{var}"
        if not all(col in x_base_station_df.columns for col in (r2_col, mae_col, rmse_col)):
            continue
        part = x_base_station_df[base_cols].copy()
        part["variable"] = var
        part["x_base_r2"] = x_base_station_df[r2_col]
        part["x_base_mae"] = x_base_station_df[mae_col]
        part["x_base_rmse"] = x_base_station_df[rmse_col]
        frames.append(part)
    if not frames:
        return pd.DataFrame(columns=base_cols + ["variable", "x_base_r2", "x_base_mae", "x_base_rmse"])
    return pd.concat(frames, ignore_index=True)


def _x_base_variable_r2_gain_relation(
    station_variable_gain_df: pd.DataFrame,
    x_base_station_df: pd.DataFrame,
    variables: Sequence[str],
) -> pd.DataFrame:
    x_long = _x_base_station_variable_long(x_base_station_df, variables)
    gain_df = station_variable_gain_df[station_variable_gain_df["metric"].isin(["mae", "rmse"])].copy()
    merged = gain_df.merge(x_long, on=["station_id", "variable"], how="left")
    rows = []
    for var in variables:
        for metric in ("mae", "rmse"):
            sub = (
                merged.loc[(merged["variable"] == var) & (merged["metric"] == metric), ["x_base_r2", "gain"]]
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
            )
            if len(sub) < 5:
                continue
            rho, p = spearmanr(sub["x_base_r2"], sub["gain"])
            rows.append(
                {
                    "variable": var,
                    "y_gain": f"gain_{metric}",
                    "spearman_r": _safe_float(rho),
                    "p_value": _safe_float(p),
                    "n": int(len(sub)),
                    "mean_x_base_r2": _safe_float(sub["x_base_r2"].mean()),
                    "mean_gain": _safe_float(sub["gain"].mean()),
                    "median_gain": _safe_float(sub["gain"].median()),
                }
            )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["variable"] = pd.Categorical(out["variable"], categories=list(variables), ordered=True)
    return out.sort_values(["variable", "y_gain"]).reset_index(drop=True)


def _x_base_basin_r2_gain_relation(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    gain_cols = [
        "gain_mae_mean",
        "gain_rmse_mean",
        "gain_normalized_mae_mean",
        "gain_normalized_rmse_mean",
    ]
    for (basin_id, basin), part in df.groupby(["basin_id", "basin"], dropna=False):
        for gain_col in gain_cols:
            sub = part[["x_base_r2_mean", gain_col]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(sub) < 5:
                continue
            rho, p = spearmanr(sub["x_base_r2_mean"], sub[gain_col])
            rows.append(
                {
                    "basin_id": basin_id,
                    "basin": basin,
                    "y_gain": gain_col,
                    "spearman_r": _safe_float(rho),
                    "p_value": _safe_float(p),
                    "n": int(len(sub)),
                    "mean_x_base_r2": _safe_float(sub["x_base_r2_mean"].mean()),
                    "mean_gain": _safe_float(sub[gain_col].mean()),
                    "median_gain": _safe_float(sub[gain_col].median()),
                }
            )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    basin_order = _canonical_basin_order(out["basin_id"].dropna().astype(str).tolist())
    out["basin_id"] = pd.Categorical(out["basin_id"].astype(str), categories=basin_order, ordered=True)
    return out.sort_values(["basin_id", "y_gain"]).reset_index(drop=True)


def _df_to_markdown(df: pd.DataFrame, max_rows: int = 20, float_fmt: str = ".4f") -> str:
    if df is None or df.empty:
        return "_No results available_\n"
    view = df.head(max_rows).copy()
    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda x: f"{x:{float_fmt}}" if pd.notna(x) else "nan")
    headers = [str(c) for c in view.columns]
    rows = [[str(v) for v in row] for row in view.to_numpy().tolist()]
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def _fmt_row(cells: Sequence[str]) -> str:
        padded = [cell.ljust(widths[i]) for i, cell in enumerate(cells)]
        return "| " + " | ".join(padded) + " |"

    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    parts = [_fmt_row(headers), sep]
    parts.extend(_fmt_row(row) for row in rows)
    return "\n".join(parts) + "\n"


def _apply_publication_style(ax: plt.Axes, hide_top_right: bool = True) -> None:
    ax.grid(False)
    if hide_top_right:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="both", labelsize=9, width=0.8, length=3)


def _benefit_cmap() -> colors.LinearSegmentedColormap:
    return colors.LinearSegmentedColormap.from_list(
        "benefit_diverging",
        ["#c75b39", "#f4f1ea", "#2f7d67"],
        N=256,
    )


def _panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.04,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=12,
        fontweight="bold",
    )


def _pretty_metric_label(metric: str) -> str:
    mapping = {
        "mae": "MAE",
        "rmse": "RMSE",
        "smape": "SMAPE",
        "r2": r"$R^2$",
        "nse": "NSE",
        "picp_80": "PICP@80",
        "mpiw_80": "MPIW@80",
        "normalized_mae": "Norm MAE",
        "normalized_rmse": "Norm RMSE",
        "normalized_smape": "Norm SMAPE",
        "normalized_r2": "Norm $R^2$",
        "normalized_nse": "Norm NSE",
        "normalized_picp_80": "Norm PICP@80",
        "normalized_mpiw_80": "Norm MPIW@80",
    }
    return mapping.get(metric, metric.upper())


def _canonical_basin_order(values: Sequence[str]) -> List[str]:
    basin_ids = []
    seen = set()
    for value in values:
        basin = str(value)
        if basin not in seen:
            basin_ids.append(basin)
            seen.add(basin)

    def _key(basin: str) -> Tuple[int, str]:
        match = re.match(r"^H(\d+)$", basin)
        if match:
            return (int(match.group(1)), basin)
        return (10**9, basin)

    return sorted(basin_ids, key=_key)


def _robust_abs_limit(values: np.ndarray, quantile: float = 0.95, floor: float = 1.0) -> float:
    finite = np.abs(np.asarray(values, dtype=np.float64))
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return floor
    limit = float(np.quantile(finite, quantile))
    return max(limit, floor)


def _annotate_bar_values(ax: plt.Axes, values: Sequence[float], fmt: str = "{:+.1f}%") -> None:
    xmin, xmax = ax.get_xlim()
    span = max(abs(xmin), abs(xmax), 1.0)
    pad = span * 0.03
    for idx, value in enumerate(values):
        if value >= 0:
            x = value + pad
            ha = "left"
        elif abs(value) >= pad * 1.5:
            # Put labels for substantial negative bars just inside the bar,
            # avoiding overlap with y tick labels at the left margin.
            x = value + pad
            ha = "left"
        else:
            x = value - pad * 0.7
            ha = "right"
        ax.text(x, idx, fmt.format(value), va="center", ha=ha, fontsize=8, color="#2b2b2b")


def _heatmap(
    ax: plt.Axes,
    data: pd.DataFrame,
    title: str,
    vlim: float,
    show_ylabels: bool = True,
    annotate: bool = False,
) -> Any:
    arr = data.to_numpy(dtype=np.float64)
    im = ax.imshow(arr, cmap=_benefit_cmap(), vmin=-vlim, vmax=vlim, aspect="auto")
    ax.set_title(title, fontsize=11, pad=8)
    ax.set_xticks(np.arange(len(data.columns)))
    ax.set_xticklabels([_pretty_metric_label(col) if col in PRIMARY_METRIC_ORDER else col for col in data.columns], rotation=35, ha="right", fontsize=9)
    ax.set_yticks(np.arange(len(data.index)))
    if show_ylabels:
        ax.set_yticklabels(list(data.index), fontsize=9)
    else:
        ax.set_yticklabels([])
    ax.tick_params(axis="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(data.columns), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(data.index), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)
    if annotate:
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                value = arr[i, j]
                if np.isfinite(value):
                    ax.text(j, i, f"{value:+.1f}", ha="center", va="center", fontsize=7, color="#222222")
    return im


def _save_global_benefit_figure(
    overall_metrics: pd.DataFrame,
    per_variable_metrics: pd.DataFrame,
    output_dir: Path,
) -> Path:
    overall = overall_metrics.copy()
    overall["benefit_pct"] = [
        _benefit_percent(metric, causal, baseline)
        for metric, causal, baseline in overall[["metric", "causal", "baseline"]].itertuples(index=False, name=None)
    ]
    overall = overall[overall["metric"].isin(GLOBAL_METRIC_ORDER)].copy()

    raw_df = overall[overall["metric"].isin(PRIMARY_METRIC_ORDER)].copy()
    raw_df["metric"] = pd.Categorical(raw_df["metric"], PRIMARY_METRIC_ORDER, ordered=True)
    raw_df = raw_df.sort_values("metric", ascending=False)

    norm_order = ["normalized_mae", "normalized_rmse", "normalized_smape", "normalized_r2"]
    norm_df = overall[overall["metric"].isin(norm_order)].copy()
    norm_df["metric"] = pd.Categorical(norm_df["metric"], norm_order, ordered=True)
    norm_df = norm_df.sort_values("metric", ascending=False)

    variable_df = per_variable_metrics.copy()
    variable_df["benefit_pct"] = [
        _benefit_percent(metric, causal, baseline)
        for metric, causal, baseline in variable_df[["metric", "causal", "baseline"]].itertuples(index=False, name=None)
    ]
    heatmap_df = variable_df.pivot(index="variable", columns="metric", values="benefit_pct")
    var_order = [var for var in VARIABLE_ORDER if var in heatmap_df.index]
    if not heatmap_df.empty:
        avg_rank = heatmap_df[PRIMARY_METRIC_ORDER].mean(axis=1, skipna=True).sort_values(ascending=False)
        var_order = [var for var in avg_rank.index if var in var_order] + [var for var in var_order if var not in avg_rank.index]
    heatmap_df = heatmap_df.reindex(index=var_order, columns=PRIMARY_METRIC_ORDER)
    heatmap_limit = _robust_abs_limit(heatmap_df.to_numpy(), quantile=0.90, floor=5.0)

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 11, "axes.labelsize": 9})
    fig = plt.figure(figsize=(9.2, 7.0))
    gs = GridSpec(2, 2, height_ratios=[1.0, 1.35], hspace=0.38, wspace=0.32, figure=fig)
    ax_raw = fig.add_subplot(gs[0, 0])
    ax_norm = fig.add_subplot(gs[0, 1])
    ax_heat = fig.add_subplot(gs[1, :])

    for ax, frame, title, label in (
        (ax_raw, raw_df, "Overall Raw Metrics", "A"),
        (ax_norm, norm_df, "Overall Normalized Metrics", "B"),
    ):
        values = frame["benefit_pct"].to_numpy(dtype=np.float64)
        colors_bar = ["#2f7d67" if v >= 0 else "#c75b39" for v in values]
        ax.barh([_pretty_metric_label(m) for m in frame["metric"]], values, color=colors_bar, height=0.55)
        ax.axvline(0.0, color="#3f3f3f", linewidth=0.9)
        lim = _robust_abs_limit(values, quantile=1.0, floor=2.0) * 1.20
        ax.set_xlim(-lim, lim)
        ax.set_xlabel("Relative benefit vs baseline (%)")
        ax.set_title(title, fontsize=11, pad=8)
        _apply_publication_style(ax)
        _annotate_bar_values(ax, values)
        _panel_label(ax, label)

    im = _heatmap(
        ax_heat,
        heatmap_df,
        title="Variable-Level Benefit Landscape",
        vlim=heatmap_limit,
        annotate=True,
    )
    ax_heat.set_xlabel("Metric")
    ax_heat.set_ylabel("Variable")
    _panel_label(ax_heat, "C")
    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.025, pad=0.02)
    cbar.set_label("Relative benefit (%)", fontsize=9)
    cbar.ax.tick_params(labelsize=8, width=0.8, length=3)

    fig.suptitle("Global Benefit of the Learned Graph Structure", fontsize=13, y=0.98)
    figure_path = output_dir / "global_benefit_nature_style.png"
    fig.savefig(figure_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return figure_path


def _save_basin_benefit_figure(basin_metrics: pd.DataFrame, output_dir: Path) -> Path:
    basin_df = basin_metrics.copy()
    basin_df["benefit_pct"] = [
        _benefit_percent(metric, causal, baseline)
        for metric, causal, baseline in basin_df[["metric", "causal", "baseline"]].itertuples(index=False, name=None)
    ]
    heatmap_df = basin_df.pivot(index="basin_id", columns="metric", values="benefit_pct")
    score = heatmap_df[PRIMARY_METRIC_ORDER].mean(axis=1, skipna=True)
    basin_order = _canonical_basin_order(list(heatmap_df.index))
    heatmap_df = heatmap_df.reindex(index=basin_order, columns=PRIMARY_METRIC_ORDER)
    station_counts = (
        basin_df[["basin_id", "station_count"]]
        .drop_duplicates()
        .set_index("basin_id")
        .reindex(basin_order)["station_count"]
        .fillna(0)
    )
    heatmap_limit = _robust_abs_limit(heatmap_df.to_numpy(), quantile=0.90, floor=5.0)

    fig = plt.figure(figsize=(9.0, 6.3))
    gs = GridSpec(1, 2, width_ratios=[1.2, 0.9], wspace=0.28, figure=fig)
    ax_heat = fig.add_subplot(gs[0, 0])
    ax_rank = fig.add_subplot(gs[0, 1])

    im = _heatmap(
        ax_heat,
        heatmap_df,
        title="Basin-by-Metric Relative Benefit",
        vlim=heatmap_limit,
        annotate=True,
    )
    ax_heat.set_xlabel("Metric")
    ax_heat.set_ylabel("Basin")
    _panel_label(ax_heat, "A")
    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.03)
    cbar.set_label("Relative benefit (%)", fontsize=9)
    cbar.ax.tick_params(labelsize=8, width=0.8, length=3)

    score_values = score.reindex(basin_order).to_numpy(dtype=np.float64)
    colors_bar = ["#2f7d67" if v >= 0 else "#c75b39" for v in score_values]
    y = np.arange(len(basin_order))
    ax_rank.barh(y, score_values, color=colors_bar, height=0.55)
    ax_rank.scatter(
        score_values,
        y,
        s=np.clip(station_counts.to_numpy(dtype=np.float64) / 3.0, 18.0, 160.0),
        facecolor="none",
        edgecolor="#4b4b4b",
        linewidth=0.8,
        zorder=3,
    )
    ax_rank.axvline(0.0, color="#3f3f3f", linewidth=0.9)
    lim = _robust_abs_limit(score_values, quantile=1.0, floor=2.0) * 1.20
    ax_rank.set_xlim(-lim, lim)
    ax_rank.set_yticks(y)
    ax_rank.set_yticklabels(basin_order, fontsize=9)
    ax_rank.tick_params(axis="y", pad=5)
    ax_rank.invert_yaxis()
    ax_rank.set_xlabel("Mean relative benefit across metrics (%)")
    ax_rank.set_title("Mean Benefit by Basin", fontsize=11, pad=8)
    _apply_publication_style(ax_rank)
    _annotate_bar_values(ax_rank, score_values)
    _panel_label(ax_rank, "B")

    fig.suptitle("Spatial Heterogeneity of Graph Benefit", fontsize=13, y=0.98)
    figure_path = output_dir / "basin_benefit_nature_style.png"
    fig.savefig(figure_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return figure_path


def _save_basin_variable_benefit_figure(
    basin_metrics: pd.DataFrame,
    basin_variable_metrics: pd.DataFrame,
    output_dir: Path,
) -> Path:
    basin_df = basin_metrics.copy()
    basin_df["benefit_pct"] = [
        _benefit_percent(metric, causal, baseline)
        for metric, causal, baseline in basin_df[["metric", "causal", "baseline"]].itertuples(index=False, name=None)
    ]
    basin_order = _canonical_basin_order(
        basin_df.pivot(index="basin_id", columns="metric", values="benefit_pct").index.tolist()
    )

    var_df = basin_variable_metrics.copy()
    var_df["benefit_pct"] = [
        _benefit_percent(metric, causal, baseline)
        for metric, causal, baseline in var_df[["metric", "causal", "baseline"]].itertuples(index=False, name=None)
    ]
    panels: Dict[str, pd.DataFrame] = {}
    for metric in PRIMARY_METRIC_ORDER:
        panel = var_df[var_df["metric"] == metric].pivot(index="basin_id", columns="variable", values="benefit_pct")
        panels[metric] = panel.reindex(index=basin_order, columns=[var for var in VARIABLE_ORDER if var in panel.columns])
    combined = np.concatenate([panel.to_numpy(dtype=np.float64).ravel() for panel in panels.values() if not panel.empty])
    heatmap_limit = _robust_abs_limit(combined, quantile=0.90, floor=5.0)

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11.0, 8.6),
        gridspec_kw={"hspace": 0.22, "wspace": 0.18},
    )
    axes = axes.flatten()
    ims = []
    for idx, metric in enumerate(PRIMARY_METRIC_ORDER):
        ax = axes[idx]
        im = _heatmap(
            ax,
            panels[metric],
            title=_pretty_metric_label(metric),
            vlim=heatmap_limit,
            show_ylabels=(idx % 2 == 0),
            annotate=False,
        )
        if idx >= 2:
            ax.set_xlabel("Variable", labelpad=6)
        else:
            ax.set_xlabel("")
            ax.set_xticklabels([])
        if idx % 2 == 0:
            ax.set_ylabel("Basin")
        ims.append(im)
        _panel_label(ax, chr(ord("A") + idx))

    cbar = fig.colorbar(ims[-1], ax=axes.tolist(), fraction=0.02, pad=0.02)
    cbar.set_label("Relative benefit (%)", fontsize=9)
    cbar.ax.tick_params(labelsize=8, width=0.8, length=3)
    fig.suptitle("Basin-Specific Benefit Fingerprints Across Variables", fontsize=13, y=0.97)
    figure_path = output_dir / "basin_variable_benefit_nature_style.png"
    fig.savefig(figure_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return figure_path


def _load_cached_x_base_outputs(output_dir: Path) -> Optional[Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any], pd.DataFrame]]:
    overall_path = output_dir / "x_base_overall.json"
    variable_path = output_dir / "x_base_per_variable.csv"
    basin_path = output_dir / "x_base_per_basin.csv"
    station_path = output_dir / "x_base_station_summary.csv"
    relation_path = output_dir / "x_base_gain_relation.csv"
    required = [overall_path, variable_path, basin_path, station_path]
    if not all(path.exists() for path in required):
        return None
    x_base_overall = _read_json(str(overall_path))
    x_base_variable_df = pd.read_csv(variable_path)
    x_base_basin_df = pd.read_csv(basin_path)
    x_base_station_df = pd.read_csv(station_path)
    x_base_gain_relation_df = pd.read_csv(relation_path) if relation_path.exists() else pd.DataFrame()
    return x_base_variable_df, x_base_basin_df, x_base_station_df, x_base_overall, x_base_gain_relation_df


def _generate_markdown_report(
    output_dir: str,
    overall_metrics: pd.DataFrame,
    per_variable_metrics: pd.DataFrame,
    basin_metrics: pd.DataFrame,
    basin_variable_metrics: pd.DataFrame,
    station_gain_df: pd.DataFrame,
    feature_type_df: pd.DataFrame,
    feature_river_df: pd.DataFrame,
    numeric_corr_df: pd.DataFrame,
    quantile_bin_frames: Sequence[pd.DataFrame],
    water_quality_national_df: pd.DataFrame,
    water_quality_regime_df: pd.DataFrame,
    water_quality_basin_df: pd.DataFrame,
    x_base_overall: Dict[str, Any],
    x_base_variable_df: pd.DataFrame,
    x_base_basin_df: pd.DataFrame,
    x_base_gain_relation_df: pd.DataFrame,
    x_base_variable_relation_df: pd.DataFrame,
    x_base_basin_relation_df: pd.DataFrame,
    global_figure_path: Path,
    basin_figure_path: Path,
    basin_variable_figure_path: Path,
) -> str:
    md = []
    md.append("# Forecast gains from the learned graph\n")
    md.append("## Models and inputs\n")
    md.append("- Causal model at `experiments/20260330_052703`\n")
    md.append("- Noncausal control at `experiments_contrast/20260413_182303_nocausal/nocausal`\n")
    md.append("- The two experiments used the same test split. Gain is defined as `baseline - causal`. Positive values indicate a gain from the learned graph.\n")

    md.append("## 1. Forecast gains across all sites\n")
    md.append("### 1.1 Overall metrics\n")
    md.append(f"![Overall forecast gains]({global_figure_path.name})\n")
    md.append("- Positive values indicate that the learned graph outperformed the noncausal control. The top row shows overall metrics and the bottom row shows heatmaps of gains by variable.\n")
    md.append(_df_to_markdown(overall_metrics, max_rows=20))
    benefit_raw = float(station_gain_df["benefit_station_raw"].mean())
    benefit_norm = float(station_gain_df["benefit_station_norm"].mean())
    md.append(
        f"- The fraction of sites with gains in both raw `MAE` and raw `RMSE` was `{benefit_raw:.4f}`.\n"
        f"- The fraction of sites with gains in both normalized `MAE` and normalized `RMSE` was `{benefit_norm:.4f}`.\n"
        f"- Mean normalized gains were `gain_normalized_mae_mean={station_gain_df['gain_normalized_mae_mean'].mean():.4f}` and "
        f"`gain_normalized_rmse_mean={station_gain_df['gain_normalized_rmse_mean'].mean():.4f}`.\n"
    )

    md.append("### 1.2 Results by variable\n")
    md.append(_df_to_markdown(per_variable_metrics, max_rows=40))
    md.append(
        "- Overall `MAE` improved for `TEM`. Most losses came from `CON` and `NTU`. No variable had a higher `R2` than the noncausal control.\n"
    )

    md.append("## 2. Variation in forecast gains across basins\n")
    md.append("### 2.1 Overall metrics by basin\n")
    md.append(f"![Overall forecast gains by basin]({basin_figure_path.name})\n")
    md.append("- The left panel shows relative gains in four metrics by basin. The right panel ranks basins by their mean gain across the four metrics, and hollow circles are sized by the number of sites.\n")
    md.append(_df_to_markdown(basin_metrics.sort_values(["metric", "delta_causal_minus_baseline"]), max_rows=40))
    md.append("### 2.2 Results by basin and variable\n")
    md.append(f"![Forecast gains by basin and variable]({basin_variable_figure_path.name})\n")
    md.append("- The four heatmaps show how gains and losses in `MAE`, `RMSE`, `SMAPE` and `R2` vary across basins and variables.\n")
    md.append(_df_to_markdown(basin_variable_metrics, max_rows=80))
    md.append(
        "- Modest site-level gains were more common in the Huai River (`H05`), Yangtze River (`H06`) and Songhua River (`H01`) basins. Large losses were more common in the Hai River (`H03`), Southeast Rivers (`H08`) and Pearl River (`H07`) basins.\n"
    )

    md.append("## 3. Forecast gains and river-reach characteristics\n")
    md.append("### 3.1 Site type (`type`)\n")
    md.append(_df_to_markdown(feature_type_df, max_rows=20))
    md.append("### 3.2 River (`river`, groups with at least five sites)\n")
    md.append(_df_to_markdown(feature_river_df, max_rows=30))
    md.append("### 3.3 Correlations with numeric attributes\n")
    md.append(_df_to_markdown(numeric_corr_df, max_rows=20))
    md.append(
        "- Spearman correlations measure the monotonic association between each of `upa`, `slope`, `strahler_order` and `shreve_order` and the normalized gain.\n"
    )
    md.append("### 3.4 Results across quantiles of numeric attributes\n")
    for frame in quantile_bin_frames:
        if frame is None or frame.empty:
            continue
        feature = frame["feature"].iloc[0]
        md.append(f"#### {feature}\n")
        md.append(_df_to_markdown(frame, max_rows=10))
    md.append("### 3.5 Dominant water quality class and nationwide forecast gains\n")
    md.append(
        "- Long-term `water_quality_class` records define each site's most frequent class (`dominant_water_quality_class`). Gains are summarized by that class.\n"
        "- To reduce variability from infrequent classes, the analysis also uses the groups `I-II / III / IV-V / Inferior V` and reports the site means of `bad_ge_4_ratio` and `bad_ge_5_ratio`.\n"
    )
    md.append(_df_to_markdown(water_quality_national_df, max_rows=20))
    md.append("#### Results by grouped dominant water quality class\n")
    md.append(_df_to_markdown(water_quality_regime_df, max_rows=20))
    md.append("### 3.6 Water quality class and forecast gains by basin\n")
    md.append(_df_to_markdown(water_quality_basin_df, max_rows=60))
    md.append(
        "- The table shows whether graph-based gains are more common at cleaner, intermediate or more polluted sites within each basin.\n"
    )

    md.append("## 4. Historical reconstruction with X_base\n")
    md.append(
        "- HydroCD uses the learned graph and propagation through the observed history to reconstruct `targets_h` as `X_base`. This analysis evaluates reconstruction of historical observations.\n"
    )
    md.append(
        "- For each test batch, `X_base` and `targets_h` are transformed back to their original units using the training-set statistics. Errors are evaluated only at observed historical positions with `masks_h=1`.\n"
        "- `MAE` is `mean(|X_base - targets_h|)` and measures mean absolute error.\n"
        "- `RMSE` is `sqrt(mean((X_base - targets_h)^2))` and gives greater weight to large errors.\n"
        "- `SMAPE` is `mean(|X_base-targets_h| / ((|X_base|+|targets_h|)/2 + 1e-5))` and measures relative error.\n"
        "- For each variable, `R2` is `1 - SS_res / SS_tot`, with `SS_res = sum((X_base-targets_h)^2)` and `SS_tot = sum((targets_h-mean(targets_h))^2)`. Overall `R2` is the mean across variables.\n"
        "- The table by variable uses observations pooled within each variable across the test set.\n"
        "- The table by basin pools test observations across sites in each basin and averages the resulting metrics across variables.\n"
        "- Site-level metrics such as `x_base_r2_mean` and `x_base_mae_mean` are averaged across variables and compared with forecast gains using Spearman correlations.\n"
    )
    md.append("### 4.1 Overall historical reconstruction\n")
    x_base_overall_df = pd.DataFrame(
        [
            {"metric": "x_base_global_mae", "value": x_base_overall["x_base_global_mae"]},
            {"metric": "x_base_global_rmse", "value": x_base_overall["x_base_global_rmse"]},
            {"metric": "x_base_global_smape", "value": x_base_overall["x_base_global_smape"]},
            {"metric": "x_base_global_r2", "value": x_base_overall["x_base_global_r2"]},
        ]
    )
    md.append(_df_to_markdown(x_base_overall_df, max_rows=10))
    md.append("### 4.2 Historical reconstruction by variable\n")
    md.append(_df_to_markdown(x_base_variable_df, max_rows=20))
    md.append("### 4.3 Historical reconstruction by basin\n")
    md.append(_df_to_markdown(x_base_basin_df, max_rows=20))
    md.append("### 4.4 Relationship between X_base reconstruction and forecast gains\n")
    md.append(_df_to_markdown(x_base_gain_relation_df, max_rows=20))
    md.append(
        "- Correlations with normalized and absolute gains help assess whether the relationship reflects the learned graph or differences in scale and normalization.\n"
    )
    md.append("### 4.5 Scale effects in absolute and normalized gains\n")
    md.append(
        "- If the negative correlation between `x_base_mae_mean` and `gain_mae_mean` remains significant, larger X_base errors are associated with smaller forecast gains even in original units.\n"
        "- If the correlation with absolute gain weakens substantially while the correlation with normalized gain remains strong, differences in variable scale may amplify the association.\n"
    )
    md.append("### 4.6 Relationship between X_base R² and gains by variable\n")
    md.append(_df_to_markdown(x_base_variable_relation_df, max_rows=30))
    md.append(
        "- The table tests for Simpson's paradox. The overall correlation may be close to zero if correlations within variables point in different directions and offset each other.\n"
    )
    md.append("### 4.7 Relationship between X_base R² and gains by basin\n")
    md.append(_df_to_markdown(x_base_basin_relation_df, max_rows=50))
    md.append(
        "- The table tests whether the relationship between historical reconstruction and forecast gains varies by basin. Significant within-basin correlations combined with a nonsignificant overall correlation would indicate that the relationship varies across basins.\n"
    )

    md.append("## 5. Main findings\n")
    md.append(
        "- Forecast gains from the learned graph varied by basin and variable.\n"
        "- Gains occurred mainly for smoother variables such as `TEM` and at some sites in the Huai, Yangtze and Songhua river basins.\n"
        "- Most losses occurred for `CON` and `NTU` and at sites with complex boundary conditions or high variability in the Hai River (`H03`), Southeast Rivers (`H08`) and Pearl River (`H07`) basins.\n"
        "- X_base reconstruction provides an internal check on the learned graph. Strong reconstruction confined to particular areas suggests that the graph is useful under specific conditions.\n"
    )

    md.append("## 6. Output files\n")
    md.append(f"- Outputs are saved in `{output_dir}`.\n")
    md.append("- `overall_metrics.csv` compares overall metrics.\n")
    md.append("- `per_variable_metrics.csv` compares metrics by variable.\n")
    md.append("- `basin_metrics.csv` compares overall metrics by basin.\n")
    md.append("- `basin_variable_metrics.csv` compares metrics by basin and variable.\n")
    md.append(f"- `{global_figure_path.name}` summarizes overall forecast gains.\n")
    md.append(f"- `{basin_figure_path.name}` shows overall forecast gains by basin.\n")
    md.append(f"- `{basin_variable_figure_path.name}` shows forecast gains by basin and variable.\n")
    md.append("- `station_gain_summary.csv` summarizes gains by site.\n")
    md.append("- `station_variable_gain_long.csv` gives gains by site and variable in long format.\n")
    md.append("- `feature_type_summary.csv` and `feature_river_summary.csv` summarize gains by site characteristics.\n")
    md.append("- `numeric_feature_correlations.csv` and `feature_quantile_bins.csv` report correlations and results across quantiles of numeric attributes.\n")
    md.append("- `station_water_quality_class_summary.csv` summarizes long-term water quality by site.\n")
    md.append("- `water_quality_class_national_summary.csv` reports nationwide gains by dominant water quality class.\n")
    md.append("- `water_quality_regime_national_summary.csv` reports nationwide gains by class group.\n")
    md.append("- `water_quality_regime_basin_summary.csv` reports gains by basin and class group.\n")
    md.append("- `x_base_overall.json`, `x_base_per_variable.csv` and `x_base_per_basin.csv` report historical reconstruction metrics.\n")
    md.append("- `x_base_station_summary.csv` and `x_base_gain_relation.csv` report site-level relationships between X_base and forecast gains.\n")
    md.append("- `x_base_variable_r2_gain_relation.csv` reports the relationship between X_base R2 and gains by variable.\n")
    md.append("- `x_base_basin_r2_gain_relation.csv` reports the relationship between X_base R2 and gains by basin.\n")
    return "".join(md)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate markdown report for causal benefit analysis")
    parser.add_argument("--causal_eval", type=str, default=DEFAULT_CAUSAL_EVAL)
    parser.add_argument("--causal_checkpoint", type=str, default=DEFAULT_CAUSAL_CKPT)
    parser.add_argument("--baseline_eval", type=str, default=DEFAULT_BASELINE_EVAL)
    parser.add_argument("--baseline_checkpoint", type=str, default=DEFAULT_BASELINE_CKPT)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    causal_experiment_dir = _infer_experiment_dir_from_eval(args.causal_eval)
    default_output_dir = benefit_report_dir(causal_experiment_dir) if benefit_report_dir is not None else DEFAULT_OUTPUT_DIR
    output_dir = Path(args.output_dir or default_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    causal_eval = _read_json(args.causal_eval)
    baseline_eval = _read_json(args.baseline_eval)
    cfg = AppConfig()
    station_info = _load_station_info(cfg)
    variables = list(cfg.target_variables)
    station_ids = _load_station_ids(args.causal_checkpoint)

    overall_metrics = _overall_metric_table(causal_eval, baseline_eval)
    per_variable_metrics = _per_variable_metric_table(causal_eval, baseline_eval, variables)
    basin_ids = _basin_ids_from_eval(causal_eval)
    basin_metrics = _per_basin_metric_table(causal_eval, baseline_eval, basin_ids)
    basin_variable_metrics = _per_basin_variable_metric_table(causal_eval, baseline_eval, basin_ids, variables)

    station_gain_df = _station_gain_frame(
        causal_eval, baseline_eval, args.causal_checkpoint, args.baseline_checkpoint, station_info
    )
    station_wq_df = _load_station_water_quality_class_summary(cfg)
    station_gain_df = station_gain_df.merge(station_wq_df, on="station_id", how="left")
    station_variable_gain_df = _station_variable_gain_frame(
        causal_eval, baseline_eval, station_ids, variables, station_info
    )

    feature_type_df = _feature_group_summary(station_gain_df, "type", min_count=1)
    feature_river_df = _feature_group_summary(station_gain_df, "river", min_count=5)
    feature_river_df = feature_river_df.head(30).copy()
    numeric_cols = ["upa", "slope", "strahler_order", "shreve_order"]
    numeric_corr_df = _numeric_feature_correlation(station_gain_df, numeric_cols)
    quantile_bin_frames = [_quantile_bin_summary(station_gain_df, col) for col in numeric_cols]
    feature_quantile_bins = pd.concat([f for f in quantile_bin_frames if f is not None and not f.empty], ignore_index=True)
    water_quality_national_df = _water_quality_group_summary(station_gain_df, "dominant_water_quality_class", min_count=5)
    water_quality_regime_df = _water_quality_group_summary(station_gain_df, "dominant_water_quality_regime", min_count=5)
    water_quality_basin_df = _water_quality_basin_summary(
        station_gain_df, grade_col="dominant_water_quality_regime", min_count=5
    )

    cached_x_base = _load_cached_x_base_outputs(output_dir)
    if cached_x_base is None:
        device = torch.device(args.device)
        x_base_variable_df, x_base_basin_df, x_base_station_df, x_base_overall = _history_reconstruction_analysis(
            args.causal_checkpoint, station_info, device=device
        )
    else:
        x_base_variable_df, x_base_basin_df, x_base_station_df, x_base_overall, x_base_gain_relation_df = cached_x_base
    station_gain_with_x_base_df = _merge_x_base_with_gain(station_gain_df, x_base_station_df)
    x_base_gain_relation_df = _x_base_gain_relation(station_gain_with_x_base_df)

    x_base_variable_relation_df = _x_base_variable_r2_gain_relation(
        station_variable_gain_df, x_base_station_df, variables
    )
    x_base_basin_relation_df = _x_base_basin_r2_gain_relation(station_gain_with_x_base_df)

    global_figure_path = _save_global_benefit_figure(overall_metrics, per_variable_metrics, output_dir)
    basin_figure_path = _save_basin_benefit_figure(basin_metrics, output_dir)
    basin_variable_figure_path = _save_basin_variable_benefit_figure(basin_metrics, basin_variable_metrics, output_dir)

    overall_metrics.to_csv(output_dir / "overall_metrics.csv", index=False, encoding="utf-8-sig")
    per_variable_metrics.to_csv(output_dir / "per_variable_metrics.csv", index=False, encoding="utf-8-sig")
    basin_metrics.to_csv(output_dir / "basin_metrics.csv", index=False, encoding="utf-8-sig")
    basin_variable_metrics.to_csv(output_dir / "basin_variable_metrics.csv", index=False, encoding="utf-8-sig")
    station_gain_df.to_csv(output_dir / "station_gain_summary.csv", index=False, encoding="utf-8-sig")
    station_variable_gain_df.to_csv(output_dir / "station_variable_gain_long.csv", index=False, encoding="utf-8-sig")
    feature_type_df.to_csv(output_dir / "feature_type_summary.csv", index=False, encoding="utf-8-sig")
    feature_river_df.to_csv(output_dir / "feature_river_summary.csv", index=False, encoding="utf-8-sig")
    numeric_corr_df.to_csv(output_dir / "numeric_feature_correlations.csv", index=False, encoding="utf-8-sig")
    feature_quantile_bins.to_csv(output_dir / "feature_quantile_bins.csv", index=False, encoding="utf-8-sig")
    station_wq_df.to_csv(output_dir / "station_water_quality_class_summary.csv", index=False, encoding="utf-8-sig")
    water_quality_national_df.to_csv(output_dir / "water_quality_class_national_summary.csv", index=False, encoding="utf-8-sig")
    water_quality_regime_df.to_csv(output_dir / "water_quality_regime_national_summary.csv", index=False, encoding="utf-8-sig")
    water_quality_basin_df.to_csv(output_dir / "water_quality_regime_basin_summary.csv", index=False, encoding="utf-8-sig")
    x_base_variable_df.to_csv(output_dir / "x_base_per_variable.csv", index=False, encoding="utf-8-sig")
    x_base_basin_df.to_csv(output_dir / "x_base_per_basin.csv", index=False, encoding="utf-8-sig")
    x_base_station_df.to_csv(output_dir / "x_base_station_summary.csv", index=False, encoding="utf-8-sig")
    x_base_gain_relation_df.to_csv(output_dir / "x_base_gain_relation.csv", index=False, encoding="utf-8-sig")
    x_base_variable_relation_df.to_csv(output_dir / "x_base_variable_r2_gain_relation.csv", index=False, encoding="utf-8-sig")
    x_base_basin_relation_df.to_csv(output_dir / "x_base_basin_r2_gain_relation.csv", index=False, encoding="utf-8-sig")
    _write_json(str(output_dir / "x_base_overall.json"), x_base_overall)

    report_md = _generate_markdown_report(
        output_dir=str(output_dir),
        overall_metrics=overall_metrics,
        per_variable_metrics=per_variable_metrics,
        basin_metrics=basin_metrics,
        basin_variable_metrics=basin_variable_metrics,
        station_gain_df=station_gain_df,
        feature_type_df=feature_type_df,
        feature_river_df=feature_river_df,
        numeric_corr_df=numeric_corr_df,
        quantile_bin_frames=quantile_bin_frames,
        water_quality_national_df=water_quality_national_df,
        water_quality_regime_df=water_quality_regime_df,
        water_quality_basin_df=water_quality_basin_df,
        x_base_overall=x_base_overall,
        x_base_variable_df=x_base_variable_df,
        x_base_basin_df=x_base_basin_df,
        x_base_gain_relation_df=x_base_gain_relation_df,
        x_base_variable_relation_df=x_base_variable_relation_df,
        x_base_basin_relation_df=x_base_basin_relation_df,
        global_figure_path=global_figure_path,
        basin_figure_path=basin_figure_path,
        basin_variable_figure_path=basin_variable_figure_path,
    )
    report_path = output_dir / "causal_benefit_report.md"
    report_path.write_text(report_md, encoding="utf-8")

    summary = {
        "output_dir": str(output_dir),
        "report_path": str(report_path),
        "overall_benefit_station_ratio_raw": float(station_gain_df["benefit_station_raw"].mean()),
        "overall_benefit_station_ratio_norm": float(station_gain_df["benefit_station_norm"].mean()),
        "x_base_global_r2": float(x_base_overall["x_base_global_r2"]),
    }
    _write_json(str(output_dir / "report_summary.json"), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
