import json
import os
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

EXPLICIT_HYDRO_EVAL = os.path.join("..", "..", "..", "experiments", "20260324_022817", "evaluation_results.json")
EXPLICIT_HYDRO_CHECKPOINT = os.path.join("..", "..", "..", "experiments", "20260324_022817", "checkpoints", "best_model.pth")
EXPLICIT_BASELINE_EVAL = os.path.join("..", "..", "..", "experiments_contrast", "20260329_184056_nocausal", "nocausal", "evaluation_results.json")
EXPLICIT_BASELINE_CHECKPOINT = os.path.join("..", "..", "..", "experiments_contrast", "20260329_184056_nocausal", "nocausal", "checkpoints", "best_model.pth")

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from wq_causal.config import AppConfig
from wq_causal.utils.analysis_paths import causal_gain_dir


def _resolve_input_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(current_dir, path))


def _read_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _default_experiment_label(eval_path: str) -> str:
    eval_dir = os.path.dirname(eval_path)
    parent_name = os.path.basename(eval_dir)
    if parent_name.lower() in {"nocausal", "causal"}:
        return os.path.basename(os.path.dirname(eval_dir))
    return parent_name


def _default_output_dir(hydro_eval_path: str, baseline_eval_path: str) -> str:
    hydro_exp_dir = os.path.dirname(hydro_eval_path)
    baseline_label = _default_experiment_label(baseline_eval_path)
    return causal_gain_dir(hydro_exp_dir, baseline_label)


def _load_station_ids(checkpoint_path: str) -> List[int]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    return [int(x) for x in checkpoint.get("station_ids", [])]


def _metric_key(payload: Dict, preferred: str, legacy: str) -> str:
    if preferred in payload:
        return preferred
    if legacy in payload:
        return legacy
    raise KeyError(f"Missing metric key: {preferred} / {legacy}")


def _mean_rows(values: List[List[float]]) -> np.ndarray:
    return np.asarray([float(np.mean(v)) for v in values], dtype=np.float64)


def _load_station_metadata() -> pd.DataFrame:
    cfg = AppConfig()
    info = pd.read_csv(cfg.stations_info_file)
    info["station_id"] = info["station_id"].astype(int)
    return info


def _build_gain_frame(hydro_eval: Dict, baseline_eval: Dict, hydro_ckpt: str, baseline_ckpt: str) -> pd.DataFrame:
    hydro_ids = _load_station_ids(hydro_ckpt)
    baseline_ids = _load_station_ids(baseline_ckpt)
    if hydro_ids != baseline_ids:
        raise ValueError("station_ids between hydro and baseline checkpoints are not aligned")

    hydro_mae = _mean_rows(hydro_eval["per_node_mae"])
    base_mae = _mean_rows(baseline_eval["per_node_mae"])
    hydro_rmse = _mean_rows(hydro_eval["per_node_rmse"])
    base_rmse = _mean_rows(baseline_eval["per_node_rmse"])
    hydro_smape = _mean_rows(hydro_eval["per_node_smape"])
    base_smape = _mean_rows(baseline_eval["per_node_smape"])

    hydro_norm_mae = _mean_rows(hydro_eval[_metric_key(hydro_eval, "normalized_per_node_mae", "_normalizedper_node_mae")])
    base_norm_mae = _mean_rows(baseline_eval[_metric_key(baseline_eval, "normalized_per_node_mae", "_normalizedper_node_mae")])
    hydro_norm_rmse = _mean_rows(hydro_eval[_metric_key(hydro_eval, "normalized_per_node_rmse", "_normalizedper_node_rmse")])
    base_norm_rmse = _mean_rows(baseline_eval[_metric_key(baseline_eval, "normalized_per_node_rmse", "_normalizedper_node_rmse")])
    hydro_norm_smape = _mean_rows(hydro_eval[_metric_key(hydro_eval, "normalized_per_node_smape", "_normalizedper_node_smape")])
    base_norm_smape = _mean_rows(baseline_eval[_metric_key(baseline_eval, "normalized_per_node_smape", "_normalizedper_node_smape")])

    df = pd.DataFrame(
        {
            "station_id": hydro_ids,
            "hydro_mae": hydro_mae,
            "baseline_mae": base_mae,
            "causal_gain_mae": base_mae - hydro_mae,
            "hydro_rmse": hydro_rmse,
            "baseline_rmse": base_rmse,
            "causal_gain_rmse": base_rmse - hydro_rmse,
            "hydro_smape": hydro_smape,
            "baseline_smape": base_smape,
            "causal_gain_smape": base_smape - hydro_smape,
            "hydro_normalized_mae": hydro_norm_mae,
            "baseline_normalized_mae": base_norm_mae,
            "causal_gain_normalized_mae": base_norm_mae - hydro_norm_mae,
            "hydro_normalized_rmse": hydro_norm_rmse,
            "baseline_normalized_rmse": base_norm_rmse,
            "causal_gain_normalized_rmse": base_norm_rmse - hydro_norm_rmse,
            "hydro_normalized_smape": hydro_norm_smape,
            "baseline_normalized_smape": base_norm_smape,
            "causal_gain_normalized_smape": base_norm_smape - hydro_norm_smape,
        }
    )

    info = _load_station_metadata()
    df = df.merge(info, on="station_id", how="left")
    df["benefit_station"] = (df["causal_gain_mae"] > 0) & (df["causal_gain_rmse"] > 0)
    return df


def _overall_summary(df: pd.DataFrame) -> Dict:
    return {
        "station_count": int(len(df)),
        "benefit_station_count": int(df["benefit_station"].sum()),
        "benefit_station_ratio": float(df["benefit_station"].mean()),
        "positive_mae_gain_count": int((df["causal_gain_mae"] > 0).sum()),
        "positive_rmse_gain_count": int((df["causal_gain_rmse"] > 0).sum()),
        "avg_causal_gain_mae": float(df["causal_gain_mae"].mean()),
        "avg_causal_gain_rmse": float(df["causal_gain_rmse"].mean()),
        "avg_causal_gain_smape": float(df["causal_gain_smape"].mean()),
        "avg_causal_gain_normalized_mae": float(df["causal_gain_normalized_mae"].mean()),
        "avg_causal_gain_normalized_rmse": float(df["causal_gain_normalized_rmse"].mean()),
        "avg_causal_gain_normalized_smape": float(df["causal_gain_normalized_smape"].mean()),
    }


def _group_summary(df: pd.DataFrame, group_col: str) -> List[Dict]:
    grouped = (
        df.groupby(group_col, dropna=False)
        .agg(
            station_count=("station_id", "count"),
            benefit_station_count=("benefit_station", "sum"),
            avg_causal_gain_mae=("causal_gain_mae", "mean"),
            avg_causal_gain_rmse=("causal_gain_rmse", "mean"),
            avg_causal_gain_normalized_mae=("causal_gain_normalized_mae", "mean"),
            avg_causal_gain_normalized_rmse=("causal_gain_normalized_rmse", "mean"),
        )
        .reset_index()
    )
    grouped["benefit_station_ratio"] = grouped["benefit_station_count"] / grouped["station_count"]
    return grouped.sort_values(["benefit_station_ratio", "benefit_station_count"], ascending=False).to_dict("records")


def _save_histogram(df: pd.DataFrame, output_dir: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(df["causal_gain_normalized_mae"], bins=40, color="#1f77b4", alpha=0.8)
    axes[0].axvline(0.0, color="black", linestyle="--", linewidth=1)
    axes[0].set_title("Station-level Causal Gain (Normalized MAE)")
    axes[0].set_xlabel("Baseline - HydroCD")
    axes[0].set_ylabel("Station count")

    axes[1].hist(df["causal_gain_normalized_rmse"], bins=40, color="#ff7f0e", alpha=0.8)
    axes[1].axvline(0.0, color="black", linestyle="--", linewidth=1)
    axes[1].set_title("Station-level Causal Gain (Normalized RMSE)")
    axes[1].set_xlabel("Baseline - HydroCD")
    axes[1].set_ylabel("Station count")

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "causal_gain_histograms.png"))
    plt.close(fig)


def _save_basin_plot(df: pd.DataFrame, output_dir: str) -> None:
    basin_df = (
        df.groupby("basin", dropna=False)
        .agg(
            station_count=("station_id", "count"),
            benefit_station_count=("benefit_station", "sum"),
            avg_gain=("causal_gain_normalized_mae", "mean"),
        )
        .reset_index()
    )
    basin_df["benefit_ratio"] = basin_df["benefit_station_count"] / basin_df["station_count"]
    basin_df = basin_df.sort_values("benefit_ratio", ascending=False)

    fig, ax = plt.subplots(figsize=(11, 5))
    colors = ["#2ca02c" if x >= 0 else "#d62728" for x in basin_df["avg_gain"]]
    ax.bar(basin_df["basin"].astype(str), basin_df["benefit_ratio"], color=colors, alpha=0.85)
    ax.set_title("Benefit Station Ratio by Basin")
    ax.set_ylabel("Benefit station ratio")
    ax.set_xlabel("Basin")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "causal_gain_basin_ratio.png"))
    plt.close(fig)


def _save_top_station_plot(df: pd.DataFrame, output_dir: str) -> None:
    top = df.sort_values("causal_gain_normalized_mae", ascending=False).head(15).copy()
    top["label"] = top["station_id"].astype(str) + "_" + top["river"].fillna("NA").astype(str)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(top["label"], top["causal_gain_normalized_mae"], color="#17becf", alpha=0.85)
    ax.set_title("Top 15 Stations by Normalized MAE Causal Gain")
    ax.set_ylabel("Normalized MAE gain")
    ax.set_xlabel("Station")
    ax.tick_params(axis="x", rotation=60)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "causal_gain_top_stations.png"))
    plt.close(fig)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Analyze causal gain from two evaluation results")
    parser.add_argument("--hydro_eval", type=str, default=EXPLICIT_HYDRO_EVAL)
    parser.add_argument("--hydro_checkpoint", type=str, default=EXPLICIT_HYDRO_CHECKPOINT)
    parser.add_argument("--baseline_eval", type=str, default=EXPLICIT_BASELINE_EVAL)
    parser.add_argument("--baseline_checkpoint", type=str, default=EXPLICIT_BASELINE_CHECKPOINT)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    hydro_eval_path = _resolve_input_path(args.hydro_eval)
    hydro_checkpoint_path = _resolve_input_path(args.hydro_checkpoint)
    baseline_eval_path = _resolve_input_path(args.baseline_eval)
    baseline_checkpoint_path = _resolve_input_path(args.baseline_checkpoint)

    hydro_eval = _read_json(hydro_eval_path)
    baseline_eval = _read_json(baseline_eval_path)
    df = _build_gain_frame(hydro_eval, baseline_eval, hydro_checkpoint_path, baseline_checkpoint_path)

    output_dir = args.output_dir or _default_output_dir(hydro_eval_path, baseline_eval_path)
    os.makedirs(output_dir, exist_ok=True)

    summary = {
        "hydro_eval": hydro_eval_path,
        "baseline_eval": baseline_eval_path,
        "hydro_checkpoint": hydro_checkpoint_path,
        "baseline_checkpoint": baseline_checkpoint_path,
        "overall": _overall_summary(df),
        "basin_summary": _group_summary(df, "basin"),
        "type_summary": _group_summary(df, "type"),
        "province_summary": _group_summary(df, "province"),
        "top_positive_gain_stations": df.sort_values("causal_gain_normalized_mae", ascending=False).head(20).to_dict("records"),
        "top_negative_gain_stations": df.sort_values("causal_gain_normalized_mae", ascending=True).head(20).to_dict("records"),
    }

    csv_path = os.path.join(output_dir, "causal_gain_per_station.csv")
    json_path = os.path.join(output_dir, "causal_gain_summary.json")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    _save_histogram(df, output_dir)
    _save_basin_plot(df, output_dir)
    _save_top_station_plot(df, output_dir)

    print("Causal Gain Summary")
    print("=" * 50)
    print(f"Station count: {summary['overall']['station_count']}")
    print(f"Benefit station count: {summary['overall']['benefit_station_count']}")
    print(f"Benefit station ratio: {summary['overall']['benefit_station_ratio']:.4f}")
    print(f"Average normalized MAE gain: {summary['overall']['avg_causal_gain_normalized_mae']:.6f}")
    print(f"Average normalized RMSE gain: {summary['overall']['avg_causal_gain_normalized_rmse']:.6f}")
    print(f"Saved summary to {json_path}")
    print(f"Saved station table to {csv_path}")
    print(f"Saved plots to {output_dir}")


if __name__ == "__main__":
    main()
