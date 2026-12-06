import argparse
import json
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
try:
    import torch
except Exception:
    torch = None

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

try:
    from scipy import stats
except Exception:
    stats = None


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "../../../"))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


DEFAULT_EXPERIMENT_DIR = os.path.join(PROJECT_ROOT, "experiments", "20260330_052703")
DEFAULT_STATIONS_INFO = os.path.join(PROJECT_ROOT, "data", "real", "stations_info_1.csv")
DEFAULT_CHECKPOINT = os.path.join(DEFAULT_EXPERIMENT_DIR, "checkpoints", "best_model.pth")
DEFAULT_WATER_QUALITY_FILLED = os.path.join(PROJECT_ROOT, "data", "real", "water_quality_filled.csv")
DEFAULT_WATER_QUALITY_RAW = os.path.join(PROJECT_ROOT, "data", "real", "water_quality.csv")

try:
    from wq_causal.config import AppConfig
    from wq_causal.utils.analysis_paths import (
        causal_structure_dir,
        full_causal_structure_dir,
        full_topology_dir,
        topology_dir,
    )
    from wq_causal.data import create_dataloaders
    from wq_causal.utils.evaluate import denormalize_batch, load_model
    from wq_causal.utils.experiment import get_station_ids, load_experiment_state, unwrap_dataset
except Exception:
    AppConfig = None
    causal_structure_dir = None
    full_causal_structure_dir = None
    full_topology_dir = None
    topology_dir = None
    create_dataloaders = None
    denormalize_batch = None
    get_station_ids = None
    load_model = None
    load_experiment_state = None
    unwrap_dataset = None


def _resolve_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(CURRENT_DIR, path))


def _safe_full_topology_dir(experiment_dir: str) -> str:
    if callable(full_topology_dir):
        return str(full_topology_dir(experiment_dir))
    return os.path.join(experiment_dir, "analysis_full", "20_structure", "topology")


def _safe_topology_dir(experiment_dir: str) -> str:
    if callable(topology_dir):
        return str(topology_dir(experiment_dir))
    return os.path.join(experiment_dir, "analysis", "report")


def _safe_full_causal_structure_dir(experiment_dir: str) -> str:
    if callable(full_causal_structure_dir):
        return str(full_causal_structure_dir(experiment_dir))
    return os.path.join(experiment_dir, "analysis_full", "20_structure", "causal_deep_dive")


def _resolve_water_quality_path() -> str:
    if os.path.exists(DEFAULT_WATER_QUALITY_FILLED):
        return DEFAULT_WATER_QUALITY_FILLED
    return DEFAULT_WATER_QUALITY_RAW


def _read_json(path: str) -> Optional[Dict]:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _first_existing_path(candidates: List[str]) -> Optional[str]:
    return next((path for path in candidates if os.path.exists(path)), None)


def _safe_float(value: object) -> Optional[float]:
    try:
        out = float(value)
    except Exception:
        return None
    if math.isnan(out):
        return None
    return out


def _load_norm_params_from_loader(test_loader) -> Tuple[Optional[Dict], str]:
    if torch is None:
        return None, "torch_unavailable"
    if unwrap_dataset is None:
        return None, "unwrap_dataset_unavailable"
    try:
        dataset = unwrap_dataset(test_loader)
    except Exception:
        return None, "unwrap_failed"
    norm_params = getattr(dataset, "norm_params", None)
    if norm_params is not None:
        return norm_params, "dataset.norm_params"
    processor = getattr(dataset, "processor", None)
    if processor is None:
        return None, "none"
    try:
        cache_path = processor._get_cache_path()
        cache_base = os.path.basename(cache_path)
        norm_base = cache_base.replace("dataset_cache_", "norm_params_")
        processed_dir = getattr(getattr(processor, "config", None), "processed_data_dir", None)
        if processed_dir:
            norm_path = os.path.join(processed_dir, norm_base)
            if os.path.exists(norm_path):
                return torch.load(norm_path, map_location="cpu"), norm_path
    except Exception:
        pass
    return None, "none"


def _edge_key(src_id: object, dst_id: object) -> str:
    return f"{str(src_id)}->{str(dst_id)}"


def _gini(series: pd.Series) -> Optional[float]:
    arr = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return None
    if np.all(arr == 0):
        return 0.0
    arr = np.sort(arr)
    n = len(arr)
    index = np.arange(1, n + 1, dtype=np.float64)
    gini = (2.0 * np.sum(index * arr) / (n * np.sum(arr))) - (n + 1.0) / n
    return _safe_float(gini)


def _label_temporal_class(value: float) -> str:
    if value >= 0.8:
        return "persistent"
    if value >= 0.2:
        return "intermittent"
    return "flickering"


def _lag_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c.startswith("lag_")]


def _compute_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    lag_cols = _lag_columns(df)
    arr = df[lag_cols].to_numpy(dtype=np.float64)
    lag_sum = arr.sum(axis=1)
    idx = np.arange(arr.shape[1], dtype=np.float64)
    dominant_lag = arr.argmax(axis=1)
    mean_lag = np.divide((arr * idx).sum(axis=1), lag_sum, out=np.full(len(df), np.nan), where=lag_sum > 0)
    prob = np.divide(arr, lag_sum[:, None], out=np.zeros_like(arr), where=lag_sum[:, None] > 0)
    peak_mass = prob.max(axis=1)
    entropy = -(prob * np.log(prob + 1e-12)).sum(axis=1)
    norm_entropy = np.divide(entropy, np.log(arr.shape[1]), out=np.zeros(len(df)), where=arr.shape[1] > 1)
    effective_lag_count = np.exp(entropy)
    nonzero_lag_count = (arr > 0).sum(axis=1)
    out = df.copy()
    out["dominant_lag"] = dominant_lag.astype(int)
    out["mean_lag"] = mean_lag
    out["lag_peak_mass"] = peak_mass
    out["lag_entropy"] = norm_entropy
    out["effective_lag_count"] = effective_lag_count
    out["nonzero_lag_count"] = nonzero_lag_count.astype(int)
    if "presence_ratio" not in out.columns:
        out["presence_ratio"] = 0.0
    if "count" not in out.columns:
        out["count"] = 0.0
    out["temporal_class"] = pd.to_numeric(out["presence_ratio"], errors="coerce").fillna(0.0).map(_label_temporal_class)
    out["reuse_count"] = pd.to_numeric(out["count"], errors="coerce")
    out["reuse_ratio"] = pd.to_numeric(out["presence_ratio"], errors="coerce")
    return out


def _load_edges(path_edges: str, path_profile: str, edge_type: str) -> pd.DataFrame:
    profile = pd.read_csv(path_profile, dtype={"src_id": str, "dst_id": str})
    if os.path.exists(path_edges):
        edges = pd.read_csv(path_edges, dtype={"src_id": str, "dst_id": str})
    else:
        # Some analysis_full exports only keep lag profiles. Reconstruct a minimal edge table on the fly.
        edges = profile[["src_id", "dst_id"]].copy()
        if "weight" in profile.columns:
            edges["weight"] = pd.to_numeric(profile["weight"], errors="coerce").fillna(0.0)
        else:
            lag_cols = _lag_columns(profile)
            if lag_cols:
                lag_sum = profile[lag_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).sum(axis=1)
                edges["weight"] = lag_sum
            else:
                edges["weight"] = 0.0
    edges["src_id"] = edges["src_id"].astype(str)
    edges["dst_id"] = edges["dst_id"].astype(str)
    profile["src_id"] = profile["src_id"].astype(str)
    profile["dst_id"] = profile["dst_id"].astype(str)
    merged = edges.merge(profile, on=["src_id", "dst_id"], how="left")
    merged["edge_type"] = edge_type
    return _compute_lag_features(merged)


def _load_station_metadata(path: str) -> pd.DataFrame:
    meta = pd.read_csv(path, dtype={"station_id": str})
    meta["station_id"] = meta["station_id"].astype(str)
    use_cols = [
        "station_id",
        "basin",
        "river",
        "type",
        "longitude",
        "latitude",
        "slope",
        "strahler_order",
        "shreve_order",
        "zheng_order",
        "upa",
        "length",
        "dir",
    ]
    keep_cols = [c for c in use_cols if c in meta.columns]
    return meta[keep_cols].copy()


def _enrich_edges(edges: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    out = edges.copy()
    out = out.merge(stations.add_prefix("src_"), left_on="src_id", right_on="src_station_id", how="left")
    out = out.merge(stations.add_prefix("dst_"), left_on="dst_id", right_on="dst_station_id", how="left")
    out["same_basin"] = out["src_basin"].eq(out["dst_basin"])
    out["same_river"] = out["src_river"].eq(out["dst_river"])
    out["same_type"] = out["src_type"].eq(out["dst_type"])
    numeric_pairs = ["slope", "strahler_order", "shreve_order", "zheng_order", "upa", "length"]
    for col in numeric_pairs:
        src_col = f"src_{col}"
        dst_col = f"dst_{col}"
        out[src_col] = pd.to_numeric(out[src_col], errors="coerce")
        out[dst_col] = pd.to_numeric(out[dst_col], errors="coerce")
        out[f"delta_{col}"] = out[src_col] - out[dst_col]
        out[f"abs_delta_{col}"] = (out[src_col] - out[dst_col]).abs()
    out["weight"] = pd.to_numeric(out["weight"], errors="coerce")
    out["presence_ratio"] = pd.to_numeric(out["presence_ratio"], errors="coerce")
    out["internal_basin"] = np.where(out["same_basin"], out["src_basin"], pd.NA)
    out["internal_river"] = np.where(out["same_river"], out["src_river"], pd.NA)
    out["src_order_bin"] = out["src_strahler_order"].map(_order_bin)
    out["dst_order_bin"] = out["dst_strahler_order"].map(_order_bin)
    out["order_transition"] = out["src_order_bin"].astype(str) + "->" + out["dst_order_bin"].astype(str)
    return out


def _group_summary(df: pd.DataFrame, group_col: str, min_edges: int = 1) -> pd.DataFrame:
    grouped = (
        df.groupby(group_col, dropna=False)
        .agg(
            edge_count=("src_id", "count"),
            unique_src=("src_id", "nunique"),
            unique_dst=("dst_id", "nunique"),
            mean_weight=("weight", "mean"),
            weight_sum=("weight", "sum"),
            mean_presence=("presence_ratio", "mean"),
            persistent_ratio=("temporal_class", lambda s: float((s == "persistent").mean())),
            intermittent_ratio=("temporal_class", lambda s: float((s == "intermittent").mean())),
            flickering_ratio=("temporal_class", lambda s: float((s == "flickering").mean())),
            mean_lag=("mean_lag", "mean"),
            median_lag=("mean_lag", "median"),
            max_lag=("mean_lag", "max"),
            long_lag_ratio=("mean_lag", lambda s: float((s >= 18).mean())),
            mean_lag_entropy=("lag_entropy", "mean"),
            mean_lag_peak_mass=("lag_peak_mass", "mean"),
            mean_reuse_ratio=("reuse_ratio", "mean"),
            mean_reuse_count=("reuse_count", "mean"),
        )
        .reset_index()
    )
    grouped = grouped[grouped["edge_count"] >= min_edges].copy()
    grouped = grouped.sort_values(["edge_count", "weight_sum"], ascending=[False, False])
    return grouped


def _order_bin(value: object) -> str:
    num = _safe_float(value)
    if num is None:
        return "unknown"
    if num <= 2:
        return "low_1_2"
    if num <= 5:
        return "mid_3_5"
    return "high_6_plus"


def _quantile(series: pd.Series, q: float) -> Optional[float]:
    valid = pd.to_numeric(series, errors="coerce").dropna()
    if len(valid) == 0:
        return None
    return _safe_float(valid.quantile(q))


def _mann_whitney(x: pd.Series, y: pd.Series) -> Tuple[Optional[float], Optional[float]]:
    if stats is None:
        return None, None
    if len(x) == 0 or len(y) == 0:
        return None, None
    try:
        result = stats.mannwhitneyu(x, y, alternative="two-sided")
        return _safe_float(result.statistic), _safe_float(result.pvalue)
    except Exception:
        return None, None


def _spearman(x: pd.Series, y: pd.Series) -> Tuple[Optional[float], Optional[float]]:
    if stats is None:
        rho = x.corr(y, method="spearman")
        return _safe_float(rho), None
    try:
        result = stats.spearmanr(x, y, nan_policy="omit")
        return _safe_float(result.correlation), _safe_float(result.pvalue)
    except Exception:
        rho = x.corr(y, method="spearman")
        return _safe_float(rho), None


def _compare_binary_groups(df: pd.DataFrame, flag_col: str, metrics: List[str]) -> pd.DataFrame:
    rows = []
    left = df[df[flag_col] == True]
    right = df[df[flag_col] == False]
    for metric in metrics:
        x = pd.to_numeric(left[metric], errors="coerce").dropna()
        y = pd.to_numeric(right[metric], errors="coerce").dropna()
        stat, pvalue = _mann_whitney(x, y)
        rows.append(
            {
                "flag": flag_col,
                "metric": metric,
                "true_count": int(len(x)),
                "false_count": int(len(y)),
                "true_mean": _safe_float(x.mean()),
                "false_mean": _safe_float(y.mean()),
                "true_median": _safe_float(x.median()),
                "false_median": _safe_float(y.median()),
                "mean_diff_true_minus_false": _safe_float(x.mean() - y.mean()) if len(x) and len(y) else None,
                "mann_whitney_u": stat,
                "pvalue": pvalue,
            }
        )
    return pd.DataFrame(rows)


def _attribute_correlations(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    attrs = ["delta_slope", "delta_strahler_order", "delta_shreve_order", "delta_zheng_order", "delta_upa", "delta_length"]
    targets = ["weight", "presence_ratio", "mean_lag", "lag_entropy", "lag_peak_mass"]
    for attr in attrs:
        for target in targets:
            sub = df[[attr, target]].dropna()
            if len(sub) < 5:
                continue
            rho, pvalue = _spearman(sub[attr], sub[target])
            rows.append(
                {
                    "attribute": attr,
                    "target": target,
                    "n": int(len(sub)),
                    "spearman_rho": rho,
                    "pvalue": pvalue,
                    "abs_rho": abs(rho) if rho is not None else None,
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["abs_rho", "n"], ascending=[False, False])
    return out


def _temporal_class_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("temporal_class")
        .agg(
            edge_count=("src_id", "count"),
            mean_weight=("weight", "mean"),
            median_weight=("weight", "median"),
            mean_presence_ratio=("presence_ratio", "mean"),
            median_presence_ratio=("presence_ratio", "median"),
            mean_lag=("mean_lag", "mean"),
            median_lag=("mean_lag", "median"),
            mean_lag_entropy=("lag_entropy", "mean"),
            median_lag_entropy=("lag_entropy", "median"),
            mean_lag_peak_mass=("lag_peak_mass", "mean"),
            median_lag_peak_mass=("lag_peak_mass", "median"),
            mean_reuse_count=("reuse_count", "mean"),
            median_reuse_count=("reuse_count", "median"),
        )
        .reset_index()
    )
    order = pd.Categorical(summary["temporal_class"], categories=["persistent", "intermittent", "flickering"], ordered=True)
    summary["temporal_class"] = order
    summary = summary.sort_values("temporal_class").reset_index(drop=True)
    return summary


def _backbone_opportunistic_labels(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    median_weight = _quantile(out["weight"], 0.5) or 0.0
    q25_weight = _quantile(out["weight"], 0.25) or 0.0
    q25_reuse = _quantile(out["reuse_count"], 0.25) or 0.0
    out["backbone_edge"] = (
        (out["presence_ratio"] >= 0.95)
        & (out["weight"] >= median_weight)
        & (out["lag_peak_mass"] >= 0.9)
    )
    out["opportunistic_edge"] = (
        (out["presence_ratio"] < 0.2)
        | (
            (out["presence_ratio"] < 0.8)
            & (out["reuse_count"] <= q25_reuse)
            & (out["weight"] <= q25_weight)
        )
    )
    out["structure_role"] = "middle"
    out.loc[out["opportunistic_edge"], "structure_role"] = "opportunistic"
    out.loc[out["backbone_edge"], "structure_role"] = "backbone"
    return out


def _structure_role_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("structure_role")
        .agg(
            edge_count=("src_id", "count"),
            mean_weight=("weight", "mean"),
            median_weight=("weight", "median"),
            mean_presence_ratio=("presence_ratio", "mean"),
            median_presence_ratio=("presence_ratio", "median"),
            mean_lag=("mean_lag", "mean"),
            median_lag=("mean_lag", "median"),
            mean_lag_entropy=("lag_entropy", "mean"),
            mean_lag_peak_mass=("lag_peak_mass", "mean"),
            mean_reuse_count=("reuse_count", "mean"),
            median_reuse_count=("reuse_count", "median"),
        )
        .reset_index()
    )
    order = pd.Categorical(summary["structure_role"], categories=["backbone", "middle", "opportunistic"], ordered=True)
    summary["structure_role"] = order
    return summary.sort_values("structure_role").reset_index(drop=True)


def _edge_reuse_distribution(df: pd.DataFrame) -> pd.DataFrame:
    bins = [0, 0.2, 0.8, 0.95, 1.000001]
    labels = ["<0.2", "0.2-0.8", "0.8-0.95", ">=0.95"]
    out = df.copy()
    out["reuse_bin"] = pd.cut(out["presence_ratio"], bins=bins, labels=labels, include_lowest=True)
    summary = (
        out.groupby(["reuse_bin", "temporal_class"], dropna=False)
        .agg(edge_count=("src_id", "count"), mean_weight=("weight", "mean"), mean_lag=("mean_lag", "mean"))
        .reset_index()
    )
    return summary


def _order_bin_summary(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    summary = (
        df.groupby(group_col, dropna=False)
        .agg(
            edge_count=("src_id", "count"),
            mean_weight=("weight", "mean"),
            mean_presence_ratio=("presence_ratio", "mean"),
            persistent_ratio=("temporal_class", lambda s: float((s == "persistent").mean())),
            mean_lag=("mean_lag", "mean"),
            median_lag=("mean_lag", "median"),
            mean_lag_entropy=("lag_entropy", "mean"),
            mean_lag_peak_mass=("lag_peak_mass", "mean"),
        )
        .reset_index()
        .sort_values(["edge_count", "mean_lag"], ascending=[False, False])
    )
    return summary


def _recurrence_summary(df: pd.DataFrame) -> pd.DataFrame:
    presence = pd.to_numeric(df["presence_ratio"], errors="coerce").dropna()
    reuse = pd.to_numeric(df["reuse_count"], errors="coerce").dropna()
    mean_presence = _safe_float(presence.mean())
    std_presence = _safe_float(presence.std())
    mean_reuse = _safe_float(reuse.mean())
    std_reuse = _safe_float(reuse.std())
    row = {
        "edge_count": int(len(df)),
        "presence_mean": mean_presence,
        "presence_median": _safe_float(presence.median()),
        "presence_std": std_presence,
        "presence_cv": _safe_float(std_presence / mean_presence) if mean_presence not in (None, 0) and std_presence is not None else None,
        "presence_q10": _quantile(presence, 0.10),
        "presence_q25": _quantile(presence, 0.25),
        "presence_q50": _quantile(presence, 0.50),
        "presence_q75": _quantile(presence, 0.75),
        "presence_q90": _quantile(presence, 0.90),
        "presence_q95": _quantile(presence, 0.95),
        "presence_gini": _gini(presence),
        "reuse_mean": mean_reuse,
        "reuse_median": _safe_float(reuse.median()),
        "reuse_std": std_reuse,
        "reuse_cv": _safe_float(std_reuse / mean_reuse) if mean_reuse not in (None, 0) and std_reuse is not None else None,
        "reuse_q10": _quantile(reuse, 0.10),
        "reuse_q25": _quantile(reuse, 0.25),
        "reuse_q50": _quantile(reuse, 0.50),
        "reuse_q75": _quantile(reuse, 0.75),
        "reuse_q90": _quantile(reuse, 0.90),
        "reuse_q95": _quantile(reuse, 0.95),
        "reuse_gini": _gini(reuse),
        "ratio_ge_0_95": _safe_float((presence >= 0.95).mean()),
        "ratio_ge_0_90": _safe_float((presence >= 0.90).mean()),
        "ratio_ge_0_80": _safe_float((presence >= 0.80).mean()),
        "ratio_lt_0_20": _safe_float((presence < 0.20).mean()),
        "ratio_lt_0_05": _safe_float((presence < 0.05).mean()),
    }
    return pd.DataFrame([row])


def _recurrence_bin_summary(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    bins = [0.0, 0.05, 0.20, 0.50, 0.80, 0.95, 1.000001]
    labels = ["<0.05", "0.05-0.2", "0.2-0.5", "0.5-0.8", "0.8-0.95", ">=0.95"]
    out["presence_bin"] = pd.cut(out["presence_ratio"], bins=bins, labels=labels, include_lowest=True, right=False)
    summary = (
        out.groupby("presence_bin", dropna=False)
        .agg(
            edge_count=("src_id", "count"),
            edge_ratio=("src_id", lambda s: float(len(s)) / float(len(out)) if len(out) else np.nan),
            mean_weight=("weight", "mean"),
            mean_lag=("mean_lag", "mean"),
            mean_lag_entropy=("lag_entropy", "mean"),
            mean_lag_peak_mass=("lag_peak_mass", "mean"),
            mean_same_river=("same_river", lambda s: float(pd.Series(s).fillna(False).astype(bool).mean())),
            mean_same_type=("same_type", lambda s: float(pd.Series(s).fillna(False).astype(bool).mean())),
            mean_reuse_count=("reuse_count", "mean"),
        )
        .reset_index()
    )
    return summary


def _threshold_sensitivity(df: pd.DataFrame, thresholds: Optional[List[float]] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if thresholds is None:
        thresholds = [0.70, 0.80, 0.90, 0.95]
    out = df.copy()
    out["edge_key"] = out["src_id"].astype(str) + "->" + out["dst_id"].astype(str)
    set_map: Dict[float, set] = {}
    rows: List[Dict] = []
    for threshold in thresholds:
        subset = out[out["presence_ratio"] >= threshold].copy()
        key_set = set(subset["edge_key"].tolist())
        set_map[threshold] = key_set
        rows.append(
            {
                "threshold": threshold,
                "edge_count": int(len(subset)),
                "edge_ratio": _safe_float(len(subset) / len(out)) if len(out) else None,
                "mean_weight": _safe_float(subset["weight"].mean()),
                "mean_lag": _safe_float(subset["mean_lag"].mean()),
                "mean_lag_entropy": _safe_float(subset["lag_entropy"].mean()),
                "mean_same_river": _safe_float(subset["same_river"].fillna(False).astype(bool).mean()),
            }
        )
    overlap_rows: List[Dict] = []
    for i, left in enumerate(thresholds):
        for right in thresholds[i + 1:]:
            a = set_map[left]
            b = set_map[right]
            inter = len(a & b)
            union = len(a | b)
            overlap_rows.append(
                {
                    "left_threshold": left,
                    "right_threshold": right,
                    "left_count": len(a),
                    "right_count": len(b),
                    "intersection_count": inter,
                    "union_count": union,
                    "jaccard": _safe_float(inter / union) if union else None,
                    "right_in_left_ratio": _safe_float(inter / len(b)) if len(b) else None,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(overlap_rows)


def _spatial_role_summary(df: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    src = (
        df.groupby("src_id")
        .agg(
            backbone_out_count=("backbone_edge", "sum"),
            opportunistic_out_count=("opportunistic_edge", "sum"),
            all_out_count=("dst_id", "count"),
            backbone_out_strength=("weight", lambda s: float(s[df.loc[s.index, "backbone_edge"]].sum())),
            opportunistic_out_strength=("weight", lambda s: float(s[df.loc[s.index, "opportunistic_edge"]].sum())),
        )
        .reset_index()
        .rename(columns={"src_id": "station_id"})
    )
    dst = (
        df.groupby("dst_id")
        .agg(
            backbone_in_count=("backbone_edge", "sum"),
            opportunistic_in_count=("opportunistic_edge", "sum"),
            all_in_count=("src_id", "count"),
        )
        .reset_index()
        .rename(columns={"dst_id": "station_id"})
    )
    out = stations.merge(src, on="station_id", how="left").merge(dst, on="station_id", how="left")
    fill_cols = [
        "backbone_out_count", "opportunistic_out_count", "all_out_count",
        "backbone_out_strength", "opportunistic_out_strength",
        "backbone_in_count", "opportunistic_in_count", "all_in_count"
    ]
    for col in fill_cols:
        out[col] = out[col].fillna(0)
    out["backbone_source_bias"] = out["backbone_out_count"] - out["backbone_in_count"]
    out["opportunistic_source_bias"] = out["opportunistic_out_count"] - out["opportunistic_in_count"]
    return out.sort_values(["backbone_out_count", "backbone_out_strength"], ascending=[False, False])


def _top_station_case_edges(df: pd.DataFrame, station_roles: pd.DataFrame, top_n: int = 5, per_station_top_k: int = 8) -> pd.DataFrame:
    top_station_ids = station_roles.sort_values("out_strength", ascending=False).head(top_n)["station_id"].astype(str).tolist()
    subset = df[df["src_id"].isin(top_station_ids)].copy()
    subset["station_rank"] = subset["src_id"].map({sid: i + 1 for i, sid in enumerate(top_station_ids)})
    subset = subset.sort_values(["station_rank", "weight", "presence_ratio"], ascending=[True, False, False])
    subset = subset.groupby("src_id", as_index=False, group_keys=False).head(per_station_top_k).copy()
    keep_cols = [
        "src_id", "dst_id", "src_basin", "src_river", "src_type", "dst_basin", "dst_river", "dst_type",
        "weight", "presence_ratio", "mean_lag", "dominant_lag", "lag_entropy", "lag_peak_mass",
        "temporal_class", "structure_role", "same_river", "same_type"
    ]
    keep_cols = [c for c in keep_cols if c in subset.columns]
    return subset[keep_cols]


def _station_roles(df: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    out_stats = (
        df.groupby("src_id")
        .agg(
            out_degree=("dst_id", "count"),
            out_strength=("weight", "sum"),
            out_mean_presence=("presence_ratio", "mean"),
            out_mean_lag=("mean_lag", "mean"),
            out_persistent_ratio=("temporal_class", lambda s: float((s == "persistent").mean())),
        )
        .reset_index()
        .rename(columns={"src_id": "station_id"})
    )
    in_stats = (
        df.groupby("dst_id")
        .agg(
            in_degree=("src_id", "count"),
            in_strength=("weight", "sum"),
            in_mean_presence=("presence_ratio", "mean"),
            in_mean_lag=("mean_lag", "mean"),
            in_persistent_ratio=("temporal_class", lambda s: float((s == "persistent").mean())),
        )
        .reset_index()
        .rename(columns={"dst_id": "station_id"})
    )
    merged = stations.merge(out_stats, on="station_id", how="left").merge(in_stats, on="station_id", how="left")
    fill_cols = [
        "out_degree",
        "out_strength",
        "out_mean_presence",
        "out_mean_lag",
        "out_persistent_ratio",
        "in_degree",
        "in_strength",
        "in_mean_presence",
        "in_mean_lag",
        "in_persistent_ratio",
    ]
    for col in fill_cols:
        merged[col] = merged[col].fillna(0)
    merged["net_strength"] = merged["out_strength"] - merged["in_strength"]
    merged["net_degree"] = merged["out_degree"] - merged["in_degree"]
    merged["role_score"] = merged["net_strength"]
    merged = merged.sort_values(["out_strength", "in_strength"], ascending=[False, False])
    return merged


def _counting_summary(experiment_dir: str, edges: pd.DataFrame) -> Dict:
    full_topo_dir = _safe_full_topology_dir(experiment_dir)
    topo_dir = _safe_topology_dir(experiment_dir)
    topo_summary = (
        _read_json(
            _first_existing_path(
                [
                    os.path.join(full_topo_dir, "topology_compare_summary.json"),
                    os.path.join(topo_dir, "topology_compare_summary.json"),
                    os.path.join(experiment_dir, "analysis", "topology_compare_summary.json"),
                ]
            )
            or ""
        )
        or {}
    )
    base_bypass = (
        _read_json(
            _first_existing_path(
                [
                    os.path.join(full_topo_dir, "base_bypass_summary.json"),
                    os.path.join(topo_dir, "base_bypass_summary.json"),
                    os.path.join(experiment_dir, "analysis", "report", "base_bypass_summary.json"),
                ]
            )
            or ""
        )
        or {}
    )
    unique_total = int(len(edges))
    direct_topology_limit = topo_summary.get("topology_edge_count")
    activated_direct = base_bypass.get("base_edge_count")
    activated_bypass = base_bypass.get("bypass_edge_count")
    direct_activation_ratio = None
    if direct_topology_limit and activated_direct is not None:
        direct_activation_ratio = float(activated_direct) / float(direct_topology_limit)
    return {
        "candidate_direct_topology_edges": direct_topology_limit,
        "activated_direct_edges": activated_direct,
        "activated_bypass_edges": activated_bypass,
        "aggregated_unique_edges": unique_total,
        "direct_activation_ratio": direct_activation_ratio,
        "counting_note": "aggregated_unique_edges counts unique (src,dst) pairs rather than the full edge×time×lag activation volume",
    }


def _science_leads(
    edges: pd.DataFrame,
    basin_summary: pd.DataFrame,
    river_summary: pd.DataFrame,
    river_summary_strict: pd.DataFrame,
    order_bin_summary: pd.DataFrame,
    order_transition_summary: pd.DataFrame,
    comparisons: pd.DataFrame,
    correlations: pd.DataFrame,
    station_roles: pd.DataFrame,
    spatial_role_summary: pd.DataFrame,
    top_station_case_edges: pd.DataFrame,
    structure_role_summary: pd.DataFrame,
    counting: Dict,
) -> List[Dict]:
    leads: List[Dict] = []
    class_ratio = edges["temporal_class"].value_counts(normalize=True).to_dict()
    persistent_ratio = class_ratio.get("persistent", 0.0)
    flickering_ratio = class_ratio.get("flickering", 0.0)
    leads.append(
        {
            "theme": "temporal_architecture",
            "finding": f"Persistent edges account for {persistent_ratio:.3f} of aggregated unique edges, whereas flickering edges account for {flickering_ratio:.3f}.",
            "scientific_question": "Does the national water-quality causal graph consist of a stable backbone plus a small set of transient event-like links?",
        }
    )
    lag_by_class = edges.groupby("temporal_class")["mean_lag"].median().to_dict()
    if lag_by_class:
        ordered = ", ".join(f"{k}={v:.2f}" for k, v in sorted(lag_by_class.items()))
        leads.append(
            {
                "theme": "lag_vs_temporal_class",
                "finding": f"Median mean lag differs across temporal classes ({ordered}).",
                "scientific_question": "Are stable and transient causal edges governed by distinct propagation time scales?",
            }
        )
    if not comparisons.empty:
        same_river_rows = comparisons[comparisons["flag"] == "same_river"]
        for metric in ["weight", "presence_ratio", "mean_lag"]:
            row = same_river_rows[same_river_rows["metric"] == metric]
            if not row.empty:
                r = row.iloc[0]
                leads.append(
                    {
                        "theme": f"same_river_{metric}",
                        "finding": f"For {metric}, same-river edges show mean {r['true_mean']:.4f} versus {r['false_mean']:.4f} for cross-river edges.",
                        "scientific_question": "Does sharing the same river channel impose a measurable constraint on causal strength, persistence, or propagation lag?",
                    }
                )
                break
    if not river_summary.empty:
        top_river = river_summary.sort_values("mean_lag", ascending=False).iloc[0]
        leads.append(
            {
                "theme": "river_scale_lag",
                "finding": f"The river with the highest internal mean lag is {top_river['internal_river']} ({top_river['mean_lag']:.2f}, n={int(top_river['edge_count'])}).",
                "scientific_question": "Why do some rivers sustain markedly longer causal propagation delays than others?",
            }
        )
    if not river_summary_strict.empty:
        top_river_strict = river_summary_strict.sort_values("mean_lag", ascending=False).iloc[0]
        leads.append(
            {
                "theme": "river_scale_lag_strict",
                "finding": f"After enforcing a stricter river sample threshold, {top_river_strict['internal_river']} still has the highest internal mean lag ({top_river_strict['mean_lag']:.2f}, n={int(top_river_strict['edge_count'])}).",
                "scientific_question": "Do long-lag rivers remain identifiable after excluding small-sample rivers?",
            }
        )
    if not basin_summary.empty:
        top_basin = basin_summary.sort_values("mean_lag", ascending=False).iloc[0]
        leads.append(
            {
                "theme": "basin_scale_lag",
                "finding": f"The basin with the highest internal mean lag is {top_basin['internal_basin']} ({top_basin['mean_lag']:.2f}, n={int(top_basin['edge_count'])}).",
                "scientific_question": "Do broad regional hydrological regimes modulate propagation speed even after river-level effects are considered?",
            }
        )
    if not order_bin_summary.empty:
        high = order_bin_summary[order_bin_summary["src_order_bin"] == "high_6_plus"]
        low = order_bin_summary[order_bin_summary["src_order_bin"] == "low_1_2"]
        if not high.empty and not low.empty:
            h = high.iloc[0]
            l = low.iloc[0]
            leads.append(
                {
                    "theme": "order_bin_lag_entropy",
                    "finding": f"High-order source bins show mean lag entropy {h['mean_lag_entropy']:.3f} versus {l['mean_lag_entropy']:.3f} for low-order source bins, with mean lag {h['mean_lag']:.2f} versus {l['mean_lag']:.2f}.",
                    "scientific_question": "Does river-network hierarchy control not only lag magnitude but also how concentrated lag profiles are?",
                }
            )
    if not order_transition_summary.empty:
        top_transition = order_transition_summary.sort_values("mean_lag", ascending=False).iloc[0]
        leads.append(
            {
                "theme": "order_transition",
                "finding": f"The longest-lag order transition is {top_transition['order_transition']} with mean lag {top_transition['mean_lag']:.2f} (n={int(top_transition['edge_count'])}).",
                "scientific_question": "Are certain source-to-destination river-order transitions especially prone to delayed causal propagation?",
            }
        )
    if not structure_role_summary.empty:
        backbone = structure_role_summary[structure_role_summary["structure_role"].astype(str) == "backbone"]
        opportunistic = structure_role_summary[structure_role_summary["structure_role"].astype(str) == "opportunistic"]
        if not backbone.empty and not opportunistic.empty:
            b = backbone.iloc[0]
            o = opportunistic.iloc[0]
            leads.append(
                {
                    "theme": "backbone_vs_opportunistic",
                    "finding": f"Backbone edges show mean weight {b['mean_weight']:.3f} and mean reuse count {b['mean_reuse_count']:.0f}, whereas opportunistic edges show {o['mean_weight']:.3f} and {o['mean_reuse_count']:.0f}.",
                    "scientific_question": "Can the aggregated causal graph be decomposed into a repeatedly reused backbone and a low-strength opportunistic layer?",
                }
            )
    if not correlations.empty:
        top_corr = correlations.iloc[0]
        leads.append(
            {
                "theme": "morphology_correlation",
                "finding": f"The strongest morphology association is {top_corr['attribute']} vs {top_corr['target']} with Spearman rho={top_corr['spearman_rho']:.3f} (n={int(top_corr['n'])}).",
                "scientific_question": "Which channel morphology gradients most strongly constrain causal persistence and lag structure?",
            }
        )
    if not station_roles.empty:
        top_station = station_roles.sort_values("out_strength", ascending=False).iloc[0]
        leads.append(
            {
                "theme": "station_roles",
                "finding": f"Station {top_station['station_id']} has the largest outgoing causal strength ({top_station['out_strength']:.3f}) in {top_station.get('river', 'NA')}.",
                "scientific_question": "Do a small number of source-like stations dominate causal broadcasting, and are they tied to specific river orders or catchment positions?",
            }
        )
    if not spatial_role_summary.empty:
        top_spatial = spatial_role_summary.sort_values("backbone_out_count", ascending=False).iloc[0]
        leads.append(
            {
                "theme": "spatial_backbone_source",
                "finding": f"Station {top_spatial['station_id']} has the largest backbone outgoing count ({int(top_spatial['backbone_out_count'])}) in {top_spatial.get('river', 'NA')}.",
                "scientific_question": "Are backbone sources spatially clustered in particular rivers or network positions?",
            }
        )
    if not top_station_case_edges.empty:
        same_river_ratio = float(top_station_case_edges["same_river"].mean())
        leads.append(
            {
                "theme": "top_station_case",
                "finding": f"Among top-source case edges, the same-river share is {same_river_ratio:.3f}.",
                "scientific_question": "Do the strongest source stations primarily broadcast along the same river, or do they bridge across river labels?",
            }
        )
    if counting.get("direct_activation_ratio") is not None:
        leads.append(
            {
                "theme": "sparsity_scale",
                "finding": f"Only {counting['direct_activation_ratio']:.3f} of candidate direct-topology edges survive into the aggregated causal graph.",
                "scientific_question": "How much of the physically admissible graph becomes part of the stable causal backbone after temporal aggregation?",
            }
        )
    return leads


def _save_temporal_class_plot(edges: pd.DataFrame, output_dir: str) -> None:
    counts = edges["temporal_class"].value_counts().reindex(["persistent", "intermittent", "flickering"], fill_value=0)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(counts.index.tolist(), counts.values.tolist(), color=["#1b9e77", "#d95f02", "#7570b3"])
    ax.set_title("Temporal class distribution of causal edges")
    ax.set_xlabel("Temporal class")
    ax.set_ylabel("Edge count")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "temporal_class_distribution.png"))
    plt.close(fig)


def _save_presence_histogram(edges: pd.DataFrame, output_dir: str) -> None:
    values = pd.to_numeric(edges["presence_ratio"], errors="coerce").dropna()
    if values.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(values, bins=np.linspace(0, 1, 21), color="#4c78a8", edgecolor="white")
    axes[0].set_title("Presence ratio distribution")
    axes[0].set_xlabel("presence_ratio")
    axes[0].set_ylabel("Edge count")
    q = values.quantile([0.1, 0.5, 0.9]).to_dict()
    xs = np.sort(values.to_numpy())
    ys = np.arange(1, len(xs) + 1, dtype=np.float64) / len(xs)
    axes[1].plot(xs, ys, color="#1b9e77")
    axes[1].set_title("Presence ratio cumulative distribution")
    axes[1].set_xlabel("presence_ratio")
    axes[1].set_ylabel("Cumulative share")
    for quantile in [0.1, 0.5, 0.9]:
        x = q.get(quantile)
        if x is not None and not np.isnan(x):
            axes[1].axvline(x, color="#d95f02", linestyle="--", linewidth=1)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "presence_ratio_distribution.png"))
    plt.close(fig)


def _save_recurrence_bin_plot(summary: pd.DataFrame, output_dir: str) -> None:
    if summary.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(summary["presence_bin"].astype(str), summary["edge_count"], color="#4c78a8")
    axes[0].set_title("Edge count by presence bin")
    axes[0].tick_params(axis="x", rotation=25)
    axes[1].bar(summary["presence_bin"].astype(str), summary["mean_weight"], color="#1b9e77")
    axes[1].set_title("Mean weight by presence bin")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "presence_bin_summary.png"))
    plt.close(fig)


def _save_threshold_sensitivity_plot(summary: pd.DataFrame, output_dir: str) -> None:
    if summary.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(summary["threshold"], summary["edge_count"], marker="o", color="#4c78a8")
    axes[0].set_title("High-recurrence edge count by threshold")
    axes[0].set_xlabel("presence threshold")
    axes[0].set_ylabel("edge_count")
    axes[1].plot(summary["threshold"], summary["mean_weight"], marker="o", color="#1b9e77")
    axes[1].set_title("Mean weight by high-recurrence threshold")
    axes[1].set_xlabel("presence threshold")
    axes[1].set_ylabel("mean_weight")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "threshold_sensitivity.png"))
    plt.close(fig)


def _apply_publication_style(ax, hide_top_right: bool = True) -> None:
    ax.grid(False)
    if hide_top_right:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="both", labelsize=9, width=0.8, length=3)


def _save_q1_presence_weight_lag_entropy_bubble(edges: pd.DataFrame, output_dir: str) -> None:
    required = ["presence_ratio", "weight", "mean_lag", "lag_entropy"]
    if edges.empty or any(col not in edges.columns for col in required):
        return
    plot_df = edges[required].copy()
    for col in required:
        plot_df[col] = pd.to_numeric(plot_df[col], errors="coerce")
    plot_df = plot_df.replace([np.inf, -np.inf], np.nan).dropna()
    if plot_df.empty:
        return

    lag_root = np.sqrt(np.clip(plot_df["mean_lag"].to_numpy(dtype=float), a_min=0.0, a_max=None))
    lag_min = float(np.nanmin(lag_root))
    lag_max = float(np.nanmax(lag_root))
    if lag_max <= lag_min:
        sizes = np.full(len(plot_df), 64.0)
    else:
        sizes = 24.0 + 180.0 * (lag_root - lag_min) / (lag_max - lag_min)

    entropy_vals = plot_df["lag_entropy"].to_numpy(dtype=float)
    cmin = float(np.nanpercentile(entropy_vals, 5))
    cmax = float(np.nanpercentile(entropy_vals, 95))
    if not np.isfinite(cmin) or not np.isfinite(cmax) or cmax <= cmin:
        cmin = float(np.nanmin(entropy_vals))
        cmax = float(np.nanmax(entropy_vals))
    if not np.isfinite(cmin) or not np.isfinite(cmax) or cmax <= cmin:
        cmin, cmax = 0.0, 1.0

    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    scatter = ax.scatter(
        plot_df["presence_ratio"],
        plot_df["weight"],
        s=sizes,
        c=entropy_vals,
        cmap="viridis",
        vmin=cmin,
        vmax=cmax,
        alpha=0.72,
        edgecolors="white",
        linewidths=0.35,
    )

    cutoff = float(plot_df.loc[plot_df["presence_ratio"] < 1.0, "presence_ratio"].median()) if (plot_df["presence_ratio"] < 1.0).any() else None
    if cutoff is not None and np.isfinite(cutoff):
        ax.axvline(cutoff, color="#9a9a9a", linestyle="--", linewidth=1.0)
        ax.text(cutoff + 0.01, ax.get_ylim()[1] * 0.97, f"non-saturated median = {cutoff:.2f}", fontsize=8, color="#666666", va="top")
    ax.axvline(1.0, color="#1f4e79", linestyle=":", linewidth=1.0)

    ax.set_xlim(-0.02, 1.03)
    ax.set_xlabel("Presence ratio")
    ax.set_ylabel("Edge weight")
    ax.set_title("Presence frequency and temporal structure", loc="left", fontsize=11, fontweight="bold")
    ax.text(
        0.02,
        0.98,
        "Bubble size: mean lag\nColour: lag entropy",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color="#4d4d4d",
    )
    _apply_publication_style(ax)

    cbar = fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.035)
    cbar.set_label("Lag entropy", fontsize=9)
    cbar.ax.tick_params(labelsize=8, width=0.8, length=3)
    cbar.outline.set_linewidth(0.8)

    lag_quantiles = np.unique(np.round(np.nanpercentile(plot_df["mean_lag"], [25, 50, 75]), 1))
    handles = []
    labels = []
    for q in lag_quantiles:
        q_root = math.sqrt(max(float(q), 0.0))
        if lag_max <= lag_min:
            s = 64.0
        else:
            s = 24.0 + 180.0 * (q_root - lag_min) / (lag_max - lag_min)
        handles.append(ax.scatter([], [], s=s, facecolor="#bdbdbd", edgecolor="#7f7f7f", linewidth=0.35, alpha=0.9))
        labels.append(f"{q:g}")
    ax.legend(
        handles,
        labels,
        title="Mean lag",
        frameon=False,
        fontsize=8,
        title_fontsize=8,
        loc="lower left",
    )

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "q1_presence_weight_lag_entropy_bubble.png"), dpi=300)
    plt.close(fig)


def _save_q1_temporal_class_triptych(summary: pd.DataFrame, output_dir: str) -> None:
    if summary.empty:
        return
    order = ["persistent", "intermittent", "flickering"]
    plot_df = summary.copy()
    plot_df["temporal_class"] = pd.Categorical(plot_df["temporal_class"], categories=order, ordered=True)
    plot_df = plot_df.sort_values("temporal_class")
    total_edges = float(pd.to_numeric(plot_df["edge_count"], errors="coerce").sum())
    if total_edges <= 0:
        return
    plot_df["edge_ratio_pct"] = 100.0 * pd.to_numeric(plot_df["edge_count"], errors="coerce") / total_edges
    colors = ["#1f4e79", "#6baed6", "#d95f02"]

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))
    panels = [
        ("edge_ratio_pct", "A  Edge share", "Edge share (%)", False),
        ("mean_weight", "B  Mean weight", "Mean weight", False),
        ("mean_reuse_count", "C  Mean reuse count", "Mean reuse count", True),
    ]
    for ax, (col, title, ylabel, use_log), color in zip(axes, panels, [colors, colors, colors]):
        vals = pd.to_numeric(plot_df[col], errors="coerce").to_numpy(dtype=float)
        ax.bar(plot_df["temporal_class"].astype(str), vals, color=colors, width=0.72)
        if use_log:
            ax.set_yscale("log")
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xlabel("")
        for i, v in enumerate(vals):
            if np.isnan(v):
                continue
            if use_log:
                ax.text(i, v * 1.08, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
            else:
                ax.text(i, v + max(vals) * 0.03, f"{v:.3g}", ha="center", va="bottom", fontsize=8)
        _apply_publication_style(ax)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(os.path.join(output_dir, "q1_temporal_class_triptych.png"), dpi=300)
    plt.close(fig)


def _save_q1_recurrence_triptych(
    recurrence_summary: pd.DataFrame,
    recurrence_bin_summary: pd.DataFrame,
    output_dir: str,
) -> None:
    if recurrence_summary.empty or recurrence_bin_summary.empty:
        return
    row = recurrence_summary.iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    ax1, ax2, ax3 = axes

    labels1 = ["median", "q10", ">=0.95", "<0.05"]
    vals1 = [
        float(row["presence_median"]),
        float(row["presence_q10"]),
        100.0 * float(row["ratio_ge_0_95"]),
        100.0 * float(row["ratio_lt_0_05"]),
    ]
    colors1 = ["#4c78a8", "#9ecae9", "#1f4e79", "#c44e52"]
    ax1.bar(labels1, vals1, color=colors1, width=0.72)
    ax1.set_title("A  Recurrence concentration", loc="left", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Value / share (%)")
    for i, v in enumerate(vals1):
        txt = f"{v:.3f}" if i < 2 else f"{v:.1f}"
        ax1.text(i, v + max(vals1) * 0.03, txt, ha="center", va="bottom", fontsize=8)
    _apply_publication_style(ax1)

    plot_df = recurrence_bin_summary.copy()
    plot_df["edge_ratio_pct"] = 100.0 * pd.to_numeric(plot_df["edge_ratio"], errors="coerce")
    ax2.bar(plot_df["presence_bin"].astype(str), plot_df["edge_ratio_pct"], color="#4c78a8", width=0.72)
    ax2.set_title("B  Edge share by recurrence tier", loc="left", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Edge share (%)")
    ax2.tick_params(axis="x", rotation=25)
    for i, v in enumerate(plot_df["edge_ratio_pct"]):
        ax2.text(i, float(v) + max(plot_df["edge_ratio_pct"]) * 0.02, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    _apply_publication_style(ax2)

    focus = plot_df[plot_df["presence_bin"].astype(str).isin(["<0.05", ">=0.95"])].copy()
    if focus.empty:
        focus = plot_df.head(2).copy()
    ax3.bar(focus["presence_bin"].astype(str), pd.to_numeric(focus["mean_weight"], errors="coerce"), color=["#c44e52", "#1f4e79"][: len(focus)], width=0.6)
    ax3.set_title("C  Tail vs backbone strength", loc="left", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Mean weight")
    for i, v in enumerate(pd.to_numeric(focus["mean_weight"], errors="coerce")):
        ax3.text(i, float(v) + max(pd.to_numeric(focus["mean_weight"], errors="coerce")) * 0.04, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    _apply_publication_style(ax3)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(os.path.join(output_dir, "q1_recurrence_triptych.png"), dpi=300)
    plt.close(fig)


def _save_q1_edge_context_triptych(summary: pd.DataFrame, output_dir: str) -> None:
    if summary.empty:
        return
    order = ["short_tail_lt_0_05", "flickering_lt_0_20", "persistent_ge_0_80", "high_recurrence_ge_0_95"]
    label_map = {
        "short_tail_lt_0_05": "<0.05",
        "flickering_lt_0_20": "<0.20",
        "persistent_ge_0_80": ">=0.80",
        "high_recurrence_ge_0_95": ">=0.95",
    }
    plot_df = summary[summary["edge_group"].astype(str).isin(order)].copy()
    if plot_df.empty:
        return
    plot_df["edge_group"] = pd.Categorical(plot_df["edge_group"], categories=order, ordered=True)
    plot_df = plot_df.sort_values("edge_group")
    labels = [label_map.get(str(x), str(x)) for x in plot_df["edge_group"]]
    colors = ["#c44e52", "#dd8452", "#64b5cd", "#1f4e79"][: len(plot_df)]

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.8))
    panels = [
        ("mean_endpoint_wq_class", "A  Water-quality background", "Mean endpoint class"),
        ("mean_endpoint_bad_quality_ratio", "B  Bad-quality share", "Bad-quality ratio"),
        ("mean_weight", "C  Edge strength", "Mean weight"),
    ]
    for ax, (col, title, ylabel) in zip(axes, panels):
        vals = pd.to_numeric(plot_df[col], errors="coerce").to_numpy(dtype=float)
        ax.bar(labels, vals, color=colors, width=0.7)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel)
        for i, v in enumerate(vals):
            if np.isnan(v):
                continue
            ax.text(i, v + max(vals) * 0.03, f"{v:.3g}", ha="center", va="bottom", fontsize=8)
        _apply_publication_style(ax)
    fig.tight_layout(w_pad=1.6)
    fig.savefig(os.path.join(output_dir, "q1_edge_context_triptych.png"), dpi=300)
    plt.close(fig)


def _save_q1_time_aligned_triptych(summary: pd.DataFrame, output_dir: str) -> None:
    if summary.empty:
        return
    order = ["high_recurrence_ge_0_95", "short_tail_lt_0_05"]
    label_map = {"high_recurrence_ge_0_95": ">=0.95", "short_tail_lt_0_05": "<0.05"}
    plot_df = summary[summary["edge_group"].astype(str).isin(order)].copy()
    if len(plot_df) < 2:
        return
    plot_df["edge_group"] = pd.Categorical(plot_df["edge_group"], categories=order, ordered=True)
    plot_df = plot_df.sort_values("edge_group")
    labels = [label_map.get(str(x), str(x)) for x in plot_df["edge_group"]]
    colors = ["#1f4e79", "#c44e52"]

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))
    panels = [
        ("mean_src_bad_rate", "A  Source bad-state rate", "Rate"),
        ("mean_dst_bad_rate_at_lag", "B  Destination bad-state rate", "Rate"),
        ("mean_bad_excess", "C  Absolute risk increment", "Bad excess"),
    ]
    for ax, (col, title, ylabel) in zip(axes, panels):
        vals = pd.to_numeric(plot_df[col], errors="coerce").to_numpy(dtype=float)
        ax.bar(labels, vals, color=colors, width=0.62)
        ax.set_ylim(0, max(vals) * 1.25 if np.nanmax(vals) > 0 else 1)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel)
        for i, v in enumerate(vals):
            ax.text(i, v + max(vals) * 0.04, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        _apply_publication_style(ax)
    fig.tight_layout(w_pad=1.6)
    fig.savefig(os.path.join(output_dir, "q1_time_aligned_triptych.png"), dpi=300)
    plt.close(fig)


def _save_q3_lag_structure_figure(
    edges: pd.DataFrame,
    comparisons: pd.DataFrame,
    order_transition_summary: pd.DataFrame,
    output_dir: str,
) -> None:
    if edges.empty or comparisons.empty or order_transition_summary.empty:
        return

    plot_edges = edges.copy()
    for col in ["presence_ratio", "mean_lag", "lag_entropy", "lag_peak_mass"]:
        plot_edges[col] = pd.to_numeric(plot_edges[col], errors="coerce")
    plot_edges = plot_edges.dropna(subset=["presence_ratio", "mean_lag", "lag_entropy", "lag_peak_mass"])
    if plot_edges.empty:
        return

    non1 = plot_edges.loc[plot_edges["presence_ratio"] < 1.0, "presence_ratio"]
    cut = float(non1.median()) if not non1.empty else 1.0

    def _fg(val: float) -> str:
        if pd.isna(val):
            return "unknown"
        if val == 1.0:
            return "high"
        if val < cut:
            return "low"
        return "mid"

    plot_edges["frequency_group"] = plot_edges["presence_ratio"].apply(_fg)
    lag_bins = [0, 6, 12, 24, 48, np.inf]
    lag_labels = ["0-5", "6-11", "12-23", "24-47", "48+"]
    plot_edges["lag_bin"] = pd.cut(plot_edges["mean_lag"], bins=lag_bins, labels=lag_labels, right=False)
    freq_share = pd.crosstab(plot_edges["frequency_group"], plot_edges["lag_bin"], normalize="index").reindex(
        index=["low", "mid", "high"], columns=lag_labels, fill_value=0.0
    )

    same_river_df = comparisons[comparisons["flag"].astype(str) == "same_river"].copy()
    metric_map = {
        "mean_lag": "mean_lag",
        "lag_entropy": "lag_entropy",
        "lag_peak_mass": "lag_peak_mass",
    }
    river_summary = {}
    for metric, key in metric_map.items():
        row = same_river_df[same_river_df["metric"].astype(str) == metric]
        if row.empty:
            return
        river_summary[key] = {
            "same": float(row.iloc[0]["true_mean"]),
            "diff": float(row.iloc[0]["false_mean"]),
        }

    trans = order_transition_summary.copy()
    for col in ["edge_count", "mean_lag", "mean_lag_entropy", "mean_lag_peak_mass"]:
        trans[col] = pd.to_numeric(trans[col], errors="coerce")
    trans = trans.dropna(subset=["edge_count", "mean_lag", "mean_lag_entropy", "mean_lag_peak_mass"])
    trans = trans[trans["edge_count"] >= 30].sort_values("mean_lag", ascending=False).head(6)
    if trans.empty:
        return

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2), gridspec_kw={"width_ratios": [1.05, 0.95, 1.15]})
    ax1, ax2, ax3 = axes

    # A. lag-band composition across frequency groups
    stack_colors = ["#d9e3f0", "#9ecae1", "#6baed6", "#3182bd", "#08519c"]
    bottom = np.zeros(len(freq_share))
    x = np.arange(len(freq_share.index))
    for label, color in zip(lag_labels, stack_colors):
        vals = (freq_share[label].to_numpy(dtype=float) * 100.0)
        ax1.bar(x, vals, bottom=bottom, color=color, width=0.72, edgecolor="white", linewidth=0.5, label=label)
        bottom += vals
    ax1.set_xticks(x)
    ax1.set_xticklabels(["low", "mid", "high"])
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("Edge share within group (%)")
    ax1.set_title("A  Lag Bands Across Frequency Groups", loc="left", fontsize=11, fontweight="bold")
    ax1.legend(frameon=False, fontsize=7.5, ncol=1, loc="upper left")
    _apply_publication_style(ax1)

    # B. same-river vs different-river
    labels = ["Different-river", "Same-river"]
    xpos = np.arange(2)
    lag_vals = [river_summary["mean_lag"]["diff"], river_summary["mean_lag"]["same"]]
    ax2.bar(xpos, lag_vals, color=["#c7d4e8", "#4c78a8"], width=0.62)
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(labels, rotation=10)
    ax2.set_ylabel("Mean lag")
    ax2.set_title("B  River-Path Control On Lag Shape", loc="left", fontsize=11, fontweight="bold")
    for i, v in enumerate(lag_vals):
        ax2.text(i, v + max(lag_vals) * 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    _apply_publication_style(ax2)

    ax2b = ax2.twinx()
    entropy_vals = [river_summary["lag_entropy"]["diff"], river_summary["lag_entropy"]["same"]]
    peak_vals = [river_summary["lag_peak_mass"]["diff"], river_summary["lag_peak_mass"]["same"]]
    ax2b.plot(xpos, entropy_vals, color="#d95f02", marker="o", linewidth=1.5, markersize=4, label="Lag entropy")
    ax2b.plot(xpos, peak_vals, color="#1f4e79", marker="s", linewidth=1.5, markersize=4, label="Lag peak mass")
    ax2b.set_ylim(0, 1.0)
    ax2b.set_ylabel("Entropy / peak mass")
    ax2b.spines["top"].set_visible(False)
    ax2b.spines["right"].set_linewidth(0.8)
    ax2b.tick_params(axis="y", labelsize=8, width=0.8, length=3)
    ax2b.legend(frameon=False, fontsize=7.5, loc="upper left")

    # C. order-transition lag spectrum
    y = np.arange(len(trans))
    cvals = trans["mean_lag_entropy"].to_numpy(dtype=float)
    sizes = 40.0 + 180.0 * trans["edge_count"].to_numpy(dtype=float) / float(trans["edge_count"].max())
    ax3.hlines(y, xmin=0, xmax=trans["mean_lag"].to_numpy(dtype=float), color="#d9d9d9", linewidth=1.0)
    sc = ax3.scatter(
        trans["mean_lag"],
        y,
        s=sizes,
        c=cvals,
        cmap="viridis",
        edgecolors="white",
        linewidths=0.4,
        zorder=3,
    )
    ax3.set_yticks(y)
    ax3.set_yticklabels(trans["order_transition"].astype(str), fontsize=8)
    ax3.invert_yaxis()
    ax3.set_xlabel("Mean lag")
    ax3.set_title("C  Order-Transition Lag Spectrum", loc="left", fontsize=11, fontweight="bold")
    _apply_publication_style(ax3)
    cbar = fig.colorbar(sc, ax=ax3, fraction=0.055, pad=0.03)
    cbar.set_label("Lag entropy", fontsize=8)
    cbar.ax.tick_params(labelsize=8, width=0.8, length=3)
    cbar.outline.set_linewidth(0.8)
    for yi, lag, peak, n in zip(y, trans["mean_lag"], trans["mean_lag_peak_mass"], trans["edge_count"]):
        ax3.text(float(lag) + 0.25, yi, f"peak {float(peak):.2f}, n={int(n)}", va="center", fontsize=7.5, color="#4d4d4d")

    fig.tight_layout(w_pad=1.7)
    fig.savefig(os.path.join(output_dir, "q3_lag_structure_nature_style.png"), dpi=300)
    plt.close(fig)


def _save_q1_variable_direction_plot(output_dir: str) -> None:
    path = os.path.join(output_dir, "q1_real_short_edge_variable_direction_summary.csv")
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    if df.empty:
        return
    plot_df = df.copy()
    plot_df["metric_label"] = (
        plot_df["metric"].astype(str)
        .str.replace("mean_", "", regex=False)
        .str.replace("_anom", "", regex=False)
        .str.replace("_", " ", regex=False)
    )
    plot_df = plot_df.sort_values("mean_anom").reset_index(drop=True)
    y = np.arange(len(plot_df))
    colors = ["#c44e52" if float(v) < 0 else "#4c78a8" for v in pd.to_numeric(plot_df["mean_anom"], errors="coerce")]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax1, ax2 = axes
    vals = pd.to_numeric(plot_df["mean_anom"], errors="coerce").to_numpy(dtype=float)
    ax1.barh(y, vals, color=colors)
    ax1.axvline(0, color="#999999", linestyle="--", linewidth=1)
    ax1.set_yticks(y)
    ax1.set_yticklabels(plot_df["metric_label"], fontsize=9)
    ax1.set_xlabel("Mean anomaly")
    ax1.set_title("A  Variable anomaly direction", loc="left", fontsize=11, fontweight="bold")
    _apply_publication_style(ax1)

    pos = pd.to_numeric(plot_df["positive_count"], errors="coerce").to_numpy(dtype=float)
    neg = pd.to_numeric(plot_df["negative_count"], errors="coerce").to_numpy(dtype=float)
    ax2.barh(y, neg, color="#c44e52", label="Negative")
    ax2.barh(y, pos, left=neg, color="#4c78a8", label="Positive")
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlabel("Edge count")
    ax2.set_title("B  Sign consistency across edges", loc="left", fontsize=11, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8, loc="lower right")
    _apply_publication_style(ax2)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(os.path.join(output_dir, "q1_variable_direction_summary.png"), dpi=300)
    plt.close(fig)


def _save_q1_nature_summary_figure(
    edges: pd.DataFrame,
    recurrence_bin_summary: pd.DataFrame,
    threshold_overlap: pd.DataFrame,
    output_dir: str,
) -> None:
    if edges.empty or recurrence_bin_summary.empty or threshold_overlap.empty:
        return
    values = pd.to_numeric(edges["presence_ratio"], errors="coerce").dropna()
    if values.empty:
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax1, ax2, ax3, ax4 = axes.ravel()

    bins = np.linspace(0, 1, 31)
    ax1.hist(values, bins=bins, color="#cfd8e3", edgecolor="white")
    ax1.axvspan(0.0, 0.05, color="#c44e52", alpha=0.18)
    ax1.axvspan(0.95, 1.0, color="#4c78a8", alpha=0.18)
    ax1.axvline(0.95, color="#4c78a8", linestyle="--", linewidth=1)
    ax1.axvline(0.05, color="#c44e52", linestyle="--", linewidth=1)
    ax1.set_xlabel("Presence ratio")
    ax1.set_ylabel("Edge count")
    ax1.set_title("A  Recurrence distribution", loc="left", fontsize=11, fontweight="bold")
    _apply_publication_style(ax1)

    plot_df = recurrence_bin_summary.copy()
    plot_df["edge_ratio_pct"] = 100.0 * pd.to_numeric(plot_df["edge_ratio"], errors="coerce")
    ax2.bar(
        plot_df["presence_bin"].astype(str),
        plot_df["edge_ratio_pct"],
        color=["#c44e52", "#dd8452", "#ccb974", "#64b5cd", "#4c78a8", "#1f4e79"][: len(plot_df)],
    )
    ax2.set_xlabel("Presence ratio bin")
    ax2.set_ylabel("Edge share (%)")
    ax2.set_title("B  Structured recurrence tiers", loc="left", fontsize=11, fontweight="bold")
    ax2.tick_params(axis="x", rotation=25)
    for x, y in enumerate(plot_df["edge_ratio_pct"]):
        ax2.text(x, float(y) + 1.0, f"{y:.1f}", ha="center", va="bottom", fontsize=8)
    _apply_publication_style(ax2)

    thresholds = sorted(set(threshold_overlap["left_threshold"]).union(set(threshold_overlap["right_threshold"])))
    mat = pd.DataFrame(np.eye(len(thresholds)), index=thresholds, columns=thresholds, dtype=float)
    for _, row in threshold_overlap.iterrows():
        l = float(row["left_threshold"])
        r = float(row["right_threshold"])
        j = float(row["jaccard"])
        mat.loc[l, r] = j
        mat.loc[r, l] = j
    im = ax3.imshow(mat.to_numpy(dtype=float), cmap="Blues", vmin=0.94, vmax=1.0, interpolation="nearest")
    ax3.set_xticks(range(len(thresholds)))
    ax3.set_yticks(range(len(thresholds)))
    ax3.set_xticklabels([str(t) for t in thresholds], fontsize=9)
    ax3.set_yticklabels([str(t) for t in thresholds], fontsize=9)
    ax3.set_xlabel("Threshold")
    ax3.set_ylabel("Threshold")
    ax3.set_title("C  Backbone stability", loc="left", fontsize=11, fontweight="bold")
    ax3.set_aspect("equal", adjustable="box")
    ax3.set_anchor("C")
    ax3.set_xticks(np.arange(-0.5, len(thresholds), 1), minor=True)
    ax3.set_yticks(np.arange(-0.5, len(thresholds), 1), minor=True)
    ax3.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax3.tick_params(which="minor", bottom=False, left=False)
    for i in range(len(thresholds)):
        for j in range(len(thresholds)):
            ax3.text(j, i, f"{mat.iloc[i, j]:.3f}", ha="center", va="center", fontsize=8, color="#1b1b1b")
    _apply_publication_style(ax3, hide_top_right=False)

    q = values.quantile([0.1, 0.5, 0.9]).to_dict()
    xs = np.sort(values.to_numpy())
    ys = np.arange(1, len(xs) + 1, dtype=np.float64) / len(xs)
    ax4.plot(xs, ys, color="#4c78a8", linewidth=2)
    for quantile, color, label in [(0.1, "#999999", "q10"), (0.5, "#333333", "median"), (0.9, "#c44e52", "q90")]:
        x = q.get(quantile)
        if x is not None and not np.isnan(x):
            ax4.axvline(x, color=color, linestyle="--", linewidth=1)
            ax4.text(float(x), 0.08 + 0.06 * list(q.keys()).index(quantile), label, color=color, fontsize=8, rotation=90)
    ax4.set_xlabel("Presence ratio")
    ax4.set_ylabel("Cumulative share")
    ax4.set_title("D  Concentration toward persistent edges", loc="left", fontsize=11, fontweight="bold")
    _apply_publication_style(ax4)

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "q1_recurrence_nature_style.png"), dpi=300)
    plt.close(fig)


def _save_q1_short_edge_nature_figure(
    variable_mode_table: pd.DataFrame,
    output_dir: str,
) -> None:
    if variable_mode_table.empty:
        return

    plot_df = variable_mode_table.copy()
    plot_df["edge_label"] = plot_df["src_id"].astype(str) + "→" + plot_df["dst_id"].astype(str)
    plot_df = plot_df.sort_values(["variable_mode", "joint_bad_rate", "activation_event_count"], ascending=[True, False, False]).reset_index(drop=True)
    colors = {
        "low_do_high_ntu_both_ends": "#4c78a8",
        "low_do_high_ntu_source_dominant": "#72b7b2",
        "low_do_both_ends_mixed_turbidity": "#dd8452",
        "mixed_response": "#c44e52",
    }
    bar_colors = [colors.get(v, "#999999") for v in plot_df["variable_mode"]]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax1, ax2, ax3, ax4 = axes.ravel()
    y = np.arange(len(plot_df))

    ax1.barh(y, plot_df["activation_event_count"], color=bar_colors)
    ax1.set_yticks(y)
    ax1.set_yticklabels(plot_df["edge_label"], fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Activation event count")
    ax1.set_title("A  Real activation frequency", loc="left", fontsize=11, fontweight="bold")
    _apply_publication_style(ax1)

    ax2.hlines(y, plot_df["mean_src_DO_anom"], plot_df["mean_dst_DO_anom"], color="#b0b0b0", linewidth=1.2)
    ax2.scatter(plot_df["mean_src_DO_anom"], y, color="#1f77b4", s=36, label="Source")
    ax2.scatter(plot_df["mean_dst_DO_anom"], y, color="#4c78a8", s=36, marker="s", label="Destination")
    ax2.axvline(0, color="#999999", linestyle="--", linewidth=1)
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.invert_yaxis()
    ax2.set_xlabel("DO anomaly")
    ax2.set_title("B  Low-DO signal", loc="left", fontsize=11, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8, loc="lower right")
    _apply_publication_style(ax2)

    ax3.hlines(y, plot_df["mean_src_NTU_anom"], plot_df["mean_dst_NTU_anom"], color="#b0b0b0", linewidth=1.2)
    ax3.scatter(plot_df["mean_src_NTU_anom"], y, color="#2ca02c", s=36, label="Source")
    ax3.scatter(plot_df["mean_dst_NTU_anom"], y, color="#59a14f", s=36, marker="s", label="Destination")
    ax3.axvline(0, color="#999999", linestyle="--", linewidth=1)
    ax3.set_yticks(y)
    ax3.set_yticklabels(plot_df["edge_label"], fontsize=9)
    ax3.invert_yaxis()
    ax3.set_xlabel("NTU anomaly")
    ax3.set_title("C  High-NTU signal", loc="left", fontsize=11, fontweight="bold")
    _apply_publication_style(ax3)

    ax4.barh(y, plot_df["joint_bad_rate"], color=bar_colors)
    ax4.set_yticks(y)
    ax4.set_yticklabels([])
    ax4.invert_yaxis()
    ax4.set_xlim(0, 1.0)
    ax4.set_xlabel("Joint bad-state rate")
    ax4.set_title("D  Joint stressed-state activation", loc="left", fontsize=11, fontweight="bold")
    _apply_publication_style(ax4)

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "q1_short_edge_modes_nature_style.png"), dpi=300)
    plt.close(fig)


def _extreme_score(x):
    abs_x = torch.abs(x)
    if abs_x.dim() >= 4:
        return abs_x.mean(dim=(-1, -2, -3))
    if abs_x.dim() == 3:
        return abs_x.mean(dim=(-1, -2))
    return abs_x.mean(dim=-1)


def _analyze_short_term_edges_vs_extremes(
    edges_df: pd.DataFrame,
    experiment_dir: str,
    checkpoint_path: str,
    device: str,
    output_dir: str,
    short_term_presence_max: float = 0.05,
    max_batches: int = 200,
    activation_top_pct: float = 0.10,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if torch is None or AppConfig is None or create_dataloaders is None or load_experiment_state is None or load_model is None:
        return pd.DataFrame(), pd.DataFrame()

    short_edges = edges_df[pd.to_numeric(edges_df["presence_ratio"], errors="coerce") <= float(short_term_presence_max)].copy()
    if short_edges.empty:
        return pd.DataFrame(), pd.DataFrame()
    short_edge_keys = set(_edge_key(r["src_id"], r["dst_id"]) for _, r in short_edges.iterrows())

    config, split_manifest, _ = load_experiment_state(exp_dir=experiment_dir, checkpoint_config=None)
    config.eval_batch_size = 2
    config.num_workers = 0
    config.device = device

    _, _, test_loader = create_dataloaders(config, split_spec=split_manifest)
    station_ids = get_station_ids(test_loader) or []
    norm_params, norm_source = _load_norm_params_from_loader(test_loader)
    model = load_model(checkpoint_path, torch.device(device), test_loader=test_loader, config=config)
    model.eval()

    rows: List[Dict] = []
    batch_count = 0
    with torch.no_grad():
        for batch in test_loader:
            batch_count += 1
            if max_batches and batch_count > max_batches:
                break

            out = model(batch, stage="stage2")
            B_causal = out.get("B_causal")
            edge_indices = out.get("edge_indices")
            if not isinstance(B_causal, list) or not isinstance(edge_indices, list):
                continue

            targets_f = batch.get("targets_f")
            masks_f = batch.get("masks_f")
            targets_h = batch.get("targets_h")
            masks_h = batch.get("masks_h")
            timestamps = batch.get("timestamp")

            if targets_f is None or masks_f is None:
                continue

            device_t = next(model.parameters()).device
            targets_f = targets_f.to(device_t)
            masks_f = masks_f.to(device_t)
            targets_h = targets_h.to(device_t) if targets_h is not None else None
            masks_h = masks_h.to(device_t) if masks_h is not None else None

            if norm_params is not None and denormalize_batch is not None:
                try:
                    targets_f_orig = denormalize_batch(targets_f, norm_params, device_t)
                except Exception:
                    targets_f_orig = targets_f
            else:
                targets_f_orig = targets_f

            valid_f = masks_f.to(dtype=targets_f_orig.dtype).unsqueeze(-1)
            targets_f_masked = targets_f_orig * valid_f
            sample_future_abs = _extreme_score(targets_f_masked)

            if targets_h is not None and masks_h is not None:
                if norm_params is not None and denormalize_batch is not None:
                    try:
                        targets_h_orig = denormalize_batch(targets_h, norm_params, device_t)
                    except Exception:
                        targets_h_orig = targets_h
                else:
                    targets_h_orig = targets_h
                valid_h = masks_h.to(dtype=targets_h_orig.dtype).unsqueeze(-1)
                targets_h_masked = targets_h_orig * valid_h
                sample_hist_abs = _extreme_score(targets_h_masked)
                sample_change_abs = torch.abs(sample_future_abs - sample_hist_abs)
            else:
                sample_hist_abs = torch.full_like(sample_future_abs, float("nan"))
                sample_change_abs = torch.full_like(sample_future_abs, float("nan"))

            B_batch = int(targets_f.shape[0])
            short_strength = torch.zeros(B_batch, device=device_t)
            short_hit_count = torch.zeros(B_batch, device=device_t)

            for t, (b_val, e_idx) in enumerate(zip(B_causal, edge_indices)):
                if b_val is None or e_idx is None:
                    continue
                if b_val.numel() == 0 or e_idx.numel() == 0:
                    continue
                edge_strength = b_val.abs().sum(dim=-1)
                src = e_idx[0].detach().cpu().numpy()
                dst = e_idx[1].detach().cpu().numpy()
                for ei in range(int(len(src))):
                    src_station = station_ids[int(src[ei])] if int(src[ei]) < len(station_ids) else src[ei]
                    dst_station = station_ids[int(dst[ei])] if int(dst[ei]) < len(station_ids) else dst[ei]
                    key = _edge_key(src_station, dst_station)
                    if key not in short_edge_keys:
                        continue
                    short_strength += edge_strength[:, ei]
                    short_hit_count += (edge_strength[:, ei] > 1e-6).to(dtype=short_strength.dtype)

            for i in range(B_batch):
                ts = None
                if isinstance(timestamps, list) and i < len(timestamps):
                    ts = str(timestamps[i])
                elif isinstance(timestamps, (tuple, np.ndarray)) and i < len(timestamps):
                    ts = str(timestamps[i])
                elif isinstance(timestamps, torch.Tensor) and i < int(timestamps.shape[0]):
                    ts = str(timestamps[i])

                rows.append(
                    {
                        "timestamp": ts,
                        "short_term_presence_max": float(short_term_presence_max),
                        "short_term_total_strength": _safe_float(short_strength[i].detach().cpu().item()),
                        "short_term_hit_count": _safe_float(short_hit_count[i].detach().cpu().item()),
                        "future_abs_mean": _safe_float(sample_future_abs[i].detach().cpu().item()),
                        "hist_abs_mean": _safe_float(sample_hist_abs[i].detach().cpu().item()),
                        "abs_change_mean": _safe_float(sample_change_abs[i].detach().cpu().item()),
                    }
                )

    df = pd.DataFrame(rows)
    if df.empty:
        return df, pd.DataFrame()

    df["short_term_total_strength"] = pd.to_numeric(df["short_term_total_strength"], errors="coerce").fillna(0.0)
    df["future_abs_mean"] = pd.to_numeric(df["future_abs_mean"], errors="coerce")
    df["abs_change_mean"] = pd.to_numeric(df["abs_change_mean"], errors="coerce")
    cutoff = float(df["short_term_total_strength"].quantile(1.0 - float(activation_top_pct)))
    df["short_term_active"] = df["short_term_total_strength"] >= cutoff

    def _group_stats(flag: bool) -> Dict:
        sub = df[df["short_term_active"] == flag]
        return {
            "active": flag,
            "n": int(len(sub)),
            "future_abs_mean": _safe_float(sub["future_abs_mean"].mean()),
            "abs_change_mean": _safe_float(sub["abs_change_mean"].mean()),
            "short_term_total_strength_mean": _safe_float(sub["short_term_total_strength"].mean()),
        }

    summary = pd.DataFrame([_group_stats(False), _group_stats(True)])
    summary["norm_source"] = norm_source
    summary["device"] = device

    df.to_csv(os.path.join(output_dir, "q1_short_term_edge_activation_samples.csv"), index=False, encoding="utf-8-sig")
    summary.to_csv(os.path.join(output_dir, "q1_short_term_edge_activation_summary.csv"), index=False, encoding="utf-8-sig")
    return df, summary


def _extract_real_short_edge_activation_events(
    edges_df: pd.DataFrame,
    experiment_dir: str,
    checkpoint_path: str,
    device: str,
    output_dir: str,
    water_quality_path: str,
    short_term_presence_max: float = 0.05,
    max_batches: int = 20,
    per_edge_top_k: int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if (
        torch is None
        or AppConfig is None
        or create_dataloaders is None
        or load_experiment_state is None
        or load_model is None
        or get_station_ids is None
    ):
        return pd.DataFrame(), pd.DataFrame()

    short_edges = edges_df[pd.to_numeric(edges_df["presence_ratio"], errors="coerce") <= float(short_term_presence_max)].copy()
    if short_edges.empty:
        return pd.DataFrame(), pd.DataFrame()
    short_edge_keys = set(_edge_key(r["src_id"], r["dst_id"]) for _, r in short_edges.iterrows())

    config, split_manifest, _ = load_experiment_state(exp_dir=experiment_dir, checkpoint_config=None)
    config.eval_batch_size = 2
    config.num_workers = 0
    config.device = device

    _, _, test_loader = create_dataloaders(config, split_spec=split_manifest)
    station_ids = get_station_ids(test_loader) or []
    station_to_idx = {str(station_id): idx for idx, station_id in enumerate(station_ids)}
    series_df = _load_station_water_quality_series(water_quality_path, station_ids=[str(x) for x in station_ids])
    regime_df = _station_water_quality_regime(water_quality_path)
    regime_lookup: Dict[str, Dict[str, object]] = {}
    if not regime_df.empty:
        regime_lookup = {
            str(row["station_id"]): row.to_dict()
            for _, row in regime_df.iterrows()
        }
    series_lookup: Dict[Tuple[str, pd.Timestamp], Dict[str, object]] = {}
    if not series_df.empty:
        for _, row in series_df.iterrows():
            ts = pd.to_datetime(row["tm"], errors="coerce")
            if pd.isna(ts):
                continue
            series_lookup[(str(row["station_id"]), ts)] = {
                "water_quality_class": _safe_float(row.get("water_quality_class")),
                "bad_quality": bool(row.get("bad_quality", False)),
                "extreme_quality": bool(row.get("extreme_quality", False)),
                "class_abs_diff": _safe_float(row.get("class_abs_diff")),
                "DO": _safe_float(row.get("DO")),
                "NH_N": _safe_float(row.get("NH_N")),
                "TP": _safe_float(row.get("TP")),
                "TN": _safe_float(row.get("TN")),
                "NTU": _safe_float(row.get("NTU")),
            }

    norm_params, norm_source = _load_norm_params_from_loader(test_loader)
    model = load_model(checkpoint_path, torch.device(device), test_loader=test_loader, config=config)
    model.eval()

    rows: List[Dict] = []
    batch_count = 0
    delta_hours = int(getattr(config, "delta_t", 4))
    t_in = int(getattr(config, "t_in", 0))

    with torch.no_grad():
        for batch in test_loader:
            batch_count += 1
            if max_batches and batch_count > max_batches:
                break

            out = model(batch, stage="stage2")
            B_causal = out.get("B_causal")
            edge_indices = out.get("edge_indices")
            if not isinstance(B_causal, list) or not isinstance(edge_indices, list):
                continue

            timestamps = batch.get("timestamp")
            B_batch = int(B_causal[0].shape[0]) if B_causal and B_causal[0] is not None else 0

            for history_idx, (b_val, e_idx) in enumerate(zip(B_causal, edge_indices)):
                if b_val is None or e_idx is None or b_val.numel() == 0 or e_idx.numel() == 0:
                    continue
                src = e_idx[0].detach().cpu().numpy()
                dst = e_idx[1].detach().cpu().numpy()
                lag_strength = b_val.abs()
                peak_strength, peak_lag = lag_strength.max(dim=-1)
                sum_strength = lag_strength.sum(dim=-1)

                for ei in range(int(len(src))):
                    src_station = station_ids[int(src[ei])] if int(src[ei]) < len(station_ids) else src[ei]
                    dst_station = station_ids[int(dst[ei])] if int(dst[ei]) < len(station_ids) else dst[ei]
                    key = _edge_key(src_station, dst_station)
                    if key not in short_edge_keys:
                        continue
                    src_id = str(src_station)
                    dst_id = str(dst_station)
                    for i in range(B_batch):
                        target_ts = None
                        if isinstance(timestamps, list) and i < len(timestamps):
                            target_ts = pd.to_datetime(str(timestamps[i]), errors="coerce")
                        elif isinstance(timestamps, (tuple, np.ndarray)) and i < len(timestamps):
                            target_ts = pd.to_datetime(str(timestamps[i]), errors="coerce")
                        elif isinstance(timestamps, torch.Tensor) and i < int(timestamps.shape[0]):
                            target_ts = pd.to_datetime(str(timestamps[i]), errors="coerce")
                        if pd.isna(target_ts):
                            continue

                        activation_strength = _safe_float(sum_strength[i, ei].detach().cpu().item())
                        if activation_strength is None or activation_strength <= 1e-6:
                            continue

                        peak_lag_idx = int(peak_lag[i, ei].detach().cpu().item())
                        history_ts = target_ts - pd.Timedelta(hours=(t_in - history_idx) * delta_hours)
                        arrival_ts = history_ts + pd.Timedelta(hours=peak_lag_idx * delta_hours)

                        src_state = series_lookup.get((src_id, history_ts), {})
                        dst_state = series_lookup.get((dst_id, arrival_ts), {})
                        src_regime = regime_lookup.get(src_id, {})
                        dst_regime = regime_lookup.get(dst_id, {})

                        rows.append(
                            {
                                "src_id": src_id,
                                "dst_id": dst_id,
                                "target_timestamp": target_ts.isoformat(),
                                "history_index": int(history_idx),
                                "history_timestamp": history_ts.isoformat(),
                                "arrival_timestamp": arrival_ts.isoformat(),
                                "peak_lag": int(peak_lag_idx),
                                "activation_strength": activation_strength,
                                "peak_strength": _safe_float(peak_strength[i, ei].detach().cpu().item()),
                                "src_wq_class_at_history": _safe_float(src_state.get("water_quality_class")),
                                "src_bad_at_history": bool(src_state.get("bad_quality", False)),
                                "src_extreme_at_history": bool(src_state.get("extreme_quality", False)),
                                "dst_wq_class_at_arrival": _safe_float(dst_state.get("water_quality_class")),
                                "dst_bad_at_arrival": bool(dst_state.get("bad_quality", False)),
                                "dst_extreme_at_arrival": bool(dst_state.get("extreme_quality", False)),
                                "src_DO_at_history": _safe_float(src_state.get("DO")),
                                "dst_DO_at_arrival": _safe_float(dst_state.get("DO")),
                                "src_NH_N_at_history": _safe_float(src_state.get("NH_N")),
                                "dst_NH_N_at_arrival": _safe_float(dst_state.get("NH_N")),
                                "src_TP_at_history": _safe_float(src_state.get("TP")),
                                "dst_TP_at_arrival": _safe_float(dst_state.get("TP")),
                                "src_TN_at_history": _safe_float(src_state.get("TN")),
                                "dst_TN_at_arrival": _safe_float(dst_state.get("TN")),
                                "src_NTU_at_history": _safe_float(src_state.get("NTU")),
                                "dst_NTU_at_arrival": _safe_float(dst_state.get("NTU")),
                                "src_DO_anom": _safe_float(_safe_float(src_state.get("DO")) - _safe_float(src_regime.get("DO_mean"))) if _safe_float(src_state.get("DO")) is not None and _safe_float(src_regime.get("DO_mean")) is not None else None,
                                "dst_DO_anom": _safe_float(_safe_float(dst_state.get("DO")) - _safe_float(dst_regime.get("DO_mean"))) if _safe_float(dst_state.get("DO")) is not None and _safe_float(dst_regime.get("DO_mean")) is not None else None,
                                "src_NH_N_anom": _safe_float(_safe_float(src_state.get("NH_N")) - _safe_float(src_regime.get("NH_N_mean"))) if _safe_float(src_state.get("NH_N")) is not None and _safe_float(src_regime.get("NH_N_mean")) is not None else None,
                                "dst_NH_N_anom": _safe_float(_safe_float(dst_state.get("NH_N")) - _safe_float(dst_regime.get("NH_N_mean"))) if _safe_float(dst_state.get("NH_N")) is not None and _safe_float(dst_regime.get("NH_N_mean")) is not None else None,
                                "src_TP_anom": _safe_float(_safe_float(src_state.get("TP")) - _safe_float(src_regime.get("TP_mean"))) if _safe_float(src_state.get("TP")) is not None and _safe_float(src_regime.get("TP_mean")) is not None else None,
                                "dst_TP_anom": _safe_float(_safe_float(dst_state.get("TP")) - _safe_float(dst_regime.get("TP_mean"))) if _safe_float(dst_state.get("TP")) is not None and _safe_float(dst_regime.get("TP_mean")) is not None else None,
                                "src_TN_anom": _safe_float(_safe_float(src_state.get("TN")) - _safe_float(src_regime.get("TN_mean"))) if _safe_float(src_state.get("TN")) is not None and _safe_float(src_regime.get("TN_mean")) is not None else None,
                                "dst_TN_anom": _safe_float(_safe_float(dst_state.get("TN")) - _safe_float(dst_regime.get("TN_mean"))) if _safe_float(dst_state.get("TN")) is not None and _safe_float(dst_regime.get("TN_mean")) is not None else None,
                                "src_NTU_anom": _safe_float(_safe_float(src_state.get("NTU")) - _safe_float(src_regime.get("NTU_mean"))) if _safe_float(src_state.get("NTU")) is not None and _safe_float(src_regime.get("NTU_mean")) is not None else None,
                                "dst_NTU_anom": _safe_float(_safe_float(dst_state.get("NTU")) - _safe_float(dst_regime.get("NTU_mean"))) if _safe_float(dst_state.get("NTU")) is not None and _safe_float(dst_regime.get("NTU_mean")) is not None else None,
                                "norm_source": norm_source,
                                "device": device,
                            }
                        )

    events_df = pd.DataFrame(rows)
    if events_df.empty:
        return events_df, pd.DataFrame()

    events_df["activation_strength"] = pd.to_numeric(events_df["activation_strength"], errors="coerce")
    events_df["src_bad_at_history"] = events_df["src_bad_at_history"].astype(bool)
    events_df["dst_bad_at_arrival"] = events_df["dst_bad_at_arrival"].astype(bool)
    events_df["src_extreme_at_history"] = events_df["src_extreme_at_history"].astype(bool)
    events_df["dst_extreme_at_arrival"] = events_df["dst_extreme_at_arrival"].astype(bool)
    events_df["joint_bad_event"] = events_df["src_bad_at_history"] & events_df["dst_bad_at_arrival"]
    events_df["joint_extreme_event"] = events_df["src_extreme_at_history"] & events_df["dst_extreme_at_arrival"]
    events_df["activation_rank_within_edge"] = events_df.groupby(["src_id", "dst_id"])["activation_strength"].rank(method="first", ascending=False)
    top_events_df = events_df[events_df["activation_rank_within_edge"] <= float(per_edge_top_k)].copy()
    summary_df = (
        events_df.groupby(["src_id", "dst_id"])
        .agg(
            activation_event_count=("src_id", "count"),
            unique_target_timestamps=("target_timestamp", "nunique"),
            mean_activation_strength=("activation_strength", "mean"),
            max_activation_strength=("activation_strength", "max"),
            mean_peak_lag=("peak_lag", "mean"),
            src_bad_rate_at_activation=("src_bad_at_history", "mean"),
            dst_bad_rate_at_arrival=("dst_bad_at_arrival", "mean"),
            joint_bad_rate=("joint_bad_event", "mean"),
            src_extreme_rate_at_activation=("src_extreme_at_history", "mean"),
            dst_extreme_rate_at_arrival=("dst_extreme_at_arrival", "mean"),
            joint_extreme_rate=("joint_extreme_event", "mean"),
            mean_src_wq_class_at_history=("src_wq_class_at_history", "mean"),
            mean_dst_wq_class_at_arrival=("dst_wq_class_at_arrival", "mean"),
            mean_src_DO_at_history=("src_DO_at_history", "mean"),
            mean_dst_DO_at_arrival=("dst_DO_at_arrival", "mean"),
            mean_src_NH_N_at_history=("src_NH_N_at_history", "mean"),
            mean_dst_NH_N_at_arrival=("dst_NH_N_at_arrival", "mean"),
            mean_src_TP_at_history=("src_TP_at_history", "mean"),
            mean_dst_TP_at_arrival=("dst_TP_at_arrival", "mean"),
            mean_src_TN_at_history=("src_TN_at_history", "mean"),
            mean_dst_TN_at_arrival=("dst_TN_at_arrival", "mean"),
            mean_src_NTU_at_history=("src_NTU_at_history", "mean"),
            mean_dst_NTU_at_arrival=("dst_NTU_at_arrival", "mean"),
            mean_src_DO_anom=("src_DO_anom", "mean"),
            mean_dst_DO_anom=("dst_DO_anom", "mean"),
            mean_src_NH_N_anom=("src_NH_N_anom", "mean"),
            mean_dst_NH_N_anom=("dst_NH_N_anom", "mean"),
            mean_src_TP_anom=("src_TP_anom", "mean"),
            mean_dst_TP_anom=("dst_TP_anom", "mean"),
            mean_src_TN_anom=("src_TN_anom", "mean"),
            mean_dst_TN_anom=("dst_TN_anom", "mean"),
            mean_src_NTU_anom=("src_NTU_anom", "mean"),
            mean_dst_NTU_anom=("dst_NTU_anom", "mean"),
        )
        .reset_index()
        .sort_values(["joint_bad_rate", "mean_activation_strength"], ascending=[False, False])
    )
    variable_pattern_df = summary_df[
        [
            "src_id",
            "dst_id",
            "activation_event_count",
            "mean_peak_lag",
            "mean_src_DO_anom",
            "mean_dst_DO_anom",
            "mean_src_NH_N_anom",
            "mean_dst_NH_N_anom",
            "mean_src_TP_anom",
            "mean_dst_TP_anom",
            "mean_src_TN_anom",
            "mean_dst_TN_anom",
            "mean_src_NTU_anom",
            "mean_dst_NTU_anom",
        ]
    ].copy()
    direction_rows: List[Dict] = []
    for col in [c for c in variable_pattern_df.columns if c.endswith("_anom")]:
        series = pd.to_numeric(variable_pattern_df[col], errors="coerce").dropna()
        direction_rows.append(
            {
                "metric": col,
                "positive_count": int((series > 0).sum()),
                "negative_count": int((series < 0).sum()),
                "mean_anom": _safe_float(series.mean()),
            }
        )
    variable_direction_df = pd.DataFrame(direction_rows).sort_values("metric").reset_index(drop=True)

    top_events_df.to_csv(os.path.join(output_dir, "q1_real_short_edge_activation_events.csv"), index=False, encoding="utf-8-sig")
    summary_df.to_csv(os.path.join(output_dir, "q1_real_short_edge_activation_summary.csv"), index=False, encoding="utf-8-sig")
    variable_pattern_df.to_csv(os.path.join(output_dir, "q1_real_short_edge_variable_pattern_summary.csv"), index=False, encoding="utf-8-sig")
    variable_direction_df.to_csv(os.path.join(output_dir, "q1_real_short_edge_variable_direction_summary.csv"), index=False, encoding="utf-8-sig")
    return top_events_df, summary_df


def _summarize_real_short_edge_variable_modes(
    activation_summary_df: pd.DataFrame,
    short_case_df: pd.DataFrame,
    output_dir: str,
) -> pd.DataFrame:
    if activation_summary_df.empty:
        return pd.DataFrame()

    out = activation_summary_df.copy()
    out["src_id"] = out["src_id"].astype(str)
    out["dst_id"] = out["dst_id"].astype(str)
    if not short_case_df.empty:
        short_case_df = short_case_df.copy()
        short_case_df["src_id"] = short_case_df["src_id"].astype(str)
        short_case_df["dst_id"] = short_case_df["dst_id"].astype(str)
        meta_cols = [
            "src_id",
            "dst_id",
            "src_basin",
            "src_river",
            "dst_basin",
            "dst_river",
            "same_river_context",
            "dominant_lag",
            "presence_ratio_context",
            "weight_context",
        ]
        keep_cols = [c for c in meta_cols if c in short_case_df.columns]
        out = out.merge(short_case_df[keep_cols], on=["src_id", "dst_id"], how="left")

    def _mode_label(row: pd.Series) -> str:
        src_do_low = pd.notna(row.get("mean_src_DO_anom")) and float(row["mean_src_DO_anom"]) < -0.5
        dst_do_low = pd.notna(row.get("mean_dst_DO_anom")) and float(row["mean_dst_DO_anom"]) < -0.5
        src_ntu_high = pd.notna(row.get("mean_src_NTU_anom")) and float(row["mean_src_NTU_anom"]) > 0
        dst_ntu_high = pd.notna(row.get("mean_dst_NTU_anom")) and float(row["mean_dst_NTU_anom"]) > 0
        if src_do_low and dst_do_low and src_ntu_high and dst_ntu_high:
            return "low_do_high_ntu_both_ends"
        if src_do_low and dst_do_low and src_ntu_high and not dst_ntu_high:
            return "low_do_high_ntu_source_dominant"
        if src_do_low and dst_do_low:
            return "low_do_both_ends_mixed_turbidity"
        return "mixed_response"

    out["variable_mode"] = out.apply(_mode_label, axis=1)
    out["tp_signal"] = np.where(
        (pd.to_numeric(out.get("mean_src_TP_anom"), errors="coerce") > 0) | (pd.to_numeric(out.get("mean_dst_TP_anom"), errors="coerce") > 0),
        "tp_positive_present",
        "tp_not_positive",
    )
    out["tn_signal"] = np.where(
        (pd.to_numeric(out.get("mean_src_TN_anom"), errors="coerce") > 0) | (pd.to_numeric(out.get("mean_dst_TN_anom"), errors="coerce") > 0),
        "tn_positive_present",
        "tn_not_positive",
    )
    ordered_cols = [
        "src_id",
        "dst_id",
        "src_basin",
        "src_river",
        "dst_basin",
        "dst_river",
        "same_river_context",
        "dominant_lag",
        "mean_peak_lag",
        "activation_event_count",
        "variable_mode",
        "tp_signal",
        "tn_signal",
        "mean_src_DO_anom",
        "mean_dst_DO_anom",
        "mean_src_NTU_anom",
        "mean_dst_NTU_anom",
        "mean_src_TP_anom",
        "mean_dst_TP_anom",
        "mean_src_TN_anom",
        "mean_dst_TN_anom",
        "src_bad_rate_at_activation",
        "dst_bad_rate_at_arrival",
        "joint_bad_rate",
    ]
    ordered_cols = [c for c in ordered_cols if c in out.columns]
    out = out[ordered_cols].sort_values(
        ["variable_mode", "joint_bad_rate", "activation_event_count"],
        ascending=[True, False, False],
    ).reset_index(drop=True)
    out.to_csv(os.path.join(output_dir, "q1_real_short_edge_variable_mode_table.csv"), index=False, encoding="utf-8-sig")
    return out


def _station_water_quality_regime(water_quality_path: str) -> pd.DataFrame:
    if not os.path.exists(water_quality_path):
        return pd.DataFrame()
    header = pd.read_csv(water_quality_path, nrows=0)
    wq_col = "water_quality_class_filled" if "water_quality_class_filled" in header.columns else "water_quality_class"
    use_cols = ["tm", "station_id", wq_col, "station_condition", "DO", "NH_N", "TP", "TN", "NTU"]
    df = pd.read_csv(water_quality_path, usecols=[c for c in use_cols if c in header.columns], dtype={"station_id": str})
    if df.empty:
        return df
    if wq_col != "water_quality_class":
        df = df.rename(columns={wq_col: "water_quality_class"})
    df["station_id"] = df["station_id"].astype(str)
    df["tm"] = pd.to_datetime(df["tm"], errors="coerce")
    df = df.sort_values(["station_id", "tm"])
    df["water_quality_class"] = pd.to_numeric(df["water_quality_class"], errors="coerce")
    valid_wq = df["water_quality_class"].notna()
    df["bad_quality"] = np.where(valid_wq, (df["water_quality_class"] >= 4).astype(float), np.nan)
    df["extreme_quality"] = np.where(valid_wq, (df["water_quality_class"] >= 5).astype(float), np.nan)
    if "station_condition" in df.columns:
        df["maintenance_ratio_flag"] = df["station_condition"].fillna("").astype(str).ne("\u6b63\u5e38")
    else:
        df["maintenance_ratio_flag"] = False

    if "water_quality_class" in df.columns:
        df["class_abs_diff"] = df.groupby("station_id")["water_quality_class"].diff().abs()
    regime = (
        df.groupby("station_id")
        .agg(
            obs_count=("station_id", "count"),
            valid_wq_obs_count=("water_quality_class", lambda s: int(pd.to_numeric(s, errors="coerce").notna().sum())),
            mean_wq_class=("water_quality_class", "mean"),
            median_wq_class=("water_quality_class", "median"),
            p90_wq_class=("water_quality_class", lambda s: float(pd.to_numeric(s, errors="coerce").quantile(0.9))),
            bad_quality_ratio=("bad_quality", "mean"),
            extreme_quality_ratio=("extreme_quality", "mean"),
            maintenance_ratio=("maintenance_ratio_flag", "mean"),
            mean_class_abs_diff=("class_abs_diff", "mean"),
        )
        .reset_index()
    )
    extra_vars = ["DO", "NH_N", "TP", "TN", "NTU"]
    for var in extra_vars:
        if var not in df.columns:
            continue
        df[var] = pd.to_numeric(df[var], errors="coerce")
        regime_var = (
            df.groupby("station_id")
            .agg(**{
                f"{var}_mean": (var, "mean"),
                f"{var}_p90": (var, lambda s: float(pd.to_numeric(s, errors="coerce").quantile(0.9))),
                f"{var}_abs_diff_mean": (var, lambda s: float(pd.to_numeric(s, errors="coerce").diff().abs().mean())),
            })
            .reset_index()
        )
        regime = regime.merge(regime_var, on="station_id", how="left")
    return regime


def _load_station_water_quality_series(
    water_quality_path: str,
    station_ids: Optional[List[str]] = None,
    chunksize: int = 300000,
) -> pd.DataFrame:
    if not os.path.exists(water_quality_path):
        return pd.DataFrame()
    header = pd.read_csv(water_quality_path, nrows=0)
    wq_col = "water_quality_class_filled" if "water_quality_class_filled" in header.columns else "water_quality_class"
    use_cols = [c for c in ["tm", "station_id", wq_col, "DO", "NH_N", "TP", "TN", "NTU"] if c in header.columns]
    if len(use_cols) < 3:
        return pd.DataFrame()
    station_filter = None
    if station_ids:
        station_filter = {str(x) for x in station_ids}
    chunks: List[pd.DataFrame] = []
    for chunk in pd.read_csv(water_quality_path, usecols=use_cols, dtype={"station_id": str}, chunksize=chunksize):
        if station_filter is not None:
            chunk = chunk[chunk["station_id"].astype(str).isin(station_filter)]
        if chunk.empty:
            continue
        chunks.append(chunk)
    if not chunks:
        return pd.DataFrame(columns=use_cols)
    df = pd.concat(chunks, ignore_index=True)
    if wq_col != "water_quality_class":
        df = df.rename(columns={wq_col: "water_quality_class"})
    df["station_id"] = df["station_id"].astype(str)
    df["tm"] = pd.to_datetime(df["tm"], errors="coerce")
    df["water_quality_class"] = pd.to_numeric(df["water_quality_class"], errors="coerce")
    for col in ["DO", "NH_N", "TP", "TN", "NTU"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["tm", "station_id"]).sort_values(["station_id", "tm"])
    valid_wq = df["water_quality_class"].notna()
    df["bad_quality"] = np.where(valid_wq, (df["water_quality_class"] >= 4).astype(float), np.nan)
    df["extreme_quality"] = np.where(valid_wq, (df["water_quality_class"] >= 5).astype(float), np.nan)
    df["class_abs_diff"] = df.groupby("station_id")["water_quality_class"].diff().abs()
    valid_diff = df["class_abs_diff"].notna()
    df["class_jump"] = np.where(valid_diff, (df["class_abs_diff"] >= 1).astype(float), np.nan)
    return df


def _edge_water_quality_context(edges_df: pd.DataFrame, water_quality_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    regime = _station_water_quality_regime(water_quality_path)
    if regime.empty:
        return pd.DataFrame(), pd.DataFrame()
    out = edges_df.copy()
    out["src_id"] = out["src_id"].astype(str)
    out["dst_id"] = out["dst_id"].astype(str)
    out = out.merge(regime.add_prefix("src_"), left_on="src_id", right_on="src_station_id", how="left")
    out = out.merge(regime.add_prefix("dst_"), left_on="dst_id", right_on="dst_station_id", how="left")
    out["endpoint_mean_wq_class"] = (pd.to_numeric(out["src_mean_wq_class"], errors="coerce") + pd.to_numeric(out["dst_mean_wq_class"], errors="coerce")) / 2.0
    out["endpoint_bad_quality_ratio"] = (pd.to_numeric(out["src_bad_quality_ratio"], errors="coerce") + pd.to_numeric(out["dst_bad_quality_ratio"], errors="coerce")) / 2.0
    out["endpoint_extreme_quality_ratio"] = (pd.to_numeric(out["src_extreme_quality_ratio"], errors="coerce") + pd.to_numeric(out["dst_extreme_quality_ratio"], errors="coerce")) / 2.0
    out["endpoint_class_abs_diff"] = (pd.to_numeric(out["src_mean_class_abs_diff"], errors="coerce") + pd.to_numeric(out["dst_mean_class_abs_diff"], errors="coerce")) / 2.0
    out["endpoint_DO_abs_diff_mean"] = (pd.to_numeric(out["src_DO_abs_diff_mean"], errors="coerce") + pd.to_numeric(out["dst_DO_abs_diff_mean"], errors="coerce")) / 2.0
    out["endpoint_TP_abs_diff_mean"] = (pd.to_numeric(out["src_TP_abs_diff_mean"], errors="coerce") + pd.to_numeric(out["dst_TP_abs_diff_mean"], errors="coerce")) / 2.0
    out["endpoint_TN_abs_diff_mean"] = (pd.to_numeric(out["src_TN_abs_diff_mean"], errors="coerce") + pd.to_numeric(out["dst_TN_abs_diff_mean"], errors="coerce")) / 2.0
    out["endpoint_NTU_abs_diff_mean"] = (pd.to_numeric(out["src_NTU_abs_diff_mean"], errors="coerce") + pd.to_numeric(out["dst_NTU_abs_diff_mean"], errors="coerce")) / 2.0
    out["endpoint_NH_N_abs_diff_mean"] = (pd.to_numeric(out["src_NH_N_abs_diff_mean"], errors="coerce") + pd.to_numeric(out["dst_NH_N_abs_diff_mean"], errors="coerce")) / 2.0

    bins = [
        ("short_tail_lt_0_05", out["presence_ratio"] < 0.05),
        ("flickering_lt_0_20", out["presence_ratio"] < 0.20),
        ("persistent_ge_0_80", out["presence_ratio"] >= 0.80),
        ("high_recurrence_ge_0_95", out["presence_ratio"] >= 0.95),
    ]
    rows: List[Dict] = []
    for label, mask in bins:
        sub = out[mask].copy()
        if sub.empty:
            continue
        rows.append(
            {
                "edge_group": label,
                "edge_count": int(len(sub)),
                "mean_weight": _safe_float(sub["weight"].mean()),
                "mean_endpoint_wq_class": _safe_float(sub["endpoint_mean_wq_class"].mean()),
                "mean_endpoint_bad_quality_ratio": _safe_float(sub["endpoint_bad_quality_ratio"].mean()),
                "mean_endpoint_extreme_quality_ratio": _safe_float(sub["endpoint_extreme_quality_ratio"].mean()),
                "mean_endpoint_class_abs_diff": _safe_float(sub["endpoint_class_abs_diff"].mean()),
                "mean_endpoint_DO_abs_diff_mean": _safe_float(sub["endpoint_DO_abs_diff_mean"].mean()),
                "mean_endpoint_TP_abs_diff_mean": _safe_float(sub["endpoint_TP_abs_diff_mean"].mean()),
                "mean_endpoint_TN_abs_diff_mean": _safe_float(sub["endpoint_TN_abs_diff_mean"].mean()),
                "mean_endpoint_NTU_abs_diff_mean": _safe_float(sub["endpoint_NTU_abs_diff_mean"].mean()),
                "mean_same_river": _safe_float(sub["same_river"].fillna(False).astype(bool).mean()),
            }
        )
    return out, pd.DataFrame(rows)


def _edge_time_aligned_water_quality_analysis(
    edges_df: pd.DataFrame,
    water_quality_path: str,
    output_dir: str,
    sample_hours: int = 4,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    focus = edges_df[(edges_df["presence_ratio"] < 0.05) | (edges_df["presence_ratio"] >= 0.95)].copy()
    if focus.empty:
        return pd.DataFrame(), pd.DataFrame()
    focus["src_id"] = focus["src_id"].astype(str)
    focus["dst_id"] = focus["dst_id"].astype(str)
    station_ids = sorted(set(focus["src_id"].astype(str)) | set(focus["dst_id"].astype(str)))
    series_df = _load_station_water_quality_series(water_quality_path, station_ids=station_ids)
    if series_df.empty:
        return pd.DataFrame(), pd.DataFrame()
    station_series = {
        str(station_id): sub[["tm", "water_quality_class", "bad_quality", "extreme_quality", "class_abs_diff", "class_jump"]].copy()
        for station_id, sub in series_df.groupby("station_id")
    }

    rows: List[Dict] = []
    for _, edge in focus.iterrows():
        src_id = str(edge["src_id"])
        dst_id = str(edge["dst_id"])
        src = station_series.get(src_id)
        dst = station_series.get(dst_id)
        if src is None or dst is None or src.empty or dst.empty:
            continue
        lag_value = _safe_float(edge.get("dominant_lag", 0.0))
        lag_step = int(round(lag_value if lag_value is not None else 0.0))
        if lag_step < 0:
            lag_step = 0
        lag_delta = pd.Timedelta(hours=sample_hours * lag_step)
        src_align = src.rename(
            columns={
                "water_quality_class": "src_class",
                "bad_quality": "src_bad",
                "extreme_quality": "src_extreme",
                "class_abs_diff": "src_class_abs_diff",
                "class_jump": "src_jump",
            }
        )
        dst_align = dst.rename(
            columns={
                "water_quality_class": "dst_class_at_lag",
                "bad_quality": "dst_bad_at_lag",
                "extreme_quality": "dst_extreme_at_lag",
                "class_abs_diff": "dst_class_abs_diff_at_lag",
                "class_jump": "dst_jump_at_lag",
            }
        ).copy()
        dst_align["tm"] = dst_align["tm"] - lag_delta
        merged = src_align.merge(dst_align, on="tm", how="inner")
        if merged.empty:
            continue

        src_bad_rate = _safe_float(merged["src_bad"].mean())
        dst_bad_rate = _safe_float(merged["dst_bad_at_lag"].mean())
        src_extreme_rate = _safe_float(merged["src_extreme"].mean())
        dst_extreme_rate = _safe_float(merged["dst_extreme_at_lag"].mean())
        src_jump_rate = _safe_float(merged["src_jump"].mean())
        dst_jump_rate = _safe_float(merged["dst_jump_at_lag"].mean())

        src_bad_mask = merged["src_bad"] == 1
        src_extreme_mask = merged["src_extreme"] == 1
        src_jump_mask = merged["src_jump"] == 1
        cond_bad = _safe_float(merged.loc[src_bad_mask, "dst_bad_at_lag"].mean()) if bool(src_bad_mask.any()) else math.nan
        cond_extreme = _safe_float(merged.loc[src_extreme_mask, "dst_extreme_at_lag"].mean()) if bool(src_extreme_mask.any()) else math.nan
        cond_jump = _safe_float(merged.loc[src_jump_mask, "dst_jump_at_lag"].mean()) if bool(src_jump_mask.any()) else math.nan
        lift_bad = _safe_float(cond_bad / dst_bad_rate) if pd.notna(cond_bad) and dst_bad_rate not in [0, None] and not pd.isna(dst_bad_rate) else math.nan
        lift_extreme = _safe_float(cond_extreme / dst_extreme_rate) if pd.notna(cond_extreme) and dst_extreme_rate not in [0, None] and not pd.isna(dst_extreme_rate) else math.nan
        lift_jump = _safe_float(cond_jump / dst_jump_rate) if pd.notna(cond_jump) and dst_jump_rate not in [0, None] and not pd.isna(dst_jump_rate) else math.nan
        bad_excess = _safe_float(cond_bad - dst_bad_rate) if pd.notna(cond_bad) and pd.notna(dst_bad_rate) else math.nan
        extreme_excess = _safe_float(cond_extreme - dst_extreme_rate) if pd.notna(cond_extreme) and pd.notna(dst_extreme_rate) else math.nan
        jump_excess = _safe_float(cond_jump - dst_jump_rate) if pd.notna(cond_jump) and pd.notna(dst_jump_rate) else math.nan

        rows.append(
            {
                "src_id": src_id,
                "dst_id": dst_id,
                "presence_ratio": _safe_float(edge["presence_ratio"]),
                "weight": _safe_float(edge["weight"]),
                "dominant_lag": lag_step,
                "mean_lag": _safe_float(edge["mean_lag"]),
                "edge_group": "short_tail_lt_0_05" if _safe_float(edge["presence_ratio"]) < 0.05 else "high_recurrence_ge_0_95",
                "aligned_sample_count": int(len(merged)),
                "src_bad_rate": src_bad_rate,
                "dst_bad_rate_at_lag": dst_bad_rate,
                "dst_bad_given_src_bad": cond_bad,
                "bad_lift": lift_bad,
                "bad_excess": bad_excess,
                "src_extreme_rate": src_extreme_rate,
                "dst_extreme_rate_at_lag": dst_extreme_rate,
                "dst_extreme_given_src_extreme": cond_extreme,
                "extreme_lift": lift_extreme,
                "extreme_excess": extreme_excess,
                "src_jump_rate": src_jump_rate,
                "dst_jump_rate_at_lag": dst_jump_rate,
                "dst_jump_given_src_jump": cond_jump,
                "jump_lift": lift_jump,
                "jump_excess": jump_excess,
                "src_mean_class": _safe_float(merged["src_class"].mean()),
                "dst_mean_class_at_lag": _safe_float(merged["dst_class_at_lag"].mean()),
                "src_mean_class_abs_diff": _safe_float(merged["src_class_abs_diff"].mean()),
                "dst_mean_class_abs_diff_at_lag": _safe_float(merged["dst_class_abs_diff_at_lag"].mean()),
                "same_river": bool(edge.get("same_river", False)),
            }
        )

    edge_df = pd.DataFrame(rows)
    if edge_df.empty:
        return edge_df, pd.DataFrame()
    summary = (
        edge_df.groupby("edge_group")
        .agg(
            edge_count=("src_id", "count"),
            mean_aligned_sample_count=("aligned_sample_count", "mean"),
            mean_src_bad_rate=("src_bad_rate", "mean"),
            mean_dst_bad_rate_at_lag=("dst_bad_rate_at_lag", "mean"),
            mean_dst_bad_given_src_bad=("dst_bad_given_src_bad", "mean"),
            median_bad_excess=("bad_excess", "median"),
            mean_bad_excess=("bad_excess", "mean"),
            median_bad_lift=("bad_lift", "median"),
            mean_bad_lift=("bad_lift", "mean"),
            mean_src_extreme_rate=("src_extreme_rate", "mean"),
            mean_dst_extreme_rate_at_lag=("dst_extreme_rate_at_lag", "mean"),
            mean_dst_extreme_given_src_extreme=("dst_extreme_given_src_extreme", "mean"),
            median_extreme_excess=("extreme_excess", "median"),
            mean_extreme_excess=("extreme_excess", "mean"),
            median_extreme_lift=("extreme_lift", "median"),
            mean_extreme_lift=("extreme_lift", "mean"),
            mean_src_jump_rate=("src_jump_rate", "mean"),
            mean_dst_jump_rate_at_lag=("dst_jump_rate_at_lag", "mean"),
            mean_dst_jump_given_src_jump=("dst_jump_given_src_jump", "mean"),
            median_jump_excess=("jump_excess", "median"),
            mean_jump_excess=("jump_excess", "mean"),
            median_jump_lift=("jump_lift", "median"),
            mean_jump_lift=("jump_lift", "mean"),
            mean_src_mean_class=("src_mean_class", "mean"),
            mean_dst_mean_class_at_lag=("dst_mean_class_at_lag", "mean"),
        )
        .reset_index()
    )
    short_subtype_summary = (
        edge_df[edge_df["edge_group"] == "short_tail_lt_0_05"]
        .groupby(["same_river", "dominant_lag"])
        .agg(
            edge_count=("src_id", "count"),
            mean_bad_excess=("bad_excess", "mean"),
            mean_extreme_excess=("extreme_excess", "mean"),
            mean_jump_excess=("jump_excess", "mean"),
            mean_weight=("weight", "mean"),
        )
        .reset_index()
        .sort_values(["edge_count", "mean_bad_excess"], ascending=[False, False])
    )
    edge_df.to_csv(os.path.join(output_dir, "q1_time_aligned_edge_event_context.csv"), index=False, encoding="utf-8-sig")
    summary.to_csv(os.path.join(output_dir, "q1_time_aligned_group_summary.csv"), index=False, encoding="utf-8-sig")
    if not short_subtype_summary.empty:
        short_subtype_summary.to_csv(os.path.join(output_dir, "q1_short_edge_subtype_summary.csv"), index=False, encoding="utf-8-sig")
    return edge_df, summary


def _save_group_bar(df: pd.DataFrame, group_col: str, value_col: str, title: str, output_path: str, head: int = 15) -> None:
    if df.empty:
        return
    plot_df = df.sort_values(value_col, ascending=False).head(head).copy()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(plot_df[group_col].astype(str), plot_df[value_col], color="#4c78a8")
    ax.set_title(title)
    ax.set_xlabel(group_col)
    ax.set_ylabel(value_col)
    ax.tick_params(axis="x", rotation=60)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _save_same_river_plot(comparisons: pd.DataFrame, output_dir: str) -> None:
    if comparisons.empty:
        return
    target = comparisons[comparisons["flag"] == "same_river"].copy()
    if target.empty:
        return
    metrics = ["weight", "presence_ratio", "mean_lag"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, metric in zip(axes, metrics):
        row = target[target["metric"] == metric]
        if row.empty:
            continue
        r = row.iloc[0]
        ax.bar(["same river", "different river"], [r["true_mean"], r["false_mean"]], color=["#1b9e77", "#d95f02"])
        ax.set_title(metric)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "same_river_metric_means.png"))
    plt.close(fig)


def _save_structure_role_plot(summary: pd.DataFrame, output_dir: str) -> None:
    if summary.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    value_cols = ["edge_count", "mean_reuse_count", "mean_weight"]
    for ax, col in zip(axes, value_cols):
        ax.bar(summary["structure_role"].astype(str), summary[col], color=["#1b9e77", "#4c78a8", "#d95f02"])
        ax.set_title(col)
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "structure_role_summary.png"))
    plt.close(fig)


def _save_order_bin_plot(summary: pd.DataFrame, group_col: str, value_col: str, output_path: str, title: str) -> None:
    if summary.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(summary[group_col].astype(str), summary[value_col], color="#4c78a8")
    ax.set_title(title)
    ax.set_xlabel(group_col)
    ax.set_ylabel(value_col)
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _save_spatial_role_plot(spatial_df: pd.DataFrame, output_dir: str) -> None:
    valid = spatial_df.dropna(subset=["longitude", "latitude"]).copy()
    if valid.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    panels = [
        ("backbone_out_count", "Backbone outgoing edge count"),
        ("opportunistic_out_count", "Opportunistic outgoing edge count"),
    ]
    for ax, (col, title) in zip(axes, panels):
        size = 20 + 20 * np.sqrt(valid[col].astype(float) + 1.0)
        sc = ax.scatter(valid["longitude"], valid["latitude"], c=valid[col], s=size, cmap="viridis", alpha=0.8)
        ax.set_title(title)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "spatial_structure_roles.png"))
    plt.close(fig)


def _save_top_station_case_plot(case_df: pd.DataFrame, output_dir: str) -> None:
    if case_df.empty:
        return
    top_station = str(case_df.iloc[0]["src_id"])
    subset = case_df[case_df["src_id"].astype(str) == top_station].copy().head(8)
    if subset.empty:
        return
    subset["dst_label"] = subset["dst_id"].astype(str) + "_" + subset["dst_river"].fillna("NA").astype(str)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].bar(subset["dst_label"], subset["weight"], color="#1b9e77")
    axes[0].set_title(f"Top outgoing weights from station {top_station}")
    axes[0].tick_params(axis="x", rotation=60)
    axes[0].set_ylabel("weight")
    axes[1].bar(subset["dst_label"], subset["mean_lag"], color="#d95f02")
    axes[1].set_title(f"Mean lag of outgoing edges from station {top_station}")
    axes[1].tick_params(axis="x", rotation=60)
    axes[1].set_ylabel("mean_lag")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "top_source_station_case.png"))
    plt.close(fig)


def run_analysis(
    experiment_dir: str,
    stations_info: str,
    output_dir: str,
    checkpoint_path: Optional[str] = None,
    device: str = "cpu",
    q1_short_term_presence_max: float = 0.05,
    q1_max_batches: int = 200,
) -> Dict:
    os.makedirs(output_dir, exist_ok=True)
    full_topo_dir = _safe_full_topology_dir(experiment_dir)
    topo_dir = _safe_topology_dir(experiment_dir)

    report_dir = _first_existing_path(
        [
            full_topo_dir,
            topo_dir,
            os.path.join(experiment_dir, "analysis", "report"),
        ]
    )
    if report_dir is None:
        raise FileNotFoundError(
            "Missing topology export inputs. Expected one of: "
            f"{full_topo_dir}, "
            f"{topo_dir}, "
            f"{os.path.join(experiment_dir, 'analysis', 'report')}"
        )

    stations = _load_station_metadata(stations_info)
    base_edges = _load_edges(
        os.path.join(report_dir, "base_edges.csv"),
        os.path.join(report_dir, "base_edge_lag_profile.csv"),
        "base",
    )

    bypass_edge_path = os.path.join(report_dir, "bypass_edges.csv")
    bypass_profile_path = os.path.join(report_dir, "bypass_edge_lag_profile.csv")
    edge_tables = [base_edges]
    if os.path.exists(bypass_edge_path) and os.path.exists(bypass_profile_path):
        edge_tables.append(_load_edges(bypass_edge_path, bypass_profile_path, "bypass"))

    edges = pd.concat(edge_tables, ignore_index=True)
    edges = _enrich_edges(edges, stations)
    edges = _backbone_opportunistic_labels(edges)
    edges = edges.sort_values(["weight", "presence_ratio"], ascending=[False, False]).reset_index(drop=True)

    internal_basin_edges = edges[edges["same_basin"] & edges["src_basin"].notna()].copy()
    internal_river_edges = edges[edges["same_river"] & edges["src_river"].notna()].copy()

    basin_summary = _group_summary(internal_basin_edges, "internal_basin", min_edges=5)
    river_summary = _group_summary(internal_river_edges, "internal_river", min_edges=3)
    river_summary_strict = _group_summary(internal_river_edges, "internal_river", min_edges=10)
    temporal_class_summary = _temporal_class_summary(edges)
    structure_role_summary = _structure_role_summary(edges)
    reuse_distribution = _edge_reuse_distribution(edges)
    recurrence_summary = _recurrence_summary(edges)
    recurrence_bin_summary = _recurrence_bin_summary(edges)
    threshold_sensitivity, threshold_overlap = _threshold_sensitivity(edges)
    order_bin_summary = _order_bin_summary(edges, "src_order_bin")
    order_transition_summary = _order_bin_summary(edges, "order_transition")
    station_roles = _station_roles(edges, stations)
    top_station_case_edges = _top_station_case_edges(edges, station_roles)
    spatial_role_summary = _spatial_role_summary(edges, stations)
    comparisons = pd.concat(
        [
            _compare_binary_groups(edges, "same_river", ["weight", "presence_ratio", "mean_lag", "lag_entropy", "lag_peak_mass"]),
            _compare_binary_groups(edges, "same_type", ["weight", "presence_ratio", "mean_lag", "lag_entropy", "lag_peak_mass"]),
        ],
        ignore_index=True,
    )
    correlations = _attribute_correlations(edges)
    counting = _counting_summary(experiment_dir, edges)
    water_quality_path = _resolve_water_quality_path()
    edges_wq_context, q1_wq_group_summary = _edge_water_quality_context(edges, water_quality_path)
    q1_time_aligned_edge_df, q1_time_aligned_group_summary = _edge_time_aligned_water_quality_analysis(
        edges,
        water_quality_path=water_quality_path,
        output_dir=output_dir,
    )
    q1_short_case_table = pd.DataFrame()
    q1_short_state_propagation_summary = pd.DataFrame()
    if not q1_time_aligned_edge_df.empty and not edges_wq_context.empty:
        q1_short_case_table = (
            q1_time_aligned_edge_df[q1_time_aligned_edge_df["edge_group"] == "short_tail_lt_0_05"]
            .merge(
                edges_wq_context[
                    [
                        "src_id",
                        "dst_id",
                        "src_basin",
                        "src_river",
                        "dst_basin",
                        "dst_river",
                        "same_river",
                        "presence_ratio",
                        "weight",
                        "mean_lag",
                        "endpoint_mean_wq_class",
                        "endpoint_bad_quality_ratio",
                        "endpoint_extreme_quality_ratio",
                    ]
                ],
                on=["src_id", "dst_id"],
                how="left",
                suffixes=("_time", "_context"),
            )
            .sort_values(["bad_excess", "extreme_excess", "weight_context"], ascending=[False, False, False])
            .reset_index(drop=True)
        )
        if not q1_short_case_table.empty:
            q1_short_state_propagation_summary = q1_short_case_table[
                [
                    "src_id",
                    "dst_id",
                    "src_basin",
                    "src_river",
                    "dst_basin",
                    "dst_river",
                    "same_river_context",
                    "presence_ratio_context",
                    "weight_context",
                    "dominant_lag",
                    "mean_lag_context",
                    "endpoint_mean_wq_class",
                    "endpoint_bad_quality_ratio",
                    "endpoint_extreme_quality_ratio",
                    "src_bad_rate",
                    "dst_bad_rate_at_lag",
                    "dst_bad_given_src_bad",
                    "bad_excess",
                    "src_extreme_rate",
                    "dst_extreme_rate_at_lag",
                    "dst_extreme_given_src_extreme",
                    "extreme_excess",
                    "src_jump_rate",
                    "dst_jump_rate_at_lag",
                    "dst_jump_given_src_jump",
                    "jump_excess",
                ]
            ].copy()
            q1_short_state_propagation_summary.insert(0, "risk_rank", np.arange(1, len(q1_short_state_propagation_summary) + 1))
    leads = _science_leads(
        edges,
        basin_summary,
        river_summary,
        river_summary_strict,
        order_bin_summary,
        order_transition_summary,
        comparisons,
        correlations,
        station_roles,
        spatial_role_summary,
        top_station_case_edges,
        structure_role_summary,
        counting,
    )

    enriched_path = os.path.join(output_dir, "causal_edges_enriched.csv")
    basin_path = os.path.join(output_dir, "causal_basin_summary.csv")
    river_path = os.path.join(output_dir, "causal_river_summary.csv")
    river_strict_path = os.path.join(output_dir, "causal_river_summary_min10.csv")
    temporal_class_path = os.path.join(output_dir, "causal_temporal_class_summary.csv")
    structure_role_path = os.path.join(output_dir, "causal_structure_role_summary.csv")
    reuse_dist_path = os.path.join(output_dir, "causal_reuse_distribution.csv")
    recurrence_summary_path = os.path.join(output_dir, "causal_recurrence_summary.csv")
    recurrence_bin_path = os.path.join(output_dir, "causal_recurrence_bin_summary.csv")
    threshold_sensitivity_path = os.path.join(output_dir, "causal_threshold_sensitivity.csv")
    threshold_overlap_path = os.path.join(output_dir, "causal_threshold_overlap.csv")
    q1_wq_edge_context_path = os.path.join(output_dir, "q1_edge_water_quality_context.csv")
    q1_wq_group_path = os.path.join(output_dir, "q1_edge_water_quality_group_summary.csv")
    q1_short_case_path = os.path.join(output_dir, "q1_short_edge_case_table.csv")
    q1_short_state_path = os.path.join(output_dir, "q1_short_edge_state_propagation_summary.csv")
    order_bin_path = os.path.join(output_dir, "causal_order_bin_summary.csv")
    order_transition_path = os.path.join(output_dir, "causal_order_transition_summary.csv")
    station_path = os.path.join(output_dir, "causal_station_roles.csv")
    station_case_path = os.path.join(output_dir, "causal_top_station_case_edges.csv")
    spatial_role_path = os.path.join(output_dir, "causal_spatial_role_summary.csv")
    compare_path = os.path.join(output_dir, "causal_group_comparisons.csv")
    corr_path = os.path.join(output_dir, "causal_attribute_correlations.csv")
    json_path = os.path.join(output_dir, "causal_structure_summary.json")

    edges.to_csv(enriched_path, index=False, encoding="utf-8-sig")
    basin_summary.to_csv(basin_path, index=False, encoding="utf-8-sig")
    river_summary.to_csv(river_path, index=False, encoding="utf-8-sig")
    river_summary_strict.to_csv(river_strict_path, index=False, encoding="utf-8-sig")
    temporal_class_summary.to_csv(temporal_class_path, index=False, encoding="utf-8-sig")
    structure_role_summary.to_csv(structure_role_path, index=False, encoding="utf-8-sig")
    reuse_distribution.to_csv(reuse_dist_path, index=False, encoding="utf-8-sig")
    recurrence_summary.to_csv(recurrence_summary_path, index=False, encoding="utf-8-sig")
    recurrence_bin_summary.to_csv(recurrence_bin_path, index=False, encoding="utf-8-sig")
    threshold_sensitivity.to_csv(threshold_sensitivity_path, index=False, encoding="utf-8-sig")
    threshold_overlap.to_csv(threshold_overlap_path, index=False, encoding="utf-8-sig")
    if not edges_wq_context.empty:
        edges_wq_context.to_csv(q1_wq_edge_context_path, index=False, encoding="utf-8-sig")
    if not q1_wq_group_summary.empty:
        q1_wq_group_summary.to_csv(q1_wq_group_path, index=False, encoding="utf-8-sig")
    if not q1_short_case_table.empty:
        q1_short_case_table.to_csv(q1_short_case_path, index=False, encoding="utf-8-sig")
    if not q1_short_state_propagation_summary.empty:
        q1_short_state_propagation_summary.to_csv(q1_short_state_path, index=False, encoding="utf-8-sig")
    order_bin_summary.to_csv(order_bin_path, index=False, encoding="utf-8-sig")
    order_transition_summary.to_csv(order_transition_path, index=False, encoding="utf-8-sig")
    station_roles.to_csv(station_path, index=False, encoding="utf-8-sig")
    top_station_case_edges.to_csv(station_case_path, index=False, encoding="utf-8-sig")
    spatial_role_summary.to_csv(spatial_role_path, index=False, encoding="utf-8-sig")
    comparisons.to_csv(compare_path, index=False, encoding="utf-8-sig")
    correlations.to_csv(corr_path, index=False, encoding="utf-8-sig")

    q1_short_df, q1_short_summary = _analyze_short_term_edges_vs_extremes(
        edges_df=edges,
        experiment_dir=experiment_dir,
        checkpoint_path=checkpoint_path or os.path.join(experiment_dir, "checkpoints", "best_model.pth"),
        device=device,
        output_dir=output_dir,
        short_term_presence_max=q1_short_term_presence_max,
        max_batches=q1_max_batches,
    )

    q1_real_activation_events, q1_real_activation_summary = _extract_real_short_edge_activation_events(
        edges_df=edges,
        experiment_dir=experiment_dir,
        checkpoint_path=checkpoint_path or os.path.join(experiment_dir, "checkpoints", "best_model.pth"),
        device=device,
        output_dir=output_dir,
        water_quality_path=water_quality_path,
        short_term_presence_max=q1_short_term_presence_max,
        max_batches=int(min(int(q1_max_batches), 50)) if q1_max_batches else 50,
    )
    q1_real_activation_mode_table = _summarize_real_short_edge_variable_modes(
        activation_summary_df=q1_real_activation_summary,
        short_case_df=q1_short_case_table,
        output_dir=output_dir,
    )

    summary = {
        "experiment_dir": experiment_dir,
        "stations_info": stations_info,
        "output_dir": output_dir,
        "counting_summary": counting,
        "overall": {
            "edge_count": int(len(edges)),
            "base_edge_count": int((edges["edge_type"] == "base").sum()),
            "bypass_edge_count": int((edges["edge_type"] == "bypass").sum()),
            "persistent_ratio": float((edges["temporal_class"] == "persistent").mean()),
            "intermittent_ratio": float((edges["temporal_class"] == "intermittent").mean()),
            "flickering_ratio": float((edges["temporal_class"] == "flickering").mean()),
            "mean_weight": _safe_float(edges["weight"].mean()),
            "mean_presence": _safe_float(edges["presence_ratio"].mean()),
            "mean_lag": _safe_float(edges["mean_lag"].mean()),
            "median_lag": _safe_float(edges["mean_lag"].median()),
            "backbone_ratio": float((edges["structure_role"] == "backbone").mean()),
            "opportunistic_ratio": float((edges["structure_role"] == "opportunistic").mean()),
        },
        "top_internal_basins_by_lag": basin_summary.sort_values("mean_lag", ascending=False).head(10).to_dict("records"),
        "top_internal_rivers_by_lag": river_summary.sort_values("mean_lag", ascending=False).head(10).to_dict("records"),
        "top_internal_rivers_by_lag_min10": river_summary_strict.sort_values("mean_lag", ascending=False).head(10).to_dict("records"),
        "temporal_class_summary": temporal_class_summary.to_dict("records"),
        "structure_role_summary": structure_role_summary.to_dict("records"),
        "reuse_distribution": reuse_distribution.to_dict("records"),
        "recurrence_summary": recurrence_summary.to_dict("records"),
        "recurrence_bin_summary": recurrence_bin_summary.to_dict("records"),
        "threshold_sensitivity": threshold_sensitivity.to_dict("records"),
        "threshold_overlap": threshold_overlap.to_dict("records"),
        "q1_short_term_activation_summary": q1_short_summary.to_dict("records"),
        "q1_edge_water_quality_group_summary": q1_wq_group_summary.to_dict("records"),
        "q1_time_aligned_group_summary": q1_time_aligned_group_summary.to_dict("records"),
        "q1_short_edge_cases": q1_short_case_table.head(8).to_dict("records"),
        "q1_short_edge_state_propagation_summary": q1_short_state_propagation_summary.to_dict("records"),
        "q1_real_short_edge_activation_summary": q1_real_activation_summary.to_dict("records"),
        "q1_real_short_edge_activation_events": q1_real_activation_events.head(30).to_dict("records"),
        "q1_real_short_edge_variable_modes": q1_real_activation_mode_table.to_dict("records"),
        "water_quality_path_used": water_quality_path,
        "order_bin_summary": order_bin_summary.to_dict("records"),
        "order_transition_summary": order_transition_summary.head(20).to_dict("records"),
        "same_group_comparisons": comparisons.to_dict("records"),
        "top_attribute_correlations": correlations.head(20).to_dict("records"),
        "top_outgoing_stations": station_roles.sort_values("out_strength", ascending=False).head(20).to_dict("records"),
        "top_station_case_edges": top_station_case_edges.to_dict("records"),
        "top_spatial_backbone_sources": spatial_role_summary.sort_values("backbone_out_count", ascending=False).head(20).to_dict("records"),
        "science_leads": leads,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    _save_temporal_class_plot(edges, output_dir)
    _save_presence_histogram(edges, output_dir)
    _save_recurrence_bin_plot(recurrence_bin_summary, output_dir)
    _save_threshold_sensitivity_plot(threshold_sensitivity, output_dir)
    _save_q1_temporal_class_triptych(temporal_class_summary, output_dir)
    _save_q1_recurrence_triptych(recurrence_summary, recurrence_bin_summary, output_dir)
    _save_q1_presence_weight_lag_entropy_bubble(edges, output_dir)
    _save_q1_edge_context_triptych(q1_wq_group_summary, output_dir)
    _save_q1_time_aligned_triptych(q1_time_aligned_group_summary, output_dir)
    _save_q1_nature_summary_figure(edges, recurrence_bin_summary, threshold_overlap, output_dir)
    _save_q3_lag_structure_figure(edges, comparisons, order_transition_summary, output_dir)
    _save_group_bar(basin_summary, "internal_basin", "mean_lag", "Internal Basin Mean Lag", os.path.join(output_dir, "basin_mean_lag_top15.png"))
    _save_group_bar(river_summary, "internal_river", "mean_lag", "Internal River Mean Lag", os.path.join(output_dir, "river_mean_lag_top15.png"))
    _save_group_bar(river_summary_strict, "internal_river", "mean_lag", "Internal River Mean Lag (min 10 edges)", os.path.join(output_dir, "river_mean_lag_min10_top15.png"))
    _save_same_river_plot(comparisons, output_dir)
    _save_structure_role_plot(structure_role_summary, output_dir)
    _save_order_bin_plot(order_bin_summary, "src_order_bin", "mean_lag_entropy", os.path.join(output_dir, "order_bin_lag_entropy.png"), "Lag entropy by source river-order bin")
    _save_order_bin_plot(order_transition_summary.head(12), "order_transition", "mean_lag", os.path.join(output_dir, "order_transition_mean_lag_top12.png"), "Mean lag by order transition")
    _save_spatial_role_plot(spatial_role_summary, output_dir)
    _save_top_station_case_plot(top_station_case_edges, output_dir)
    _save_q1_short_edge_nature_figure(q1_real_activation_mode_table, output_dir)
    _save_q1_variable_direction_plot(output_dir)

    print("Causal Structure Analysis")
    print("=" * 50)
    print(f"Experiment dir: {experiment_dir}")
    print(f"Output dir: {output_dir}")
    print(f"Aggregated unique edges: {len(edges)}")
    print(f"Persistent ratio: {summary['overall']['persistent_ratio']:.4f}")
    print(f"Mean lag: {summary['overall']['mean_lag']:.4f}")
    print(f"Backbone ratio: {summary['overall']['backbone_ratio']:.4f}")
    print(f"Opportunistic ratio: {summary['overall']['opportunistic_ratio']:.4f}")
    if counting.get("candidate_direct_topology_edges") is not None:
        print(
            "Counting summary: "
            f"candidate_direct={counting['candidate_direct_topology_edges']}, "
            f"activated_direct={counting['activated_direct_edges']}, "
            f"activated_bypass={counting['activated_bypass_edges']}, "
            f"aggregated_unique={counting['aggregated_unique_edges']}"
        )
    if leads:
        print("Top science lead:")
        print(leads[0]["finding"])
        print(leads[0]["scientific_question"])
    print(f"Saved summary to {json_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze pure causal structure from one HydroCD experiment")
    parser.add_argument("--experiment_dir", type=str, default=DEFAULT_EXPERIMENT_DIR)
    parser.add_argument("--stations_info", type=str, default=DEFAULT_STATIONS_INFO)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--q1_short_term_presence_max", type=float, default=0.05)
    parser.add_argument("--q1_max_batches", type=int, default=200)
    args = parser.parse_args()

    experiment_dir = _resolve_path(args.experiment_dir)
    stations_info = _resolve_path(args.stations_info)
    output_dir = args.output_dir or _safe_full_causal_structure_dir(experiment_dir)
    output_dir = _resolve_path(output_dir)

    checkpoint_path = _resolve_path(args.checkpoint)

    run_analysis(
        experiment_dir=experiment_dir,
        stations_info=stations_info,
        output_dir=output_dir,
        checkpoint_path=checkpoint_path,
        device=args.device,
        q1_short_term_presence_max=float(args.q1_short_term_presence_max),
        q1_max_batches=int(args.q1_max_batches),
    )


if __name__ == "__main__":
    main()
