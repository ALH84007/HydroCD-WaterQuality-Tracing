import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import torch
    from torch.utils.data import DataLoader
except Exception:
    torch = None
    DataLoader = None


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "../../../"))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


AppConfig = None
DataProcessor = None
WaterQualityDataset = None
load_model = None
load_experiment_state = None
causal_full_timeline_dir = None
full_causal_structure_dir = None

try:
    from wq_causal.config import AppConfig
except Exception:
    AppConfig = None

try:
    from wq_causal.utils.analysis_paths import causal_full_timeline_dir, full_causal_structure_dir
except Exception:
    causal_full_timeline_dir = None
    full_causal_structure_dir = None

try:
    from wq_causal.data import DataProcessor, WaterQualityDataset
except Exception:
    DataProcessor = None
    WaterQualityDataset = None

try:
    from wq_causal.utils.evaluate import load_model
except Exception:
    load_model = None

try:
    from wq_causal.utils.experiment import load_experiment_state
except Exception:
    load_experiment_state = None


DEFAULT_EXPERIMENT_DIR = os.path.join(PROJECT_ROOT, "experiments", "20260330_052703")
DEFAULT_CHECKPOINT = os.path.join(DEFAULT_EXPERIMENT_DIR, "checkpoints", "best_model.pth")
if callable(causal_full_timeline_dir):
    DEFAULT_OUTPUT_DIR = causal_full_timeline_dir(DEFAULT_EXPERIMENT_DIR)
else:
    # Fallback to a deterministic path when analysis_paths import is unavailable.
    DEFAULT_OUTPUT_DIR = os.path.join(DEFAULT_EXPERIMENT_DIR, "analysis", "30_timeline", "full_timeline")

# ==============================================================================
# DIRECT RUN CONFIGURATION
# Edit these values and run this file directly in the IDE.
# Command-line arguments still override these values when provided.
# ==============================================================================
RUN_WITH_CLI = False
EXPLICIT_EXPERIMENT_DIR = DEFAULT_EXPERIMENT_DIR
EXPLICIT_CHECKPOINT = DEFAULT_CHECKPOINT
EXPLICIT_OUTPUT_DIR = DEFAULT_OUTPUT_DIR
EXPLICIT_DEVICE = "cuda"
EXPLICIT_BATCH_SIZE = 4
EXPLICIT_MIN_ACTIVATION_STRENGTH = 1e-6
EXPLICIT_SHORT_PRESENCE_MAX = 0.05
EXPLICIT_MAX_SAMPLES = 0
EXPLICIT_FLUSH_ROW_THRESHOLD = 50000
EXPLICIT_PROGRESS_EVERY_N_BATCHES = 10
EXPLICIT_REBUILD_SUMMARIES_ONLY = False


def _resolve_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    # Prefer CWD/PROJECT_ROOT resolution for CLI usage from project root,
    # and keep CURRENT_DIR as a fallback for direct script execution.
    cwd_candidate = os.path.abspath(path)
    project_candidate = os.path.abspath(os.path.join(PROJECT_ROOT, path))
    current_candidate = os.path.abspath(os.path.join(CURRENT_DIR, path))

    if os.path.exists(cwd_candidate):
        return cwd_candidate
    if os.path.exists(project_candidate):
        return project_candidate
    if os.path.exists(current_candidate):
        return current_candidate

    # For output dirs and not-yet-existing paths, experiments-style relative paths
    # should live under project root by default.
    normalized = path.replace("\\", "/")
    if normalized.startswith("./experiments") or normalized.startswith("experiments"):
        return project_candidate
    return cwd_candidate


def _safe_float(value: object) -> Optional[float]:
    try:
        out = float(value)
    except Exception:
        return None
    if np.isnan(out):
        return None
    return out


def _edge_key(src_id: object, dst_id: object) -> str:
    return f"{str(src_id)}->{str(dst_id)}"


def _safe_full_causal_structure_dir(experiment_dir: str) -> str:
    if callable(full_causal_structure_dir):
        return full_causal_structure_dir(experiment_dir)
    return os.path.join(experiment_dir, "analysis_full", "20_structure", "causal_deep_dive")


def _safe_causal_full_timeline_dir(experiment_dir: str) -> str:
    if callable(causal_full_timeline_dir):
        return causal_full_timeline_dir(experiment_dir)
    return os.path.join(experiment_dir, "analysis", "30_timeline", "full_timeline")


def _season_label(ts: pd.Timestamp) -> str:
    if pd.isna(ts):
        return "unknown"
    month = int(ts.month)
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    if month in (9, 10, 11):
        return "autumn"
    return "winter"


def _build_edge_meta_from_topology_profiles(experiment_dir: str) -> Optional[pd.DataFrame]:
    topology_candidates = [
        os.path.join(experiment_dir, "analysis_full", "20_structure", "topology"),
        os.path.join(experiment_dir, "analysis", "20_structure", "topology"),
    ]
    profile_paths = []
    for topo_dir in topology_candidates:
        profile_paths.extend(
            [
                os.path.join(topo_dir, "base_edge_lag_profile.csv"),
                os.path.join(topo_dir, "bypass_edge_lag_profile.csv"),
            ]
        )
    profile_paths = [p for p in profile_paths if os.path.exists(p)]
    if not profile_paths:
        return None

    parts: List[pd.DataFrame] = []
    for path in profile_paths:
        try:
            df = pd.read_csv(path, dtype={"src_id": str, "dst_id": str})
        except Exception:
            continue
        if df.empty:
            continue

        # Robustly find src/dst columns.
        src_col = next((c for c in ["src_id", "src", "source_id", "from_id"] if c in df.columns), None)
        dst_col = next((c for c in ["dst_id", "dst", "target_id", "to_id"] if c in df.columns), None)
        if src_col is None or dst_col is None:
            continue
        if src_col != "src_id":
            df = df.rename(columns={src_col: "src_id"})
        if dst_col != "dst_id":
            df = df.rename(columns={dst_col: "dst_id"})

        df["src_id"] = df["src_id"].astype(str)
        df["dst_id"] = df["dst_id"].astype(str)
        df["edge_key"] = df["src_id"].astype(str) + "->" + df["dst_id"].astype(str)

        lag_cols = [c for c in df.columns if str(c).startswith("lag_")]
        if "weight" not in df.columns:
            if lag_cols:
                lag_vals = df[lag_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
                df["weight"] = lag_vals.abs().sum(axis=1)
            else:
                df["weight"] = np.nan
        else:
            df["weight"] = pd.to_numeric(df["weight"], errors="coerce")

        # Keep optional fields when available; downstream will gracefully handle missing values.
        for col in ["presence_ratio", "mean_lag", "lag_entropy", "lag_peak_mass", "reuse_count", "temporal_class", "structure_role"]:
            if col not in df.columns:
                df[col] = np.nan

        # Fill a basic structure role based on profile source if missing.
        if df["structure_role"].isna().all():
            if "bypass_edge_lag_profile.csv" in path:
                df["structure_role"] = "bypass"
            elif "base_edge_lag_profile.csv" in path:
                df["structure_role"] = "base"

        parts.append(
            df[
                [
                    "src_id",
                    "dst_id",
                    "edge_key",
                    "weight",
                    "presence_ratio",
                    "mean_lag",
                    "lag_entropy",
                    "lag_peak_mass",
                    "reuse_count",
                    "temporal_class",
                    "structure_role",
                ]
            ].copy()
        )

    if not parts:
        return None
    meta = pd.concat(parts, ignore_index=True)
    # Prefer records with larger |weight| when duplicates exist.
    meta["__abs_w"] = pd.to_numeric(meta["weight"], errors="coerce").abs().fillna(-1.0)
    meta = meta.sort_values("__abs_w", ascending=False).drop_duplicates(subset=["edge_key"]).drop(columns=["__abs_w"])
    return meta.reset_index(drop=True)


def _load_edge_meta(experiment_dir: str) -> pd.DataFrame:
    candidates = [
        os.path.join(_safe_full_causal_structure_dir(experiment_dir), "causal_edges_enriched.csv"),
        os.path.join(experiment_dir, "analysis", "20_structure", "causal_deep_dive", "causal_edges_enriched.csv"),
        os.path.join(experiment_dir, "analysis", "report", "causal_deep_dive", "causal_edges_enriched.csv"),
    ]
    preferred = next((path for path in candidates if os.path.exists(path)), None)
    if preferred is None:
        fallback_meta = _build_edge_meta_from_topology_profiles(experiment_dir)
        if fallback_meta is not None and not fallback_meta.empty:
            print(
                "[WARN] Enriched edge table not found; fallback to topology lag profiles for edge metadata.",
                flush=True,
            )
            return fallback_meta
        raise FileNotFoundError(
            "Missing enriched edge table. Checked: "
            + ", ".join(candidates)
            + ". Also failed to build fallback metadata from analysis_full/20_structure/topology profiles."
        )
    meta = pd.read_csv(preferred, dtype={"src_id": str, "dst_id": str})
    meta["src_id"] = meta["src_id"].astype(str)
    meta["dst_id"] = meta["dst_id"].astype(str)
    meta["edge_key"] = meta["src_id"].astype(str) + "->" + meta["dst_id"].astype(str)
    return meta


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


def _order_bin(value: object) -> str:
    num = _safe_float(value)
    if num is None:
        return "unknown"
    if num <= 2:
        return "low_1_2"
    if num <= 5:
        return "mid_3_5"
    return "high_6_plus"


def _build_full_timeline_edge_context(
    edge_summary: pd.DataFrame,
    station_metadata_path: str,
    reference_edge_meta: Optional[pd.DataFrame],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    out = edge_summary.copy()
    out["src_id"] = out["src_id"].astype(str)
    out["dst_id"] = out["dst_id"].astype(str)
    out["edge_key"] = out["src_id"].astype(str) + "->" + out["dst_id"].astype(str)

    stations = _load_station_metadata(station_metadata_path)
    out = out.merge(stations.add_prefix("src_"), left_on="src_id", right_on="src_station_id", how="left")
    out = out.merge(stations.add_prefix("dst_"), left_on="dst_id", right_on="dst_station_id", how="left")
    out["same_basin_context"] = out["src_basin"].eq(out["dst_basin"])
    out["same_river_context"] = out["src_river"].eq(out["dst_river"])
    out["same_type_context"] = out["src_type"].eq(out["dst_type"])

    numeric_pairs = ["slope", "strahler_order", "shreve_order", "zheng_order", "upa", "length"]
    for col in numeric_pairs:
        src_col = f"src_{col}"
        dst_col = f"dst_{col}"
        out[src_col] = pd.to_numeric(out[src_col], errors="coerce")
        out[dst_col] = pd.to_numeric(out[dst_col], errors="coerce")
        out[f"delta_{col}_context"] = out[src_col] - out[dst_col]
        out[f"abs_delta_{col}_context"] = (out[src_col] - out[dst_col]).abs()

    out["internal_basin_context"] = np.where(out["same_basin_context"], out["src_basin"], pd.NA)
    out["internal_river_context"] = np.where(out["same_river_context"], out["src_river"], pd.NA)
    out["src_order_bin_context"] = out["src_strahler_order"].map(_order_bin)
    out["dst_order_bin_context"] = out["dst_strahler_order"].map(_order_bin)
    out["order_transition_context"] = out["src_order_bin_context"].astype(str) + "->" + out["dst_order_bin_context"].astype(str)
    out["src_basin_context"] = out["src_basin"]
    out["src_river_context"] = out["src_river"]
    out["dst_basin_context"] = out["dst_basin"]
    out["dst_river_context"] = out["dst_river"]
    out["src_type_context"] = out["src_type"]
    out["dst_type_context"] = out["dst_type"]

    if reference_edge_meta is not None and not reference_edge_meta.empty:
        ref = reference_edge_meta.copy()
        ref["src_id"] = ref["src_id"].astype(str)
        ref["dst_id"] = ref["dst_id"].astype(str)
        ref["edge_key"] = ref["src_id"].astype(str) + "->" + ref["dst_id"].astype(str)
        keep_cols = [
            "edge_key",
            "weight",
            "presence_ratio",
            "mean_lag",
            "lag_entropy",
            "lag_peak_mass",
            "reuse_count",
            "temporal_class",
            "structure_role",
            "backbone_edge",
            "opportunistic_edge",
        ]
        keep_cols = [c for c in keep_cols if c in ref.columns]
        ref = ref[keep_cols].drop_duplicates(subset=["edge_key"])
        rename_map = {
            "weight": "weight_context",
            "presence_ratio": "presence_ratio_context",
            "mean_lag": "aggregated_mean_lag_context",
            "lag_entropy": "aggregated_lag_entropy_context",
            "lag_peak_mass": "aggregated_lag_peak_mass_context",
            "reuse_count": "aggregated_reuse_count_context",
            "temporal_class": "temporal_class_context",
            "structure_role": "structure_role_context",
            "backbone_edge": "backbone_edge_context",
            "opportunistic_edge": "opportunistic_edge_context",
        }
        ref = ref.rename(columns=rename_map)
        out = out.drop(
            columns=[
                c
                for c in [
                    "weight_context",
                    "presence_ratio_context",
                    "aggregated_mean_lag_context",
                    "aggregated_lag_entropy_context",
                    "aggregated_lag_peak_mass_context",
                    "aggregated_reuse_count_context",
                    "temporal_class_context",
                    "structure_role_context",
                ]
                if c in out.columns
            ],
            errors="ignore",
        )
        out = out.merge(ref, on="edge_key", how="left")
        out["reference_edge_available"] = out["presence_ratio_context"].notna()
    else:
        out["reference_edge_available"] = False

    out["structure_role_full_timeline"] = "middle"
    out.loc[out["presence_ratio_full_timeline"] >= 0.95, "structure_role_full_timeline"] = "backbone"
    out.loc[out["presence_ratio_full_timeline"] < 0.05, "structure_role_full_timeline"] = "opportunistic"
    out["temporal_class_full_timeline"] = "intermittent"
    out.loc[out["presence_ratio_full_timeline"] >= 0.95, "temporal_class_full_timeline"] = "persistent"
    out.loc[out["presence_ratio_full_timeline"] < 0.05, "temporal_class_full_timeline"] = "flickering"
    out["strength_full_timeline"] = pd.to_numeric(out["mean_activation_strength"], errors="coerce")

    missing_reference = out.loc[~out["reference_edge_available"]].copy()
    return out, missing_reference


def _build_full_timeline_loader(
    config: AppConfig,
    split_manifest: Optional[Dict],
    batch_size: int,
) -> Tuple[DataLoader, WaterQualityDataset]:
    if DataProcessor is None or WaterQualityDataset is None or DataLoader is None:
        raise RuntimeError("Data pipeline modules are unavailable.")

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

    loader = DataLoader(
        full_dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=0,
        pin_memory=bool(getattr(config, "pin_memory", False)),
        persistent_workers=False,
    )
    return loader, full_dataset


def _flush_rows(rows: List[Dict], output_path: str, header_written: bool) -> bool:
    if not rows:
        return header_written
    df = pd.DataFrame(rows)
    df.to_csv(
        output_path,
        index=False,
        mode="a" if header_written else "w",
        header=not header_written,
        encoding="utf-8-sig",
    )
    rows.clear()
    return True


def _jaccard(a: set, b: set) -> Optional[float]:
    union = a | b
    if not union:
        return None
    return float(len(a & b)) / float(len(union))


def _summarize_outputs(
    events_path: str,
    output_dir: str,
    total_samples: int,
    short_presence_max: float,
    station_metadata_path: Optional[str] = None,
    reference_edge_meta: Optional[pd.DataFrame] = None,
) -> Dict:
    if not os.path.exists(events_path) or os.path.getsize(events_path) == 0:
        summary = {
            "events_path": events_path,
            "edge_summary_path": None,
            "month_summary_path": None,
            "edge_season_summary_path": None,
            "seasonal_summary_path": None,
            "seasonal_overlap_path": None,
            "total_samples_full_timeline": int(total_samples),
            "sample_edge_event_count": 0,
            "unique_edges_activated": 0,
            "target_timestamp_start": None,
            "target_timestamp_end": None,
        }
        summary_path = os.path.join(output_dir, "full_timeline_extraction_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        summary["summary_path"] = summary_path
        return summary

    events = pd.read_csv(events_path, dtype={"src_id": str, "dst_id": str})
    events["edge_key"] = events["src_id"].astype(str) + "->" + events["dst_id"].astype(str)
    events["target_timestamp"] = pd.to_datetime(events["target_timestamp"], errors="coerce")
    events["activation_strength"] = pd.to_numeric(events["activation_strength"], errors="coerce")
    events["peak_strength"] = pd.to_numeric(events["peak_strength"], errors="coerce")
    events["peak_lag"] = pd.to_numeric(events["peak_lag"], errors="coerce")
    events["presence_ratio_context"] = pd.to_numeric(events.get("presence_ratio_context"), errors="coerce")

    edge_summary = (
        events.groupby(["edge_key", "src_id", "dst_id"], dropna=False)
        .agg(
            sample_activation_count=("target_timestamp", "count"),
            unique_target_timestamps=("target_timestamp", "nunique"),
            mean_activation_strength=("activation_strength", "mean"),
            max_activation_strength=("activation_strength", "max"),
            mean_peak_strength=("peak_strength", "mean"),
            mean_peak_lag=("peak_lag", "mean"),
            median_peak_lag=("peak_lag", "median"),
            min_target_timestamp=("target_timestamp", "min"),
            max_target_timestamp=("target_timestamp", "max"),
            season_count=("season", "nunique"),
            same_river_context=("same_river_context", "max"),
            same_type_context=("same_type_context", "max"),
            same_basin_context=("same_basin_context", "max"),
            structure_role_context=("structure_role_context", "first"),
            temporal_class_context=("temporal_class_context", "first"),
            order_transition_context=("order_transition_context", "first"),
            src_order_bin_context=("src_order_bin_context", "first"),
            dst_order_bin_context=("dst_order_bin_context", "first"),
            src_type_context=("src_type_context", "first"),
            dst_type_context=("dst_type_context", "first"),
            weight_context=("weight_context", "first"),
            aggregated_mean_lag_context=("aggregated_mean_lag_context", "first"),
            aggregated_lag_entropy_context=("aggregated_lag_entropy_context", "first"),
            aggregated_lag_peak_mass_context=("aggregated_lag_peak_mass_context", "first"),
            aggregated_reuse_count_context=("aggregated_reuse_count_context", "first"),
            presence_ratio_context=("presence_ratio_context", "first"),
            delta_slope_context=("delta_slope_context", "first"),
            delta_strahler_order_context=("delta_strahler_order_context", "first"),
            delta_shreve_order_context=("delta_shreve_order_context", "first"),
            delta_zheng_order_context=("delta_zheng_order_context", "first"),
            delta_upa_context=("delta_upa_context", "first"),
            delta_length_context=("delta_length_context", "first"),
        )
        .reset_index()
    )
    edge_summary["presence_ratio_full_timeline"] = edge_summary["sample_activation_count"] / float(max(total_samples, 1))
    edge_summary["short_edge_context"] = edge_summary["presence_ratio_context"] <= float(short_presence_max)
    edge_summary = edge_summary.sort_values(
        ["sample_activation_count", "mean_activation_strength"],
        ascending=[False, False],
    ).reset_index(drop=True)
    if station_metadata_path:
        edge_summary, missing_reference = _build_full_timeline_edge_context(
            edge_summary=edge_summary,
            station_metadata_path=station_metadata_path,
            reference_edge_meta=reference_edge_meta,
        )
        edge_summary["short_edge_context"] = pd.to_numeric(edge_summary["presence_ratio_context"], errors="coerce") <= float(short_presence_max)
    else:
        missing_reference = pd.DataFrame()
    edge_summary_path = os.path.join(output_dir, "full_timeline_edge_event_summary.csv")
    edge_summary.to_csv(edge_summary_path, index=False, encoding="utf-8-sig")
    full_enriched_path = os.path.join(output_dir, "full_timeline_edges_enriched.csv")
    edge_summary.to_csv(full_enriched_path, index=False, encoding="utf-8-sig")
    missing_reference_path = os.path.join(output_dir, "full_timeline_missing_reference_edges.csv")
    missing_reference.to_csv(missing_reference_path, index=False, encoding="utf-8-sig")

    context_cols = [c for c in edge_summary.columns if c.endswith("_context")] + [
        "edge_key",
        "reference_edge_available",
        "structure_role_full_timeline",
        "temporal_class_full_timeline",
        "strength_full_timeline",
    ]
    context_cols = [c for c in context_cols if c in edge_summary.columns]
    event_context = edge_summary[context_cols].copy()
    drop_cols = [c for c in context_cols if c != "edge_key" and c in events.columns]
    events = events.drop(columns=drop_cols, errors="ignore").merge(event_context, on="edge_key", how="left")

    month_summary = (
        events.groupby(["year", "month", "season"], dropna=False)
        .agg(
            sample_edge_event_count=("edge_key", "count"),
            unique_edges=("edge_key", "nunique"),
            short_edge_event_count=("presence_ratio_context", lambda s: int((pd.to_numeric(s, errors="coerce") <= float(short_presence_max)).sum())),
            mean_activation_strength=("activation_strength", "mean"),
            median_activation_strength=("activation_strength", "median"),
            mean_peak_lag=("peak_lag", "mean"),
            median_peak_lag=("peak_lag", "median"),
            same_river_ratio=("same_river_context", lambda s: float(pd.Series(s).fillna(False).astype(bool).mean())),
        )
        .reset_index()
    )
    month_summary["short_edge_event_ratio"] = (
        month_summary["short_edge_event_count"] / month_summary["sample_edge_event_count"].replace(0, np.nan)
    )
    month_summary = month_summary.sort_values(["year", "month"]).reset_index(drop=True)
    month_summary_path = os.path.join(output_dir, "full_timeline_month_summary.csv")
    month_summary.to_csv(month_summary_path, index=False, encoding="utf-8-sig")

    edge_season_summary = (
        events.groupby(["season", "edge_key", "src_id", "dst_id"], dropna=False)
        .agg(
            sample_activation_count=("target_timestamp", "count"),
            mean_activation_strength=("activation_strength", "mean"),
            mean_peak_lag=("peak_lag", "mean"),
            presence_ratio_context=("presence_ratio_context", "first"),
            structure_role_context=("structure_role_context", "first"),
        )
        .reset_index()
        .sort_values(["season", "sample_activation_count"], ascending=[True, False])
        .reset_index(drop=True)
    )
    edge_season_summary_path = os.path.join(output_dir, "full_timeline_edge_season_summary.csv")
    edge_season_summary.to_csv(edge_season_summary_path, index=False, encoding="utf-8-sig")

    seasonal_summary = (
        events.groupby("season", dropna=False)
        .agg(
            sample_edge_event_count=("edge_key", "count"),
            unique_edges=("edge_key", "nunique"),
            short_edge_event_count=("presence_ratio_context", lambda s: int((pd.to_numeric(s, errors="coerce") <= float(short_presence_max)).sum())),
            unique_short_edges=("edge_key", lambda s: int(events.loc[s.index, "presence_ratio_context"].le(float(short_presence_max)).groupby(s).any().sum()) if len(s) else 0),
            high_recurrence_event_count=("presence_ratio_context", lambda s: int((pd.to_numeric(s, errors="coerce") >= 0.95).sum())),
            unique_high_recurrence_edges=("edge_key", lambda s: int(events.loc[s.index, "presence_ratio_context"].ge(0.95).groupby(s).any().sum()) if len(s) else 0),
            mean_activation_strength=("activation_strength", "mean"),
            median_activation_strength=("activation_strength", "median"),
            mean_peak_lag=("peak_lag", "mean"),
            median_peak_lag=("peak_lag", "median"),
            same_river_ratio=("same_river_context", lambda s: float(pd.Series(s).fillna(False).astype(bool).mean())),
        )
        .reset_index()
    )
    seasonal_summary["short_edge_event_ratio"] = seasonal_summary["short_edge_event_count"] / seasonal_summary["sample_edge_event_count"].replace(0, np.nan)
    seasonal_summary["short_edge_unique_ratio"] = seasonal_summary["unique_short_edges"] / seasonal_summary["unique_edges"].replace(0, np.nan)
    seasonal_summary["high_recurrence_unique_ratio"] = seasonal_summary["unique_high_recurrence_edges"] / seasonal_summary["unique_edges"].replace(0, np.nan)
    seasonal_order = pd.Categorical(seasonal_summary["season"], categories=["spring", "summer", "autumn", "winter"], ordered=True)
    seasonal_summary["season"] = seasonal_order
    seasonal_summary = seasonal_summary.sort_values("season").reset_index(drop=True)
    seasonal_summary_path = os.path.join(output_dir, "full_timeline_season_summary.csv")
    seasonal_summary.to_csv(seasonal_summary_path, index=False, encoding="utf-8-sig")

    season_to_active_edges: Dict[str, set] = {
        str(season): set(sub["edge_key"].astype(str).tolist())
        for season, sub in events.groupby("season", dropna=False)
    }
    season_to_backbone_edges: Dict[str, set] = {
        str(season): set(sub.loc[pd.to_numeric(sub["presence_ratio_context"], errors="coerce") >= 0.95, "edge_key"].astype(str).tolist())
        for season, sub in events.groupby("season", dropna=False)
    }
    season_to_top_activated_edges: Dict[str, set] = {}
    for season, sub in edge_season_summary.groupby("season", dropna=False):
        ordered = sub.sort_values(["sample_activation_count", "mean_activation_strength"], ascending=[False, False]).reset_index(drop=True)
        if ordered.empty:
            season_to_top_activated_edges[str(season)] = set()
            continue
        top_k = max(5, int(np.ceil(len(ordered) * 0.10)))
        season_to_top_activated_edges[str(season)] = set(ordered.head(top_k)["edge_key"].astype(str).tolist())

    overlap_rows: List[Dict] = []
    seasons_sorted = [str(s) for s in seasonal_summary["season"].astype(str).tolist() if str(s) != "nan"]
    for i, left in enumerate(seasons_sorted):
        for right in seasons_sorted[i + 1:]:
            active_left = season_to_active_edges.get(left, set())
            active_right = season_to_active_edges.get(right, set())
            backbone_left = season_to_backbone_edges.get(left, set())
            backbone_right = season_to_backbone_edges.get(right, set())
            top_left = season_to_top_activated_edges.get(left, set())
            top_right = season_to_top_activated_edges.get(right, set())
            overlap_rows.append(
                {
                    "left_season": left,
                    "right_season": right,
                    "active_edge_jaccard": _jaccard(active_left, active_right),
                    "backbone_edge_jaccard": _jaccard(backbone_left, backbone_right),
                    "top_activated_edge_jaccard": _jaccard(top_left, top_right),
                    "left_active_edge_count": len(active_left),
                    "right_active_edge_count": len(active_right),
                    "left_backbone_edge_count": len(backbone_left),
                    "right_backbone_edge_count": len(backbone_right),
                    "left_top_activated_edge_count": len(top_left),
                    "right_top_activated_edge_count": len(top_right),
                }
            )
    seasonal_overlap = pd.DataFrame(overlap_rows)
    seasonal_overlap_path = os.path.join(output_dir, "full_timeline_season_overlap.csv")
    seasonal_overlap.to_csv(seasonal_overlap_path, index=False, encoding="utf-8-sig")

    summary = {
        "events_path": events_path,
        "edge_summary_path": edge_summary_path,
        "full_enriched_path": full_enriched_path,
        "missing_reference_path": missing_reference_path,
        "month_summary_path": month_summary_path,
        "edge_season_summary_path": edge_season_summary_path,
        "seasonal_summary_path": seasonal_summary_path,
        "seasonal_overlap_path": seasonal_overlap_path,
        "total_samples_full_timeline": int(total_samples),
        "sample_edge_event_count": int(len(events)),
        "unique_edges_activated": int(events["edge_key"].nunique()),
        "target_timestamp_start": events["target_timestamp"].min().isoformat() if not events.empty else None,
        "target_timestamp_end": events["target_timestamp"].max().isoformat() if not events.empty else None,
    }
    summary_path = os.path.join(output_dir, "full_timeline_extraction_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    summary["summary_path"] = summary_path
    return summary


def rebuild_full_timeline_summaries_from_existing_events(
    experiment_dir: str,
    output_dir: str,
    short_presence_max: float = 0.05,
) -> Dict:
    events_path = os.path.join(output_dir, "full_timeline_sample_edge_events.csv")
    if not os.path.exists(events_path):
        raise FileNotFoundError(f"Missing events file: {events_path}")

    config, _, _ = load_experiment_state(exp_dir=experiment_dir, checkpoint_config=None)
    processor = DataProcessor(config)
    dims = processor.process()
    config.update_dims(**dims)
    dataset = WaterQualityDataset(processor)
    total_samples = len(dataset)
    reference_edge_meta = _load_edge_meta(experiment_dir)
    return _summarize_outputs(
        events_path=events_path,
        output_dir=output_dir,
        total_samples=total_samples,
        short_presence_max=short_presence_max,
        station_metadata_path=config.stations_info_file,
        reference_edge_meta=reference_edge_meta,
    )


def extract_full_timeline_sample_edge_events(
    experiment_dir: str,
    checkpoint_path: str,
    output_dir: str,
    device: str = "cpu",
    batch_size: int = 4,
    min_activation_strength: float = 1e-6,
    short_presence_max: float = 0.05,
    max_samples: int = 0,
    flush_row_threshold: int = 50000,
    progress_every_n_batches: int = 10,
) -> Dict:
    if torch is None or load_model is None or load_experiment_state is None:
        raise RuntimeError("Torch/model loading modules are unavailable.")

    os.makedirs(output_dir, exist_ok=True)

    config, split_manifest, _ = load_experiment_state(exp_dir=experiment_dir, checkpoint_config=None)
    config.eval_batch_size = int(batch_size)
    config.num_workers = 0
    config.device = device

    full_loader, full_dataset = _build_full_timeline_loader(config, split_manifest, batch_size=int(batch_size))
    station_ids = [str(x) for x in getattr(full_dataset, "station_ids", [])]
    station_count = len(station_ids)
    total_samples = len(full_dataset)
    if max_samples and max_samples > 0:
        total_samples = min(int(total_samples), int(max_samples))

    total_batches = int(np.ceil(float(total_samples) / float(max(int(batch_size), 1))))
    progress_every_n_batches = max(int(progress_every_n_batches), 1)
    start_time = time.time()

    print(f"[1/5] Full timeline dataset prepared: total_samples={total_samples}, batch_size={batch_size}, estimated_batches={total_batches}", flush=True)
    print(f"[2/5] Loading fixed model from: {checkpoint_path}", flush=True)

    model = load_model(checkpoint_path, torch.device(device), test_loader=full_loader, config=config)
    model.eval()
    print("[3/5] Model loaded. Building edge metadata lookup...", flush=True)

    edge_meta = _load_edge_meta(experiment_dir)
    edge_meta_lookup = {
        str(row["edge_key"]): row.to_dict()
        for _, row in edge_meta.iterrows()
    }
    print(f"[4/5] Edge metadata ready: unique_edges={len(edge_meta_lookup)}", flush=True)

    events_path = os.path.join(output_dir, "full_timeline_sample_edge_events.csv")
    if os.path.exists(events_path):
        os.remove(events_path)

    rows_buffer: List[Dict] = []
    header_written = False
    processed_samples = 0
    processed_batches = 0
    total_event_rows = 0
    delta_hours = int(getattr(config, "delta_t", 4))
    t_in = int(getattr(config, "t_in", 0))

    print("[5/5] Starting full-timeline causal event extraction...", flush=True)
    with torch.no_grad():
        for batch in full_loader:
            batch_size_now = 0
            for value in batch.values():
                if isinstance(value, torch.Tensor):
                    batch_size_now = int(value.shape[0])
                    break
            if batch_size_now <= 0:
                timestamps = batch.get("timestamp", [])
                batch_size_now = len(timestamps) if isinstance(timestamps, list) else 0
            if batch_size_now <= 0:
                continue
            if max_samples and processed_samples >= int(max_samples):
                break
            if max_samples and processed_samples + batch_size_now > int(max_samples):
                keep_n = int(max_samples) - processed_samples
                if keep_n <= 0:
                    break
                for key, value in list(batch.items()):
                    if isinstance(value, torch.Tensor):
                        batch[key] = value[:keep_n]
                    elif isinstance(value, list):
                        batch[key] = value[:keep_n]
                batch_size_now = keep_n

            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    batch[key] = value.to(device)

            out = model(batch, stage="stage2")
            B_causal = out.get("B_causal")
            edge_indices = out.get("edge_indices")
            if not isinstance(B_causal, list) or not isinstance(edge_indices, list):
                processed_samples += batch_size_now
                continue

            timestamps = batch.get("timestamp", [])
            parsed_timestamps: List[pd.Timestamp] = []
            for i in range(batch_size_now):
                ts = None
                if isinstance(timestamps, list) and i < len(timestamps):
                    ts = pd.to_datetime(str(timestamps[i]), errors="coerce")
                elif isinstance(timestamps, (tuple, np.ndarray)) and i < len(timestamps):
                    ts = pd.to_datetime(str(timestamps[i]), errors="coerce")
                elif torch.is_tensor(timestamps) and i < int(timestamps.shape[0]):
                    ts = pd.to_datetime(str(timestamps[i]), errors="coerce")
                parsed_timestamps.append(ts)

            sample_edge_maps: List[Dict[str, Dict]] = [dict() for _ in range(batch_size_now)]

            for history_idx, (b_val, e_idx) in enumerate(zip(B_causal, edge_indices)):
                if b_val is None or e_idx is None or b_val.numel() == 0 or e_idx.numel() == 0:
                    continue

                lag_strength = b_val.abs()
                peak_strength, peak_lag = lag_strength.max(dim=-1)
                sum_strength = lag_strength.sum(dim=-1)

                src = e_idx[0].detach().cpu().numpy()
                dst = e_idx[1].detach().cpu().numpy()
                sum_strength_np = sum_strength.detach().cpu().numpy()
                peak_strength_np = peak_strength.detach().cpu().numpy()
                peak_lag_np = peak_lag.detach().cpu().numpy()

                edge_count = int(len(src))
                for edge_i in range(edge_count):
                    src_idx = int(src[edge_i])
                    dst_idx = int(dst[edge_i])
                    if src_idx >= station_count or dst_idx >= station_count:
                        continue
                    src_id = station_ids[src_idx]
                    dst_id = station_ids[dst_idx]
                    edge_key = _edge_key(src_id, dst_id)
                    active_samples = np.where(sum_strength_np[:, edge_i] > float(min_activation_strength))[0]
                    if len(active_samples) == 0:
                        continue
                    for sample_i in active_samples.tolist():
                        total_strength = float(sum_strength_np[sample_i, edge_i])
                        current_peak_strength = float(peak_strength_np[sample_i, edge_i])
                        current_peak_lag = int(peak_lag_np[sample_i, edge_i])
                        event_map = sample_edge_maps[sample_i]
                        rec = event_map.get(edge_key)
                        if rec is None:
                            event_map[edge_key] = {
                                "src_id": src_id,
                                "dst_id": dst_id,
                                "edge_key": edge_key,
                                "activation_strength": total_strength,
                                "peak_strength": current_peak_strength,
                                "peak_lag": current_peak_lag,
                                "history_index_of_peak": int(history_idx),
                                "history_hit_count": 1,
                            }
                        else:
                            rec["activation_strength"] += total_strength
                            rec["history_hit_count"] += 1
                            if current_peak_strength > float(rec["peak_strength"]):
                                rec["peak_strength"] = current_peak_strength
                                rec["peak_lag"] = current_peak_lag
                                rec["history_index_of_peak"] = int(history_idx)

            for sample_i, event_map in enumerate(sample_edge_maps):
                target_ts = parsed_timestamps[sample_i]
                if pd.isna(target_ts):
                    continue
                season = _season_label(target_ts)
                for edge_key, rec in event_map.items():
                    peak_history_idx = int(rec["history_index_of_peak"])
                    history_ts = target_ts - pd.Timedelta(hours=(t_in - peak_history_idx) * delta_hours)
                    arrival_ts = history_ts + pd.Timedelta(hours=int(rec["peak_lag"]) * delta_hours)
                    meta = edge_meta_lookup.get(edge_key, {})
                    rows_buffer.append(
                        {
                            "src_id": rec["src_id"],
                            "dst_id": rec["dst_id"],
                            "edge_key": edge_key,
                            "target_timestamp": target_ts.isoformat(),
                            "year": int(target_ts.year),
                            "month": int(target_ts.month),
                            "season": season,
                            "peak_history_index": peak_history_idx,
                            "history_timestamp": history_ts.isoformat(),
                            "arrival_timestamp": arrival_ts.isoformat(),
                            "peak_lag": int(rec["peak_lag"]),
                            "activation_strength": _safe_float(rec["activation_strength"]),
                            "peak_strength": _safe_float(rec["peak_strength"]),
                            "history_hit_count": int(rec["history_hit_count"]),
                            "weight_context": _safe_float(meta.get("weight")),
                            "presence_ratio_context": _safe_float(meta.get("presence_ratio")),
                            "aggregated_mean_lag_context": _safe_float(meta.get("mean_lag")),
                            "aggregated_lag_entropy_context": _safe_float(meta.get("lag_entropy")),
                            "aggregated_lag_peak_mass_context": _safe_float(meta.get("lag_peak_mass")),
                            "aggregated_reuse_count_context": _safe_float(meta.get("reuse_count")),
                            "same_river_context": bool(meta.get("same_river", False)),
                            "same_type_context": bool(meta.get("same_type", False)),
                            "same_basin_context": bool(meta.get("same_basin", False)),
                            "structure_role_context": meta.get("structure_role"),
                            "temporal_class_context": meta.get("temporal_class"),
                            "order_transition_context": meta.get("order_transition"),
                            "src_order_bin_context": meta.get("src_order_bin"),
                            "dst_order_bin_context": meta.get("dst_order_bin"),
                            "src_type_context": meta.get("src_type"),
                            "dst_type_context": meta.get("dst_type"),
                            "src_basin_context": meta.get("src_basin"),
                            "src_river_context": meta.get("src_river"),
                            "dst_basin_context": meta.get("dst_basin"),
                            "dst_river_context": meta.get("dst_river"),
                            "delta_slope_context": _safe_float(meta.get("delta_slope")),
                            "delta_strahler_order_context": _safe_float(meta.get("delta_strahler_order")),
                            "delta_shreve_order_context": _safe_float(meta.get("delta_shreve_order")),
                            "delta_zheng_order_context": _safe_float(meta.get("delta_zheng_order")),
                            "delta_upa_context": _safe_float(meta.get("delta_upa")),
                            "delta_length_context": _safe_float(meta.get("delta_length")),
                        }
                    )
                    total_event_rows += 1
                if len(rows_buffer) >= int(flush_row_threshold):
                    header_written = _flush_rows(rows_buffer, events_path, header_written)
                    print(
                        f"[flush] processed_samples={processed_samples + batch_size_now}/{total_samples}, "
                        f"written_event_rows={total_event_rows}, output={events_path}",
                        flush=True,
                    )

            processed_samples += batch_size_now
            processed_batches += 1
            if processed_batches == 1 or processed_batches % progress_every_n_batches == 0 or processed_samples >= total_samples:
                elapsed = time.time() - start_time
                samples_per_sec = processed_samples / elapsed if elapsed > 0 else np.nan
                progress_pct = 100.0 * processed_samples / float(max(total_samples, 1))
                print(
                    f"[progress] batches={processed_batches}/{total_batches}, "
                    f"samples={processed_samples}/{total_samples} ({progress_pct:.2f}%), "
                    f"buffered_rows={len(rows_buffer)}, written_event_rows={total_event_rows}, "
                    f"speed={samples_per_sec:.2f} samples/s, elapsed={elapsed/60.0:.2f} min",
                    flush=True,
                )

    header_written = _flush_rows(rows_buffer, events_path, header_written)
    elapsed = time.time() - start_time
    print(
        f"[done] sample-edge extraction finished: processed_samples={processed_samples}, "
        f"written_event_rows={total_event_rows}, elapsed={elapsed/60.0:.2f} min",
        flush=True,
    )
    print("[post] Building edge/month/season summary tables...", flush=True)
    summary = _summarize_outputs(
        events_path=events_path,
        output_dir=output_dir,
        total_samples=total_samples,
        short_presence_max=short_presence_max,
        station_metadata_path=config.stations_info_file,
        reference_edge_meta=edge_meta,
    )
    summary["processed_samples"] = int(processed_samples)
    summary["station_count"] = int(station_count)
    summary["output_dir"] = output_dir
    summary["elapsed_minutes"] = elapsed / 60.0
    return summary


def main() -> None:
    use_cli = len(sys.argv) > 1
    if use_cli:
        parser = argparse.ArgumentParser(description="Extract full-timeline sample-edge causal activation events with a fixed model")
        parser.add_argument("--experiment_dir", type=str, default=EXPLICIT_EXPERIMENT_DIR)
        parser.add_argument("--checkpoint", type=str, default=EXPLICIT_CHECKPOINT)
        parser.add_argument("--output_dir", type=str, default=None)
        parser.add_argument("--device", type=str, default=EXPLICIT_DEVICE)
        parser.add_argument("--batch_size", type=int, default=EXPLICIT_BATCH_SIZE)
        parser.add_argument("--min_activation_strength", type=float, default=EXPLICIT_MIN_ACTIVATION_STRENGTH)
        parser.add_argument("--short_presence_max", type=float, default=EXPLICIT_SHORT_PRESENCE_MAX)
        parser.add_argument("--max_samples", type=int, default=EXPLICIT_MAX_SAMPLES)
        parser.add_argument("--flush_row_threshold", type=int, default=EXPLICIT_FLUSH_ROW_THRESHOLD)
        parser.add_argument("--progress_every_n_batches", type=int, default=EXPLICIT_PROGRESS_EVERY_N_BATCHES)
        parser.add_argument("--rebuild_summaries_only", action="store_true")
        args = parser.parse_args()
        if args.rebuild_summaries_only:
            summary = rebuild_full_timeline_summaries_from_existing_events(
                experiment_dir=_resolve_path(args.experiment_dir),
                output_dir=_resolve_path(args.output_dir or _safe_causal_full_timeline_dir(_resolve_path(args.experiment_dir))),
                short_presence_max=float(args.short_presence_max),
            )
        else:
            summary = extract_full_timeline_sample_edge_events(
                experiment_dir=_resolve_path(args.experiment_dir),
                checkpoint_path=_resolve_path(args.checkpoint),
                output_dir=_resolve_path(args.output_dir or _safe_causal_full_timeline_dir(_resolve_path(args.experiment_dir))),
                device=args.device,
                batch_size=int(args.batch_size),
                min_activation_strength=float(args.min_activation_strength),
                short_presence_max=float(args.short_presence_max),
                max_samples=int(args.max_samples),
                flush_row_threshold=int(args.flush_row_threshold),
                progress_every_n_batches=int(args.progress_every_n_batches),
            )
    else:
        if EXPLICIT_REBUILD_SUMMARIES_ONLY:
            summary = rebuild_full_timeline_summaries_from_existing_events(
                experiment_dir=_resolve_path(EXPLICIT_EXPERIMENT_DIR),
                output_dir=_resolve_path(EXPLICIT_OUTPUT_DIR),
                short_presence_max=float(EXPLICIT_SHORT_PRESENCE_MAX),
            )
        else:
            summary = extract_full_timeline_sample_edge_events(
                experiment_dir=_resolve_path(EXPLICIT_EXPERIMENT_DIR),
                checkpoint_path=_resolve_path(EXPLICIT_CHECKPOINT),
                output_dir=_resolve_path(EXPLICIT_OUTPUT_DIR),
                device=EXPLICIT_DEVICE,
                batch_size=int(EXPLICIT_BATCH_SIZE),
                min_activation_strength=float(EXPLICIT_MIN_ACTIVATION_STRENGTH),
                short_presence_max=float(EXPLICIT_SHORT_PRESENCE_MAX),
                max_samples=int(EXPLICIT_MAX_SAMPLES),
                flush_row_threshold=int(EXPLICIT_FLUSH_ROW_THRESHOLD),
                progress_every_n_batches=int(EXPLICIT_PROGRESS_EVERY_N_BATCHES),
            )

    print("Full-timeline causal extraction completed")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
