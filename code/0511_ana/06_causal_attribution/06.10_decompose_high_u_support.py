from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wq_causal.config import AppConfig
from wq_causal.data import DataProcessor, WaterQualityDataset
from wq_causal.models.hydrocd import HydroCDModel
from wq_causal.utils.experiment import load_experiment_state


STATION_INFO_PATH = ROOT / "data" / "real" / "stations_info.csv"


def log(message: str) -> None:
    print(f"[06.10] {message}", flush=True)


def build_full_dataset(config: AppConfig, split_manifest: Optional[Dict]) -> WaterQualityDataset:
    processor = DataProcessor(config)
    dims = processor.process()
    config.update_dims(**dims)

    train_ts_end_idx = None
    if split_manifest is not None:
        train_indices = [int(i) for i in split_manifest.get("train_indices", [])]
        if train_indices:
            last_train_sample_idx = int(train_indices[-1])
            t_pred_start_idx_last = int(config.t_in) + last_train_sample_idx
            train_ts_end_idx = t_pred_start_idx_last + int(config.t_out)

    processor.apply_normalization(train_ratio=float(config.train_ratio), train_ts_end_idx=train_ts_end_idx)
    return WaterQualityDataset(processor)


def find_best_checkpoint(exp_dir: Path) -> Path:
    candidates = [
        exp_dir / "checkpoints" / "best_model.pth",
        exp_dir / "checkpoints" / "best_model.pt",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No best checkpoint found under {exp_dir / 'checkpoints'}")


def load_model(exp_dir: Path, dataset: WaterQualityDataset, config: AppConfig, device: torch.device) -> HydroCDModel:
    topology_matrix, distance_matrix, velocity_matrix = dataset.processor.get_matrices()
    model = HydroCDModel(
        config=config,
        topology_matrix=topology_matrix,
        distance_matrix=distance_matrix,
        velocity_matrix=velocity_matrix,
    )
    checkpoint_path = find_best_checkpoint(exp_dir)
    payload = torch.load(checkpoint_path, map_location="cpu")
    state_dict = payload
    if isinstance(payload, dict):
        state_dict = (
            payload.get("model_state_dict")
            or payload.get("state_dict")
            or payload.get("model_state")
            or payload
        )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def unsqueeze_batch(sample: Dict) -> Dict:
    batch = {}
    for key, value in sample.items():
        if isinstance(value, torch.Tensor):
            batch[key] = value.unsqueeze(0)
        else:
            batch[key] = value
    return batch


def move_batch_to_device(batch: Dict, device: torch.device) -> Dict:
    moved = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def parse_event_timestamp(row: pd.Series) -> pd.Timestamp:
    for key in ["event_timestamp", "first_target_timestamp", "matched_test_timestamp", "episode_start"]:
        if key in row and pd.notna(row[key]):
            ts = pd.to_datetime(row[key], errors="coerce")
            if pd.notna(ts):
                return ts
    event_id = str(row.get("event_id", ""))
    parts = event_id.split("|", 4)
    if len(parts) >= 4:
        ts = pd.to_datetime(parts[-1], errors="coerce")
        if pd.notna(ts):
            return ts
    return pd.NaT


def prepare_events(
    events: pd.DataFrame,
    timestamp_to_idx: Dict[pd.Timestamp, int],
    station_to_idx: Dict[str, int],
    var_to_idx: Dict[str, int],
    t_in: int,
) -> pd.DataFrame:
    prepared = events.copy()
    prepared["event_ts"] = prepared.apply(parse_event_timestamp, axis=1)
    prepared["station_id_str"] = prepared["target_station_id"].astype(str)
    prepared["variable_str"] = prepared["variable"].astype(str)
    prepared["station_valid"] = prepared["station_id_str"].isin(station_to_idx)
    prepared["variable_valid"] = prepared["variable_str"].isin(var_to_idx)
    prepared["time_idx"] = prepared["event_ts"].map(timestamp_to_idx)
    prepared["sample_idx"] = prepared["time_idx"] + 1 - int(t_in)
    prepared["sample_idx"] = prepared["sample_idx"].where(prepared["time_idx"].notna())
    prepared["sample_idx"] = prepared["sample_idx"].astype("Int64")
    prepared["eligible"] = (
        prepared["event_ts"].notna()
        & prepared["station_valid"]
        & prepared["variable_valid"]
        & prepared["time_idx"].notna()
        & (prepared["sample_idx"] >= 0)
    )
    return prepared


def forward_sample(
    dataset: WaterQualityDataset,
    sample_idx: int,
    model: HydroCDModel,
    device: torch.device,
) -> Optional[Tuple[Dict, Dict, Dict]]:
    if sample_idx < 0 or sample_idx >= len(dataset):
        return None

    sample = dataset[sample_idx]
    batch = move_batch_to_device(unsqueeze_batch(sample), device)
    with torch.no_grad():
        outputs = model(batch, stage="stage2")
    return sample, batch, outputs


def load_station_meta() -> pd.DataFrame:
    usecols = [
        "station_id",
        "province",
        "city",
        "basin",
        "river",
        "longitude",
        "latitude",
        "type",
        "type_id",
        "basin_id",
    ]
    meta = pd.read_csv(STATION_INFO_PATH, usecols=usecols, dtype={"station_id": str})
    meta["station_id"] = meta["station_id"].astype(str)
    return meta


def attach_station_context(events: pd.DataFrame, station_meta: pd.DataFrame) -> pd.DataFrame:
    meta = station_meta.rename(columns={"station_id": "station_id_str"}).copy()
    merged = events.merge(
        meta[
            [
                "station_id_str",
                "province",
                "city",
                "basin",
                "river",
                "longitude",
                "latitude",
                "type",
                "type_id",
                "basin_id",
            ]
        ],
        on="station_id_str",
        how="left",
        suffixes=("", "_meta"),
    )
    for col in ["province", "city", "basin", "river", "longitude", "latitude", "type", "type_id", "basin_id"]:
        meta_col = f"{col}_meta"
        if meta_col in merged.columns and col not in merged.columns:
            merged[col] = merged[meta_col]
        elif meta_col in merged.columns and col in merged.columns:
            merged[col] = merged[col].where(merged[col].notna(), merged[meta_col])
        elif meta_col not in merged.columns and col not in merged.columns:
            merged[col] = np.nan
        if meta_col in merged.columns:
            merged = merged.drop(columns=[meta_col])
    return merged


def tercile_bin(rank_idx: int, k_valid: int) -> str:
    if k_valid <= 1:
        return "short"
    short_cut = max(1, math.ceil(k_valid / 3))
    mid_cut = max(short_cut + 1, math.ceil(2 * k_valid / 3))
    if rank_idx < short_cut:
        return "short"
    if rank_idx < mid_cut:
        return "mid"
    return "long"


def edge_boundary_class(row: pd.Series) -> str:
    if bool(row["cross_basin"]):
        return "cross_basin"
    if bool(row["cross_province"]):
        return "cross_province"
    if bool(row["cross_city"]):
        return "cross_city"
    return "same_city"


def dominant_u_pattern(row: pd.Series) -> str:
    if row["cross_boundary_u_share"] >= 0.5:
        return "cross_boundary"
    if row["top1_u_share"] >= 0.6:
        return "single_corridor"
    if row["long_lag_u_share"] >= 0.5:
        return "long_lag"
    if row["same_river_u_share"] >= 0.7:
        return "local_river_chain"
    if row["effective_source_count"] >= 3.0:
        return "multi_source"
    return "diffuse"


def compute_event_edge_lag_contrib(
    row: pd.Series,
    dataset: WaterQualityDataset,
    batch: Dict,
    outputs: Dict,
    station_to_idx: Dict[str, int],
    var_to_idx: Dict[str, int],
    station_meta: pd.DataFrame,
    device: torch.device,
) -> pd.DataFrame:
    history_pos = int(row["history_pos"]) if "history_pos" in row and pd.notna(row["history_pos"]) else int(dataset.config.t_in) - 1
    dst_station_id = str(row["target_station_id"])
    variable = str(row["variable"])
    dst_idx = station_to_idx[dst_station_id]
    var_idx = var_to_idx[variable]

    z_h = outputs["Z_h"]
    masks_h = batch["masks_h"]
    b_causal = outputs["B_causal"]
    edge_indices = outputs["edge_indices"]

    x_history = z_h[:, :, :, : dataset.config.o]
    t = history_pos
    b_edge_t = b_causal[t]
    edge_index_t = edge_indices[t]
    if b_edge_t.shape[1] == 0:
        return pd.DataFrame()

    src = edge_index_t[0]
    dst = edge_index_t[1]
    mask_edge = dst == dst_idx
    if not bool(mask_edge.any()):
        return pd.DataFrame()

    src = src[mask_edge]
    dst = dst[mask_edge]
    b_edge_t = b_edge_t[:, mask_edge, :]

    k_len = int(b_edge_t.shape[-1])
    k_valid = min(k_len, t + 1)
    if k_valid <= 0:
        return pd.DataFrame()

    valid_ks = torch.arange(0, k_valid, device=device, dtype=torch.long)
    t_sources = (t - valid_ks).to(torch.long)
    x_subset = x_history.index_select(1, t_sources)
    x_source = x_subset[:, :, src, var_idx]
    src_valid = masks_h.index_select(1, t_sources)[:, :, src].to(dtype=x_history.dtype)
    b_sub = b_edge_t.index_select(2, valid_ks).permute(0, 2, 1)

    # High-U decomposition should follow the ungated upstream-support definition
    # used in the final event-level U/L/R interpretation. We therefore normalize
    # only by the effective upstream edge weight sum and do not re-introduce the
    # local gate delta_0 used by the predictive baseline mixture.
    contrib_norm = (b_sub * x_source * src_valid)[0]
    w_contrib = (b_sub * src_valid)[0]
    w_sum_dst = w_contrib.sum(dim=(0, 1))
    denom = w_sum_dst + 1e-8
    contrib_norm = contrib_norm / denom
    w_contrib = w_contrib / denom

    event_direction = 1.0 if float(row["y_norm"]) >= 0 else -1.0
    target_std = float(dataset.norm_params["target_std"][var_idx].to(device).detach().cpu().item())

    station_meta_idx = station_meta.set_index("station_id")
    dst_meta = station_meta_idx.loc[dst_station_id] if dst_station_id in station_meta_idx.index else None

    records: List[Dict[str, object]] = []
    edge_totals: Dict[Tuple[str, str], float] = {}
    for edge_pos in range(contrib_norm.shape[1]):
        src_station_id = str(dataset.station_ids[int(src[edge_pos].detach().cpu().item())])
        edge_key = f"{src_station_id}->{dst_station_id}"
        edge_total = float(contrib_norm[:, edge_pos].sum().detach().cpu().item())
        edge_totals[(src_station_id, edge_key)] = max(event_direction * edge_total, 0.0)

    ranked_edges = {
        key: rank + 1
        for rank, (key, _) in enumerate(
            sorted(edge_totals.items(), key=lambda kv: kv[1], reverse=True)
        )
    }

    for lag_rank, lag_step_tensor in enumerate(valid_ks.detach().cpu().tolist()):
        lag_bin = tercile_bin(lag_rank, k_valid)
        lag_hours = int(lag_step_tensor) * 4
        for edge_pos in range(contrib_norm.shape[1]):
            src_station_id = str(dataset.station_ids[int(src[edge_pos].detach().cpu().item())])
            edge_key = f"{src_station_id}->{dst_station_id}"
            edge_u_norm = float(contrib_norm[lag_rank, edge_pos].detach().cpu().item())
            edge_u_raw = edge_u_norm * target_std
            edge_u_directed = event_direction * edge_u_norm
            edge_u_support = max(edge_u_directed, 0.0)

            src_meta = station_meta_idx.loc[src_station_id] if src_station_id in station_meta_idx.index else None
            same_river = False
            cross_city = False
            cross_province = False
            cross_basin = False
            if src_meta is not None and dst_meta is not None:
                same_river = pd.notna(src_meta["river"]) and pd.notna(dst_meta["river"]) and src_meta["river"] == dst_meta["river"]
                cross_city = pd.notna(src_meta["city"]) and pd.notna(dst_meta["city"]) and src_meta["city"] != dst_meta["city"]
                cross_province = pd.notna(src_meta["province"]) and pd.notna(dst_meta["province"]) and src_meta["province"] != dst_meta["province"]
                cross_basin = pd.notna(src_meta["basin"]) and pd.notna(dst_meta["basin"]) and src_meta["basin"] != dst_meta["basin"]

            records.append(
                {
                    "event_id": row["event_id"],
                    "target_station_id": dst_station_id,
                    "variable": variable,
                    "event_timestamp": str(row["event_timestamp"]),
                    "src_id": src_station_id,
                    "dst_id": dst_station_id,
                    "edge_key": edge_key,
                    "lag_step": int(lag_step_tensor),
                    "lag_hours": lag_hours,
                    "lag_bin": lag_bin,
                    "edge_u_norm": edge_u_norm,
                    "edge_u_raw": edge_u_raw,
                    "edge_u_directed_norm": edge_u_directed,
                    "edge_u_support_norm": edge_u_support,
                    "edge_weight_norm": float(w_contrib[lag_rank, edge_pos].detach().cpu().item()),
                    "src_basin": None if src_meta is None else src_meta["basin"],
                    "src_river": None if src_meta is None else src_meta["river"],
                    "src_province": None if src_meta is None else src_meta["province"],
                    "src_city": None if src_meta is None else src_meta["city"],
                    "dst_basin": None if dst_meta is None else dst_meta["basin"],
                    "dst_river": None if dst_meta is None else dst_meta["river"],
                    "dst_province": None if dst_meta is None else dst_meta["province"],
                    "dst_city": None if dst_meta is None else dst_meta["city"],
                    "same_river": same_river,
                    "cross_city": cross_city,
                    "cross_province": cross_province,
                    "cross_basin": cross_basin,
                    "topk_rank": ranked_edges.get((src_station_id, edge_key), np.nan),
                }
            )
    return pd.DataFrame.from_records(records)


def summarize_event(event_row: pd.Series, edge_df: pd.DataFrame) -> Dict[str, object]:
    summary = event_row.to_dict()
    if edge_df.empty:
        summary.update(
            {
                "u_support_sum_norm": 0.0,
                "u_support_sum_raw": 0.0,
                "top1_u_share": 0.0,
                "top3_u_share": 0.0,
                "effective_source_count": 0.0,
                "short_lag_u_share": 0.0,
                "mid_lag_u_share": 0.0,
                "long_lag_u_share": 0.0,
                "same_river_u_share": 0.0,
                "cross_river_u_share": 0.0,
                "same_city_u_share": 0.0,
                "cross_city_u_share": 0.0,
                "cross_province_u_share": 0.0,
                "cross_basin_u_share": 0.0,
                "cross_boundary_u_share": 0.0,
                "dominant_u_pattern": "diffuse",
            }
        )
        return summary

    pos_total = float(edge_df["edge_u_support_norm"].sum())
    raw_total = float((edge_df["edge_u_support_norm"] * edge_df["edge_u_raw"].abs() / (edge_df["edge_u_norm"].abs() + 1e-12)).replace([np.inf, -np.inf], 0).fillna(0).sum())

    edge_support = (
        edge_df.groupby("edge_key", as_index=False)
        .agg(
            edge_support_norm=("edge_u_support_norm", "sum"),
            src_id=("src_id", "first"),
        )
        .sort_values("edge_support_norm", ascending=False)
        .reset_index(drop=True)
    )
    if pos_total > 0:
        edge_support["p_i"] = edge_support["edge_support_norm"] / pos_total
    else:
        edge_support["p_i"] = 0.0

    lag_support = (
        edge_df.groupby("lag_bin", as_index=False)["edge_u_support_norm"]
        .sum()
        .set_index("lag_bin")["edge_u_support_norm"]
        .to_dict()
    )

    edge_with_boundary = edge_df.copy()
    edge_with_boundary["boundary_class"] = edge_with_boundary.apply(edge_boundary_class, axis=1)
    boundary_support = (
        edge_with_boundary.groupby("boundary_class", as_index=False)["edge_u_support_norm"]
        .sum()
        .set_index("boundary_class")["edge_u_support_norm"]
        .to_dict()
    )

    same_river_support = float(edge_df.loc[edge_df["same_river"], "edge_u_support_norm"].sum())
    cross_river_support = float(edge_df.loc[~edge_df["same_river"], "edge_u_support_norm"].sum())

    top1_u_share = float(edge_support["p_i"].iloc[0]) if not edge_support.empty else 0.0
    top3_u_share = float(edge_support["p_i"].head(3).sum()) if not edge_support.empty else 0.0
    effective_source_count = float(1.0 / np.square(edge_support["p_i"]).sum()) if not edge_support.empty and edge_support["p_i"].sum() > 0 else 0.0

    summary.update(
        {
            "u_support_sum_norm": pos_total,
            "u_support_sum_raw": raw_total,
            "top1_u_share": top1_u_share,
            "top3_u_share": top3_u_share,
            "effective_source_count": effective_source_count,
            "short_lag_u_share": float(lag_support.get("short", 0.0) / pos_total) if pos_total > 0 else 0.0,
            "mid_lag_u_share": float(lag_support.get("mid", 0.0) / pos_total) if pos_total > 0 else 0.0,
            "long_lag_u_share": float(lag_support.get("long", 0.0) / pos_total) if pos_total > 0 else 0.0,
            "same_river_u_share": float(same_river_support / pos_total) if pos_total > 0 else 0.0,
            "cross_river_u_share": float(cross_river_support / pos_total) if pos_total > 0 else 0.0,
            "same_city_u_share": float(boundary_support.get("same_city", 0.0) / pos_total) if pos_total > 0 else 0.0,
            "cross_city_u_share": float(boundary_support.get("cross_city", 0.0) / pos_total) if pos_total > 0 else 0.0,
            "cross_province_u_share": float(boundary_support.get("cross_province", 0.0) / pos_total) if pos_total > 0 else 0.0,
            "cross_basin_u_share": float(boundary_support.get("cross_basin", 0.0) / pos_total) if pos_total > 0 else 0.0,
        }
    )
    summary["cross_boundary_u_share"] = summary["cross_city_u_share"] + summary["cross_province_u_share"] + summary["cross_basin_u_share"]
    summary["dominant_u_pattern"] = dominant_u_pattern(pd.Series(summary))
    return summary


def build_lag_summary(edge_df: pd.DataFrame) -> pd.DataFrame:
    if edge_df.empty:
        return pd.DataFrame(
            columns=[
                "event_id",
                "target_station_id",
                "variable",
                "event_timestamp",
                "lag_step",
                "lag_hours",
                "lag_bin",
                "lag_u_support_norm",
                "lag_u_support_share",
            ]
        )
    lag_df = (
        edge_df.groupby(
            ["event_id", "target_station_id", "variable", "event_timestamp", "lag_step", "lag_hours", "lag_bin"],
            as_index=False,
        )["edge_u_support_norm"]
        .sum()
        .rename(columns={"edge_u_support_norm": "lag_u_support_norm"})
    )
    event_total = lag_df.groupby("event_id")["lag_u_support_norm"].transform("sum")
    lag_df["lag_u_support_share"] = np.where(event_total > 0, lag_df["lag_u_support_norm"] / event_total, 0.0)
    return lag_df


def build_waterbody_summary(event_df: pd.DataFrame) -> pd.DataFrame:
    if event_df.empty:
        return pd.DataFrame()
    df = event_df.copy()
    waterbody_col = "river" if "river" in df.columns else "target_station_id"
    if waterbody_col not in df.columns:
        df[waterbody_col] = "unknown"
    if "basin" not in df.columns:
        if "province" in df.columns:
            df["basin"] = df["province"].fillna("unknown")
        else:
            df["basin"] = "unknown"
    summary = (
        df.groupby([waterbody_col, "basin"], dropna=False)
        .agg(
            high_u_event_count=("event_id", "size"),
            station_count=("target_station_id", "nunique"),
            mean_top1_u_share=("top1_u_share", "mean"),
            mean_effective_source_count=("effective_source_count", "mean"),
            mean_cross_city_u_share=("cross_city_u_share", "mean"),
            mean_cross_province_u_share=("cross_province_u_share", "mean"),
            mean_cross_basin_u_share=("cross_basin_u_share", "mean"),
            mean_long_lag_u_share=("long_lag_u_share", "mean"),
        )
        .reset_index()
        .sort_values("high_u_event_count", ascending=False)
    )
    dominant_mode = (
        df.groupby([waterbody_col, "basin"])["dominant_u_pattern"]
        .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else "diffuse")
        .reset_index()
        .rename(columns={"dominant_u_pattern": "dominant_u_pattern_mode"})
    )
    out = summary.merge(dominant_mode, on=[waterbody_col, "basin"], how="left")
    if waterbody_col != "river":
        out = out.rename(columns={waterbody_col: "waterbody_proxy"})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Decompose high-U raw upstream support into edge-, lag-, and boundary-resolved structure.")
    parser.add_argument(
        "--exp-dir",
        type=Path,
        default=ROOT / "experiments" / "20260330_052703",
        help="Freeze experiment directory.",
    )
    parser.add_argument(
        "--events-path",
        type=Path,
        default=ROOT / "0511_ana" / "06_causal_attribution" / "06.0_main_regime_events_class4_ulr.csv",
        help="Event-level ULR CSV.",
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=ROOT / "0511_ana" / "06_causal_attribution" / "06.10_high_u",
        help="Prefix for output files.",
    )
    parser.add_argument(
        "--u-threshold",
        type=float,
        default=0.3,
        help="High-U threshold on u_share_pos.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional event limit for debugging.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=50,
        help="Progress interval.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device for inference.",
    )
    args = parser.parse_args()

    log("loading experiment state")
    config, split_manifest, exp_dir = load_experiment_state(exp_dir=str(args.exp_dir))
    exp_dir = Path(exp_dir or args.exp_dir)
    log("building dataset")
    dataset = build_full_dataset(config, split_manifest)
    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"loading model on device={device}")
    model = load_model(exp_dir, dataset, config, device)

    station_ids = [str(x) for x in dataset.station_ids]
    station_to_idx = {sid: idx for idx, sid in enumerate(station_ids)}
    var_to_idx = {str(v): idx for idx, v in enumerate(config.target_variables)}
    timestamp_to_idx = {pd.Timestamp(ts): idx for idx, ts in enumerate(dataset.processor.timestamps)}
    station_meta = load_station_meta()

    log(f"reading events from {args.events_path}")
    events = pd.read_csv(args.events_path)
    if "u_share_pos" not in events.columns:
        raise ValueError("events file must contain u_share_pos")
    events = events[events["u_share_pos"] >= float(args.u_threshold)].copy()
    if args.limit and args.limit > 0:
        events = events.head(int(args.limit)).copy()
    log(f"high-U candidate events={len(events)} with threshold={args.u_threshold}")

    events = prepare_events(
        events=events,
        timestamp_to_idx=timestamp_to_idx,
        station_to_idx=station_to_idx,
        var_to_idx=var_to_idx,
        t_in=int(dataset.config.t_in),
    )
    events = attach_station_context(events, station_meta)
    eligible_events = events[events["eligible"] & (events["sample_idx"] < len(dataset))].copy()
    log(f"eligible high-U events={len(eligible_events)}")

    edge_rows: List[pd.DataFrame] = []
    event_rows: List[Dict[str, object]] = []
    processed = 0
    total_events = len(eligible_events)

    for sample_idx, group_df in eligible_events.groupby("sample_idx", sort=True):
        forwarded = forward_sample(dataset=dataset, sample_idx=int(sample_idx), model=model, device=device)
        if forwarded is None:
            continue
        _, batch, outputs = forwarded
        for _, row in group_df.iterrows():
            edge_df = compute_event_edge_lag_contrib(
                row=row,
                dataset=dataset,
                batch=batch,
                outputs=outputs,
                station_to_idx=station_to_idx,
                var_to_idx=var_to_idx,
                station_meta=station_meta,
                device=device,
            )
            if not edge_df.empty:
                event_total = float(edge_df["edge_u_support_norm"].sum())
                edge_df["edge_u_support_share"] = np.where(
                    event_total > 0,
                    edge_df["edge_u_support_norm"] / event_total,
                    0.0,
                )
                edge_rows.append(edge_df)
            event_rows.append(summarize_event(row, edge_df))
            processed += 1
            if args.progress_every > 0 and processed % int(args.progress_every) == 0:
                log(f"progress: processed={processed}/{total_events}, edge_rows={sum(len(df) for df in edge_rows)}")

    event_out = pd.DataFrame(event_rows)
    edge_out = pd.concat(edge_rows, ignore_index=True) if edge_rows else pd.DataFrame()
    lag_out = build_lag_summary(edge_out)
    waterbody_out = build_waterbody_summary(event_out)

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    event_path = Path(f"{args.output_prefix}_event_decomposition.csv")
    edge_path = Path(f"{args.output_prefix}_event_edge_contrib.csv")
    lag_path = Path(f"{args.output_prefix}_event_lag_contrib.csv")
    waterbody_path = Path(f"{args.output_prefix}_waterbody_summary.csv")
    event_out.to_csv(event_path, index=False, encoding="utf-8-sig")
    edge_out.to_csv(edge_path, index=False, encoding="utf-8-sig")
    lag_out.to_csv(lag_path, index=False, encoding="utf-8-sig")
    waterbody_out.to_csv(waterbody_path, index=False, encoding="utf-8-sig")

    log(f"saved event summary: {event_path}")
    log(f"saved edge detail: {edge_path}")
    log(f"saved lag detail: {lag_path}")
    log(f"saved waterbody summary: {waterbody_path}")
    log(
        f"done: events={len(event_out)}, edge_rows={len(edge_out)}, lag_rows={len(lag_out)}, "
        f"waterbodies={len(waterbody_out)}"
    )


if __name__ == "__main__":
    main()
