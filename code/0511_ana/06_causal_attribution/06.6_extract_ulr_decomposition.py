from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
WATER_QUALITY_PATH = ROOT / "data" / "real" / "water_quality.csv"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wq_causal.config import AppConfig
from wq_causal.data import DataProcessor, WaterQualityDataset
from wq_causal.models.hydrocd import HydroCDModel
from wq_causal.utils.experiment import load_experiment_state


def log(message: str) -> None:
    print(f"[06.6] {message}", flush=True)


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


def compute_ul_components(
    z_h: torch.Tensor,
    masks_h: torch.Tensor,
    b_causal: List[torch.Tensor],
    edge_indices: List[torch.Tensor],
    delta_0: torch.Tensor,
    target_dim: int,
) -> Dict[str, torch.Tensor]:
    x_history = z_h[:, :, :, :target_dim]
    bsz, t_in, n_nodes, n_vars = x_history.shape
    device = x_history.device
    dtype = x_history.dtype

    x_local_raw = torch.zeros(bsz, t_in, n_nodes, n_vars, device=device, dtype=dtype)
    x_causal_raw = torch.zeros(bsz, t_in, n_nodes, n_vars, device=device, dtype=dtype)
    l_term = torch.zeros_like(x_local_raw)
    u_term = torch.zeros_like(x_local_raw)
    x_base = torch.zeros_like(x_local_raw)

    for t in range(t_in):
        if t > 0:
            x_local_t = x_history[:, t - 1, :, :]
        else:
            x_local_t = torch.zeros(bsz, n_nodes, n_vars, device=device, dtype=dtype)

        x_causal_t = torch.zeros(bsz, n_nodes, n_vars, device=device, dtype=dtype)
        w_sum = torch.zeros(bsz, n_nodes, 1, device=device, dtype=dtype)

        b_edge_t = b_causal[t]
        edge_index_t = edge_indices[t]

        if b_edge_t.shape[1] > 0:
            src, dst = edge_index_t[0], edge_index_t[1]
            k_len = int(b_edge_t.shape[-1])
            k_valid = min(k_len, t + 1)
            if k_valid > 0:
                valid_ks = torch.arange(0, k_valid, device=device, dtype=torch.long)
                t_sources = (t - valid_ks).to(torch.long)

                x_subset = x_history.index_select(1, t_sources)
                x_source = x_subset[:, :, src, :]
                b_sub = b_edge_t.index_select(2, valid_ks).permute(0, 2, 1).unsqueeze(-1)

                src_valid = masks_h.index_select(1, t_sources)[:, :, src].to(dtype=dtype).unsqueeze(-1)
                message = (b_sub * x_source * src_valid).sum(dim=1)
                w_message = (b_sub * src_valid).sum(dim=1)

                dst_idx = dst.view(1, -1, 1).expand(bsz, -1, n_vars)
                x_causal_t = x_causal_t.scatter_add(1, dst_idx, message)

                dst_idx_w = dst.view(1, -1, 1).expand(bsz, -1, 1)
                w_sum = w_sum.scatter_add(1, dst_idx_w, w_message)

        eps = 1e-8
        # Predictive baseline, reproducing hydrocd.compute_baseline_prediction
        # exactly: delta_0 enters both as the mixing weight and in the
        # normalizer. Kept for auditing against the model's own reconstruction.
        x_causal_pred_t = x_causal_t / (w_sum + delta_0 + eps)
        l_term_t = delta_0 * x_local_t
        u_term_t = (1.0 - delta_0) * x_causal_pred_t
        x_base_t = l_term_t + u_term_t

        # Attribution term. delta_0 is a predictor belief, not a physical
        # quantity, so the upstream support is normalized by the effective
        # upstream weight alone (Methods equation 9). Dropping the mixing
        # weight but keeping delta_0 in the normalizer would leave the shares
        # dependent on how that weight was learned.
        x_causal_attr_t = x_causal_t / (w_sum + eps)

        mask_t = masks_h[:, t, :].unsqueeze(-1).to(dtype=dtype)
        x_local_raw[:, t, :, :] = x_local_t * mask_t
        x_causal_raw[:, t, :, :] = x_causal_attr_t * mask_t
        l_term[:, t, :, :] = l_term_t * mask_t
        u_term[:, t, :, :] = u_term_t * mask_t
        x_base[:, t, :, :] = x_base_t * mask_t

    return {
        "x_local_raw": x_local_raw,
        "x_causal_raw": x_causal_raw,
        "l_term": l_term,
        "u_term": u_term,
        "x_base": x_base,
    }


def parse_event_timestamp(row: pd.Series) -> pd.Timestamp:
    for key in ["first_target_timestamp", "event_timestamp", "matched_test_timestamp", "episode_start"]:
        if key in row and pd.notna(row[key]):
            ts = pd.to_datetime(row[key], errors="coerce")
            if pd.notna(ts):
                return ts
    event_id = str(row.get("event_id", ""))
    parts = event_id.split("|", 3)
    if len(parts) == 4:
        ts = pd.to_datetime(parts[3], errors="coerce")
        if pd.notna(ts):
            return ts
    return pd.NaT


def parse_optional_timestamp(row: pd.Series, key: str) -> pd.Timestamp:
    if key in row and pd.notna(row[key]):
        return pd.to_datetime(row[key], errors="coerce")
    return pd.NaT


def safe_float(x: torch.Tensor) -> float:
    return float(x.detach().cpu().item())


def classify_dominance(u_dir: float, l_dir: float, r_dir: float) -> str:
    scores = {
        "upstream": max(u_dir, 0.0),
        "local_persistence": max(l_dir, 0.0),
        "external_shock": max(r_dir, 0.0),
    }
    best_label = max(scores, key=scores.get)
    if scores[best_label] <= 0:
        return "uncertain"
    return best_label


def load_water_quality_lookup_for_keys(
    path: Path,
    keys: List[Tuple[str, pd.Timestamp]],
) -> Dict[Tuple[str, pd.Timestamp], Dict[str, float]]:
    if not keys:
        return {}
    key_set = {(str(station_id), pd.Timestamp(ts)) for station_id, ts in keys}
    target_station_ids = sorted({sid for sid, _ in key_set})
    df = pd.read_csv(path)
    df["station_id"] = df["station_id"].astype(str)
    df["tm"] = pd.to_datetime(df["tm"], errors="coerce")
    df = df[df["station_id"].isin(target_station_ids)].copy()
    lookup: Dict[Tuple[str, pd.Timestamp], Dict[str, float]] = {}
    value_columns = [c for c in df.columns if c not in {"tm", "station_id", "station_condition"}]
    for _, row in df.iterrows():
        key = (row["station_id"], row["tm"])
        if key not in key_set:
            continue
        payload = {}
        for col in value_columns:
            payload[col] = row[col]
        lookup[key] = payload
    return lookup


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
        pieces = compute_ul_components(
            z_h=outputs["Z_h"],
            masks_h=batch["masks_h"],
            b_causal=outputs["B_causal"],
            edge_indices=outputs["edge_indices"],
            delta_0=outputs["delta_0"],
            target_dim=model.config.o,
        )
    return sample, batch, {"outputs": outputs, "pieces": pieces}


def extract_event_ulr_from_precomputed(
    row: pd.Series,
    dataset: WaterQualityDataset,
    batch: Dict,
    outputs: Dict,
    pieces: Dict,
    station_to_idx: Dict[str, int],
    var_to_idx: Dict[str, int],
    device: torch.device,
) -> Optional[Dict]:
    event_ts = row["event_ts"]
    station_id = row["station_id_str"]
    variable = row["variable_str"]
    dst_idx = station_to_idx[station_id]
    var_idx = var_to_idx[variable]
    history_pos = int(dataset.config.t_in) - 1

    if not bool(batch["masks_h"][0, history_pos, dst_idx].item()):
        return None

    y_norm = batch["targets_h"][0, history_pos, dst_idx, var_idx]
    # For mechanistic attribution we use the ungated raw support terms.
    u_norm = pieces["x_causal_raw"][0, history_pos, dst_idx, var_idx]
    l_norm = pieces["x_local_raw"][0, history_pos, dst_idx, var_idx]
    r_norm = y_norm - u_norm - l_norm
    # Keep the gated baseline components for auditing against the model's
    # predictive state reconstruction, but do not use them in U/L/R shares.
    u_pred_norm = pieces["u_term"][0, history_pos, dst_idx, var_idx]
    l_pred_norm = pieces["l_term"][0, history_pos, dst_idx, var_idx]
    x_base_norm = pieces["x_base"][0, history_pos, dst_idx, var_idx]

    norm_mean = dataset.norm_params["target_mean"][var_idx].to(device)
    norm_std = dataset.norm_params["target_std"][var_idx].to(device)

    y_raw = y_norm * norm_std + norm_mean
    u_raw = u_norm * norm_std
    l_raw = l_norm * norm_std
    r_raw_centered = r_norm * norm_std
    u_pred_raw = u_pred_norm * norm_std
    l_pred_raw = l_pred_norm * norm_std
    x_base_raw_centered = x_base_norm * norm_std
    y_centered_raw = y_raw - norm_mean

    event_direction = 1.0
    if abs(safe_float(y_norm)) > 1e-8:
        event_direction = 1.0 if safe_float(y_norm) >= 0 else -1.0

    u_dir = event_direction * safe_float(u_norm)
    l_dir = event_direction * safe_float(l_norm)
    r_dir = event_direction * safe_float(r_norm)
    denom_signed = max(abs(safe_float(y_norm)), 1e-8)
    u_share_signed = u_dir / denom_signed
    l_share_signed = l_dir / denom_signed
    r_share_signed = r_dir / denom_signed

    positive_sum = max(u_dir, 0.0) + max(l_dir, 0.0) + max(r_dir, 0.0)
    if positive_sum <= 0:
        u_share_pos = 0.0
        l_share_pos = 0.0
        r_share_pos = 0.0
    else:
        u_share_pos = max(u_dir, 0.0) / positive_sum
        l_share_pos = max(l_dir, 0.0) / positive_sum
        r_share_pos = max(r_dir, 0.0) / positive_sum

    episode_start_ts = parse_optional_timestamp(row, "episode_start")
    is_episode_start = bool(pd.notna(episode_start_ts) and episode_start_ts == event_ts)

    return {
        "event_id": row.get("event_id"),
        "episode_id": row.get("episode_id"),
        "event_type": row.get("event_type"),
        "target_station_id": station_id,
        "variable": variable,
        "event_timestamp": str(event_ts),
        "episode_start": "" if pd.isna(episode_start_ts) else str(episode_start_ts),
        "is_episode_start": int(is_episode_start),
        "sample_idx": int(row["sample_idx"]),
        "history_pos": int(history_pos),
        "delta_0": safe_float(outputs["delta_0"]),
        "y_norm": safe_float(y_norm),
        "u_norm": safe_float(u_norm),
        "l_norm": safe_float(l_norm),
        "r_norm": safe_float(r_norm),
        "u_pred_norm": safe_float(u_pred_norm),
        "l_pred_norm": safe_float(l_pred_norm),
        "x_base_norm": safe_float(x_base_norm),
        "y_raw": safe_float(y_raw),
        "target_mean_raw": safe_float(norm_mean),
        "y_centered_raw": safe_float(y_centered_raw),
        "u_raw": safe_float(u_raw),
        "l_raw": safe_float(l_raw),
        "r_raw_centered": safe_float(r_raw_centered),
        "u_pred_raw": safe_float(u_pred_raw),
        "l_pred_raw": safe_float(l_pred_raw),
        "x_base_raw_centered": safe_float(x_base_raw_centered),
        "u_directed": u_dir,
        "l_directed": l_dir,
        "r_directed": r_dir,
        "u_share_signed": u_share_signed,
        "l_share_signed": l_share_signed,
        "r_share_signed": r_share_signed,
        "u_share_pos": u_share_pos,
        "l_share_pos": l_share_pos,
        "r_share_pos": r_share_pos,
        "dominant_source": classify_dominance(u_dir, l_dir, r_dir),
    }


def print_sanity_checks(out_df: pd.DataFrame, obs_lookup: Dict[Tuple[str, pd.Timestamp], Dict[str, float]]) -> None:
    if out_df.empty:
        log("sanity_check: empty output")
        return

    onset_share = float(out_df["is_episode_start"].mean()) if "is_episode_start" in out_df.columns else 0.0
    onset_df = out_df[out_df["is_episode_start"] == 1].copy() if "is_episode_start" in out_df.columns else out_df.iloc[0:0].copy()

    log(f"sanity_check: onset_count={len(onset_df)} / total={len(out_df)} ({onset_share:.2%})")

    if not onset_df.empty:
        dominance_counts = onset_df["dominant_source"].value_counts(dropna=False).to_dict()
        log(f"sanity_check: onset dominant_source={dominance_counts}")
        means = onset_df[["u_share_signed", "l_share_signed", "r_share_signed"]].mean().to_dict()
        log(
            "sanity_check: onset mean signed shares="
            f"U={means['u_share_signed']:.4f}, L={means['l_share_signed']:.4f}, R={means['r_share_signed']:.4f}"
        )
    else:
        log("sanity_check: no onset rows found in current slice")

    preview = out_df.head(5).copy()
    compare_rows = []
    for _, row in preview.iterrows():
        key = (str(row["target_station_id"]), pd.Timestamp(row["event_timestamp"]))
        obs = obs_lookup.get(key, {})
        compare_rows.append(
            {
                "event_id": row["event_id"],
                "station_id": row["target_station_id"],
                "timestamp": row["event_timestamp"],
                "variable": row["variable"],
                "y_raw_from_model": row["y_raw"],
                "y_raw_from_csv": obs.get(str(row["variable"])),
                "abs_diff": None if obs.get(str(row["variable"])) is None else abs(float(row["y_raw"]) - float(obs.get(str(row["variable"])))),
            }
        )
    compare_df = pd.DataFrame(compare_rows)
    log("sanity_check: first 5 model-vs-csv comparisons")
    print(compare_df.to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract raw-support U/L/R decomposition for event rows.")
    parser.add_argument(
        "--exp-dir",
        type=Path,
        default=ROOT / "experiments" / "20260330_052703",
        help="Freeze experiment directory.",
    )
    parser.add_argument(
        "--events-path",
        type=Path,
        default=ROOT / "0511_ana" / "06_source_tracing_analysis" / "pollution_episode_variable_channels.csv",
        help="Event CSV with at least target_station_id, variable, and timestamp-like fields.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=ROOT / "0511_ana" / "06_causal_attribution" / "06.6_event_ulr_decomposition.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional row limit for quick debugging. 0 means all rows.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=50,
        help="Print progress every N processed rows.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device for inference. Use cpu to avoid occupying GPU used by training jobs.",
    )
    args = parser.parse_args()

    log("loading experiment state")
    config, split_manifest, exp_dir = load_experiment_state(exp_dir=str(args.exp_dir))
    exp_dir = Path(exp_dir or args.exp_dir)
    log("building full dataset")
    dataset = build_full_dataset(config, split_manifest)
    log(f"dataset ready: samples={len(dataset)}, stations={len(dataset.station_ids)}")
    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"loading model on device={device}")
    model = load_model(exp_dir, dataset, config, device)
    log("model loaded")

    station_ids = [str(x) for x in dataset.station_ids]
    station_to_idx = {sid: idx for idx, sid in enumerate(station_ids)}
    var_to_idx = {str(v): idx for idx, v in enumerate(config.target_variables)}
    timestamp_to_idx = {pd.Timestamp(ts): idx for idx, ts in enumerate(dataset.processor.timestamps)}

    log(f"reading events from {args.events_path}")
    events = pd.read_csv(args.events_path)
    if args.limit and args.limit > 0:
        events = events.head(int(args.limit)).copy()

    log(f"preparing events={len(events)}, stations={len(station_ids)}, variables={len(var_to_idx)}")
    events = prepare_events(
        events=events,
        timestamp_to_idx=timestamp_to_idx,
        station_to_idx=station_to_idx,
        var_to_idx=var_to_idx,
        t_in=int(dataset.config.t_in),
    )
    eligible_events = events[
        events["eligible"] & (events["sample_idx"] < len(dataset))
    ].copy()
    invalid_count = len(events) - len(eligible_events)
    unique_samples = int(eligible_events["sample_idx"].nunique()) if not eligible_events.empty else 0
    log(
        f"eligible_events={len(eligible_events)}, invalid_events={invalid_count}, "
        f"unique_sample_idx={unique_samples}"
    )

    rows: List[Dict] = []
    skipped = invalid_count
    processed = 0
    total_events = len(eligible_events)
    log("start iterating grouped sample_idx")
    for sample_idx, group_df in eligible_events.groupby("sample_idx", sort=True):
        forwarded = forward_sample(
            dataset=dataset,
            sample_idx=int(sample_idx),
            model=model,
            device=device,
        )
        if forwarded is None:
            skipped += len(group_df)
            processed += len(group_df)
            if args.progress_every > 0 and processed % int(args.progress_every) == 0:
                log(f"progress: processed={processed}/{total_events}, written={len(rows)}, skipped={skipped}")
            continue
        _, batch, forward_payload = forwarded
        outputs = forward_payload["outputs"]
        pieces = forward_payload["pieces"]
        for _, row in group_df.iterrows():
            extracted = extract_event_ulr_from_precomputed(
                row=row,
                dataset=dataset,
                batch=batch,
                outputs=outputs,
                pieces=pieces,
                station_to_idx=station_to_idx,
                var_to_idx=var_to_idx,
                device=device,
            )
            if extracted is None:
                skipped += 1
            else:
                rows.append(extracted)
            processed += 1
            if args.progress_every > 0 and processed % int(args.progress_every) == 0:
                log(f"progress: processed={processed}/{total_events}, written={len(rows)}, skipped={skipped}")

    out_df = pd.DataFrame(rows)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output_path, index=False, encoding="utf-8-sig")
    log(f"saved={args.output_path}")
    log(f"written_rows={len(out_df)}, skipped_rows={skipped}")
    sanity_keys = [
        (str(row["target_station_id"]), pd.Timestamp(row["event_timestamp"]))
        for _, row in out_df.head(5).iterrows()
    ]
    obs_lookup = load_water_quality_lookup_for_keys(WATER_QUALITY_PATH, sanity_keys)
    print_sanity_checks(out_df, obs_lookup)


if __name__ == "__main__":
    main()
