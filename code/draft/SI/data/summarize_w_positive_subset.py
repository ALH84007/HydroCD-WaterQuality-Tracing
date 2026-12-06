from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import pandas as pd
import torch

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None


ROOT = Path(__file__).resolve().parents[3]
SI_DATA_DIR = Path(__file__).resolve().parent
ULR_PATH = ROOT / "0511_ana" / "06_causal_attribution" / "06.0_main_regime_events_class4_ulr.csv"
EVENTS_PATH = ROOT / "0511_ana" / "06_causal_attribution" / "06.0_main_regime_events_class4.csv"
STATION_PATH = ROOT / "data" / "real" / "stations_info.csv"
BASELINE_DIR = ROOT / "experiments" / "20260330_052703"
MODULE_066_PATH = ROOT / "0511_ana" / "06_causal_attribution" / "06.6_extract_ulr_decomposition.py"

DETAIL_OUT = SI_DATA_DIR / "table_w_positive_event_details.csv"
OVERALL_OUT = SI_DATA_DIR / "table_w_positive_overall_mechanism_summary.csv"
VARIABLE_OUT = SI_DATA_DIR / "table_w_positive_variable_mechanism_summary.csv"
WATERBODY_OUT = SI_DATA_DIR / "table_w_positive_waterbody_mechanism_summary.csv"
BASIN_OUT = SI_DATA_DIR / "table_w_positive_basin_mechanism_summary.csv"
NOTE_OUT = SI_DATA_DIR / "w_positive_subset_summary.md"

ATOL = 1e-12
GROUP_ORDER = ["River", "Lake/Reservoir"]
VAR_ORDER = ["DO", "IMN", "NH_N", "TN", "TP"]
SOURCE_ORDER = ["local_persistence", "external_shock", "upstream"]
SOURCE_LABELS = {
    "local_persistence": "local",
    "external_shock": "residual",
    "upstream": "upstream",
}


def patch_torch_load() -> None:
    original = torch.load

    def patched(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original(*args, **kwargs)

    torch.load = patched


def load_066_module():
    patch_torch_load()
    module_name = "extract_ulr_066_module_w_positive"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, MODULE_066_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module from {MODULE_066_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def classify_station_group(raw_type: pd.Series) -> pd.Series:
    return raw_type.astype(str).eq("\u6e56\u5e93").map({True: "Lake/Reservoir", False: "River"})


def load_station_meta() -> pd.DataFrame:
    stations = pd.read_csv(STATION_PATH, dtype={"station_id": str}, usecols=["station_id", "type"])
    stations = stations.drop_duplicates(subset=["station_id"]).copy()
    stations["station_group"] = classify_station_group(stations["type"])
    return stations[["station_id", "station_group"]]


def load_events() -> pd.DataFrame:
    df = pd.read_csv(
        ULR_PATH,
        dtype={"target_station_id": str},
        usecols=[
            "event_id",
            "target_station_id",
            "variable",
            "sample_idx",
            "history_pos",
            "u_share_pos",
            "l_share_pos",
            "r_share_pos",
            "dominant_source",
        ],
    )
    event_meta = pd.read_csv(
        EVENTS_PATH,
        dtype={"target_station_id": str},
        usecols=["event_id", "target_station_id", "variable", "basin"],
    ).drop_duplicates(["event_id", "target_station_id", "variable"])
    df = df.merge(
        event_meta,
        on=["event_id", "target_station_id", "variable"],
        how="left",
        validate="one_to_one",
    )
    df["sample_idx"] = df["sample_idx"].astype(int)
    df["history_pos"] = df["history_pos"].astype(int)
    return df


def compute_w_sum_for_history(batch: Dict, outputs: Dict, history_pos: int) -> torch.Tensor:
    masks_h = batch["masks_h"]
    n_nodes = int(masks_h.shape[2])
    device = masks_h.device
    dtype = outputs["B_causal"][history_pos].dtype
    bsz = int(masks_h.shape[0])

    w_sum = torch.zeros(bsz, n_nodes, device=device, dtype=dtype)
    b_edge_t = outputs["B_causal"][history_pos]
    edge_index_t = outputs["edge_indices"][history_pos]
    if b_edge_t.shape[1] <= 0:
        return w_sum

    src, dst = edge_index_t[0], edge_index_t[1]
    k_len = int(b_edge_t.shape[-1])
    k_valid = min(k_len, history_pos + 1)
    if k_valid <= 0:
        return w_sum

    valid_ks = torch.arange(0, k_valid, device=device, dtype=torch.long)
    t_sources = (history_pos - valid_ks).to(torch.long)
    src_valid = masks_h.index_select(1, t_sources)[:, :, src].to(dtype=dtype)
    b_sub = b_edge_t.index_select(2, valid_ks).permute(0, 2, 1)
    w_message = (b_sub * src_valid).sum(dim=1)
    dst_idx = dst.view(1, -1).expand(bsz, -1)
    w_sum = w_sum.scatter_add(1, dst_idx, w_message)
    return w_sum


def iter_with_progress(grouped: Iterable, total: int, desc: str):
    if tqdm is None:
        return grouped
    return tqdm(grouped, total=total, desc=desc, dynamic_ncols=True, mininterval=2.0, leave=True)


def compute_w_details(events_df: pd.DataFrame, device: str = "auto") -> pd.DataFrame:
    module_066 = load_066_module()
    config, split_manifest, exp_dir = module_066.load_experiment_state(exp_dir=str(BASELINE_DIR))
    dataset = module_066.build_full_dataset(config, split_manifest)
    if device == "auto":
        device_obj = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device_obj = torch.device(device)
    model = module_066.load_model(Path(exp_dir), dataset, config, device_obj)

    station_ids = [str(x) for x in dataset.station_ids]
    station_to_idx = {sid: idx for idx, sid in enumerate(station_ids)}
    unique_targets = events_df[["sample_idx", "target_station_id", "history_pos"]].drop_duplicates().copy()
    grouped = unique_targets.groupby("sample_idx", sort=True)
    total_groups = int(unique_targets["sample_idx"].nunique())

    rows = []
    for sample_idx, group_df in iter_with_progress(grouped, total_groups, "W-positive audit"):
        forwarded = module_066.forward_sample(dataset=dataset, sample_idx=int(sample_idx), model=model, device=device_obj)
        if forwarded is None:
            continue
        _, batch, forward_payload = forwarded
        outputs = forward_payload["outputs"]
        history_pos = int(group_df["history_pos"].iloc[0])
        w_sum = compute_w_sum_for_history(batch=batch, outputs=outputs, history_pos=history_pos)[0].detach().cpu().numpy()

        for _, row in group_df.iterrows():
            station_id = str(row["target_station_id"])
            dst_idx = station_to_idx.get(station_id)
            if dst_idx is None:
                continue
            w_value = float(w_sum[dst_idx])
            rows.append(
                {
                    "sample_idx": int(sample_idx),
                    "target_station_id": station_id,
                    "history_pos": history_pos,
                    "w_sum_effective": w_value,
                    "w_zero": bool(abs(w_value) <= ATOL),
                    "w_positive": bool(w_value > ATOL),
                }
            )
    return pd.DataFrame(rows).drop_duplicates(["sample_idx", "target_station_id"])


def dominant_pct(df: pd.DataFrame, source: str) -> float:
    if df.empty:
        return np.nan
    return float(df["dominant_source"].eq(source).mean() * 100.0)


def summarize_scope(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    grouped = df.groupby(group_cols, dropna=False) if group_cols else [((), df)]
    for keys, sub in grouped:
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: val for col, val in zip(group_cols, keys)}
        row.update(
            {
                "subset_event_count": int(len(sub)),
                "subset_event_pct_of_all_onsets": float(len(sub) / TOTAL_ONSETS * 100.0),
                "mean_upstream_share": float(sub["u_share_pos"].mean()),
                "mean_local_share": float(sub["l_share_pos"].mean()),
                "mean_residual_share": float(sub["r_share_pos"].mean()),
                "upstream_dominant_pct": dominant_pct(sub, "upstream"),
                "local_dominant_pct": dominant_pct(sub, "local_persistence"),
                "residual_dominant_pct": dominant_pct(sub, "external_shock"),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def format_numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if not pd.api.types.is_numeric_dtype(out[col]):
            continue
        if col.endswith("_count"):
            out[col] = out[col].round(0).astype("Int64")
        elif col.endswith("_pct_of_all_onsets") or col.endswith("_dominant_pct"):
            out[col] = out[col].round(2)
        else:
            out[col] = out[col].round(4)
    return out


def write_note(overall: pd.DataFrame, waterbody: pd.DataFrame, variable: pd.DataFrame, basin: pd.DataFrame) -> None:
    overall_row = overall.iloc[0]
    river_row = waterbody.loc[waterbody["station_group"] == "River"].iloc[0]
    lake_row = waterbody.loc[waterbody["station_group"] == "Lake/Reservoir"].iloc[0]
    top_basin = basin.sort_values("subset_event_count", ascending=False).iloc[0]
    top_var = variable.sort_values("mean_upstream_share", ascending=False).iloc[0]
    lines = [
        "# W>0 subset attribution summary",
        "",
        f"- The `W > 0` subset (with an admissible upstream edge) contains `{int(overall_row['subset_event_count'])}` events, or `{overall_row['subset_event_pct_of_all_onsets']:.2f}%` of all onsets.",
        f"- Mean `U/L/R` shares in this subset were `{overall_row['mean_upstream_share']:.4f} / {overall_row['mean_local_share']:.4f} / {overall_row['mean_residual_share']:.4f}`.",
        f"- The dominant-component proportions were `Local {overall_row['local_dominant_pct']:.2f}%`, `Residual {overall_row['residual_dominant_pct']:.2f}%` and `Upstream {overall_row['upstream_dominant_pct']:.2f}%`.",
        f"- Mean `U/L/R` shares were `{river_row['mean_upstream_share']:.4f} / {river_row['mean_local_share']:.4f} / {river_row['mean_residual_share']:.4f}` at river sites and `{lake_row['mean_upstream_share']:.4f} / {lake_row['mean_local_share']:.4f} / {lake_row['mean_residual_share']:.4f}` at lake and reservoir sites.",
        f"- The water quality variable with the highest mean `U` was `{top_var['variable']}` (`{top_var['mean_upstream_share']:.4f}`). `{top_basin['basin']}` had the most `W > 0` events (`{int(top_basin['subset_event_count'])}`).",
        "- If local support remains clearly larger, the main finding holds among events for which upstream support is possible. If the shares are similar, upstream availability and network structure warrant closer examination.",
    ]
    NOTE_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    device = "auto"
    if len(sys.argv) >= 2:
        device = str(sys.argv[1]).strip() or "auto"

    stations = load_station_meta()
    events = load_events()
    w_df = compute_w_details(events_df=events, device=device)
    merged = events.merge(
        w_df[["sample_idx", "target_station_id", "w_sum_effective", "w_zero", "w_positive"]],
        on=["sample_idx", "target_station_id"],
        how="left",
        validate="many_to_one",
    )
    merged["w_sum_effective"] = merged["w_sum_effective"].fillna(0.0)
    merged["w_zero"] = merged["w_zero"].fillna(True)
    merged["w_positive"] = merged["w_positive"].fillna(False)
    merged = merged.merge(
        stations.rename(columns={"station_id": "target_station_id"}),
        on="target_station_id",
        how="left",
        validate="many_to_one",
    )
    merged["station_group"] = merged["station_group"].fillna("River")
    merged.to_csv(DETAIL_OUT, index=False, encoding="utf-8-sig")

    work = merged[merged["w_positive"]].copy()
    overall = summarize_scope(work, group_cols=[])
    waterbody = summarize_scope(work, group_cols=["station_group"])
    variable = summarize_scope(work, group_cols=["variable"])
    basin = summarize_scope(work, group_cols=["basin"])

    waterbody["station_group"] = pd.Categorical(waterbody["station_group"], categories=GROUP_ORDER, ordered=True)
    waterbody = waterbody.sort_values("station_group").reset_index(drop=True)
    variable["variable"] = pd.Categorical(variable["variable"], categories=VAR_ORDER, ordered=True)
    variable = variable.sort_values("variable").reset_index(drop=True)
    basin = basin.sort_values("subset_event_count", ascending=False).reset_index(drop=True)

    format_numeric(overall).to_csv(OVERALL_OUT, index=False, encoding="utf-8-sig")
    format_numeric(waterbody).to_csv(WATERBODY_OUT, index=False, encoding="utf-8-sig")
    format_numeric(variable).to_csv(VARIABLE_OUT, index=False, encoding="utf-8-sig")
    format_numeric(basin).to_csv(BASIN_OUT, index=False, encoding="utf-8-sig")
    write_note(overall=overall, waterbody=waterbody, variable=variable, basin=basin)

    print(f"[w-positive] wrote {DETAIL_OUT}")
    print(f"[w-positive] wrote {OVERALL_OUT}")
    print(f"[w-positive] wrote {WATERBODY_OUT}")
    print(f"[w-positive] wrote {VARIABLE_OUT}")
    print(f"[w-positive] wrote {BASIN_OUT}")
    print(f"[w-positive] wrote {NOTE_OUT}")


TOTAL_ONSETS = int(pd.read_csv(ULR_PATH, usecols=["event_id"]).shape[0])


if __name__ == "__main__":
    main()
