from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
import torch
try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None


ROOT = Path(__file__).resolve().parents[3]
SI_DATA_DIR = Path(__file__).resolve().parent
EVENTS_PATH = ROOT / "0511_ana" / "06_causal_attribution" / "06.0_main_regime_events_class4.csv"
STATIONS_INFO_PATH = ROOT / "data" / "real" / "stations_info.csv"
BASELINE_DIR = ROOT / "experiments" / "20260330_052703"
ROBUST_ROOT = ROOT / "experiments_robust"
MODULE_066_PATH = ROOT / "0511_ana" / "06_causal_attribution" / "06.6_extract_ulr_decomposition.py"

MAIN_RUN_NAME = "baseline"
RIVER_LABEL = "River"
LAKE_LABEL = "Lake/Reservoir"
VAR_ORDER = ["DO", "IMN", "NH_N", "TP", "TN"]
GROUP_ORDERS = ["seed", "parameter", "all"]


def patch_torch_load() -> None:
    original = torch.load

    def patched(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original(*args, **kwargs)

    torch.load = patched


def load_066_module():
    patch_torch_load()
    module_name = "extract_ulr_066_module"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, MODULE_066_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module from {MODULE_066_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@dataclass
class RunMeta:
    run: str
    perturbation_group: str
    exp_dir: str
    checkpoint_path: str
    seed: int
    gumbel_temperature: float
    lambda_sparse: float
    anchor_exp: str = ""
    notes: str = ""


def classify_run_name(dir_name: str) -> tuple[str, str]:
    if dir_name == "20260330_052703":
        return MAIN_RUN_NAME, "main"
    suffix = dir_name.split("__", 1)[-1]
    if suffix.startswith("seed"):
        return suffix, "seed"
    if suffix.startswith(("temp", "sparse")):
        return suffix, "parameter"
    return suffix, "parameter"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build_run_meta(exp_dir: Path) -> RunMeta:
    config = read_json(exp_dir / "config.json")
    anchor_info_path = exp_dir / "anchor_info.json"
    anchor_info = read_json(anchor_info_path) if anchor_info_path.exists() else {}
    run_name, perturbation_group = classify_run_name(exp_dir.name)
    checkpoint = exp_dir / "checkpoints" / "best_model.pth"
    notes_parts: List[str] = []
    if perturbation_group == "seed" and run_name.startswith("seed"):
        notes_parts.append("seed perturbation")
    if run_name.startswith("temp"):
        notes_parts.append("temperature perturbation")
    if run_name.startswith("sparse"):
        notes_parts.append("sparsity perturbation")
    if perturbation_group == "main":
        notes_parts.append("main analysis run")
    return RunMeta(
        run=run_name,
        perturbation_group=perturbation_group,
        exp_dir=str(exp_dir),
        checkpoint_path=str(checkpoint),
        seed=int(config.get("seed", -1)),
        gumbel_temperature=float(config.get("gumbel_temperature", np.nan)),
        lambda_sparse=float(config.get("lambda_sparse", np.nan)),
        anchor_exp=str(anchor_info.get("anchor_exp", "")),
        notes="; ".join(notes_parts),
    )


def discover_runs() -> list[RunMeta]:
    runs: List[RunMeta] = []
    if BASELINE_DIR.exists():
        runs.append(build_run_meta(BASELINE_DIR))
    for exp_dir in sorted(ROBUST_ROOT.glob("20260330_052703__*")):
        if (exp_dir / "config.json").exists() and (exp_dir / "checkpoints" / "best_model.pth").exists():
            runs.append(build_run_meta(exp_dir))
    return runs


def inventory_df(runs: Iterable[RunMeta]) -> pd.DataFrame:
    df = pd.DataFrame([asdict(run) for run in runs])
    if df.empty:
        return df
    df = df[
        [
            "run",
            "perturbation_group",
            "seed",
            "gumbel_temperature",
            "lambda_sparse",
            "exp_dir",
            "checkpoint_path",
            "anchor_exp",
            "notes",
        ]
    ].sort_values(["perturbation_group", "run"], kind="stable")
    return df


def station_group_lookup() -> pd.DataFrame:
    stations = pd.read_csv(STATIONS_INFO_PATH)
    stations["station_id"] = stations["station_id"].astype(str)
    stations["station_group"] = np.where(stations["type"].astype(str).eq("\u6e56\u5e93"), LAKE_LABEL, RIVER_LABEL)
    return stations[["station_id", "station_group"]].drop_duplicates()


def metric_label_map() -> dict:
    return {
        "mean_u_share": "upstream_share",
        "mean_l_share": "local_share",
        "mean_r_share": "residual_share",
        "local_dominant_pct": "local_dominant_pct",
        "residual_dominant_pct": "residual_dominant_pct",
        "upstream_dominant_pct": "upstream_dominant_pct",
    }


def run_extraction(run_meta: RunMeta, module_066, device: str = "cpu", limit: int = 0) -> pd.DataFrame:
    config, split_manifest, exp_dir = module_066.load_experiment_state(exp_dir=run_meta.exp_dir)
    print(f"[run] building dataset for {run_meta.run} from {exp_dir}", flush=True)
    dataset = module_066.build_full_dataset(config, split_manifest)
    if device == "auto":
        device_obj = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device_obj = torch.device(device)
    print(f"[run] loading model for {run_meta.run} on {device_obj}", flush=True)
    model = module_066.load_model(Path(exp_dir), dataset, config, device_obj)
    print(f"[run] model ready for {run_meta.run}", flush=True)

    station_ids = [str(x) for x in dataset.station_ids]
    station_to_idx = {sid: idx for idx, sid in enumerate(station_ids)}
    var_to_idx = {str(v): idx for idx, v in enumerate(config.target_variables)}
    timestamp_to_idx = {pd.Timestamp(ts): idx for idx, ts in enumerate(dataset.processor.timestamps)}

    print(f"[run] reading events from {EVENTS_PATH.name}", flush=True)
    events = pd.read_csv(EVENTS_PATH)
    if limit and limit > 0:
        events = events.head(int(limit)).copy()
    print(f"[run] preparing events for {run_meta.run}: n_input_rows={len(events)}", flush=True)
    events = module_066.prepare_events(
        events=events,
        timestamp_to_idx=timestamp_to_idx,
        station_to_idx=station_to_idx,
        var_to_idx=var_to_idx,
        t_in=int(dataset.config.t_in),
    )
    eligible_events = events[events["eligible"] & (events["sample_idx"] < len(dataset))].copy()
    n_groups = int(eligible_events["sample_idx"].nunique()) if not eligible_events.empty else 0
    print(
        f"[run] {run_meta.run}: eligible_events={len(eligible_events)}, unique_sample_idx={n_groups}",
        flush=True,
    )

    rows: List[Dict] = []
    grouped_events = eligible_events.groupby("sample_idx", sort=True)
    iterator = grouped_events
    progress_bar = None
    if tqdm is not None and n_groups > 0:
        progress_bar = tqdm(
            grouped_events,
            total=n_groups,
            desc=f"{run_meta.run}: sample groups",
            dynamic_ncols=True,
            mininterval=2.0,
            leave=True,
        )
        iterator = progress_bar
    for group_i, (sample_idx, group_df) in enumerate(iterator, start=1):
        forwarded = module_066.forward_sample(dataset=dataset, sample_idx=int(sample_idx), model=model, device=device_obj)
        if forwarded is None:
            continue
        _, batch, forward_payload = forwarded
        outputs = forward_payload["outputs"]
        pieces = forward_payload["pieces"]
        for _, row in group_df.iterrows():
            extracted = module_066.extract_event_ulr_from_precomputed(
                row=row,
                dataset=dataset,
                batch=batch,
                outputs=outputs,
                pieces=pieces,
                station_to_idx=station_to_idx,
                var_to_idx=var_to_idx,
                device=device_obj,
            )
            if extracted is not None:
                rows.append(extracted)
        if progress_bar is not None:
            progress_bar.set_postfix(rows=len(rows), refresh=False)
        elif group_i == 1 or group_i % 250 == 0 or group_i == n_groups:
            print(
                f"[run] {run_meta.run}: sample_group={group_i}/{n_groups}, rows_written={len(rows)}",
                flush=True,
            )
    if progress_bar is not None:
        progress_bar.close()

    out_df = pd.DataFrame(rows)
    if out_df.empty:
        return out_df
    out_df["run"] = run_meta.run
    out_df["perturbation_group"] = run_meta.perturbation_group
    out_df["seed"] = run_meta.seed
    out_df["gumbel_temperature"] = run_meta.gumbel_temperature
    out_df["lambda_sparse"] = run_meta.lambda_sparse
    return out_df


def dominant_pct(df: pd.DataFrame, label: str) -> float:
    if df.empty:
        return np.nan
    return float(df["dominant_source"].eq(label).mean() * 100.0)


def summarize_one_run_events(events_df: pd.DataFrame) -> dict:
    if events_df.empty:
        return {}
    work = events_df.copy()
    stations = station_group_lookup().rename(columns={"station_id": "target_station_id"})
    work["target_station_id"] = work["target_station_id"].astype(str)
    work = work.merge(stations, on="target_station_id", how="left")
    work["station_group"] = work["station_group"].fillna(RIVER_LABEL)

    summary = {
        "n_events": int(len(work)),
        "mean_u_share": float(work["u_share_pos"].mean()),
        "mean_l_share": float(work["l_share_pos"].mean()),
        "mean_r_share": float(work["r_share_pos"].mean()),
        "local_dominant_pct": dominant_pct(work, "local_persistence"),
        "residual_dominant_pct": dominant_pct(work, "external_shock"),
        "upstream_dominant_pct": dominant_pct(work, "upstream"),
    }
    for group in [RIVER_LABEL, LAKE_LABEL]:
        sub = work[work["station_group"] == group].copy()
        prefix = "river" if group == RIVER_LABEL else "lake"
        summary[f"{prefix}_n_events"] = int(len(sub))
        summary[f"{prefix}_mean_u_share"] = float(sub["u_share_pos"].mean()) if not sub.empty else np.nan
        summary[f"{prefix}_mean_l_share"] = float(sub["l_share_pos"].mean()) if not sub.empty else np.nan
        summary[f"{prefix}_mean_r_share"] = float(sub["r_share_pos"].mean()) if not sub.empty else np.nan
        summary[f"{prefix}_local_dominant_pct"] = dominant_pct(sub, "local_persistence")
        summary[f"{prefix}_residual_dominant_pct"] = dominant_pct(sub, "external_shock")
        summary[f"{prefix}_upstream_dominant_pct"] = dominant_pct(sub, "upstream")
    return summary


def summarize_one_run_by_group(events_df: pd.DataFrame) -> pd.DataFrame:
    if events_df.empty:
        return pd.DataFrame()
    work = events_df.copy()
    stations = station_group_lookup().rename(columns={"station_id": "target_station_id"})
    work["target_station_id"] = work["target_station_id"].astype(str)
    work = work.merge(stations, on="target_station_id", how="left")
    work["station_group"] = work["station_group"].fillna(RIVER_LABEL)
    rows: List[Dict] = []
    for station_group in [RIVER_LABEL, LAKE_LABEL]:
        sub = work[work["station_group"] == station_group].copy()
        rows.append(
            {
                "station_group": station_group,
                "n_events": int(len(sub)),
                "mean_u_share": float(sub["u_share_pos"].mean()) if not sub.empty else np.nan,
                "mean_l_share": float(sub["l_share_pos"].mean()) if not sub.empty else np.nan,
                "mean_r_share": float(sub["r_share_pos"].mean()) if not sub.empty else np.nan,
                "local_dominant_pct": dominant_pct(sub, "local_persistence"),
                "residual_dominant_pct": dominant_pct(sub, "external_shock"),
                "upstream_dominant_pct": dominant_pct(sub, "upstream"),
            }
        )
    return pd.DataFrame(rows)


def summarize_one_run_by_variable(events_df: pd.DataFrame) -> pd.DataFrame:
    if events_df.empty:
        return pd.DataFrame()
    rows: List[Dict] = []
    for variable in VAR_ORDER:
        sub = events_df[events_df["variable"].astype(str) == variable].copy()
        rows.append(
            {
                "variable": variable,
                "n_events": int(len(sub)),
                "mean_u_share": float(sub["u_share_pos"].mean()) if not sub.empty else np.nan,
                "mean_l_share": float(sub["l_share_pos"].mean()) if not sub.empty else np.nan,
                "mean_r_share": float(sub["r_share_pos"].mean()) if not sub.empty else np.nan,
                "local_dominant_pct": dominant_pct(sub, "local_persistence"),
                "residual_dominant_pct": dominant_pct(sub, "external_shock"),
                "upstream_dominant_pct": dominant_pct(sub, "upstream"),
            }
        )
    return pd.DataFrame(rows)


def format_numeric(df: pd.DataFrame, pct_cols: Optional[List[str]] = None) -> pd.DataFrame:
    out = df.copy()
    pct_cols = pct_cols or []
    for col in out.columns:
        if not pd.api.types.is_numeric_dtype(out[col]):
            continue
        if col in {"n_runs", "seed", "n_events"}:
            out[col] = out[col].astype("Int64")
            continue
        digits = 2 if col in pct_cols or col.endswith("_pct") else 4
        out[col] = out[col].round(digits)
    return out


def long_form_from_run_summary(per_run_df: pd.DataFrame, metric_names: List[str]) -> pd.DataFrame:
    rows: List[Dict] = []
    for _, row in per_run_df.iterrows():
        for metric in metric_names:
            rows.append(
                {
                    "run": row["run"],
                    "perturbation_group": row["perturbation_group"],
                    "metric": metric_label_map()[metric],
                    "value": float(row[metric]),
                }
            )
    return pd.DataFrame(rows)


def aggregate_uncertainty_table(
    source_df: pd.DataFrame,
    group_col: str,
    metric_names: List[str],
    output_key: str,
    point_source_df: pd.DataFrame,
) -> pd.DataFrame:
    rows: List[Dict] = []
    label_map = metric_label_map()
    for perturbation_group in GROUP_ORDERS:
        if perturbation_group == "all":
            subset = source_df.copy()
        else:
            subset = source_df[source_df["perturbation_group"] == perturbation_group].copy()
        if subset.empty:
            continue
        for group_value in subset[group_col].dropna().unique():
            sub = subset[subset[group_col] == group_value].copy()
            point_sub = point_source_df[point_source_df[group_col] == group_value].copy()
            for metric in metric_names:
                metric_label = label_map[metric]
                vals = pd.to_numeric(sub[metric], errors="coerce").dropna()
                point_val = pd.to_numeric(point_sub[metric], errors="coerce").iloc[0] if not point_sub.empty else np.nan
                rows.append(
                    {
                        output_key: group_value,
                        "metric": metric_label,
                        "point_estimate": float(point_val) if pd.notna(point_val) else np.nan,
                        "mean_across_runs": float(vals.mean()) if not vals.empty else np.nan,
                        "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0 if len(vals) == 1 else np.nan,
                        "min": float(vals.min()) if not vals.empty else np.nan,
                        "max": float(vals.max()) if not vals.empty else np.nan,
                        "n_runs": int(len(vals)),
                        "perturbation_group": perturbation_group,
                    }
                )
    return pd.DataFrame(rows)


def dominant_order_from_row(row: pd.Series) -> str:
    parts = [
        ("local", float(row["local_dominant_pct"])),
        ("residual", float(row["residual_dominant_pct"])),
        ("upstream", float(row["upstream_dominant_pct"])),
    ]
    parts.sort(key=lambda x: x[1], reverse=True)
    return " > ".join(name for name, _ in parts)


def build_summary_markdown(
    successful_runs: pd.DataFrame,
    overall_table: pd.DataFrame,
    dominant_table: pd.DataFrame,
    group_table: pd.DataFrame,
    failures: List[Dict],
) -> str:
    n_all = int(len(successful_runs))
    n_seed = int(successful_runs["perturbation_group"].eq("seed").sum())
    n_param = int(successful_runs["perturbation_group"].eq("parameter").sum())
    main_row = successful_runs[successful_runs["run"] == MAIN_RUN_NAME].iloc[0]
    order_rows = successful_runs[["run", "perturbation_group", "local_dominant_pct", "residual_dominant_pct", "upstream_dominant_pct"]].copy()
    order_rows["dominant_order"] = order_rows.apply(dominant_order_from_row, axis=1)
    changed = order_rows[order_rows["dominant_order"] != "local > residual > upstream"].copy()

    def lookup_mechanism(table: pd.DataFrame, mechanism: str, group: str) -> pd.Series:
        match = table[(table["mechanism"] == mechanism) & (table["perturbation_group"] == group)]
        return match.iloc[0] if not match.empty else pd.Series(dtype=float)

    def lookup_group_metric(table: pd.DataFrame, group_value: str, metric: str, group: str) -> pd.Series:
        match = table[(table.iloc[:, 0] == group_value) & (table["metric"] == metric) & (table["perturbation_group"] == group)]
        return match.iloc[0] if not match.empty else pd.Series(dtype=float)

    u_all = lookup_mechanism(overall_table, "upstream_share", "all")
    l_all = lookup_mechanism(overall_table, "local_share", "all")
    r_all = lookup_mechanism(overall_table, "residual_share", "all")
    dl_all = lookup_mechanism(dominant_table, "local_dominant_pct", "all")
    dr_all = lookup_mechanism(dominant_table, "residual_dominant_pct", "all")
    du_all = lookup_mechanism(dominant_table, "upstream_dominant_pct", "all")
    river_local = lookup_group_metric(group_table, RIVER_LABEL, "local_dominant_pct", "all")
    lake_local = lookup_group_metric(group_table, LAKE_LABEL, "local_dominant_pct", "all")

    lines = [
        "# Share Uncertainty Summary",
        "",
        f"- Successful runs: `{n_all}` total (`seed={n_seed}`, `parameter={n_param}`, plus main run `baseline`).",
        (
            f"- Main run point estimate (overall mean shares): "
            f"`U={main_row['mean_u_share']:.4f}`, `L={main_row['mean_l_share']:.4f}`, `R={main_row['mean_r_share']:.4f}`."
        ),
        (
            f"- Across all runs, overall mean shares are "
            f"`U={u_all.get('mean_across_runs', np.nan):.4f} ± {u_all.get('sd', np.nan):.4f}`, "
            f"`L={l_all.get('mean_across_runs', np.nan):.4f} ± {l_all.get('sd', np.nan):.4f}`, "
            f"`R={r_all.get('mean_across_runs', np.nan):.4f} ± {r_all.get('sd', np.nan):.4f}` "
            f"(mean ± sd across runs)."
        ),
        (
            f"- Main run dominant proportions are "
            f"`L={main_row['local_dominant_pct']:.2f}%`, "
            f"`R={main_row['residual_dominant_pct']:.2f}%`, "
            f"`U={main_row['upstream_dominant_pct']:.2f}%`."
        ),
        (
            f"- Across all runs, dominant proportions are "
            f"`L={dl_all.get('mean_across_runs', np.nan):.2f} ± {dl_all.get('sd', np.nan):.2f}%`, "
            f"`R={dr_all.get('mean_across_runs', np.nan):.2f} ± {dr_all.get('sd', np.nan):.2f}%`, "
            f"`U={du_all.get('mean_across_runs', np.nan):.2f} ± {du_all.get('sd', np.nan):.2f}%`."
        ),
        (
            f"- River local-dominant proportion across all runs: "
            f"`{river_local.get('mean_across_runs', np.nan):.2f} ± {river_local.get('sd', np.nan):.2f}%`; "
            f"Lake/Reservoir local-dominant proportion across all runs: "
            f"`{lake_local.get('mean_across_runs', np.nan):.2f} ± {lake_local.get('sd', np.nan):.2f}%`."
        ),
    ]
    if changed.empty:
        lines.append("- Dominant ranking `local > residual > upstream` is preserved in every successful run.")
    else:
        lines.append("- Dominant ranking changes are detected in the following runs:")
        for _, row in changed.iterrows():
            lines.append(
                f"  - `{row['run']}` (`{row['perturbation_group']}`): `{row['dominant_order']}`"
            )
    if failures:
        lines.append("- Failed or skipped runs:")
        for item in failures:
            lines.append(f"  - `{item['run']}`: {item['error']}")
    else:
        lines.append("- No run failed during extraction.")
    return "\n".join(lines) + "\n"


def print_inventory(df: pd.DataFrame) -> None:
    if df.empty:
        print("No runs found.", flush=True)
        return
    preview = df.copy()
    preview["gumbel_temperature"] = preview["gumbel_temperature"].map(lambda x: f"{x:.2f}")
    preview["lambda_sparse"] = preview["lambda_sparse"].map(lambda x: f"{x:.3f}")
    print(preview.to_string(index=False), flush=True)


def print_sanity(run_meta: RunMeta, events_df: pd.DataFrame) -> None:
    summary = summarize_one_run_events(events_df)
    print(f"\n[Sanity] run={run_meta.run}  n_events={summary.get('n_events', 0)}", flush=True)
    if not summary:
        print("No extracted rows.", flush=True)
        return
    print(
        (
            "overall: "
            f"U={summary['mean_u_share']:.4f}, "
            f"L={summary['mean_l_share']:.4f}, "
            f"R={summary['mean_r_share']:.4f}; "
            f"dominant(L/R/U)={summary['local_dominant_pct']:.2f}%/"
            f"{summary['residual_dominant_pct']:.2f}%/"
            f"{summary['upstream_dominant_pct']:.2f}%"
        ),
        flush=True,
    )
    print(
        (
            "river: "
            f"U={summary['river_mean_u_share']:.4f}, "
            f"L={summary['river_mean_l_share']:.4f}, "
            f"R={summary['river_mean_r_share']:.4f}; "
            f"dominant(L/R/U)={summary['river_local_dominant_pct']:.2f}%/"
            f"{summary['river_residual_dominant_pct']:.2f}%/"
            f"{summary['river_upstream_dominant_pct']:.2f}%"
        ),
        flush=True,
    )
    print(
        (
            "lake: "
            f"U={summary['lake_mean_u_share']:.4f}, "
            f"L={summary['lake_mean_l_share']:.4f}, "
            f"R={summary['lake_mean_r_share']:.4f}; "
            f"dominant(L/R/U)={summary['lake_local_dominant_pct']:.2f}%/"
            f"{summary['lake_residual_dominant_pct']:.2f}%/"
            f"{summary['lake_upstream_dominant_pct']:.2f}%"
        ),
        flush=True,
    )
    preview_cols = [
        "event_id",
        "target_station_id",
        "variable",
        "event_timestamp",
        "u_share_pos",
        "l_share_pos",
        "r_share_pos",
        "dominant_source",
    ]
    print("\n[first 5 extracted rows]", flush=True)
    print(events_df[preview_cols].head(5).to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inventory and rerun U/L/R extraction across robust HydroCD runs.")
    parser.add_argument("--mode", choices=["inventory", "single", "full"], default="inventory")
    parser.add_argument("--run-name", type=str, default=MAIN_RUN_NAME)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--limit", type=int, default=0, help="Optional event-row limit for quick debug.")
    parser.add_argument("--write-inventory", action="store_true")
    parser.add_argument("--write-single-output", action="store_true")
    args = parser.parse_args()

    runs = discover_runs()
    inv_df = inventory_df(runs)
    print_inventory(inv_df)
    if args.write_inventory:
        inv_df.to_csv(SI_DATA_DIR / "share_uncertainty_run_inventory.csv", index=False, encoding="utf-8-sig")

    if args.mode == "inventory":
        return

    module_066 = load_066_module()
    if args.mode == "single":
        target = next((r for r in runs if r.run == args.run_name), None)
        if target is None:
            raise ValueError(f"Run not found: {args.run_name}")
        events_df = run_extraction(target, module_066=module_066, device=args.device, limit=args.limit)
        if args.write_single_output:
            output_path = SI_DATA_DIR / f"_tmp_{target.run}_share_uncertainty_events.csv"
            events_df.to_csv(output_path, index=False, encoding="utf-8-sig")
            print(f"\n[saved] {output_path}", flush=True)
        print_sanity(target, events_df)
        return

    per_run_rows: List[Dict] = []
    per_group_rows: List[Dict] = []
    per_variable_rows: List[Dict] = []
    failures: List[Dict] = []

    for run_meta in runs:
        try:
            print(f"\n[full] start run={run_meta.run}", flush=True)
            events_df = run_extraction(run_meta, module_066=module_066, device=args.device, limit=args.limit)
            if events_df.empty:
                failures.append({"run": run_meta.run, "error": "empty extraction output"})
                continue
            run_summary = summarize_one_run_events(events_df)
            run_summary.update(
                {
                    "run": run_meta.run,
                    "perturbation_group": run_meta.perturbation_group,
                    "seed": run_meta.seed,
                    "gumbel_temperature": run_meta.gumbel_temperature,
                    "lambda_sparse": run_meta.lambda_sparse,
                }
            )
            per_run_rows.append(run_summary)

            group_df = summarize_one_run_by_group(events_df)
            if not group_df.empty:
                group_df["run"] = run_meta.run
                group_df["perturbation_group"] = run_meta.perturbation_group
                per_group_rows.extend(group_df.to_dict("records"))

            variable_df = summarize_one_run_by_variable(events_df)
            if not variable_df.empty:
                variable_df["run"] = run_meta.run
                variable_df["perturbation_group"] = run_meta.perturbation_group
                per_variable_rows.extend(variable_df.to_dict("records"))
            print(f"[full] finished run={run_meta.run}", flush=True)
        except Exception as exc:
            failures.append({"run": run_meta.run, "error": str(exc)})
            print(f"[full] failed run={run_meta.run}: {exc}", flush=True)

    per_run_df = pd.DataFrame(per_run_rows)
    per_group_df = pd.DataFrame(per_group_rows)
    per_variable_df = pd.DataFrame(per_variable_rows)
    if per_run_df.empty:
        raise RuntimeError("No successful runs were extracted.")

    point_run_df = per_run_df[per_run_df["run"] == MAIN_RUN_NAME].copy()
    point_group_df = per_group_df[per_group_df["run"] == MAIN_RUN_NAME].copy()
    point_variable_df = per_variable_df[per_variable_df["run"] == MAIN_RUN_NAME].copy()

    overall_metric_map = {
        "upstream_share": "mean_u_share",
        "local_share": "mean_l_share",
        "residual_share": "mean_r_share",
    }
    dominant_metric_map = {
        "local_dominant_pct": "local_dominant_pct",
        "residual_dominant_pct": "residual_dominant_pct",
        "upstream_dominant_pct": "upstream_dominant_pct",
    }

    overall_rows: List[Dict] = []
    for perturbation_group in GROUP_ORDERS:
        subset = per_run_df if perturbation_group == "all" else per_run_df[per_run_df["perturbation_group"] == perturbation_group]
        if subset.empty:
            continue
        for mechanism, col in overall_metric_map.items():
            vals = pd.to_numeric(subset[col], errors="coerce").dropna()
            point_val = float(point_run_df.iloc[0][col])
            overall_rows.append(
                {
                    "mechanism": mechanism,
                    "point_estimate": point_val,
                    "mean_across_runs": float(vals.mean()),
                    "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                    "min": float(vals.min()),
                    "max": float(vals.max()),
                    "n_runs": int(len(vals)),
                    "perturbation_group": perturbation_group,
                }
            )
    overall_table = pd.DataFrame(overall_rows)

    dominant_rows: List[Dict] = []
    for perturbation_group in GROUP_ORDERS:
        subset = per_run_df if perturbation_group == "all" else per_run_df[per_run_df["perturbation_group"] == perturbation_group]
        if subset.empty:
            continue
        for mechanism, col in dominant_metric_map.items():
            vals = pd.to_numeric(subset[col], errors="coerce").dropna()
            point_val = float(point_run_df.iloc[0][col])
            dominant_rows.append(
                {
                    "mechanism": mechanism,
                    "point_estimate": point_val,
                    "mean_across_runs": float(vals.mean()),
                    "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                    "min": float(vals.min()),
                    "max": float(vals.max()),
                    "n_runs": int(len(vals)),
                    "perturbation_group": perturbation_group,
                }
            )
    dominant_table = pd.DataFrame(dominant_rows)

    by_group_metrics = [
        "mean_u_share",
        "mean_l_share",
        "mean_r_share",
        "local_dominant_pct",
        "residual_dominant_pct",
        "upstream_dominant_pct",
    ]
    group_table = aggregate_uncertainty_table(
        source_df=per_group_df,
        group_col="station_group",
        metric_names=by_group_metrics,
        output_key="station_group",
        point_source_df=point_group_df,
    )

    variable_table = aggregate_uncertainty_table(
        source_df=per_variable_df,
        group_col="variable",
        metric_names=by_group_metrics,
        output_key="variable",
        point_source_df=point_variable_df,
    )

    per_run_out = format_numeric(
        per_run_df,
        pct_cols=["local_dominant_pct", "residual_dominant_pct", "upstream_dominant_pct"],
    )
    overall_out = format_numeric(overall_table, pct_cols=[])
    dominant_out = format_numeric(dominant_table, pct_cols=["point_estimate", "mean_across_runs", "sd", "min", "max"])
    group_out = format_numeric(group_table, pct_cols=["point_estimate", "mean_across_runs", "sd", "min", "max"])
    variable_out = format_numeric(variable_table, pct_cols=["point_estimate", "mean_across_runs", "sd", "min", "max"])

    per_run_out.to_csv(SI_DATA_DIR / "per_run_shares.csv", index=False, encoding="utf-8-sig")
    overall_out.to_csv(SI_DATA_DIR / "table_share_uncertainty_overall.csv", index=False, encoding="utf-8-sig")
    dominant_out.to_csv(SI_DATA_DIR / "table_share_uncertainty_dominant.csv", index=False, encoding="utf-8-sig")
    group_out.to_csv(SI_DATA_DIR / "table_share_uncertainty_by_group.csv", index=False, encoding="utf-8-sig")
    variable_out.to_csv(SI_DATA_DIR / "table_share_uncertainty_by_variable.csv", index=False, encoding="utf-8-sig")

    summary_text = build_summary_markdown(
        successful_runs=per_run_df,
        overall_table=overall_out,
        dominant_table=dominant_out,
        group_table=group_out,
        failures=failures,
    )
    (SI_DATA_DIR / "share_uncertainty_summary.md").write_text(summary_text, encoding="utf-8")
    if failures:
        pd.DataFrame(failures).to_csv(SI_DATA_DIR / "share_uncertainty_failures.csv", index=False, encoding="utf-8-sig")
    print("\n[full] saved per_run_shares.csv and uncertainty tables.", flush=True)


if __name__ == "__main__":
    main()
