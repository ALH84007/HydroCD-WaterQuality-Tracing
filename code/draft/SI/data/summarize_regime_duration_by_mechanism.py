from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
SI_DATA_DIR = Path(__file__).resolve().parent

ULR_PATH = ROOT / "0511_ana" / "06_causal_attribution" / "06.0_main_regime_events_class4_ulr.csv"
EVENTS_PATH = ROOT / "0511_ana" / "06_causal_attribution" / "06.0_main_regime_events_class4.csv"
WQ_PATH = ROOT / "data" / "real" / "water_quality.csv"

DETAIL_OUT = SI_DATA_DIR / "table_regime_duration_event_details.csv"
UNIT_OUT = SI_DATA_DIR / "table_regime_duration_station_variable_units.csv"
SUMMARY_OUT = SI_DATA_DIR / "table_regime_duration_station_variable_summary.csv"
VAR_OUT = SI_DATA_DIR / "table_regime_duration_by_variable.csv"
CONTROLLED_OUT = SI_DATA_DIR / "table_regime_duration_variable_controlled.csv"
NOTE_OUT = SI_DATA_DIR / "regime_duration_by_mechanism_summary.md"

SOURCE_ORDER = ["local_persistence", "external_shock", "upstream"]
SOURCE_LABELS = {
    "local_persistence": "Local",
    "external_shock": "Residual",
    "upstream": "Upstream",
}
VAR_ORDER = ["DO", "IMN", "NH_N", "TN", "TP"]
VULNERABLE_MIN = 3.0
TIME_STEP_HOURS = 4


def compute_prev_vulnerable_dwell(wq: pd.DataFrame) -> pd.DataFrame:
    wq = wq.copy()
    wq["station_id"] = wq["station_id"].astype(str)
    wq["tm"] = pd.to_datetime(wq["tm"], errors="coerce")
    wq["water_quality_class"] = pd.to_numeric(wq["water_quality_class"], errors="coerce")
    wq = wq.dropna(subset=["station_id", "tm", "water_quality_class"]).sort_values(["station_id", "tm"]).reset_index(drop=True)
    wq["vulnerable_flag"] = ((wq["water_quality_class"] >= VULNERABLE_MIN) & (wq["water_quality_class"] < 4.0)).astype(int)
    wq["vulnerable_run_len"] = (
        wq.groupby("station_id", sort=False)["vulnerable_flag"]
        .transform(lambda s: s.groupby((s != s.shift()).cumsum()).cumsum())
    )
    wq["prev_vulnerable_steps"] = (
        wq.groupby("station_id", sort=False)["vulnerable_run_len"].shift(1).fillna(0).astype(int)
    )
    return wq[["station_id", "tm", "prev_vulnerable_steps"]]


def load_event_duration_base() -> pd.DataFrame:
    ulr = pd.read_csv(
        ULR_PATH,
        dtype={"target_station_id": str},
        usecols=["event_id", "target_station_id", "variable", "dominant_source"],
    )
    events = pd.read_csv(
        EVENTS_PATH,
        dtype={"target_station_id": str},
        usecols=[
            "event_id",
            "target_station_id",
            "variable",
            "event_timestamp",
            "raw_bad_steps",
            "merged_span_steps",
            "bridged_clean_steps",
            "threshold_class",
        ],
    )
    events["event_timestamp"] = pd.to_datetime(events["event_timestamp"], errors="coerce")
    base = ulr.merge(
        events,
        on=["event_id", "target_station_id", "variable"],
        how="inner",
        validate="one_to_one",
    )
    wq_prev = compute_prev_vulnerable_dwell(pd.read_csv(WQ_PATH, usecols=["tm", "station_id", "water_quality_class"]))
    base = base.merge(
        wq_prev.rename(columns={"station_id": "target_station_id", "tm": "event_timestamp"}),
        on=["target_station_id", "event_timestamp"],
        how="left",
        validate="many_to_one",
    )
    base["prev_vulnerable_steps"] = base["prev_vulnerable_steps"].fillna(0).astype(int)
    base["bad_regime_steps"] = pd.to_numeric(base["raw_bad_steps"], errors="coerce")
    base["recovery_steps"] = pd.to_numeric(base["merged_span_steps"], errors="coerce")
    base["bridged_clean_steps"] = pd.to_numeric(base["bridged_clean_steps"], errors="coerce").fillna(0)
    base["prev_vulnerable_hours"] = base["prev_vulnerable_steps"] * TIME_STEP_HOURS
    base["bad_regime_hours"] = base["bad_regime_steps"] * TIME_STEP_HOURS
    base["recovery_hours"] = base["recovery_steps"] * TIME_STEP_HOURS
    return base


def summarize_units(detail: pd.DataFrame) -> pd.DataFrame:
    unit = (
        detail.groupby(["target_station_id", "variable", "dominant_source"], as_index=False)
        .agg(
            n_events=("event_id", "count"),
            mean_prev_vulnerable_steps=("prev_vulnerable_steps", "mean"),
            median_prev_vulnerable_steps=("prev_vulnerable_steps", "median"),
            mean_bad_regime_steps=("bad_regime_steps", "mean"),
            median_bad_regime_steps=("bad_regime_steps", "median"),
            mean_recovery_steps=("recovery_steps", "mean"),
            median_recovery_steps=("recovery_steps", "median"),
            mean_bridged_clean_steps=("bridged_clean_steps", "mean"),
        )
    )
    return unit


def summarize_by_source(unit_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for source in SOURCE_ORDER:
        sub = unit_df[unit_df["dominant_source"] == source].copy()
        rows.append(
            {
                "dominant_source": source,
                "source_label": SOURCE_LABELS[source],
                "n_station_variable_units": int(len(sub)),
                "n_events_total": int(sub["n_events"].sum()),
                "mean_prev_vulnerable_steps": float(sub["mean_prev_vulnerable_steps"].mean()),
                "median_prev_vulnerable_steps": float(sub["mean_prev_vulnerable_steps"].median()),
                "mean_bad_regime_steps": float(sub["mean_bad_regime_steps"].mean()),
                "median_bad_regime_steps": float(sub["mean_bad_regime_steps"].median()),
                "mean_recovery_steps": float(sub["mean_recovery_steps"].mean()),
                "median_recovery_steps": float(sub["mean_recovery_steps"].median()),
                "mean_bridged_clean_steps": float(sub["mean_bridged_clean_steps"].mean()),
            }
        )
    return pd.DataFrame(rows)


def summarize_by_variable(unit_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for variable in VAR_ORDER:
        var_sub = unit_df[unit_df["variable"] == variable].copy()
        for source in SOURCE_ORDER:
            sub = var_sub[var_sub["dominant_source"] == source].copy()
            rows.append(
                {
                    "variable": variable,
                    "dominant_source": source,
                    "source_label": SOURCE_LABELS[source],
                    "n_station_variable_units": int(len(sub)),
                    "n_events_total": int(sub["n_events"].sum()),
                    "mean_prev_vulnerable_steps": float(sub["mean_prev_vulnerable_steps"].mean()) if not sub.empty else np.nan,
                    "mean_bad_regime_steps": float(sub["mean_bad_regime_steps"].mean()) if not sub.empty else np.nan,
                    "mean_recovery_steps": float(sub["mean_recovery_steps"].mean()) if not sub.empty else np.nan,
                    "mean_bridged_clean_steps": float(sub["mean_bridged_clean_steps"].mean()) if not sub.empty else np.nan,
                }
            )
    out = pd.DataFrame(rows)
    out["variable"] = pd.Categorical(out["variable"], categories=VAR_ORDER, ordered=True)
    out["dominant_source"] = pd.Categorical(out["dominant_source"], categories=SOURCE_ORDER, ordered=True)
    return out.sort_values(["variable", "dominant_source"]).reset_index(drop=True)


def summarize_variable_controlled(var_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for source in SOURCE_ORDER:
        sub = var_summary[var_summary["dominant_source"] == source].copy()
        rows.append(
            {
                "dominant_source": source,
                "source_label": SOURCE_LABELS[source],
                "variables_with_units": int(sub["mean_prev_vulnerable_steps"].notna().sum()),
                "variable_controlled_prev_vulnerable_steps": float(sub["mean_prev_vulnerable_steps"].mean()),
                "variable_controlled_bad_regime_steps": float(sub["mean_bad_regime_steps"].mean()),
                "variable_controlled_recovery_steps": float(sub["mean_recovery_steps"].mean()),
                "variable_controlled_bridged_clean_steps": float(sub["mean_bridged_clean_steps"].mean()),
            }
        )
    return pd.DataFrame(rows)


def format_numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if not pd.api.types.is_numeric_dtype(out[col]):
            continue
        if col.startswith("n_") or col.endswith("_units") or col.endswith("_total"):
            out[col] = out[col].round(0).astype("Int64")
        else:
            out[col] = out[col].round(4)
    return out


def write_note(summary: pd.DataFrame, controlled: pd.DataFrame) -> None:
    def row(source: str) -> pd.Series:
        return summary.loc[summary["dominant_source"] == source].iloc[0]

    l_row = row("local_persistence")
    r_row = row("external_shock")
    u_row = row("upstream")
    c_l = controlled.loc[controlled["dominant_source"] == "local_persistence"].iloc[0]
    c_r = controlled.loc[controlled["dominant_source"] == "external_shock"].iloc[0]
    c_u = controlled.loc[controlled["dominant_source"] == "upstream"].iloc[0]
    lines = [
        "# Regime duration by dominant mechanism",
        "",
        "- The unit is a station, variable and dominant-source combination. Average event values within each unit before comparing units.",
        f"- Mean time in the vulnerable band before onset was `{l_row['mean_prev_vulnerable_steps']:.4f}` steps for `Local`, `{r_row['mean_prev_vulnerable_steps']:.4f}` for `Residual` and `{u_row['mean_prev_vulnerable_steps']:.4f}` for `Upstream`.",
        f"- Mean duration in the deteriorated state was `{l_row['mean_bad_regime_steps']:.4f}` steps for `Local`, `{r_row['mean_bad_regime_steps']:.4f}` for `Residual` and `{u_row['mean_bad_regime_steps']:.4f}` for `Upstream`.",
        f"- Mean time to recovery was `{l_row['mean_recovery_steps']:.4f}` steps for `Local`, `{r_row['mean_recovery_steps']:.4f}` for `Residual` and `{u_row['mean_recovery_steps']:.4f}` for `Upstream`.",
        f"- After averaging within variables and weighting the variable means equally, the times in the vulnerable band were `Local {c_l['variable_controlled_prev_vulnerable_steps']:.4f}`, `Residual {c_r['variable_controlled_prev_vulnerable_steps']:.4f}` and `Upstream {c_u['variable_controlled_prev_vulnerable_steps']:.4f}` steps.",
        f"- The corresponding durations in the deteriorated state were `Local {c_l['variable_controlled_bad_regime_steps']:.4f}`, `Residual {c_r['variable_controlled_bad_regime_steps']:.4f}` and `Upstream {c_u['variable_controlled_bad_regime_steps']:.4f}` steps. The recovery times were `Local {c_l['variable_controlled_recovery_steps']:.4f}`, `Residual {c_r['variable_controlled_recovery_steps']:.4f}` and `Upstream {c_u['variable_controlled_recovery_steps']:.4f}` steps.",
        "- `raw_bad_steps` counts time steps in the deteriorated state. `merged_span_steps` measures time from onset to recovery below the threshold, including bridged gaps.",
    ]
    NOTE_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    detail = load_event_duration_base()
    detail.to_csv(DETAIL_OUT, index=False, encoding="utf-8-sig")

    unit = summarize_units(detail)
    summary = summarize_by_source(unit)
    var_summary = summarize_by_variable(unit)
    controlled = summarize_variable_controlled(var_summary)

    format_numeric(unit).to_csv(UNIT_OUT, index=False, encoding="utf-8-sig")
    format_numeric(summary).to_csv(SUMMARY_OUT, index=False, encoding="utf-8-sig")
    format_numeric(var_summary).to_csv(VAR_OUT, index=False, encoding="utf-8-sig")
    format_numeric(controlled).to_csv(CONTROLLED_OUT, index=False, encoding="utf-8-sig")
    write_note(summary=summary, controlled=controlled)

    print(f"[regime-duration] wrote {DETAIL_OUT}")
    print(f"[regime-duration] wrote {UNIT_OUT}")
    print(f"[regime-duration] wrote {SUMMARY_OUT}")
    print(f"[regime-duration] wrote {VAR_OUT}")
    print(f"[regime-duration] wrote {CONTROLLED_OUT}")
    print(f"[regime-duration] wrote {NOTE_OUT}")


if __name__ == "__main__":
    main()
