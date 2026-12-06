"""Job 2 — per-section event distribution: skew, concentration, region, water body.

Inputs, all existing outputs (nothing re-run, no model touched):
  draft/SI/data/table_w_positive_event_details.csv  178,696 onsets, one row per
      event, with target_station_id, variable, basin, station_group and the
      dominant-source label.
  draft/SI/data/table_regime_duration_event_details.csv  same event_id keyspace,
      carrying bad_regime_hours / prev_vulnerable_hours / recovery_hours.
  data/real/stations_info_corrected.csv  the 1,918 sections with the adjudicated
      first-level region (basin_id_adjudicated) alongside the recorded one.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
OUT = ROOT / "draft" / "SI" / "data" / "expAB" / "scale_and_stations"
OUT.mkdir(parents=True, exist_ok=True)

WPOS = ROOT / "draft" / "SI" / "data" / "table_w_positive_event_details.csv"
DUR = ROOT / "draft" / "SI" / "data" / "table_regime_duration_event_details.csv"
ST = ROOT / "data" / "real" / "stations_info_corrected.csv"

ev = pd.read_csv(WPOS, dtype={"target_station_id": str})
ev.columns = [c.lstrip("\ufeff") for c in ev.columns]
du = pd.read_csv(DUR, dtype={"target_station_id": str})
du.columns = [c.lstrip("\ufeff") for c in du.columns]
st = pd.read_csv(ST, dtype={"station_id": str})
st.columns = [c.lstrip("\ufeff") for c in st.columns]

ev = ev.merge(du[["event_id", "bad_regime_hours", "prev_vulnerable_hours",
                  "recovery_hours", "bad_regime_steps"]], on="event_id", how="left")

res = {"n_events": int(len(ev)), "n_stations_total": int(len(st)),
       "n_stations_with_events": int(ev["target_station_id"].nunique())}

# ------------------------------------------------------------- per-station
per = (ev.groupby("target_station_id")
         .agg(n_events=("event_id", "size"),
              n_variables=("variable", "nunique"),
              median_bad_hours=("bad_regime_hours", "median"),
              mean_bad_hours=("bad_regime_hours", "mean"))
         .reset_index())
per = st[["station_id", "basin_id", "basin_id_adjudicated", "basin",
          "basin_adjudicated", "type_id", "longitude", "latitude",
          "strahler_order", "province"]].merge(
    per, left_on="station_id", right_on="target_station_id", how="left")
per["n_events"] = per["n_events"].fillna(0).astype(int)
per["waterbody"] = np.where(per["type_id"] == 1, "Lake/Reservoir", "River")

c = per["n_events"].astype(float)
res["events_per_station_all_1918"] = {
    "n": int(len(c)), "min": float(c.min()), "q1": float(c.quantile(.25)),
    "median": float(c.median()), "q3": float(c.quantile(.75)),
    "p90": float(c.quantile(.90)), "p95": float(c.quantile(.95)),
    "p99": float(c.quantile(.99)), "max": float(c.max()),
    "mean": float(c.mean()), "sd": float(c.std()),
    "zero_count": int((c == 0).sum()), "zero_frac": float((c == 0).mean()),
}
nz = c[c > 0]
res["events_per_station_nonzero"] = {
    "n": int(len(nz)), "min": float(nz.min()), "q1": float(nz.quantile(.25)),
    "median": float(nz.median()), "q3": float(nz.quantile(.75)),
    "p90": float(nz.quantile(.90)), "p95": float(nz.quantile(.95)),
    "max": float(nz.max()), "mean": float(nz.mean()),
    "skew": float(nz.skew()), "cv": float(nz.std() / nz.mean()),
}

# concentration: Lorenz / Gini over all 1,918 sections
s = np.sort(c.values)[::-1]
cum = np.cumsum(s) / s.sum()
res["concentration"] = {
    "gini_all_1918": float(1 - 2 * np.trapz(np.cumsum(np.sort(c.values)) / c.sum(),
                                            dx=1 / len(c)) + 1 / len(c)),
}
for frac in (0.05, 0.10, 0.20, 0.50):
    k = int(round(frac * len(s)))
    res["concentration"][f"top_{int(frac*100)}pct_sections_carry"] = float(cum[k - 1])
for share in (0.25, 0.5, 0.8, 0.9):
    k = int(np.searchsorted(cum, share) + 1)
    res["concentration"][f"sections_for_{int(share*100)}pct_of_events"] = int(k)
    res["concentration"][f"sections_for_{int(share*100)}pct_of_events_frac"] = float(k / len(s))

# ------------------------------------------------------------ by region
def block(g: pd.DataFrame) -> pd.Series:
    cc = g["n_events"].astype(float)
    return pd.Series({
        "n_sections": len(g),
        "n_events": int(cc.sum()),
        "mean_per_section": cc.mean(),
        "median_per_section": cc.median(),
        "q1": cc.quantile(.25), "q3": cc.quantile(.75),
        "max": cc.max(),
        "pct_zero": float((cc == 0).mean() * 100),
        "share_of_all_events": float(cc.sum() / c.sum()),
    })


by_region = per.groupby("basin_id_adjudicated").apply(block).reset_index()
by_region_recorded = per.groupby("basin_id").apply(block).reset_index()
by_wb = per.groupby("waterbody").apply(block).reset_index()

# region x waterbody
by_rw = per.groupby(["basin_id_adjudicated", "waterbody"]).apply(block).reset_index()

# region label change effect
changed = int((per["basin_id"] != per["basin_id_adjudicated"]).sum())
res["region_label_change"] = {
    "n_sections_relabelled": changed,
    "events_at_relabelled_sections": int(
        per.loc[per["basin_id"] != per["basin_id_adjudicated"], "n_events"].sum()),
    "events_at_relabelled_frac": float(
        per.loc[per["basin_id"] != per["basin_id_adjudicated"], "n_events"].sum() / c.sum()),
}
mrg = by_region.merge(by_region_recorded, on=None, left_on="basin_id_adjudicated",
                      right_on="basin_id", suffixes=("_adj", "_rec"))
res["region_label_change"]["max_abs_shift_in_region_event_count"] = int(
    (mrg["n_events_adj"] - mrg["n_events_rec"]).abs().max())

# --------------------------------------------------------- by variable
by_var = (ev.groupby("variable")
            .agg(n_events=("event_id", "size"),
                 n_sections=("target_station_id", "nunique"),
                 median_bad_hours=("bad_regime_hours", "median"),
                 mean_bad_hours=("bad_regime_hours", "mean"),
                 q1_bad_hours=("bad_regime_hours", lambda x: x.quantile(.25)),
                 q3_bad_hours=("bad_regime_hours", lambda x: x.quantile(.75)))
            .reset_index().sort_values("n_events", ascending=False))
by_var["share"] = by_var["n_events"] / len(ev)

by_wb_var = (ev.merge(per[["station_id", "waterbody"]], left_on="target_station_id",
                      right_on="station_id", how="left")
               .groupby(["waterbody", "variable"]).size().rename("n").reset_index())
by_wb_var["share_within_waterbody"] = by_wb_var.groupby("waterbody")["n"].transform(
    lambda x: x / x.sum())

d = ev["bad_regime_hours"].dropna()
res["event_duration_hours_all"] = {
    "n": int(len(d)), "q1": float(d.quantile(.25)), "median": float(d.median()),
    "q3": float(d.quantile(.75)), "p90": float(d.quantile(.90)),
    "p99": float(d.quantile(.99)), "max": float(d.max()), "mean": float(d.mean()),
}

# event rate normalised by observed record length is not available per section
# here; the raw count is reported, and the record is near-complete
# (coverage median 100% in fig1/data/basin_station_summary.csv).

res["by_variable"] = by_var.to_dict("records")
res["by_waterbody"] = by_wb.to_dict("records")
res["by_region_adjudicated"] = by_region.to_dict("records")

per.to_csv(OUT / "station_event_counts.csv", index=False)
by_region.to_csv(OUT / "events_by_region_adjudicated.csv", index=False)
by_region_recorded.to_csv(OUT / "events_by_region_recorded.csv", index=False)
by_rw.to_csv(OUT / "events_by_region_waterbody.csv", index=False)
by_var.to_csv(OUT / "events_by_variable.csv", index=False)
by_wb_var.to_csv(OUT / "events_by_waterbody_variable.csv", index=False)
(OUT / "station_event_stats.json").write_text(json.dumps(res, indent=2, default=str),
                                              encoding="utf-8")
print(json.dumps(res, indent=2, default=str))
