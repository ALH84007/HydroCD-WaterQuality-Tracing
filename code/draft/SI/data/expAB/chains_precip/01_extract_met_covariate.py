"""Step 1 - extract the per-section, 4-hourly meteorological covariate.

Reads `data/real/weather_4h.parquet` and writes one value per (section, model
step) for every moisture-related field the archive actually carries, onto the
exact 9,046-step grid the chain analysis uses.

The archive is a FORECAST archive (GraphCast, initialised 00Z/12Z, native 6 h
steps, linearly interpolated to the 4 h grid by `authorized_weather/weather_wq.py`).
Several (init_time, forecast_hour) pairs share a valid time. The rule applied
here is the project's own, `data_processor._tensorize_weather`: keep the
SMALLEST `forecast_hour` per (station_id, time), i.e. the shortest available
lead. This is the same field every other analysis in this project uses.

Whether the archive carries a precipitation field is DISCOVERED here rather
than assumed: every column of the parquet is listed in the log, and any column
whose name matches a precipitation pattern is extracted if present.

Writes:
  work/met_grid.npz      (n_steps x n_sections) float32 per field, plus the
                         section id vector and the step->timestamp mapping
  logs/01_extract.log
"""
from __future__ import annotations

import io
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[5]
WX = ROOT / "data" / "real" / "weather_4h.parquet"
OUT = ROOT / "draft" / "SI" / "data" / "expAB" / "chains_precip"
WORK = OUT / "work"
LOGS = OUT / "logs"

DELTA_T_H = 4.0
N_STEPS = 9046
T0 = pd.Timestamp("2021-01-12 20:00:00")   # asserted against the onset table

PRECIP_PAT = re.compile(r"apcp|precip|prate|^tp$|rain|^pr$|cp$", re.I)
# the moisture / synoptic fields the archive does carry
WANT = ["q_850", "q_925", "q_1000", "msl"]

LINES: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LINES.append(msg)


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    f = pq.ParquetFile(WX)
    names = list(f.schema_arrow.names)
    log(f"archive: {WX}")
    log(f"  {f.metadata.num_rows:,} rows, {f.metadata.num_row_groups} row groups")
    log(f"  columns: {names}")

    precip_cols = [c for c in names if PRECIP_PAT.search(c)]
    log(f"  columns matching a precipitation pattern {PRECIP_PAT.pattern!r}: "
        f"{precip_cols if precip_cols else 'NONE'}")
    if not precip_cols:
        log("  ** THE ARCHIVE CARRIES NO PRECIPITATION FIELD. **")

    fields = [c for c in WANT if c in names] + precip_cols
    log(f"  extracting: {fields}")

    cols = ["station_id", "time", "forecast_hour"] + fields
    key = ["station_id", "time"]
    parts = []
    t0 = time.time()
    for i in range(f.metadata.num_row_groups):
        d = f.read_row_group(i, columns=cols).to_pandas()
        d = (d.sort_values(key + ["forecast_hour"], kind="stable")
             .drop_duplicates(subset=key, keep="first"))
        parts.append(d)
        if (i + 1) % 25 == 0:
            log(f"  row group {i+1}/{f.metadata.num_row_groups} "
                f"({time.time()-t0:.0f} s, {sum(len(p) for p in parts):,} rows held)")
    wx = pd.concat(parts, ignore_index=True)
    del parts
    before = len(wx)
    wx = (wx.sort_values(key + ["forecast_hour"], kind="stable")
          .drop_duplicates(subset=key, keep="first"))
    log(f"  {before:,} row-group-deduplicated rows -> {len(wx):,} unique (section, step)")

    fh = wx.forecast_hour.value_counts().sort_index()
    log("  lead-time mix of the retained field (forecast_hour, share):")
    for k, v in fh.items():
        log(f"    {int(k):4d} h  {v/len(wx):7.3%}  ({v:,})")
    log(f"  mean retained lead time {wx.forecast_hour.mean():.2f} h, "
        f"median {wx.forecast_hour.median():.0f} h")

    wx["station_id"] = pd.to_numeric(wx.station_id, errors="coerce").astype("Int64")
    wx = wx.dropna(subset=["station_id"])
    wx["station_id"] = wx.station_id.astype(int)
    wx["tm"] = pd.to_datetime(wx["time"]).dt.tz_localize(None)

    step = ((wx.tm - T0) / pd.Timedelta(hours=DELTA_T_H)).to_numpy()
    on = (np.abs(step - np.round(step)) < 1e-6) & (step >= 0) & (step < N_STEPS)
    log(f"  rows landing exactly on the 4 h chain grid [{T0} .. +{N_STEPS} steps]: "
        f"{on.sum():,} of {len(wx):,} ({on.mean():.2%})")
    wx = wx[on].copy()
    wx["step"] = np.round(step[on]).astype(int)

    sections = np.array(sorted(wx.station_id.unique()))
    pos = {int(s): i for i, s in enumerate(sections)}
    log(f"  sections in the archive on-grid: {len(sections)}")

    si = wx.station_id.map(pos).to_numpy()
    ti = wx.step.to_numpy()
    grids = {}
    for c in fields:
        g = np.full((N_STEPS, len(sections)), np.nan, dtype=np.float32)
        g[ti, si] = wx[c].to_numpy(dtype=np.float32)
        grids[c] = g
        log(f"  {c:10s} filled {np.isfinite(g).mean():.4%} of the "
            f"{N_STEPS} x {len(sections)} grid; "
            f"mean {np.nanmean(g):.5g}  sd {np.nanstd(g):.5g}")

    np.savez_compressed(WORK / "met_grid.npz", sections=sections,
                        fields=np.array(fields, dtype=object),
                        t0=str(T0), n_steps=N_STEPS,
                        lead_mean=float(wx.forecast_hour.mean()),
                        **grids)
    log(f"wrote {WORK / 'met_grid.npz'}")
    log(f"01 done in {(time.time()-t_all)/60:.1f} min")

    (LOGS / "01_extract.log").write_text("\n".join(LINES), encoding="utf-8")


if __name__ == "__main__":
    main()
