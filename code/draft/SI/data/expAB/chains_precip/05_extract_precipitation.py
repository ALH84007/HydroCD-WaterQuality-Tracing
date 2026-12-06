"""Step 5 - extract the two REAL precipitation products onto the chain grid.

Written after `01`/`02`/`03`, when a wider search found that precipitation does
exist on this machine after all. The correction and its timeline are recorded in
`00_PREREGISTRATION.md` and in `CHAINS_PRECIP_SUMMARY.md`; nothing here is a
re-run of a computed result.

P  -- `apcp`, per-section, on the 4 h model grid, from
      `data\\real\\weather_4h.parquet`.
      This is a surviving earlier build of the SAME archive the project uses,
      made by `authorized_weather/weather_wq.py` before `remote_batches.py` dropped
      precipitation in favour of specific humidity. GraphCast (NOAA
      `noaa-oar-mlwp-data`, `GRAP_v100_IFS`), `apcp` = 6-hourly accumulated
      precipitation in metres, disaggregated to a 4 h amount and interpolated to
      the 4 h Beijing-time grid by that generator. FORECAST, short lead.
      Coverage 2023-01-01 08:00 -> 2025-01-01 04:00 BJT.

D  -- CHM_PRE, `authorized_weather/
      CHM_PRE_0.1dg_19612022\\CHM_PRE_0.1dg_19612022.nc`. China gridded DAILY
      precipitation, 0.1 deg, 1961-2022, IDW + PRISM interpolation of gauge
      observations (Beijing Normal University). GAUGE-BASED OBSERVATION, not a
      forecast. Nearest grid cell per section. DAILY -- it cannot represent
      sub-daily forcing, and every result built on it says so.

Writes:
  work/precip_apcp.npz   (n_steps x n_sections) float32, NaN outside coverage
  work/precip_chm.npz    (n_steps x n_sections) float32, the DAILY total of the
                         day each 4 h step falls in, NaN outside coverage
  logs/05_extract_precip.log
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[5]
OUT = ROOT / "draft" / "SI" / "data" / "expAB" / "chains_precip"
WORK = OUT / "work"
LOGS = OUT / "logs"
HYDRO = ROOT / "draft" / "SI" / "data" / "expAB" / "het_station_hydro.csv"

APCP = Path(r"data/real\weather_4h.parquet")
CHM = Path(r"authorized_weather/CHM_PRE_0.1dg_19612022"
           r"\CHM_PRE_0.1dg_19612022.nc")

DELTA_T_H = 4.0
N_STEPS = 9046
T0 = pd.Timestamp("2021-01-12 20:00:00")

LINES: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LINES.append(msg)


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    grid = T0 + pd.to_timedelta(np.arange(N_STEPS) * DELTA_T_H, unit="h")

    z = np.load(WORK / "met_grid.npz", allow_pickle=True)
    sections = z["sections"].astype(int)
    pos = {int(s): i for i, s in enumerate(sections)}
    log(f"target grid: {N_STEPS} steps x {len(sections)} sections, "
        f"{grid[0]} -> {grid[-1]}")

    # ---------------- P: apcp on the 4 h grid ------------------------------
    t = time.time()
    f = pq.ParquetFile(APCP)
    log(f"\n[P] {APCP}")
    log(f"    {f.metadata.num_rows:,} rows, columns {list(f.schema_arrow.names)}")
    key = ["station_id", "time"]
    parts = []
    for i in range(f.metadata.num_row_groups):
        d = f.read_row_group(i, columns=key + ["forecast_hour", "apcp"]).to_pandas()
        d = (d.sort_values(key + ["forecast_hour"], kind="stable")
             .drop_duplicates(subset=key, keep="first"))
        parts.append(d)
    ap = pd.concat(parts, ignore_index=True)
    del parts
    ap = (ap.sort_values(key + ["forecast_hour"], kind="stable")
          .drop_duplicates(subset=key, keep="first"))
    fh = ap.forecast_hour.value_counts().sort_index()
    log(f"    {len(ap):,} unique (section, step); lead-time mix "
        + ", ".join(f"{int(k)}h:{v/len(ap):.1%}" for k, v in fh.items()))
    log(f"    mean retained lead {ap.forecast_hour.mean():.2f} h")

    ap["station_id"] = pd.to_numeric(ap.station_id, errors="coerce").astype("Int64")
    ap = ap.dropna(subset=["station_id"])
    ap["station_id"] = ap.station_id.astype(int)
    ap["tm"] = pd.to_datetime(ap["time"])
    st = ((ap.tm - T0) / pd.Timedelta(hours=DELTA_T_H)).to_numpy()
    on = (np.abs(st - np.round(st)) < 1e-6) & (st >= 0) & (st < N_STEPS)
    ap = ap[on].copy()
    ap["step"] = np.round(st[on]).astype(int)
    ap = ap[ap.station_id.isin(pos)]
    log(f"    on-grid rows {len(ap):,}; sections {ap.station_id.nunique()}; "
        f"steps {ap.step.min()}..{ap.step.max()} "
        f"({grid[ap.step.min()]} -> {grid[ap.step.max()]})")

    P = np.full((N_STEPS, len(sections)), np.nan, dtype=np.float32)
    P[ap.step.to_numpy(), ap.station_id.map(pos).to_numpy()] = \
        np.maximum(ap.apcp.to_numpy(dtype=np.float32), 0.0)     # clip fp noise
    cov = np.isfinite(P).any(axis=1)
    lo, hi = int(np.argmax(cov)), int(N_STEPS - 1 - np.argmax(cov[::-1]))
    v = P[lo:hi + 1]
    gaps = int((~np.isfinite(v)).all(axis=1).sum())
    log(f"    covered step range [{lo}, {hi}] = {grid[lo]} -> {grid[hi]} "
        f"({hi-lo+1:,} of {N_STEPS} steps, {(hi-lo+1)/N_STEPS:.1%})")
    log(f"    inside it, {gaps} steps ({gaps/(hi-lo+1):.3%}) are missing at EVERY "
        f"section (absent forecast initialisations); {np.isnan(v).mean():.4%} of "
        f"cells missing overall. These are left as NaN and the antecedent-window "
        f"index is computed as a mean over the steps that exist, never imputed.")
    log(f"    apcp (m per 4 h): mean {np.nanmean(v):.5g}, max {np.nanmax(v):.5g}, "
        f"zero fraction {(v == 0).mean():.2%}, "
        f"implied annual total {np.nanmean(v)*6*365*1000:.0f} mm")
    np.savez_compressed(WORK / "precip_apcp.npz", sections=sections, precip=P,
                        step_lo=lo, step_hi=hi,
                        source="GraphCast apcp, 6-hourly accumulation "
                               "disaggregated to 4 h, forecast lead 0-8 h",
                        units="m per 4 h", resolution_native_h=6.0)
    log(f"    wrote work/precip_apcp.npz in {time.time()-t:.0f} s")

    # ---------------- D: CHM_PRE daily -------------------------------------
    import netCDF4 as nc
    t = time.time()
    log(f"\n[D] {CHM}")
    ds = nc.Dataset(CHM)
    log(f"    variables {list(ds.variables.keys())}")
    lat = ds.variables["latitude"][:].astype(float)
    lon = ds.variables["longitude"][:].astype(float)
    tv = ds.variables["time"]
    log(f"    grid {len(lat)} lat x {len(lon)} lon, "
        f"lat {lat.min():.2f}..{lat.max():.2f}, lon {lon.min():.2f}..{lon.max():.2f}")
    log(f"    time units {getattr(tv, 'units', '?')}, n {len(tv)}")
    try:
        dates = nc.num2date(tv[:], tv.units, only_use_cftime_datetimes=False)
        dt = pd.to_datetime([str(d) for d in dates])
    except Exception:
        dt = pd.date_range("1961-01-01", periods=len(tv), freq="D")
        log("    (time decoded as daily from 1961-01-01 by fallback)")
    log(f"    record {dt[0]} -> {dt[-1]}")

    h = pd.read_csv(HYDRO, encoding="utf-8-sig")
    h["station_id"] = h.station_id.astype(int)
    h = h.set_index("station_id").reindex(sections)
    ilat = np.abs(lat[None, :] - h.latitude.to_numpy()[:, None]).argmin(axis=1)
    ilon = np.abs(lon[None, :] - h.longitude.to_numpy()[:, None]).argmin(axis=1)
    dlat = np.abs(lat[ilat] - h.latitude.to_numpy())
    dlon = np.abs(lon[ilon] - h.longitude.to_numpy())
    log(f"    nearest-cell offset: lat max {dlat.max():.3f} deg, "
        f"lon max {dlon.max():.3f} deg (cell 0.1 deg)")

    day_of_step = pd.DatetimeIndex(grid).normalize()
    need = pd.DatetimeIndex(sorted(set(day_of_step)))
    tpos = {d: i for i, d in enumerate(dt)}
    have = [d for d in need if d in tpos]
    log(f"    {len(have)} of {len(need)} grid days present in CHM_PRE "
        f"({have[0].date()} -> {have[-1].date()})")

    ds.set_auto_mask(False)
    pv = ds.variables["pre"]
    fill = getattr(pv, "_FillValue", None)
    miss = getattr(pv, "missing_value", None)
    log(f"    _FillValue {fill}, missing_value {miss}")
    daily = {}
    for n, d in enumerate(have):
        sl = np.asarray(pv[tpos[d], :, :], dtype=np.float32)
        v = sl[ilat, ilon].astype(np.float32)
        for sentinel in (fill, miss):
            if sentinel is not None:
                v[np.isclose(v, float(sentinel))] = np.nan
        daily[d] = v
        if (n + 1) % 200 == 0:
            log(f"      {n+1}/{len(have)} days ({time.time()-t:.0f} s)")
    ds.close()

    D = np.full((N_STEPS, len(sections)), np.nan, dtype=np.float32)
    for i, d in enumerate(day_of_step):
        if d in daily:
            D[i] = daily[d]
    D[D < 0] = np.nan
    cov = np.isfinite(D).any(axis=1)
    lo2, hi2 = int(np.argmax(cov)), int(N_STEPS - 1 - np.argmax(cov[::-1]))
    v = D[lo2:hi2 + 1]
    log(f"    covered step range [{lo2}, {hi2}] = {grid[lo2]} -> {grid[hi2]} "
        f"({hi2-lo2+1:,} steps, {(hi2-lo2+1)/N_STEPS:.1%}); "
        f"{np.isnan(v).mean():.4%} of cells missing")
    log(f"    CHM_PRE (mm per DAY): mean {np.nanmean(v):.4g}, max {np.nanmax(v):.4g}, "
        f"dry-day fraction {np.nanmean(v == 0):.2%}, "
        f"implied annual total {np.nanmean(v)*365:.0f} mm")
    log(f"    ** DAILY resolution: this covariate cannot remove sub-daily "
        f"common forcing. **")
    np.savez_compressed(WORK / "precip_chm.npz", sections=sections, precip=D,
                        step_lo=lo2, step_hi=hi2,
                        source="CHM_PRE 0.1 deg IDW+PRISM gauge interpolation, "
                               "Beijing Normal University",
                        units="mm per day, repeated across the day's 4 h steps",
                        resolution_native_h=24.0)
    log(f"    wrote work/precip_chm.npz in {time.time()-t:.0f} s")

    (LOGS / "05_extract_precip.log").write_text("\n".join(LINES), encoding="utf-8")
    log("\n05 done")


if __name__ == "__main__":
    main()
