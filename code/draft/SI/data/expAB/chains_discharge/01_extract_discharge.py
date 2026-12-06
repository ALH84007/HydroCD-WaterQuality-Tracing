"""Step 1 - sample the GloFAS daily discharge archive at the 1,918 sections.

Sampling rule is section 2 of `00_PREREGISTRATION.md`, fixed before this script
was run:

  * containing cell from each file's OWN affine transform, floored -- the
    convention of `authorized_hydro/velocity.py`, which samples this same archive as
    `col, row = ~tif_transform * (x, y); row, col = int(row), int(col)` and skips
    NaN. No resampling, no interpolation.
  * if the containing cell is NaN on the reference raster, the nearest valid cell
    by Chebyshev ring (radius 1 then 2), ties toward the larger reference value;
    unresolved sections are DROPPED and counted, never filled.
  * one fixed (row, col) per section for the whole record, re-registered against
    every file's own transform so that the 2022/2023 grid-origin shift (71.45 ->
    71.50, 54.55 -> 54.50, 1108x1298 -> 1106x1296) is handled without a base-grid
    assumption. `glofas_max.py` handles the same shift with a per-year integer
    offset against a base grid; this is the equivalent, per file.

Reads  authorized_hydro/GloFAS_1979-2024\\{2021..2024}\\dis24_YYYYMMDD.tif   (read only)
Writes work/discharge.npz          (N_STEPS x n_sections) float32, NaN uncovered
       table_discharge_sampling.csv
       logs/01_extract_discharge.log
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

ROOT = Path(__file__).resolve().parents[5]
EXPAB = ROOT / "draft" / "SI" / "data" / "expAB"
OUT = EXPAB / "chains_discharge"
WORK = OUT / "work"
LOGS = OUT / "logs"
HYDRO = EXPAB / "het_station_hydro.csv"
MET = EXPAB / "chains_precip" / "work" / "met_grid.npz"   # the section list, read only
GLOFAS = Path(r"authorized_hydro/GloFAS_1979-2024")

DELTA_T_H = 4.0
N_STEPS = 9046
T0 = pd.Timestamp("2021-01-12 20:00:00")
RES = 0.05
YEARS = (2021, 2022, 2023, 2024)
REF = GLOFAS / "2021" / "dis24_20210101.tif"

LINES: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LINES.append(msg)


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    grid = T0 + pd.to_timedelta(np.arange(N_STEPS) * DELTA_T_H, unit="h")

    z = np.load(MET, allow_pickle=True)
    sections = z["sections"].astype(int)
    h = pd.read_csv(HYDRO, encoding="utf-8-sig")
    h["station_id"] = h.station_id.astype(int)
    h = h.set_index("station_id").reindex(sections)
    lat = h.latitude.to_numpy(dtype=float)
    lon = h.longitude.to_numpy(dtype=float)
    assert np.isfinite(lat).all() and np.isfinite(lon).all()
    log(f"sections {len(sections)}, lat {lat.min():.4f}..{lat.max():.4f}, "
        f"lon {lon.min():.4f}..{lon.max():.4f}")

    # ---- reference raster: resolve one cell per section --------------------
    with rasterio.open(REF) as src:
        t_ref = src.transform
        A = src.read(1)
        crs = str(src.crs)
        shp = A.shape
    log(f"\nreference raster {REF}")
    log(f"    CRS {crs}, shape {shp[0]} x {shp[1]}, resolution "
        f"{abs(t_ref.a):.5g} x {abs(t_ref.e):.5g} deg, origin "
        f"({t_ref.c}, {t_ref.f})")
    log(f"    valid cells {int(np.isfinite(A).sum()):,} of {A.size:,} "
        f"({np.isfinite(A).mean():.1%}); values "
        f"{np.nanmin(A):.4g} .. {np.nanmax(A):.4g} m3/s")

    col = np.floor((lon - t_ref.c) / RES).astype(int)
    row = np.floor((t_ref.f - lat) / RES).astype(int)
    inb = (row >= 0) & (row < shp[0]) & (col >= 0) & (col < shp[1])
    log(f"    sections inside the raster footprint: {int(inb.sum())} of {len(sections)}")

    v0 = np.full(len(sections), np.nan)
    v0[inb] = A[row[inb], col[inb]]
    direct = np.isfinite(v0)
    log(f"    containing cell is valid for {int(direct.sum())} of {len(sections)} "
        f"sections ({direct.mean():.2%})")

    moved = np.zeros(len(sections), dtype=np.int8)     # ring radius actually used
    resolved = direct.copy()
    for i in np.flatnonzero(inb & ~direct):
        for r in (1, 2):
            r0, r1 = max(0, row[i] - r), min(shp[0], row[i] + r + 1)
            c0, c1 = max(0, col[i] - r), min(shp[1], col[i] + r + 1)
            w = A[r0:r1, c0:c1]
            if not np.isfinite(w).any():
                continue
            rr, cc = np.mgrid[r0:r1, c0:c1]
            cheb = np.maximum(np.abs(rr - row[i]), np.abs(cc - col[i]))
            ok = np.isfinite(w)
            best = cheb.max() + 1
            cand = None
            for d in range(1, r + 1):
                m = ok & (cheb == d)
                if m.any():
                    j = np.argmax(np.where(m, w, -np.inf))     # tie -> larger value
                    cand = (int(rr.ravel()[j]), int(cc.ravel()[j]))
                    best = d
                    break
            if cand is not None:
                row[i], col[i] = cand
                moved[i] = best
                resolved[i] = True
                break
    n_moved = int((moved > 0).sum())
    n_drop = int((~resolved).sum())
    log(f"    {n_moved} section(s) moved to the nearest valid cell within radius 2; "
        f"{n_drop} dropped as unresolvable")
    if n_drop:
        log(f"    dropped station ids: {list(sections[~resolved])}")

    # offset between the section and the centre of the cell it was assigned
    cell_lon = t_ref.c + (col + 0.5) * RES
    cell_lat = t_ref.f - (row + 0.5) * RES
    dlon = np.abs(cell_lon - lon)
    dlat = np.abs(cell_lat - lat)
    gc = 111.32 * np.sqrt((dlat ** 2) + (dlon * np.cos(np.radians(lat))) ** 2)
    log(f"    section-to-cell-centre offset (resolved sections): "
        f"lon max {dlon[resolved].max():.4f} deg, lat max {dlat[resolved].max():.4f} deg, "
        f"great-circle max {gc[resolved].max():.2f} km, median {np.median(gc[resolved]):.2f} km")
    log(f"    (a 0.05 deg cell has a half-diagonal of ~0.0354 deg; any larger "
        f"offset is a section that was moved to a neighbouring valid cell)")

    # ---- walk the archive --------------------------------------------------
    files = []
    for y in YEARS:
        d = GLOFAS / str(y)
        fs = sorted(p for p in d.glob("dis24_*.tif")
                    if re.fullmatch(r"dis24_\d{8}\.tif", p.name))
        files.extend(fs)
        log(f"\n{y}: {len(fs)} daily rasters "
            f"({fs[0].name} .. {fs[-1].name})" if fs else f"\n{y}: none")
    log(f"\ntotal {len(files)} daily rasters "
        f"{files[0].name[6:14]} -> {files[-1].name[6:14]}")

    day_of_step = pd.DatetimeIndex(grid).normalize()
    daypos: dict[pd.Timestamp, list[int]] = {}
    for i, d in enumerate(day_of_step):
        daypos.setdefault(d, []).append(i)

    Q = np.full((N_STEPS, len(sections)), np.nan, dtype=np.float32)
    keep = np.flatnonzero(resolved)
    rk, ck = row[keep], col[keep]
    seen_tf = {}
    n_used = 0
    t = time.time()
    for n, p in enumerate(files):
        day = pd.Timestamp(p.name[6:14])
        idx = daypos.get(day)
        if idx is None:
            continue
        with rasterio.open(p) as src:
            tf = (src.transform.c, src.transform.f, src.shape)
            a = src.read(1)
        # re-register this file's grid against the reference grid
        if tf not in seen_tf:
            dc = int(round((tf[0] - t_ref.c) / RES))
            dr = int(round((t_ref.f - tf[1]) / RES))
            seen_tf[tf] = (dr, dc)
            log(f"    grid {tf[0]}, {tf[1]}, {tf[2]} -> offset row {dr:+d}, col {dc:+d} "
                f"(first seen at {p.name})")
        dr, dc = seen_tf[tf]
        rr, cc = rk - dr, ck - dc
        ok = (rr >= 0) & (rr < a.shape[0]) & (cc >= 0) & (cc < a.shape[1])
        val = np.full(len(keep), np.nan, dtype=np.float32)
        val[ok] = a[rr[ok], cc[ok]]
        for i in idx:
            Q[i, keep] = val
        n_used += 1
        if (n + 1) % 400 == 0:
            log(f"      {n+1}/{len(files)} rasters ({time.time()-t:.0f} s)")
    log(f"    {n_used} rasters mapped onto the 4 h grid in {time.time()-t:.0f} s")

    cov = np.isfinite(Q).any(axis=1)
    lo, hi = int(np.argmax(cov)), int(N_STEPS - 1 - np.argmax(cov[::-1]))
    v = Q[lo:hi + 1]
    log(f"\n    covered step range [{lo}, {hi}] = {grid[lo]} -> {grid[hi]} "
        f"({hi-lo+1:,} of {N_STEPS} steps, {(hi-lo+1)/N_STEPS:.1%})")
    log(f"    uncovered tail {grid[hi+1]} -> {grid[-1]} "
        f"({N_STEPS-hi-1:,} steps, {(N_STEPS-hi-1)/N_STEPS:.1%}) -- the archive "
        f"ends 2024-12-31 and the onset record does not")
    log(f"    inside coverage, {np.isnan(v).mean():.4%} of cells missing "
        f"(the {n_drop} dropped sections and nothing else)"
        if n_drop else
        f"    inside coverage, {np.isnan(v).mean():.4%} of cells missing")
    vv = v[:, keep]
    log(f"    discharge (m3/s): mean {np.nanmean(vv):.4g}, median "
        f"{np.nanmedian(vv):.4g}, max {np.nanmax(vv):.4g}, "
        f"zero fraction {np.nanmean(vv == 0):.2%}")

    # constant-series sections: their terciles cannot separate
    smin = np.nanmin(vv, axis=0)
    smax = np.nanmax(vv, axis=0)
    n_const = int((smax <= smin).sum())
    log(f"    sections whose sampled series is constant over 2021-24: {n_const} "
        f"(their within-section terciles cannot separate and all their steps fall "
        f"in the LOW bin by the pre-registered tie rule)")

    # ---- consistency with the project's own Q_max from the same archive ----
    qmax = np.nanmax(vv, axis=0)
    own = h.own_reach_qmax.to_numpy(dtype=float)[keep]
    m = np.isfinite(qmax) & np.isfinite(own) & (qmax > 0) & (own > 0)
    r_log = float(np.corrcoef(np.log10(qmax[m]), np.log10(own[m]))[0, 1])
    r_sp = float(pd.Series(qmax[m]).corr(pd.Series(own[m]), method="spearman"))
    log(f"\n    consistency with the project's own per-section Q_max "
        f"(`own_reach_qmax`, derived from THIS archive via glofas_max.py -> "
        f"velocity.py, 1979-2024 maximum along the reach):")
    log(f"      n = {int(m.sum())}; Pearson r on log10 = {r_log:.3f}; "
        f"Spearman = {r_sp:.3f}; median ratio "
        f"sampled_2021-24_max / own_reach_qmax = {np.median(qmax[m]/own[m]):.3f}")
    log(f"      (the two are not expected to be equal -- `own_reach_qmax` is the "
        f"1979-2024 maximum sampled ALONG the reach polyline, this is the "
        f"2021-24 maximum at the single section cell -- only concordant)")

    pd.DataFrame({
        "station_id": sections, "latitude": lat, "longitude": lon,
        "row": row, "col": col, "cell_lat": cell_lat, "cell_lon": cell_lon,
        "offset_deg_lat": dlat, "offset_deg_lon": dlon, "offset_km": gc,
        "ring_radius_used": moved, "resolved": resolved,
        "ref_value_m3s": v0,
    }).to_csv(OUT / "table_discharge_sampling.csv", index=False, encoding="utf-8-sig")

    np.savez_compressed(
        WORK / "discharge.npz", sections=sections, discharge=Q,
        step_lo=lo, step_hi=hi, resolved=resolved, ring_radius=moved,
        offset_km=gc,
        source="GloFAS dis24 daily mean river discharge, 0.05 deg, EPSG:4326, "
               "authorized_hydro/GloFAS_1979-2024, 2021-01-01..2024-12-31",
        units="m3 s-1, daily mean repeated across the day's 4 h steps",
        resolution_native_h=24.0)
    log(f"\n    wrote work/discharge.npz and table_discharge_sampling.csv")
    log(f"01 done in {(time.time()-t_all)/60:.1f} min")
    (LOGS / "01_extract_discharge.log").write_text("\n".join(LINES), encoding="utf-8")


if __name__ == "__main__":
    main()
