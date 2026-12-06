"""Step 2 - how good is the moisture proxy, at the one point where truth exists.

Section 2 of `00_PREREGISTRATION.md`. This is a DESCRIPTION of the covariate,
not a selection step: the primary index is `PW = q_1000 + q_925 + q_850`
whatever this script returns, and the composite `z(PW) - z(msl)` is a declared
sensitivity whatever this script returns.

Truth: `authorized_weather/output\\CMFD_point_29.25N_119.55E_2019-2022_BJT.csv`, the
China Meteorological Forcing Dataset at ONE point (29.25 N, 119.55 E), 3-hourly,
2019-01-01 -> 2022-12-31, precipitation rate in column `bcpr`. One point is one
point; the numbers below are indicative of proxy quality there and are not a
national validation.

Writes:
  table_proxy_validation.csv
  logs/02_validate.log
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[5]
OUT = ROOT / "draft" / "SI" / "data" / "expAB" / "chains_precip"
WORK = OUT / "work"
LOGS = OUT / "logs"
HYDRO = ROOT / "draft" / "SI" / "data" / "expAB" / "het_station_hydro.csv"
CMFD = Path(r"authorized_weather")

PT_LAT, PT_LON = 29.25, 119.55
DELTA_T_H = 4.0
N_STEPS = 9046
T0 = pd.Timestamp("2021-01-12 20:00:00")
WIN = 43                      # 43 steps = 172 h, the full lag window of eq. (9)

LINES: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LINES.append(msg)


def window_mean(x: np.ndarray, w: int) -> np.ndarray:
    """Mean of x[t-w+1 .. t] along axis 0, edge steps use what exists."""
    c = np.cumsum(np.vstack([np.zeros((1,) + x.shape[1:], dtype=np.float64),
                             x.astype(np.float64)]), axis=0)
    n = np.arange(1, len(x) + 1)
    lo = np.maximum(np.arange(len(x)) + 1 - w, 0)
    tot = c[np.arange(1, len(x) + 1)] - c[lo]
    cnt = (np.arange(1, len(x) + 1) - lo).astype(float)
    return (tot / cnt[:, None]).astype(np.float32)


def window_sum_1d(x: np.ndarray, w: int) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(x.astype(np.float64))])
    lo = np.maximum(np.arange(len(x)) + 1 - w, 0)
    return c[np.arange(1, len(x) + 1)] - c[lo]


def auc(score: np.ndarray, label: np.ndarray) -> float:
    """Mann-Whitney AUC, ties averaged."""
    r = pd.Series(score).rank().to_numpy()
    n1 = int(label.sum())
    n0 = len(label) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[label.astype(bool)].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)

    z = np.load(WORK / "met_grid.npz", allow_pickle=True)
    sections = z["sections"]
    PW = (z["q_1000"] + z["q_925"] + z["q_850"]).astype(np.float32)
    MSL = z["msl"].astype(np.float32)
    log(f"met grid {PW.shape}, sections {len(sections)}")

    # nearest section to the CMFD point
    h = pd.read_csv(HYDRO, encoding="utf-8-sig")
    h["station_id"] = h.station_id.astype(int)
    h = h[h.station_id.isin(sections)]
    d2 = (h.latitude - PT_LAT) ** 2 + (h.longitude - PT_LON) ** 2
    near = h.loc[d2.idxmin()]
    # rough great-circle distance
    dlat = (near.latitude - PT_LAT) * 111.32
    dlon = (near.longitude - PT_LON) * 111.32 * np.cos(np.radians(PT_LAT))
    dist_km = float(np.hypot(dlat, dlon))
    j = int(np.searchsorted(sections, int(near.station_id)))
    log(f"nearest section to ({PT_LAT}N, {PT_LON}E): station {int(near.station_id)} "
        f"at ({near.latitude:.4f}, {near.longitude:.4f}), {dist_km:.1f} km away, "
        f"basin {near.basin}")

    # ---- CMFD onto the 4 h grid -------------------------------------------
    cm = pd.read_csv(CMFD)
    cm["tm"] = pd.to_datetime(cm.time)
    dt_h = float(np.median(np.diff(cm.tm.to_numpy()).astype("timedelta64[h]").astype(int)))
    log(f"CMFD: {len(cm):,} rows, {cm.tm.min()} -> {cm.tm.max()}, native step {dt_h:.0f} h")
    log(f"  bcpr: mean {cm.bcpr.mean():.5g}, max {cm.bcpr.max():.5g}, "
        f"zero fraction {(cm.bcpr == 0).mean():.3%}")
    # bcpr is a rate; amount over its own native interval
    cm["amount"] = cm.bcpr * dt_h

    grid = T0 + pd.to_timedelta(np.arange(N_STEPS) * DELTA_T_H, unit="h")
    # assign each CMFD sample to the 4 h step whose (t-4h, t] interval contains it
    k = np.ceil((cm.tm - T0) / pd.Timedelta(hours=DELTA_T_H)).to_numpy()
    ok = (k >= 0) & (k < N_STEPS)
    rain_step = np.zeros(N_STEPS, dtype=np.float64)
    np.add.at(rain_step, k[ok].astype(int), cm.amount.to_numpy()[ok])
    log(f"  CMFD samples landing on the chain grid: {int(ok.sum()):,} of {len(cm):,}")

    rain_win = window_sum_1d(rain_step, WIN)
    pw_win = window_mean(PW[:, [j]], WIN)[:, 0]
    msl_win = window_mean(MSL[:, [j]], WIN)[:, 0]

    # restrict to the overlap where CMFD actually exists, and drop the ramp-in
    cm_lo = int(np.ceil(((cm.tm.min() - T0) / pd.Timedelta(hours=DELTA_T_H))))
    cm_hi = int(np.floor(((cm.tm.max() - T0) / pd.Timedelta(hours=DELTA_T_H))))
    lo = max(cm_lo + WIN, WIN - 1)
    hi = min(cm_hi, N_STEPS - 1)
    sl = np.arange(lo, hi + 1)
    log(f"  overlap used: steps {lo}..{hi} = {grid[lo]} -> {grid[hi]} ({len(sl):,} steps)")

    r = rain_win[sl]
    months = grid[sl].month.to_numpy()

    rows = []
    for name, x in (("PW (primary)", pw_win[sl]),
                    ("msl", msl_win[sl]),
                    ("composite z(PW)-z(msl) (declared sensitivity)",
                     ((pw_win[sl] - pw_win[sl].mean()) / pw_win[sl].std()
                      - (msl_win[sl] - msl_win[sl].mean()) / msl_win[sl].std()))):
        pear = float(np.corrcoef(x, r)[0, 1])
        spear = float(pd.Series(x).corr(pd.Series(r), method="spearman"))
        # month-removed: rank both within calendar month, as the binning does
        xs = pd.Series(x).groupby(months).rank(pct=True).to_numpy()
        rs = pd.Series(r).groupby(months).rank(pct=True).to_numpy()
        spear_m = float(np.corrcoef(xs, rs)[0, 1])
        wet_true = (rs >= 2 / 3).astype(int)
        a = auc(xs, wet_true)
        # terciles of x within month, exactly the pre-registered binning
        ter = pd.Series(xs).apply(lambda v: 0 if v <= 1 / 3 else (1 if v <= 2 / 3 else 2)).to_numpy()
        means = [float(r[ter == t].mean()) for t in (0, 1, 2)]
        fr = [float((r[ter == t] > 0).mean()) for t in (0, 1, 2)]
        rows.append({"index": name, "n_steps": len(sl),
                     "pearson_vs_rain172h": pear, "spearman_vs_rain172h": spear,
                     "spearman_within_month": spear_m,
                     "auc_wettest_third_within_month": a,
                     "mean_rain172h_dry_tercile": means[0],
                     "mean_rain172h_mid_tercile": means[1],
                     "mean_rain172h_wet_tercile": means[2],
                     "ratio_wet_over_dry": means[2] / means[0] if means[0] else np.nan,
                     "frac_windows_with_rain_dry": fr[0],
                     "frac_windows_with_rain_wet": fr[2]})
        log(f"  {name:46s} pearson {pear:+.3f}  spearman {spear:+.3f}  "
            f"within-month spearman {spear_m:+.3f}  AUC {a:.3f}  "
            f"mean 172 h rain dry/mid/wet {means[0]:.2f}/{means[1]:.2f}/{means[2]:.2f}")

    pd.DataFrame(rows).to_csv(OUT / "table_proxy_validation.csv", index=False,
                              encoding="utf-8-sig")
    extra = pd.DataFrame([{"cmfd_point_lat": PT_LAT, "cmfd_point_lon": PT_LON,
                           "nearest_station": int(near.station_id),
                           "nearest_station_lat": float(near.latitude),
                           "nearest_station_lon": float(near.longitude),
                           "distance_km": dist_km,
                           "cmfd_native_step_h": dt_h,
                           "overlap_first": str(grid[lo]), "overlap_last": str(grid[hi]),
                           "n_overlap_steps": len(sl)}])
    extra.to_csv(OUT / "table_proxy_validation_context.csv", index=False,
                 encoding="utf-8-sig")
    (LOGS / "02_validate.log").write_text("\n".join(LINES), encoding="utf-8")
    log("02 done")


if __name__ == "__main__":
    main()
