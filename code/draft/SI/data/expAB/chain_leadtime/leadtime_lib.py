"""Shared objects for the warning-lead-time analysis of the stepwise chains.

This is a DESCRIPTIVE, OPERATIONAL re-reading of an analysis that already exists.
Nothing here re-derives a link, a depth or a criterion: `chains_lib.py` in
`../chains/` is imported and its definitions are used unchanged, and the observed
link set is read from `../chains/work/links_<criterion>.csv`, which
`01_build_observed_chains.py` wrote.

The one new object is the lead time itself:

    lead_h = 4 * lag_steps = 4 * (step of the downstream onset - step of the
             upstream onset)

i.e. the wall-clock interval a downstream operator would have had between seeing
the upstream section deteriorate and seeing their own section deteriorate.

**Nothing outside `draft/SI/data/expAB/chain_leadtime/` is created or modified.**
`../chains/` and `../chains_precip/` are read only.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

# do not drop a __pycache__ into ../chains/, which is read-only for this task
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
EXPAB = ROOT / "draft" / "SI" / "data" / "expAB"
CHAINS = EXPAB / "chains"            # READ ONLY
CHAINS_WORK = CHAINS / "work"        # READ ONLY
OUT = EXPAB / "chain_leadtime"
LOGS = OUT / "logs"
WORK = OUT / "work"

sys.path.insert(0, str(CHAINS))
from chains_lib import (  # noqa: E402
    ALPHA, B_BOOT, BASIN_EN, ClusterBoot, CRITERIA, DELTA_T_H, HYDRO, K_MAX,
    N_STEPS, TYPE_EN, criterion_mask, load_edges, load_onsets, read, verdict,
)

# chains_lib has already wrapped stdout as utf-8; do not wrap it twice

SPEC = dict(CRITERIA)
PRIMARY = "C1_dominant_upstream"
SENSITIVITY = "C2_ushare_ge_0.30"
CRITS = [PRIMARY, SENSITIVITY]

# operational usefulness thresholds, in hours. 4 h is the sampling interval of
# the model grid: a lead shorter than one step cannot be acted on at all.
THRESHOLDS_H = [4, 8, 12, 24, 48]

# a new seed, because the unit resampled here is the RECEIVING section of a link,
# not the terminal section of a chain
SEED = 20260815
MAX_LAG = K_MAX          # 42 steps
N_LAGS = K_MAX + 1       # lag values 0..42


class Tee:
    def __init__(self, path: Path):
        self.f = open(path, "w", encoding="utf-8")
        self.stream = sys.stdout

    def write(self, s: str) -> None:
        self.stream.write(s)
        self.stream.flush()
        self.f.write(s)
        self.f.flush()

    def flush(self) -> None:
        self.f.flush()


def start_log(name: str) -> Tee:
    LOGS.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    t = Tee(LOGS / f"{name}.log")
    sys.stdout = t
    return t


def log(msg: str = "") -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# the link set, exactly as `01_build_observed_chains.py` wrote it
# ---------------------------------------------------------------------------
def load_links(crit: str) -> pd.DataFrame:
    """Observed links under `crit`, with the lead time attached.

    Columns of the stored file: src, dst, variable, k_min, row_src, row_dst,
    lag_steps.  `row_*` index the master onset table in its original row order.
    """
    lk = read(CHAINS_WORK / f"links_{crit}.csv")
    lk["lead_h"] = DELTA_T_H * lk.lag_steps
    lk["kmin_h"] = DELTA_T_H * lk.k_min
    lk["excess_over_kmin_h"] = lk.lead_h - lk.kmin_h
    # position inside the edge's own admissible window, 0 at k_min, 1 at 42
    width = (MAX_LAG - lk.k_min).to_numpy().astype(float)
    lk["window_pos"] = np.where(width > 0, (lk.lag_steps - lk.k_min) / np.where(width > 0, width, 1), np.nan)
    assert (lk.lag_steps >= lk.k_min).all() and (lk.lag_steps <= MAX_LAG).all()
    return lk


def load_depth(crit: str) -> np.ndarray:
    return np.load(CHAINS_WORK / f"onset_depth_{crit}.npy")


def section_attrs() -> pd.DataFrame:
    h = read(HYDRO)[["station_id", "basin", "type", "strahler_order"]]
    h["station"] = h.station_id.astype(int)
    h["basin_en"] = h.basin.map(BASIN_EN)
    h["type_en"] = h.type.map(TYPE_EN)
    h["strahler_band"] = np.where(h.strahler_order <= 3, "order<=3",
                                  np.where(h.strahler_order <= 6, "order 4-6",
                                           "order>=7"))
    return h[["station", "basin_en", "type_en", "strahler_band", "strahler_order"]]


def kmin_band(k: np.ndarray) -> np.ndarray:
    """Quartile-ish bands of the admissible-edge k_min distribution
    (quartiles of the 1,405 admissible edges: 5, 11, 20 steps)."""
    k = np.asarray(k)
    lab = np.full(len(k), "", dtype=object)
    lab[k <= 4] = "k_min 0-4 (<=16 h)"
    lab[(k >= 5) & (k <= 10)] = "k_min 5-10 (20-40 h)"
    lab[(k >= 11) & (k <= 19)] = "k_min 11-19 (44-76 h)"
    lab[k >= 20] = "k_min 20-42 (80-168 h)"
    return lab


# ---------------------------------------------------------------------------
# uncertainty: the ClusterBoot of het_analysis.py, with replicate access
# ---------------------------------------------------------------------------
class LeadBoot(ClusterBoot):
    """`ClusterBoot` (4,000 replicates, one global resample of sections reused by
    every stratum) with two additions that do not change its construction:

    * `reps()` returns the replicate vector as well as the estimate, so that a
      DIFFERENCE between two cells can be formed on the same resample;
    * `quantiles()` bootstraps a quantile of a discrete distribution by
      resampling the same sections and re-weighting a per-section histogram over
      the 43 possible lag values.

    The cluster is the RECEIVING section of a link (the section that would have
    been warned), which is the analogue of the terminal-section cluster the chain
    analysis uses.
    """

    def __init__(self, station_ids, b: int = B_BOOT, seed: int = SEED):
        super().__init__(station_ids, b=b, seed=seed)

    def _cols(self, stations):
        return np.array([self.pos[int(s)] for s in np.asarray(stations)])

    def reps(self, stations, num, den):
        stations = np.asarray(stations)
        num = np.asarray(num, dtype=float)
        den = np.asarray(den, dtype=float)
        good = np.isfinite(num) & np.isfinite(den)
        stations, num, den = stations[good], num[good], den[good]
        if len(stations) == 0 or den.sum() == 0:
            return np.nan, np.full(self.b, np.nan)
        Cs = self.C[:, self._cols(stations)]
        d = Cs @ den
        rep = (Cs @ num) / np.where(d == 0, np.nan, d)
        return float(num.sum() / den.sum()), rep

    def mean_ci(self, stations, num, den):
        est, rep = self.reps(stations, num, den)
        if not np.isfinite(est):
            return np.nan, np.nan, np.nan
        lo, hi = np.nanpercentile(rep, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
        return est, float(lo), float(hi)

    def quantiles(self, stations, hist, qs=(0.1, 0.25, 0.5, 0.75, 0.9), bin_h=DELTA_T_H):
        """Inverse-CDF quantiles of a discrete lag distribution, with a
        section-clustered interval on each.

        `hist[i, v]` = number of links at section `stations[i]` with lag `v`
        steps.  Under a section resample the replicate histogram is
        `C_rep @ hist`, so every quantile is a re-weighted inverse CDF of the
        same 43-bin table.  The point estimate uses the identical rule, so
        estimate and interval are the same functional.
        """
        stations = np.asarray(stations)
        hist = np.asarray(hist, dtype=float)
        if hist.sum() == 0:
            return {q: (np.nan, np.nan, np.nan) for q in qs}
        Cs = self.C[:, self._cols(stations)]
        W = Cs @ hist                                    # (b, N_LAGS)
        cum = np.cumsum(W, axis=1)
        tot = cum[:, -1:]
        obs = hist.sum(axis=0)
        ocum = np.cumsum(obs)
        out = {}
        for q in qs:
            idx = (cum < q * tot).sum(axis=1)
            idx = np.where(tot[:, 0] > 0, idx, -1).astype(float)
            idx[idx < 0] = np.nan
            oi = int((ocum < q * ocum[-1]).sum())
            lo, hi = np.nanpercentile(idx, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
            out[q] = (bin_h * oi, bin_h * float(lo), bin_h * float(hi))
        return out


def diff_verdict(rep_a, rep_b, est_a, est_b):
    """Difference between two cells on the SAME section resample.  Returns the
    difference, its interval and the `verdict()` of `het_analysis.py`: an
    interval covering zero is NOT RESOLVED, never 'no difference'."""
    d = rep_a - rep_b
    est = est_a - est_b
    lo, hi = np.nanpercentile(d, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return est, float(lo), float(hi), verdict(est, float(lo), float(hi))


def hist_by_section(sections_index: dict, sec: np.ndarray, lag: np.ndarray, n_sec: int,
                    n_bins: int = N_LAGS):
    """Per-section histogram over integer bin values 0..n_bins-1."""
    H = np.zeros((n_sec, n_bins), dtype=np.float64)
    rows = np.array([sections_index[int(s)] for s in sec])
    np.add.at(H, (rows, np.asarray(lag, dtype=int)), 1.0)
    return H


def fmt_ci(est, lo, hi, unit=" h", dec=0):
    if not np.isfinite(est):
        return "n/a"
    return f"{est:.{dec}f}{unit} [{lo:.{dec}f}, {hi:.{dec}f}]"
