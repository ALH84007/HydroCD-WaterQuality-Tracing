"""Shared objects for the stepwise-attribution-chain analysis.

Criteria are those of `00_PREREGISTRATION.md`, fixed before any result was seen.
Nothing here recomputes a published quantity: the onsets, their U/L/R
decomposition, and the per-edge `k_min` are read from the files the manuscript
already rests on.

Time is carried in model step index (`sample_idx`, 4 h per step) throughout,
because every lag in this analysis is a difference of two step indices.
"""
from __future__ import annotations

import io
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[5]
EXPAB = ROOT / "draft" / "SI" / "data" / "expAB"
OUT = EXPAB / "chains"
LOGS = OUT / "logs"
WORK = OUT / "work"

EV = ROOT / "0511_ana" / "06_causal_attribution" / "06.0_main_regime_events_class4_ulr.csv"
EDGES = EXPAB / "scale_and_stations" / "edge_travel_time_distance.csv"
HYDRO = EXPAB / "het_station_hydro.csv"
STATIONS = ROOT / "data" / "real" / "stations_info.csv"
AVAIL = ROOT / "data" / "real" / "station_availability.csv"
HIGHU_DECOMP = ROOT / "0511_ana" / "06_causal_attribution" / "06.10_high_u_event_decomposition.csv"
HIGHU_EDGE = ROOT / "0511_ana" / "06_causal_attribution" / "06.10_high_u_event_edge_contrib.csv"

DELTA_T_H = 4.0
K_MAX = 42                 # global ceiling, 42 steps = 168 h; travel-time cutoff 172 h
N_STEPS = 9046             # sample_idx 0..9045

# accepted lag band, as (a_k, a_c, b_k, b_c) -> [a_k*k_min + a_c, b_k*k_min + b_c].
# WIN_ADMISSIBLE is the pre-registered window; the rest are the post-hoc placebo
# bands of 02b and are labelled post-hoc wherever they are reported.
WIN_ADMISSIBLE = (1, 0, 0, K_MAX)          # [k_min, 42]      the real one
WIN_BEYOND = (0, K_MAX + 1, 0, 2 * K_MAX + 1)   # [43, 85]    past the ceiling
# width-matched to the admissible window edge by edge: [43, 85 - k_min] has
# exactly 42 - k_min + 1 accepted lags, like [k_min, 42]
WIN_BEYOND_MATCHED = (0, K_MAX + 1, -1, 2 * K_MAX + 1)
WIN_TOO_FAST = (0, 0, 1, -1)               # [0, k_min-1]     faster than the water
WIN_FUTURE = (0, -K_MAX, -1, 0)            # [-42, -k_min]    upstream onset AFTER

# --- pre-registered non-trivial-upstream-support criteria -------------------
# C1 has no free parameter; C2 is the project's own published high-U cut
# (default --u-threshold of 06.10_decompose_high_u_support.py).
CRITERIA = [
    ("C1_dominant_upstream", "dominance"),
    ("C2_ushare_ge_0.30", 0.30),
    ("tau_gt_0", 1e-12),
    ("tau_ge_0.10", 0.10),
    ("tau_ge_0.20", 0.20),
    ("tau_ge_0.40", 0.40),
    ("tau_ge_0.50", 0.50),
    ("tau_ge_0.60", 0.60),
]
PRIMARY = ["C1_dominant_upstream", "C2_ushare_ge_0.30"]
# criteria the 500-permutation nulls are run at (compute budget; the two
# primaries plus one loose and one strict point of the sensitivity grid)
NULL_CRITERIA = ["C1_dominant_upstream", "C2_ushare_ge_0.30", "tau_ge_0.10", "tau_ge_0.50"]

BASIN_EN = {"\u957f\u6c5f\u6d41\u57df": "Yangtze", "\u73e0\u6c5f\u6d41\u57df": "Pearl", "\u6dee\u6cb3\u6d41\u57df": "Huai",
            "\u6d77\u6cb3\u6d41\u57df": "Hai", "\u9ec4\u6cb3\u6d41\u57df": "Yellow", "\u4e1c\u5357\u8bf8\u6cb3": "SE-rivers",
            "\u8fbd\u6cb3\u6d41\u57df": "Liao", "\u677e\u82b1\u6c5f\u6d41\u57df": "Songhua", "\u897f\u5357\u8bf8\u6cb3": "SW-rivers",
            "\u897f\u5317\u8bf8\u6cb3": "NW-rivers"}
TYPE_EN = {"\u6cb3\u6d41": "riverine", "\u6e56\u5e93": "impounded"}

# bootstrap, copied from het_analysis.py; new seed because the section set differs
B_BOOT = 4000
SEED = 20260814
ALPHA = 0.05
N_PERM = 500


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# the section-clustered bootstrap of het_analysis.py, verbatim in construction
# ---------------------------------------------------------------------------
class ClusterBoot:
    """One global resample of sections, reused by every stratum.

    Every statistic is a ratio of two section-level sums,
    stat = sum_s c_s N_s / sum_s c_s D_s, where c_s is how many times section s
    was drawn. D_s = 1 gives the unweighted mean over sections; D_s = n_s gives
    the event-weighted mean with correctly clustered uncertainty.
    """

    def __init__(self, station_ids: np.ndarray, b: int = B_BOOT, seed: int = SEED) -> None:
        self.ids = np.asarray(station_ids)
        self.pos = {s: i for i, s in enumerate(self.ids)}
        n = len(self.ids)
        rng = np.random.default_rng(seed)
        C = np.empty((b, n), dtype=np.int32)
        draw = rng.integers(0, n, size=(b, n))
        for i in range(b):
            C[i] = np.bincount(draw[i], minlength=n)
        self.C = C
        self.b = b

    def ratio(self, stations, num, den):
        stations = np.asarray(stations)
        num = np.asarray(num, dtype=float)
        den = np.asarray(den, dtype=float)
        good = np.isfinite(num) & np.isfinite(den)
        stations, num, den = stations[good], num[good], den[good]
        if len(stations) == 0 or den.sum() == 0:
            return np.nan, np.nan, np.nan, 0
        cols = np.array([self.pos[s] for s in stations])
        Cs = self.C[:, cols]
        rep = (Cs @ num) / np.where((Cs @ den) == 0, np.nan, (Cs @ den))
        est = num.sum() / den.sum()
        lo, hi = np.nanpercentile(rep, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
        return float(est), float(lo), float(hi), int(len(stations))


def verdict(est: float, lo: float, hi: float) -> str:
    """PASS if resolved in the claimed direction, else REVERSAL or NOT RESOLVED.
    An interval covering zero is never reported as 'no difference'."""
    if not np.isfinite(est) or not np.isfinite(lo):
        return "INSUFFICIENT"
    if lo > 0:
        return "PASS"
    if hi < 0:
        return "REVERSAL"
    return "NOT RESOLVED"


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def read(path: Path, **kw) -> pd.DataFrame:
    d = pd.read_csv(path, encoding="utf-8-sig", **kw)
    d.columns = [c.lstrip("\ufeff") for c in d.columns]
    return d


def load_onsets() -> pd.DataFrame:
    ev = read(EV, usecols=["event_id", "target_station_id", "variable",
                           "event_timestamp", "sample_idx", "u_norm",
                           "u_share_pos", "l_share_pos", "r_share_pos",
                           "dominant_source"])
    ev["station"] = ev.target_station_id.astype(int)
    ev["step"] = ev.sample_idx.astype(int)
    ev["ts"] = pd.to_datetime(ev.event_timestamp)
    assert len(ev) == 178696, len(ev)
    assert int((ev.u_norm != 0).sum()) == 37041
    # the step index is an affine image of the timestamp on a strict 4 h grid;
    # asserted rather than assumed, because every lag below is a step difference
    t0 = ev.loc[ev.step.idxmin(), "ts"]
    pred = t0 + pd.to_timedelta(ev.step * DELTA_T_H, unit="h")
    assert (pred == ev.ts).all(), "sample_idx is not an affine image of the timestamp"
    ev.attrs["t0"] = t0
    return ev


def grid_t0(ev: pd.DataFrame) -> pd.Timestamp:
    return ev.attrs["t0"]


def criterion_mask(ev: pd.DataFrame, spec) -> np.ndarray:
    """Non-trivial upstream support. Always entails u_norm != 0."""
    base = (ev.u_norm.to_numpy() != 0)
    if spec == "dominance":
        return base & (ev.dominant_source.to_numpy() == "upstream")
    return base & (ev.u_share_pos.to_numpy() >= float(spec))


def load_edges() -> pd.DataFrame:
    e = read(EDGES, dtype={"upstream_id": str, "downstream_id": str})
    e["src"] = e.upstream_id.astype(int)
    e["dst"] = e.downstream_id.astype(int)
    e["k_min"] = e.k_min.astype(int)
    a = e[e.admissible].copy()
    assert len(e) == 1604 and len(a) == 1405, (len(e), len(a))
    assert (a.k_min <= K_MAX).all()
    return a[["src", "dst", "k_min", "travel_hours", "distance_km", "v_max"]].reset_index(drop=True)


def topo_rank(edges: pd.DataFrame) -> dict:
    """Kahn ordering of the admissible-edge section graph. Asserts acyclicity."""
    from collections import defaultdict
    succ, indeg, nodes = defaultdict(list), defaultdict(int), set()
    for s, d in zip(edges.src, edges.dst):
        succ[s].append(d)
        indeg[d] += 1
        nodes.add(s)
        nodes.add(d)
    q = deque(sorted(n for n in nodes if indeg[n] == 0))
    order, seen = {}, 0
    while q:
        n = q.popleft()
        order[n] = seen
        seen += 1
        for m in succ[n]:
            indeg[m] -= 1
            if indeg[m] == 0:
                q.append(m)
    assert seen == len(nodes), f"admissible edge graph is not a DAG ({seen}/{len(nodes)})"
    return order


# ---------------------------------------------------------------------------
# the chain graph
# ---------------------------------------------------------------------------
class ChainGraph:
    """Groups, edge plan and the depth recursion of section 3 of the pre-registration.

    Onsets are grouped by (section, variable). Within a group the onsets are kept
    sorted by step; the group offsets never change, so a permutation of the steps
    only needs one global lexsort.
    """

    def __init__(self, ev: pd.DataFrame, edges: pd.DataFrame, reverse: bool = False):
        self.n = len(ev)
        keys = list(zip(ev.station.to_numpy(), ev.variable.to_numpy()))
        uniq = {k: i for i, k in enumerate(sorted(set(keys)))}
        self.grp = np.array([uniq[k] for k in keys], dtype=np.int64)
        self.n_grp = len(uniq)
        self.grp_key = {v: k for k, v in uniq.items()}
        self.grp_station = np.array([self.grp_key[g][0] for g in range(self.n_grp)])

        order = np.lexsort((ev.step.to_numpy(), self.grp))
        counts = np.bincount(self.grp, minlength=self.n_grp)
        self.off = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self.base_order = order

        used = edges.rename(columns={"src": "dst", "dst": "src"}) if reverse else edges
        # the ordering must be that of the edge set actually traversed, or a
        # destination is reached before its parents are finalized and no depth
        # ever exceeds 1
        rank = topo_rank(used)
        # (edge, variable) plan: for each destination group, its admissible parents
        gid = uniq
        variables = sorted(set(ev.variable))
        plan = {}
        for s, d, k in zip(used.src, used.dst, used.k_min):
            for v in variables:
                gs, gd = gid.get((s, v)), gid.get((d, v))
                if gs is None or gd is None:
                    continue
                plan.setdefault(gd, []).append((gs, int(k)))
        # destination groups in topological order of their section
        big = len(rank) + 1
        self.plan = sorted(plan.items(), key=lambda kv: rank.get(self.grp_key[kv[0]][0], big))
        self.n_plan_edges = sum(len(v) for _, v in self.plan)

    def sort_perm(self, steps: np.ndarray) -> np.ndarray:
        return np.lexsort((steps, self.grp))

    def depths(self, steps: np.ndarray, nt: np.ndarray, order: np.ndarray | None = None,
               window: tuple = WIN_ADMISSIBLE):
        """Longest admissible chain terminating at each onset, in original row order.

        depth(o) = 0 if o fails the non-trivial-support criterion or has no
        admissible predecessor; else 1 + max depth over its predecessors.

        `window = (a_k, a_c, b_k, b_c)` puts the accepted lag in
        `[a_k*k_min + a_c, b_k*k_min + b_c]`. The default is the pre-registered
        `[k_min, 42]`; the other settings exist only for the post-hoc placebo
        windows of `02b`, which are labelled as post-hoc wherever they appear.
        """
        a_k, a_c, b_k, b_c = window
        if order is None:
            order = self.sort_perm(steps)
        st = steps[order]
        ntv = nt[order]
        dep = np.zeros(self.n, dtype=np.int16)
        off = self.off
        # per-group cumulative counts of depth >= d, filled as groups are finalized
        cums: dict[int, list[np.ndarray]] = {}

        def finalize(g: int) -> None:
            a, b = off[g], off[g + 1]
            d = dep[a:b]
            mx = int(d.max()) if b > a else 0
            lst = []
            for k in range(1, mx + 1):
                lst.append(np.concatenate([[0], np.cumsum(d >= k)]))
            cums[g] = lst

        done = np.zeros(self.n_grp, dtype=bool)
        for gd, parents in self.plan:
            assert not done[gd], "destination finalized before its own parents"
            a, b = off[gd], off[gd + 1]
            tc = st[a:b]
            best = np.full(b - a, -1, dtype=np.int32)
            for gs, kmin in parents:
                if not done[gs]:
                    finalize(gs)
                    done[gs] = True
                pa, pb = off[gs], off[gs + 1]
                tb = st[pa:pb]
                if pb == pa:
                    continue
                w_lo = a_k * kmin + a_c
                w_hi = b_k * kmin + b_c
                if w_hi < w_lo:
                    continue
                lo = np.searchsorted(tb, tc - w_hi, side="left")
                hi = np.searchsorted(tb, tc - w_lo, side="right")
                has = hi > lo
                if not has.any():
                    continue
                best = np.maximum(best, np.where(has, 0, -1))
                for k, c in enumerate(cums[gs], start=1):
                    m = (c[hi] - c[lo]) > 0
                    if not m.any():
                        break
                    best = np.maximum(best, np.where(m, k, -1))
            d = np.where(ntv[a:b] & (best >= 0), best + 1, 0)
            dep[a:b] = d.astype(np.int16)
            if not done[gd]:
                finalize(gd)
                done[gd] = True
        out = np.zeros(self.n, dtype=np.int16)
        out[order] = dep
        return out


def depth_counts(dep: np.ndarray, nt: np.ndarray) -> dict:
    """Headline counts. `n_elig` is the denominator of p2."""
    n_elig = int(nt.sum())
    res = {"n_eligible": n_elig, "max_depth": int(dep.max())}
    for k in (1, 2, 3, 4, 5):
        res[f"n_depth_ge_{k}"] = int((dep >= k).sum())
    res["p1"] = res["n_depth_ge_1"] / n_elig if n_elig else np.nan
    res["p2"] = res["n_depth_ge_2"] / n_elig if n_elig else np.nan
    res["p2_given_1"] = (res["n_depth_ge_2"] / res["n_depth_ge_1"]
                         if res["n_depth_ge_1"] else np.nan)
    return res
