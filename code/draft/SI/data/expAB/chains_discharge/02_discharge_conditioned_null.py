"""Step 2 - the chain excess under a permutation null conditioned on ANTECEDENT
DISCHARGE, and jointly on antecedent discharge and antecedent precipitation.

Design is `00_PREREGISTRATION.md`, fixed before this script was run. Structure,
statistics and every chain object are those of
`chains_precip/06_precip_conditioned_null.py`, which in turn imports
`chains/chains_lib.py` unchanged: L1-L4, the depth recursion, K_MAX = 42, C1 and
C2, ClusterBoot(4000, seed 20260814), verdict(), and the three windows.

    02_discharge_conditioned_null.py q  [n_perm]    discharge only, 2021-2024
    02_discharge_conditioned_null.py pq [n_perm]    JOINT precip x discharge,
                                                    2023-2024 (apcp coverage)

Generators
  arm q :  Q1_month_stratified                    reference for this arm
           Q2_month_x_discharge                   THE CONTROL
  arm pq:  R1_month_stratified                    reference on this population
           R5_month_x_precip                      the chains_precip control
           Q2_month_x_discharge
           Q3_month_x_precip_x_discharge          THE HEADLINE

Because both arms are subperiods their observed counts are NOT the published
556/1,072; every comparison is internal to the arm.

Writes (suffixed by the arm key):
  table_binning_<key>.csv          what the bins mean physically
  table_excess_overall_<key>.csv
  table_excess_by_stratum_<key>.csv
  table_contrasts_<key>.csv        high-low, rising-falling, on a shared resample
  table_placebo_before_after_<key>.csv
  table_null_summary_<key>.csv
  table_fallback_<key>.csv         how often an empty joint pool forced a fallback
  logs/02_<key>.log
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CHAINS = Path(__file__).resolve().parents[5] / 'draft' / 'SI' / 'data' / 'expAB' / 'chains'
PRECIP = Path(__file__).resolve().parents[5] / 'draft' / 'SI' / 'data' / 'expAB' / 'chains_precip'
sys.path.insert(0, str(CHAINS))

from chains_lib import (ALPHA, B_BOOT, ChainGraph, ClusterBoot, DELTA_T_H, HYDRO,
                        N_STEPS, SEED, WIN_ADMISSIBLE, WIN_BEYOND_MATCHED,
                        WIN_FUTURE, criterion_mask, depth_counts, load_edges,
                        load_onsets, read, verdict)

OUT = Path(__file__).resolve().parents[5] / 'draft' / 'SI' / 'data' / 'expAB' / 'chains_discharge'
WORK = OUT / "work"
LOGS = OUT / "logs"

T0 = pd.Timestamp("2021-01-12 20:00:00")
WIN_STEPS = 43            # 172 h, the admissible band width
LIMB_LAG = 12             # 48 h; median admissible edge k_min is 11 steps = 44 h
KEY = sys.argv[1] if len(sys.argv) > 1 else "q"
N_PERM = int(sys.argv[2]) if len(sys.argv) > 2 else 500
CRITS = [("C1_dominant_upstream", "dominance"), ("C2_ushare_ge_0.30", 0.30)]
WINDOWS = [("admissible", WIN_ADMISSIBLE), ("future", WIN_FUTURE),
           ("beyond_matched", WIN_BEYOND_MATCHED)]
QNAME = {0: "low", 1: "mid", 2: "high"}
PNAME = {0: "dry", 1: "mid", 2: "wet"}

LINES: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LINES.append(msg)


def window_mean(x, w):
    """Mean of x[t-w+1 .. t] along axis 0, over the steps that EXIST.

    Verbatim from `chains_precip/06_precip_conditioned_null.py`. Missing cells
    are excluded from both numerator and denominator; never imputed.
    """
    v = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(v).astype(np.float64)
    v = np.where(np.isfinite(v), v, 0.0)
    cs = np.cumsum(np.vstack([np.zeros((1, v.shape[1])), v]), axis=0)
    cn = np.cumsum(np.vstack([np.zeros((1, v.shape[1])), ok]), axis=0)
    hi = np.arange(1, len(v) + 1)
    lo = np.maximum(hi - w, 0)
    tot = cs[hi] - cs[lo]
    cnt = cn[hi] - cn[lo]
    return np.where(cnt > 0, tot / np.where(cnt == 0, 1, cnt), np.nan).astype(np.float32)


def diff_of_ratios(boot, stations, n1, d1, n2, d2):
    """Difference of two cluster-bootstrapped ratios on ONE shared resample."""
    cols = np.array([boot.pos[s] for s in np.asarray(stations)])
    C = boot.C[:, cols]
    den1, den2 = C @ np.asarray(d1, float), C @ np.asarray(d2, float)
    a = (C @ np.asarray(n1, float)) / np.where(den1 == 0, np.nan, den1)
    b = (C @ np.asarray(n2, float)) / np.where(den2 == 0, np.nan, den2)
    rep = a - b
    est = (np.asarray(n1, float).sum() / np.asarray(d1, float).sum()
           - np.asarray(n2, float).sum() / np.asarray(d2, float).sum())
    lo, hi = np.nanpercentile(rep, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return float(est), float(lo), float(hi)


def terciles(R, inwin, month):
    """Within section x calendar-month terciles; ties broken toward the LOW bin."""
    ter = np.full(R.shape, -1, dtype=np.int8)
    for m in range(1, 13):
        rows = np.flatnonzero((month == m) & inwin)
        if len(rows) == 0:
            continue
        sub = R[rows]
        q1 = np.quantile(sub, 1 / 3, axis=0)
        q2 = np.quantile(sub, 2 / 3, axis=0)
        ter[rows] = (sub > q1[None, :]).astype(np.int8) + (sub > q2[None, :]).astype(np.int8)
    return ter


class Gen:
    """Permutation generator over a declared fallback hierarchy of strata.

    `levels` is a list of (level_name, code_array_per_onset), most specific
    first, ending with the month-only level. Each onset is drawn without
    replacement from the steps of its most specific NON-EMPTY pool; the level
    actually used is recorded, because a fallback weakens the conditioning
    toward the unconditioned null and so toward a LARGER apparent excess.
    """

    def __init__(self, name, n, grp, station, mo, levels, pools, rng):
        self.name, self.rng, self.n = name, rng, n
        cols = {"g": grp, "m": mo}
        for i, (lv, code) in enumerate(levels):
            cols[f"c{i}"] = code
        key = pd.DataFrame(cols)
        self.tasks = []
        self.level_used = {lv: 0 for lv, _ in levels}
        self.level_used["NONE"] = 0
        gcols = ["g", "m"] + [f"c{i}" for i in range(len(levels))]
        for kk, idx in key.groupby(gcols).groups.items():
            rows = np.asarray(idx, dtype=np.int64)
            s = int(station[rows[0]])
            m = int(kk[1])
            cand, used = None, "NONE"
            for i, (lv, _) in enumerate(levels):
                c = int(kk[2 + i])
                p = pools.get((s, m, lv, c))
                if p is not None and len(p):
                    cand, used = p, lv
                    break
            self.level_used[used] += len(rows)
            if cand is None:
                continue
            self.tasks.append((rows, cand))

    def draw(self, base):
        out = base.copy()
        rng = self.rng
        for rows, cand in self.tasks:
            k = len(rows)
            if k == 1:
                out[rows[0]] = cand[rng.integers(0, len(cand))]
            elif k >= len(cand):
                out[rows] = rng.choice(cand, k, replace=k > len(cand))
            else:
                for _ in range(4):
                    pick = cand[rng.integers(0, len(cand), k)]
                    if len(np.unique(pick)) == k:
                        break
                else:
                    pick = rng.choice(cand, k, replace=False)
                out[rows] = pick
        return out


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    grid = T0 + pd.to_timedelta(np.arange(N_STEPS) * DELTA_T_H, unit="h")
    month = pd.DatetimeIndex(grid).month.to_numpy().astype(np.int8)
    use_p = (KEY == "pq")

    # ------------------------------------------------------------------ data
    zq = np.load(WORK / "discharge.npz", allow_pickle=True)
    Q_all = zq["discharge"]
    q_sections = zq["sections"].astype(int)
    q_lo, q_hi = int(zq["step_lo"]), int(zq["step_hi"])
    log(f"=== arm '{KEY}' ===")
    log(f"  discharge: {str(zq['source'])}")
    log(f"    units {str(zq['units'])}, native temporal resolution "
        f"{float(zq['resolution_native_h']):.0f} h")
    log("    ** DAILY REANALYSIS, not gauge observation at the sections, and on a "
        "COARSER TIME STEP than the 4 h model grid. A daily covariate cannot "
        "remove sub-daily wave propagation: this control is PARTIAL, in the same "
        "way and for the same reason the daily precipitation arm was. **")
    lo, hi = q_lo + WIN_STEPS - 1, q_hi

    if use_p:
        zp = np.load(PRECIP / "work" / "precip_apcp.npz", allow_pickle=True)
        P_all = zp["precip"]
        p_sections = zp["sections"].astype(int)
        p_lo, p_hi = int(zp["step_lo"]), int(zp["step_hi"])
        log(f"  precipitation: {str(zp['source'])}")
        log(f"    units {str(zp['units'])}, native temporal resolution "
            f"{float(zp['resolution_native_h']):.0f} h; this is the product "
            f"chains_precip/ designates PRIMARY (a short-lead FORECAST)")
        assert (p_sections == q_sections).all()
        lo = max(lo, p_lo + WIN_STEPS - 1)
        hi = min(hi, p_hi)
    sections_all = q_sections

    log(f"  usable steps after the {WIN_STEPS}-step antecedent window: [{lo}, {hi}] "
        f"= {grid[lo]} -> {grid[hi]} ({hi-lo+1:,} of {N_STEPS} steps, "
        f"{(hi-lo+1)/N_STEPS:.1%})")
    log(f"  NOT covered: {grid[hi+1]} -> {grid[-1]} "
        f"({N_STEPS-hi-1:,} steps) -- stated, not repaired")

    RQ_all = window_mean(Q_all, WIN_STEPS)
    inwin = np.zeros(N_STEPS, bool)
    inwin[lo:hi + 1] = True
    sec_ok = np.isfinite(RQ_all[inwin]).all(axis=0)
    if use_p:
        RP_all = window_mean(P_all, WIN_STEPS)
        sec_ok &= np.isfinite(RP_all[inwin]).all(axis=0)
    n_drop = int((~sec_ok).sum())
    if n_drop:
        log(f"  {n_drop} of {len(sections_all)} sections have no defined index at "
            f"some step in range; DROPPED from this arm, not filled")
    ok_sections = set(int(s) for s in sections_all[sec_ok])
    inwin &= np.isfinite(RQ_all[:, sec_ok]).all(axis=1)
    if use_p:
        inwin &= np.isfinite(RP_all[:, sec_ok]).all(axis=1)
    log(f"  steps with a defined antecedent index at every retained section: "
        f"{int(inwin.sum()):,} of {hi-lo+1:,} in range")

    # -------------------------------------------------------------- onsets
    ev_all = load_onsets()
    edges = load_edges()
    h = read(HYDRO)[["station_id", "basin"]]
    h["station_id"] = h.station_id.astype(int)
    ev_all = ev_all.merge(h.rename(columns={"station_id": "station"}),
                          on="station", how="left")
    keep = inwin[ev_all.step.to_numpy()] & ev_all.station.isin(ok_sections).to_numpy()
    ev = ev_all[keep].reset_index(drop=True)
    log(f"  onsets in window {len(ev):,} of {len(ev_all):,} "
        f"({len(ev)/len(ev_all):.1%}), sections {ev.station.nunique():,}")

    g = ChainGraph(ev, edges)
    steps = ev.step.to_numpy()
    order0 = g.sort_perm(steps)
    sections = np.array(sorted(ev.station.unique()))
    sec_pos = {int(s): i for i, s in enumerate(sections)}
    sec_idx = np.array([sec_pos[int(s)] for s in ev.station])
    colmap = {int(s): i for i, s in enumerate(sections_all)}
    cidx = np.array([colmap[int(s)] for s in sections])

    # ------------------------------------------------- indices and their bins
    RQ = RQ_all[:, cidx]
    terq = terciles(RQ, inwin, month)
    q_onset = terq[steps, sec_idx]
    assert (q_onset >= 0).all()

    brows = []
    occ = np.bincount(terq[inwin].ravel() + 1, minlength=4)[1:]
    ob = np.bincount(q_onset, minlength=3)
    log(f"  discharge tercile occupancy over the covered grid: "
        + "  ".join(f"{QNAME[i]} {occ[i]/occ.sum():.2%}" for i in range(3)))
    log(f"  onsets by discharge tercile: "
        + "  ".join(f"{QNAME[i]} {ob[i]:,} ({ob[i]/len(ev):.2%})" for i in range(3)))
    means = []
    for i in range(3):
        sel = (terq == i) & inwin[:, None]
        mu = float(RQ[sel].mean())
        means.append(mu)
        brows.append({"variable": "discharge", "bin": QNAME[i],
                      "mean_antecedent_index": mu, "units": "m3 s-1",
                      "grid_share": occ[i] / occ.sum(), "n_onsets": int(ob[i]),
                      "onset_share": ob[i] / len(ev)})
        log(f"    {QNAME[i]:4s} mean antecedent-window discharge {mu:.6g} m3/s")
    # within-section ratio: the honest statistic for a within-section stratification
    per_sec_ratio = []
    for j in range(len(sections)):
        a = RQ[inwin & (terq[:, j] == 2), j]
        b = RQ[inwin & (terq[:, j] == 0), j]
        if len(a) and len(b) and b.mean() > 0:
            per_sec_ratio.append(a.mean() / b.mean())
    per_sec_ratio = np.array(per_sec_ratio)
    log(f"  ** TERCILE SEPARATION (discharge): pooled high/low = "
        f"{means[2]/means[0]:.2f}x ; median within-section high/low = "
        f"{np.median(per_sec_ratio):.2f}x "
        f"(IQR {np.percentile(per_sec_ratio,25):.2f}-{np.percentile(per_sec_ratio,75):.2f}, "
        f"n = {len(per_sec_ratio)} sections) **")

    terp = p_onset = None
    if use_p:
        RP = RP_all[:, cidx]
        terp = terciles(RP, inwin, month)
        p_onset = terp[steps, sec_idx]
        assert (p_onset >= 0).all()
        occp = np.bincount(terp[inwin].ravel() + 1, minlength=4)[1:]
        obp = np.bincount(p_onset, minlength=3)
        pmeans = []
        for i in range(3):
            sel = (terp == i) & inwin[:, None]
            mu = float(RP[sel].mean())
            pmeans.append(mu)
            brows.append({"variable": "precipitation", "bin": PNAME[i],
                          "mean_antecedent_index": mu, "units": "m per 4 h",
                          "grid_share": occp[i] / occp.sum(), "n_onsets": int(obp[i]),
                          "onset_share": obp[i] / len(ev)})
            log(f"    {PNAME[i]:4s} mean antecedent-window precipitation {mu:.6g} m/4h")
        log(f"  ** TERCILE SEPARATION (precipitation): pooled wet/dry = "
            f"{pmeans[2]/pmeans[0]:.2f}x **")
        ct = pd.crosstab(pd.Series(p_onset, name="precip"),
                         pd.Series(q_onset, name="discharge"))
        log("  joint occupancy of the 9 bins over onsets (rows precip dry/mid/wet, "
            "cols discharge low/mid/high):")
        for r in range(3):
            log("    " + PNAME[r].ljust(4) + "  " +
                "  ".join(f"{int(ct.iloc[r, c]):6,}" for c in range(3)))
    pd.DataFrame(brows).to_csv(OUT / f"table_binning_{KEY}.csv", index=False,
                               encoding="utf-8-sig")

    # ------------------------------------------------------- rising limb flag
    Qs = Q_all[:, cidx]
    rise = np.zeros(Qs.shape, dtype=bool)
    rise[LIMB_LAG:] = Qs[LIMB_LAG:] > Qs[:-LIMB_LAG]
    rise_onset = rise[steps, sec_idx]
    log(f"  rising-limb flag: Q_day(t) > Q_day(t-{LIMB_LAG} steps = "
        f"{LIMB_LAG*DELTA_T_H:.0f} h); onsets rising {int(rise_onset.sum()):,} "
        f"({rise_onset.mean():.2%}), falling_or_flat "
        f"{int((~rise_onset).sum()):,} ({(~rise_onset).mean():.2%})")

    # ----------------------------------------------------------------- pools
    za = np.load(CHAINS / "work" / "active.npz", allow_pickle=True)
    apos = {int(s): i for i, s in enumerate(za["stations"])}
    active = za["active"]
    pools = {}
    for j, s in enumerate(sections):
        idx = np.flatnonzero(active[apos[int(s)]] & inwin).astype(np.int32)
        km = month[idx]
        for m in range(1, 13):
            sel = idx[km == m]
            pools[(int(s), m, "A", -1)] = sel
            kq = terq[sel, j]
            for t in (0, 1, 2):
                pools[(int(s), m, "Q", t)] = sel[kq == t]
            if use_p:
                kp = terp[sel, j]
                for t in (0, 1, 2):
                    pools[(int(s), m, "P", t)] = sel[kp == t]
                for a in (0, 1, 2):
                    for b in (0, 1, 2):
                        pools[(int(s), m, "PQ", 3 * a + b)] = sel[(kp == a) & (kq == b)]
    for lv in (["A", "Q"] + (["P", "PQ"] if use_p else [])):
        sz = [len(v) for k, v in pools.items() if k[2] == lv]
        log(f"  pools level {lv:2s}: {len(sz):,} pools, median {np.median(sz):.0f} "
            f"steps, {sum(1 for x in sz if x == 0)} empty")

    # -------------------------------------------------------------- observed
    nts, dep_obs = {}, {}
    for cname, spec in CRITS:
        nt = criterion_mask(ev, spec)
        nts[cname] = nt
        for wname, win in WINDOWS:
            dep_obs[(cname, wname)] = g.depths(steps, nt, order=order0, window=win)
        c = depth_counts(dep_obs[(cname, "admissible")], nt)
        log(f"  observed {cname:22s} eligible {c['n_eligible']:6,}  "
            f">=1 {c['n_depth_ge_1']:5,}  >=2 {c['n_depth_ge_2']:4,}  "
            f">=3 {c['n_depth_ge_3']:3,}  max {c['max_depth']}  p2 {c['p2']:.4f}")

    # ------------------------------------------------------------ generators
    mo = month[steps]
    rng = np.random.default_rng(20260814)
    ZERO = np.zeros(len(ev), np.int8) - 1
    stn = ev.station.to_numpy()
    if use_p:
        joint = (3 * p_onset + q_onset).astype(np.int16)
        specs = [
            ("R1_month_stratified", [("A", ZERO)]),
            ("R5_month_x_precip", [("P", p_onset), ("A", ZERO)]),
            ("Q2_month_x_discharge", [("Q", q_onset), ("A", ZERO)]),
            ("Q3_month_x_precip_x_discharge",
             [("PQ", joint), ("P", p_onset), ("Q", q_onset), ("A", ZERO)]),
        ]
    else:
        specs = [
            ("Q1_month_stratified", [("A", ZERO)]),
            ("Q2_month_x_discharge", [("Q", q_onset), ("A", ZERO)]),
        ]
    gens = [Gen(n, len(ev), g.grp, stn, mo, lv, pools, rng) for n, lv in specs]
    frows = []
    for gen in gens:
        tot = sum(gen.level_used.values())
        log(f"  {gen.name:32s} {len(gen.tasks):,} strata; onsets resolved at level "
            + ", ".join(f"{k} {v/tot:.2%}" for k, v in gen.level_used.items() if v))
        for k, v in gen.level_used.items():
            frows.append({"arm": KEY, "generator": gen.name, "level_used": k,
                          "n_onsets": v, "share": v / tot})
    pd.DataFrame(frows).to_csv(OUT / f"table_fallback_{KEY}.csv", index=False,
                               encoding="utf-8-sig")

    # ------------------------------------------------------------ permutations
    groups = ([("all", np.ones(len(ev), bool))]
              + [(QNAME[i], q_onset == i) for i in (0, 1, 2)]
              + [("rising", rise_onset), ("falling_or_flat", ~rise_onset)])
    acc = {(gen.name, cn, wn, lv, gn): np.zeros(len(sections))
           for gen in gens for cn, _ in CRITS for wn, _ in WINDOWS
           for lv in (1, 2) for gn, _ in groups}
    rep_rows = []
    for gen in gens:
        t0 = time.time()
        for p in range(N_PERM):
            s = gen.draw(steps)
            o = g.sort_perm(s)
            for cname, _ in CRITS:
                nt = nts[cname]
                for wname, win in WINDOWS:
                    d = g.depths(s, nt, order=o, window=win)
                    if wname == "admissible":
                        c = depth_counts(d, nt)
                        c.update({"generator": gen.name, "criterion": cname, "perm": p})
                        rep_rows.append(c)
                    for lv in (1, 2):
                        hit = d >= lv
                        for gn, gm in groups:
                            acc[(gen.name, cname, wname, lv, gn)] += \
                                np.bincount(sec_idx[hit & gm], minlength=len(sections))
            if (p + 1) % 100 == 0:
                log(f"    {gen.name} {p+1}/{N_PERM} "
                    f"({(time.time()-t0)/(p+1):.2f} s/perm)")
        log(f"    {gen.name} done in {(time.time()-t0)/60:.1f} min")
    for k in acc:
        acc[k] /= N_PERM

    rep = pd.DataFrame(rep_rows)
    srows = []
    for gen in gens:
        for cname, _ in CRITS:
            r = rep[(rep.generator == gen.name) & (rep.criterion == cname)]
            o = depth_counts(dep_obs[(cname, "admissible")], nts[cname])
            for stat in ("n_depth_ge_1", "n_depth_ge_2", "n_depth_ge_3", "p1", "p2"):
                nv = r[stat].to_numpy(dtype=float)
                ov = float(o[stat])
                ge = int((nv >= ov).sum())
                srows.append({"arm": KEY, "generator": gen.name, "criterion": cname,
                              "statistic": stat, "observed": ov,
                              "null_mean": float(nv.mean()),
                              "null_sd": float(nv.std(ddof=1)),
                              "ratio_obs_over_null": ov / nv.mean() if nv.mean() else np.nan,
                              "excess": ov - float(nv.mean()), "n_perm": N_PERM,
                              "p_perm_onesided": (1 + ge) / (1 + N_PERM),
                              "p_reported": ("< %.4f" % (1 / (1 + N_PERM))) if ge == 0
                                            else "%.4f" % ((1 + ge) / (1 + N_PERM))})
    pd.DataFrame(srows).to_csv(OUT / f"table_null_summary_{KEY}.csv", index=False,
                               encoding="utf-8-sig")

    boot = ClusterBoot(sections, b=B_BOOT, seed=SEED)
    log(f"  ClusterBoot: {boot.b:,} replicates over {len(sections):,} sections")

    def per_sec(mask):
        return np.bincount(sec_idx[mask], minlength=len(sections)).astype(float)

    orows, mrows, crows, prows = [], [], [], []
    for cname, _ in CRITS:
        nt = nts[cname]
        for gn, gm in groups:
            D = per_sec(nt & gm)
            for wname, _ in WINDOWS:
                dep = dep_obs[(cname, wname)]
                for lv in (1, 2):
                    N = per_sec((dep >= lv) & gm)
                    for gen in gens:
                        M = acc[(gen.name, cname, wname, lv, gn)]
                        k = D > 0
                        s, d, n, m = sections[k], D[k], N[k], M[k]
                        o_est, o_lo, o_hi, ns = boot.ratio(s, n, d)
                        nl, nl_lo, nl_hi, _ = boot.ratio(s, m, d)
                        x, x_lo, x_hi, _ = boot.ratio(s, n - m, d)
                        row = {"arm": KEY, "criterion": cname, "stratum": gn,
                               "window": wname, "depth_level": lv,
                               "generator": gen.name, "n_sections": int(ns),
                               "n_eligible": int(d.sum()), "n_chain": int(n.sum()),
                               "null_n_chain": float(m.sum()),
                               "p_obs": o_est, "p_obs_lo": o_lo, "p_obs_hi": o_hi,
                               "p_null": nl, "p_null_lo": nl_lo, "p_null_hi": nl_hi,
                               "excess": x, "excess_lo": x_lo, "excess_hi": x_hi,
                               "excess_verdict": verdict(x, x_lo, x_hi),
                               "ratio_obs_over_null": o_est / nl if nl else np.nan}
                        (orows if gn == "all" else mrows).append(row)
                        if wname == "admissible" and lv == 2:
                            log(f"  {cname:22s} {gn:15s} {gen.name:32s} obs {o_est:.4f} "
                                f"null {nl:.4f} excess {x:+.4f} "
                                f"[{x_lo:+.4f},{x_hi:+.4f}] {row['excess_verdict']}")

        # contrasts on ONE shared section resample
        for label, ga, gb in (("high_minus_low", "high", "low"),
                              ("rising_minus_falling", "rising", "falling_or_flat")):
            for wname, _ in WINDOWS:
                dep = dep_obs[(cname, wname)]
                for lv in (1, 2):
                    for gen in gens:
                        parts = {}
                        for gn in (ga, gb):
                            gm = dict(groups)[gn]
                            D = per_sec(nt & gm)
                            N = per_sec((dep >= lv) & gm)
                            parts[gn] = (D, N - acc[(gen.name, cname, wname, lv, gn)])
                        k = (parts[ga][0] > 0) & (parts[gb][0] > 0)
                        est, l_, h_ = diff_of_ratios(boot, sections[k],
                                                     parts[ga][1][k], parts[ga][0][k],
                                                     parts[gb][1][k], parts[gb][0][k])
                        crows.append({"arm": KEY, "criterion": cname, "contrast": label,
                                      "window": wname, "depth_level": lv,
                                      "generator": gen.name, "n_sections": int(k.sum()),
                                      "excess_difference": est, "lo": l_, "hi": h_,
                                      "verdict": verdict(est, l_, h_)})
                        if wname == "admissible" and lv == 2:
                            log(f"  {cname:22s} {label:20s} {gen.name:32s} "
                                f"{est:+.4f} [{l_:+.4f},{h_:+.4f}] "
                                f"{verdict(est, l_, h_)}")

        # placebo, each window against its OWN conditioned null
        for gn, gm in groups:
            D = per_sec(nt & gm)
            for lv in (1, 2):
                Na = per_sec((dep_obs[(cname, "admissible")] >= lv) & gm)
                for pl in ("future", "beyond_matched"):
                    Np = per_sec((dep_obs[(cname, pl)] >= lv) & gm)
                    k = D > 0
                    s, d = sections[k], D[k]
                    a_est, a_lo, a_hi, ns = boot.ratio(s, Na[k], d)
                    p_est, p_lo, p_hi, _ = boot.ratio(s, Np[k], d)
                    df, dl, dh, _ = boot.ratio(s, Na[k] - Np[k], d)
                    base = {"arm": KEY, "criterion": cname, "stratum": gn, "placebo": pl,
                            "depth_level": lv, "n_sections": int(ns),
                            "n_eligible": int(d.sum()), "n_admissible": int(Na[k].sum()),
                            "n_placebo": int(Np[k].sum()),
                            "p_admissible": a_est, "p_admissible_lo": a_lo,
                            "p_admissible_hi": a_hi, "p_placebo": p_est,
                            "p_placebo_lo": p_lo, "p_placebo_hi": p_hi,
                            "difference_observed": df, "difference_lo": dl,
                            "difference_hi": dh,
                            "verdict_observed": verdict(df, dl, dh),
                            "ratio_observed": a_est / p_est if p_est else np.nan}
                    for gen in gens:
                        Ma = acc[(gen.name, cname, "admissible", lv, gn)]
                        Mp = acc[(gen.name, cname, pl, lv, gn)]
                        xa, xal, xah, _ = boot.ratio(s, Na[k] - Ma[k], d)
                        xp, xpl, xph, _ = boot.ratio(s, Np[k] - Mp[k], d)
                        xd, xdl, xdh, _ = boot.ratio(s, (Na[k] - Ma[k]) - (Np[k] - Mp[k]), d)
                        r = dict(base)
                        r.update({"generator": gen.name, "excess_admissible": xa,
                                  "excess_admissible_lo": xal, "excess_admissible_hi": xah,
                                  "excess_placebo": xp, "excess_placebo_lo": xpl,
                                  "excess_placebo_hi": xph,
                                  "excess_difference": xd, "excess_difference_lo": xdl,
                                  "excess_difference_hi": xdh,
                                  "excess_difference_verdict": verdict(xd, xdl, xdh)})
                        prows.append(r)
                        if gn == "all" and lv == 2:
                            log(f"  {cname:22s} placebo {pl:15s} {gen.name:32s} "
                                f"adm {xa:+.4f} pla {xp:+.4f} diff {xd:+.4f} "
                                f"[{xdl:+.4f},{xdh:+.4f}] {verdict(xd, xdl, xdh)}")

    pd.DataFrame(orows).to_csv(OUT / f"table_excess_overall_{KEY}.csv", index=False,
                               encoding="utf-8-sig")
    pd.DataFrame(mrows).to_csv(OUT / f"table_excess_by_stratum_{KEY}.csv", index=False,
                               encoding="utf-8-sig")
    pd.DataFrame(crows).to_csv(OUT / f"table_contrasts_{KEY}.csv", index=False,
                               encoding="utf-8-sig")
    pd.DataFrame(prows).to_csv(OUT / f"table_placebo_before_after_{KEY}.csv",
                               index=False, encoding="utf-8-sig")
    log(f"02 [{KEY}] done in {(time.time()-t_all)/60:.1f} min "
        f"(n_perm = {N_PERM})")
    (LOGS / f"02_{KEY}.log").write_text("\n".join(LINES), encoding="utf-8")


if __name__ == "__main__":
    main()
