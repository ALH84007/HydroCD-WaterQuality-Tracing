"""Step 6 - the chain excess under a null conditioned on REAL precipitation.

Identical in every respect to `03_precip_conditioned_null.py` except that the
conditioning variable is measured precipitation rather than the humidity proxy,
and the analysis is restricted to the steps the precipitation product actually
covers. Usage:

    06_precip_conditioned_null.py apcp [n_perm]     4-hourly, 2023-2024
    06_precip_conditioned_null.py chm  [n_perm]     DAILY,    2021-2022

Everything about the chain object is imported from `chains/chains_lib.py`
unchanged: L1-L4, the depth recursion, K_MAX, C1/C2, ClusterBoot(4000, seed
20260814), verdict, and the three windows.

  R1  month-stratified within-series resample, inside the covered window
      (the unconditioned reference for this arm)
  R5  R1 refined by the onset's own precipitation tercile   (THE CONTROL)
  R6  R5 refined again by regional onset intensity          (hardest bar)

Because the population is a subperiod, this arm's observed counts are NOT the
published ones; the before/after comparison is internal to the arm, R1 vs R5,
which is the comparison the question needs.

Writes (suffixed by the product key):
  table_excess_overall_<key>.csv
  table_excess_by_precip_<key>.csv
  table_wet_minus_dry_<key>.csv
  table_placebo_before_after_<key>.csv
  table_null_summary_<key>.csv
  table_precip_binning_<key>.csv
  logs/06_<key>.log
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CHAINS = Path(__file__).resolve().parents[5] / 'draft' / 'SI' / 'data' / 'expAB' / 'chains'
sys.path.insert(0, str(CHAINS))

from chains_lib import (ALPHA, B_BOOT, ChainGraph, ClusterBoot, DELTA_T_H, HYDRO,
                        N_STEPS, SEED, WIN_ADMISSIBLE, WIN_BEYOND_MATCHED,
                        WIN_FUTURE, criterion_mask, depth_counts, load_edges,
                        load_onsets, read, verdict)

OUT = Path(__file__).resolve().parents[5] / 'draft' / 'SI' / 'data' / 'expAB' / 'chains_precip'
WORK = OUT / "work"
LOGS = OUT / "logs"

T0 = pd.Timestamp("2021-01-12 20:00:00")
WIN_STEPS = 43
KEY = sys.argv[1] if len(sys.argv) > 1 else "apcp"
N_PERM = int(sys.argv[2]) if len(sys.argv) > 2 else 500
CRITS = [("C1_dominant_upstream", "dominance"), ("C2_ushare_ge_0.30", 0.30)]
WINDOWS = [("admissible", WIN_ADMISSIBLE), ("future", WIN_FUTURE),
           ("beyond_matched", WIN_BEYOND_MATCHED)]
TER_NAME = {0: "dry", 1: "mid", 2: "wet"}

LINES: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LINES.append(msg)


def window_mean(x, w):
    """Mean of x[t-w+1 .. t] along axis 0, over the steps that EXIST.

    Missing cells are excluded from both numerator and denominator; they are
    never imputed, and never treated as zero rainfall.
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


class Gen:
    def __init__(self, name, n, grp, station, mo, ter_onset, pools, use_ter,
                 rng, weight_of=None):
        self.name, self.rng, self.n = name, rng, n
        key = pd.DataFrame({"g": grp, "m": mo,
                            "t": ter_onset if use_ter else np.zeros(n, np.int8)})
        self.tasks = []
        for (g, m, t), idx in key.groupby(["g", "m", "t"]).groups.items():
            rows = np.asarray(idx, dtype=np.int64)
            s = int(station[rows[0]])
            cand = pools[(s, int(m), int(t) if use_ter else -1)]
            if len(cand) == 0:
                cand = pools[(s, int(m), -1)]
            if len(cand) == 0:
                continue
            w = None
            if weight_of is not None:
                ww = weight_of[rows[0]][cand]
                ww = ww + max(ww.mean() * 0.1, 1e-6)
                w = np.log(ww)
            self.tasks.append((rows, cand, w))
        self.fallback = np.concatenate([v for v in pools.values() if len(v)])

    def draw(self, base):
        out = base.copy()
        rng = self.rng
        for rows, cand, logw in self.tasks:
            k = len(rows)
            if logw is None:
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
            else:
                gg = logw - np.log(-np.log(rng.random(len(cand))))
                if k == 1:
                    out[rows[0]] = cand[int(np.argmax(gg))]
                else:
                    out[rows] = cand[np.argpartition(-gg, min(k, len(cand)) - 1)[:k]]
        return out


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    zp = np.load(WORK / f"precip_{KEY}.npz", allow_pickle=True)
    P_all = zp["precip"]
    p_sections = zp["sections"].astype(int)
    step_lo, step_hi = int(zp["step_lo"]), int(zp["step_hi"])
    native_h = float(zp["resolution_native_h"])
    log(f"=== arm '{KEY}' : {str(zp['source'])} ===")
    log(f"    units {str(zp['units'])}, native temporal resolution {native_h:.0f} h")
    if native_h >= 24:
        log("    ** DAILY OR COARSER: this control is PARTIAL. A daily covariate "
            "cannot remove sub-daily common forcing. **")
    grid = T0 + pd.to_timedelta(np.arange(N_STEPS) * DELTA_T_H, unit="h")
    lo = step_lo + WIN_STEPS - 1               # first step with a complete window
    hi = step_hi
    log(f"    covered steps [{step_lo}, {step_hi}]; usable after the {WIN_STEPS}-step "
        f"antecedent window: [{lo}, {hi}] = {grid[lo]} -> {grid[hi]} "
        f"({hi-lo+1:,} of {N_STEPS} steps, {(hi-lo+1)/N_STEPS:.1%})")

    # the antecedent index, over every section the product carries, so that the
    # set of usable steps and sections is settled before the onset population is cut
    R_all = window_mean(P_all, WIN_STEPS)
    inwin = np.zeros(N_STEPS, bool)
    inwin[lo:hi + 1] = True
    # A section outside the product's valid domain (CHM_PRE is a gauge-interpolation
    # over China's land surface and carries -99.9 outside it) has no index at any
    # step. Such sections are DROPPED from this arm and counted, rather than the
    # whole arm being dropped or the missing values being filled.
    sec_ok = np.isfinite(R_all[inwin]).all(axis=0)
    n_drop = int((~sec_ok).sum())
    if n_drop:
        log(f"    {n_drop} of {len(p_sections)} sections have no defined index at "
            f"some step in range (outside the product's valid domain); they are "
            f"DROPPED from this arm, not filled")
    ok_sections = set(int(s) for s in p_sections[sec_ok])
    inwin &= np.isfinite(R_all[:, sec_ok]).all(axis=1)
    log(f"    steps with a defined antecedent index at every retained section: "
        f"{int(inwin.sum()):,} of {hi-lo+1:,} in range")

    # ---- onsets restricted to the covered window --------------------------
    ev_all = load_onsets()
    edges = load_edges()
    h = read(HYDRO)[["station_id", "basin"]]
    h["station_id"] = h.station_id.astype(int)
    ev_all = ev_all.merge(h.rename(columns={"station_id": "station"}),
                          on="station", how="left")
    keep = inwin[ev_all.step.to_numpy()] & ev_all.station.isin(ok_sections).to_numpy()
    ev = ev_all[keep].reset_index(drop=True)
    log(f"    onsets in window {len(ev):,} of {len(ev_all):,} "
        f"({len(ev)/len(ev_all):.1%}), sections {ev.station.nunique():,}")

    g = ChainGraph(ev, edges)
    steps = ev.step.to_numpy()
    order0 = g.sort_perm(steps)
    sections = np.array(sorted(ev.station.unique()))
    sec_pos = {int(s): i for i, s in enumerate(sections)}
    sec_idx = np.array([sec_pos[int(s)] for s in ev.station])

    # ---- the precipitation index and its terciles -------------------------
    colmap = {int(s): i for i, s in enumerate(p_sections)}
    R = R_all[:, np.array([colmap[int(s)] for s in sections])]
    month = pd.DatetimeIndex(grid).month.to_numpy().astype(np.int8)
    ter = np.full(R.shape, -1, dtype=np.int8)
    for m in range(1, 13):
        rows = np.flatnonzero((month == m) & inwin)
        if len(rows) == 0:
            continue
        sub = R[rows]
        q1 = np.quantile(sub, 1 / 3, axis=0)
        q2 = np.quantile(sub, 2 / 3, axis=0)
        # ties at zero are broken toward the DRY bin: if the lower tercile
        # boundary is itself zero rainfall, every zero-rainfall window is dry
        ter[rows] = (sub > q1[None, :]).astype(np.int8) + (sub > q2[None, :]).astype(np.int8)
    occ = np.bincount(ter[inwin].ravel() + 1, minlength=4)[1:]
    log(f"    tercile occupancy over the covered grid: "
        + "  ".join(f"{TER_NAME[i]} {occ[i]/occ.sum():.2%}" for i in range(3)))
    ter_onset = ter[steps, sec_idx]
    assert (ter_onset >= 0).all()
    ob = np.bincount(ter_onset, minlength=3)
    log(f"    onsets by tercile: "
        + "  ".join(f"{TER_NAME[i]} {ob[i]:,} ({ob[i]/len(ev):.2%})" for i in range(3)))
    # what the bins mean physically
    brows = []
    for i in range(3):
        sel = (ter == i) & inwin[:, None]
        brows.append({"tercile": TER_NAME[i],
                      "mean_antecedent_precip_index": float(R[sel].mean()),
                      "grid_share": occ[i] / occ.sum(),
                      "n_onsets": int(ob[i]), "onset_share": ob[i] / len(ev)})
        log(f"      {TER_NAME[i]:4s} mean antecedent-window precipitation "
            f"{R[sel].mean():.6g} ({str(zp['units'])})")
    pd.DataFrame(brows).to_csv(OUT / f"table_precip_binning_{KEY}.csv", index=False,
                               encoding="utf-8-sig")

    # ---- activity mask ----------------------------------------------------
    za = np.load(CHAINS / "work" / "active.npz", allow_pickle=True)
    all_sec = za["stations"]
    apos = {int(s): i for i, s in enumerate(all_sec)}
    active = za["active"]

    pools = {}
    for s in sections:
        i = apos[int(s)]
        j = sec_pos[int(s)]
        idx = np.flatnonzero(active[i] & inwin).astype(np.int32)
        km, kt = month[idx], ter[idx, j]
        for m in range(1, 13):
            sel = idx[km == m]
            pools[(int(s), m, -1)] = sel
            ks = ter[sel, j]
            for tt in (0, 1, 2):
                pools[(int(s), m, tt)] = sel[ks == tt]
    sizes = [len(v) for k, v in pools.items() if k[2] >= 0]
    log(f"    pools {len(pools):,}; median (section,month,tercile) pool "
        f"{np.median(sizes):.0f} steps, {sum(1 for x in sizes if x == 0)} empty")

    # ---- observed ---------------------------------------------------------
    nts, dep_obs = {}, {}
    for cname, spec in CRITS:
        nt = criterion_mask(ev, spec)
        nts[cname] = nt
        for wname, win in WINDOWS:
            dep_obs[(cname, wname)] = g.depths(steps, nt, order=order0, window=win)
        c = depth_counts(dep_obs[(cname, "admissible")], nt)
        log(f"    observed {cname:22s} eligible {c['n_eligible']:6,}  "
            f">=1 {c['n_depth_ge_1']:5,}  >=2 {c['n_depth_ge_2']:4,}  "
            f">=3 {c['n_depth_ge_3']:3,}  max {c['max_depth']}  p2 {c['p2']:.4f}")

    # ---- generators -------------------------------------------------------
    basin = ev.basin.to_numpy().astype(str)
    var = ev.variable.to_numpy().astype(str)
    inten = {}
    for b in np.unique(basin):
        for v in np.unique(var):
            m = (basin == b) & (var == v)
            if m.any():
                inten[(b, v)] = np.bincount(steps[m], minlength=N_STEPS).astype(float)
    wl = {i: inten[(b, v)] for i, (b, v) in enumerate(zip(basin, var))}

    class WV:
        def __getitem__(self, i):
            return wl[i]

    mo = month[steps]
    rng = np.random.default_rng(20260814)
    gens = [Gen("R1_month_stratified", len(ev), g.grp, ev.station.to_numpy(), mo,
                ter_onset, pools, False, rng),
            Gen("R5_month_x_precip", len(ev), g.grp, ev.station.to_numpy(), mo,
                ter_onset, pools, True, rng),
            Gen("R6_month_x_precip_x_synchrony", len(ev), g.grp,
                ev.station.to_numpy(), mo, ter_onset, pools, True, rng, weight_of=WV())]
    log("    generators: " + ", ".join(f"{x.name} ({len(x.tasks):,} strata)" for x in gens))

    groups = [("all", np.ones(len(ev), bool))] + \
             [(TER_NAME[i], ter_onset == i) for i in (0, 1, 2)]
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
                log(f"      {gen.name} {p+1}/{N_PERM} "
                    f"({(time.time()-t0)/(p+1):.2f} s/perm)")
        log(f"      {gen.name} done in {(time.time()-t0)/60:.1f} min")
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
    log(f"    ClusterBoot: {boot.b:,} replicates over {len(sections):,} sections")

    def per_sec(mask):
        return np.bincount(sec_idx[mask], minlength=len(sections)).astype(float)

    orows, mrows, wrows, prows = [], [], [], []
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
                        row = {"arm": KEY, "criterion": cname, "precip": gn,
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
                            log(f"  {cname:22s} {gn:4s} {gen.name:30s} obs {o_est:.4f} "
                                f"null {nl:.4f} excess {x:+.4f} "
                                f"[{x_lo:+.4f},{x_hi:+.4f}] {row['excess_verdict']}")

        for wname, _ in WINDOWS:
            dep = dep_obs[(cname, wname)]
            for lv in (1, 2):
                for gen in gens:
                    parts = {}
                    for gi in (0, 2):
                        gn = TER_NAME[gi]
                        gm = ter_onset == gi
                        D = per_sec(nt & gm)
                        N = per_sec((dep >= lv) & gm)
                        parts[gn] = (D, N - acc[(gen.name, cname, wname, lv, gn)])
                    k = (parts["wet"][0] > 0) & (parts["dry"][0] > 0)
                    est, l_, h_ = diff_of_ratios(boot, sections[k],
                                                 parts["wet"][1][k], parts["wet"][0][k],
                                                 parts["dry"][1][k], parts["dry"][0][k])
                    wrows.append({"arm": KEY, "criterion": cname, "window": wname,
                                  "depth_level": lv, "generator": gen.name,
                                  "n_sections": int(k.sum()),
                                  "excess_wet_minus_dry": est, "lo": l_, "hi": h_,
                                  "verdict": verdict(est, l_, h_)})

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
                    base = {"arm": KEY, "criterion": cname, "precip": gn, "placebo": pl,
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
                                  "ratio_of_excesses": xa / xp if xp else np.nan,
                                  "excess_difference": xd, "excess_difference_lo": xdl,
                                  "excess_difference_hi": xdh,
                                  "excess_difference_verdict": verdict(xd, xdl, xdh)})
                        prows.append(r)

    pd.DataFrame(orows).to_csv(OUT / f"table_excess_overall_{KEY}.csv", index=False,
                               encoding="utf-8-sig")
    pd.DataFrame(mrows).to_csv(OUT / f"table_excess_by_precip_{KEY}.csv", index=False,
                               encoding="utf-8-sig")
    pd.DataFrame(wrows).to_csv(OUT / f"table_wet_minus_dry_{KEY}.csv", index=False,
                               encoding="utf-8-sig")
    pd.DataFrame(prows).to_csv(OUT / f"table_placebo_before_after_{KEY}.csv",
                               index=False, encoding="utf-8-sig")
    log(f"06 [{KEY}] done in {(time.time()-t_all)/60:.1f} min")
    (LOGS / f"06_{KEY}.log").write_text("\n".join(LINES), encoding="utf-8")


if __name__ == "__main__":
    main()
