"""Step 3 - the moisture-conditioned null, the wet/dry split, and the placebo.

Sections 3-6 of `00_PREREGISTRATION.md`. Everything about the chain object is
imported from `chains/chains_lib.py`, unchanged: L1-L4, the depth recursion,
K_MAX, C1/C2, ClusterBoot(4000, seed 20260814), verdict, and the three windows.
Only the null's stratification is new.

  N1  month-stratified within-series resample                 (reference, re-run here)
  N5  N1 refined by the onset's own moisture tercile          (the control)
  N6  N5 refined again by regional onset intensity            (hardest bar)

Writes:
  table_null_summary_precip.csv
  table_excess_overall_precip.csv
  table_excess_by_moisture.csv
  table_wet_minus_dry.csv
  table_placebo_before_after.csv
  table_moisture_binning.csv
  work/moisture_tercile.npz
  logs/03_null.log
"""
from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CHAINS = Path(__file__).resolve().parents[5] / 'draft' / 'SI' / 'data' / 'expAB' / 'chains'
sys.path.insert(0, str(CHAINS))

from chains_lib import (ALPHA, B_BOOT, ChainGraph, ClusterBoot, DELTA_T_H, HYDRO,
                        K_MAX, N_STEPS, SEED, WIN_ADMISSIBLE, WIN_BEYOND_MATCHED,
                        WIN_FUTURE, criterion_mask, depth_counts, load_edges,
                        load_onsets, read, verdict)

# `chains_lib` already replaced sys.stdout with a UTF-8 wrapper on import; wrapping
# it a second time would close the underlying buffer when the first wrapper is
# collected, so nothing is done here.

OUT = Path(__file__).resolve().parents[5] / 'draft' / 'SI' / 'data' / 'expAB' / 'chains_precip'
WORK = OUT / "work"
LOGS = OUT / "logs"

T0 = pd.Timestamp("2021-01-12 20:00:00")
WIN_STEPS = 43                       # 172 h, the full lag window of eq. (9)
N_PERM = int(sys.argv[1]) if len(sys.argv) > 1 else 500
CRITS = [("C1_dominant_upstream", "dominance"), ("C2_ushare_ge_0.30", 0.30)]
WINDOWS = [("admissible", WIN_ADMISSIBLE), ("future", WIN_FUTURE),
           ("beyond_matched", WIN_BEYOND_MATCHED)]
TER_NAME = {0: "dry", 1: "mid", 2: "wet"}

LINES: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LINES.append(msg)


def window_mean(x: np.ndarray, w: int) -> np.ndarray:
    c = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x.astype(np.float64)]), axis=0)
    lo = np.maximum(np.arange(len(x)) + 1 - w, 0)
    tot = c[np.arange(1, len(x) + 1)] - c[lo]
    cnt = (np.arange(1, len(x) + 1) - lo).astype(float)
    return (tot / cnt[:, None]).astype(np.float32)


def ratio_boot(boot, stations, num, den):
    return boot.ratio(stations, num, den)


def diff_of_ratios(boot, stations, n1, d1, n2, d2):
    """(sum n1 / sum d1) - (sum n2 / sum d2) on one shared section resample."""
    cols = np.array([boot.pos[s] for s in np.asarray(stations)])
    C = boot.C[:, cols]
    a = (C @ np.asarray(n1, float)) / np.where((C @ np.asarray(d1, float)) == 0, np.nan,
                                               (C @ np.asarray(d1, float)))
    b = (C @ np.asarray(n2, float)) / np.where((C @ np.asarray(d2, float)) == 0, np.nan,
                                               (C @ np.asarray(d2, float)))
    rep = a - b
    est = np.asarray(n1, float).sum() / np.asarray(d1, float).sum() \
        - np.asarray(n2, float).sum() / np.asarray(d2, float).sum()
    lo, hi = np.nanpercentile(rep, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return float(est), float(lo), float(hi)


# ---------------------------------------------------------------------------
class Gen:
    """Stratified within-series resample. `strata` picks the pool key."""

    def __init__(self, name, ev, grp, pools, month, ter_of_onset, use_ter,
                 rng, weights=None):
        self.name = name
        self.rng = rng
        self.n = len(ev)
        st = ev.station.to_numpy()
        step = ev.step.to_numpy()
        mo = month[step]
        key = pd.DataFrame({"g": grp, "m": mo,
                            "t": ter_of_onset if use_ter else np.zeros(self.n, np.int8)})
        self.tasks = []
        for (g, m, t), idx in key.groupby(["g", "m", "t"]).groups.items():
            rows = np.asarray(idx, dtype=np.int64)
            s = int(st[rows[0]])
            cand = pools[(s, int(m), int(t))] if use_ter else pools[(s, int(m), -1)]
            if len(cand) == 0:
                cand = pools[(s, int(m), -1)]
            if len(cand) == 0:
                cand = np.flatnonzero(month == m).astype(np.int32)
            w = None
            if weights is not None:
                ww = weights[rows[0]][cand]
                ww = ww + max(ww.mean() * 0.1, 1e-6)
                w = np.log(ww)
            self.tasks.append((rows, cand, w))

    def draw(self):
        out = np.empty(self.n, dtype=np.int64)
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
                g = logw - np.log(-np.log(rng.random(len(cand))))
                if k == 1:
                    out[rows[0]] = cand[int(np.argmax(g))]
                else:
                    out[rows] = cand[np.argpartition(-g, min(k, len(cand)) - 1)[:k]]
        return out


# ---------------------------------------------------------------------------
def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    ev = load_onsets()
    edges = load_edges()
    h = read(HYDRO)[["station_id", "basin"]]
    h["station_id"] = h.station_id.astype(int)
    ev = ev.merge(h.rename(columns={"station_id": "station"}), on="station", how="left")
    assert ev.basin.notna().all()

    g = ChainGraph(ev, edges)
    steps = ev.step.to_numpy()
    order0 = g.sort_perm(steps)
    sections = np.array(sorted(ev.station.unique()))
    sec_pos = {int(s): i for i, s in enumerate(sections)}
    sec_idx = np.array([sec_pos[int(s)] for s in ev.station])
    log(f"onsets {len(ev):,}  sections {len(sections):,}  "
        f"admissible edges {len(edges):,}  n_perm {N_PERM}")

    # ---- the moisture index and its terciles ------------------------------
    z = np.load(WORK / "met_grid.npz", allow_pickle=True)
    met_sections = z["sections"]
    PW = (z["q_1000"] + z["q_925"] + z["q_850"]).astype(np.float32)
    keep = np.array([int(s) in sec_pos for s in met_sections])
    colmap = {int(s): i for i, s in enumerate(met_sections)}
    cols = np.array([colmap[int(s)] for s in sections])
    W = window_mean(PW[:, cols], WIN_STEPS)              # (N_STEPS, n_sections)
    log(f"moisture index W: {W.shape}, mean {W.mean():.6g}, "
        f"finite {np.isfinite(W).all()}")

    grid = T0 + pd.to_timedelta(np.arange(N_STEPS) * DELTA_T_H, unit="h")
    month = grid.month.to_numpy().astype(np.int8)
    # terciles WITHIN (section x calendar month-of-year), over all 9,046 steps
    ter = np.zeros_like(W, dtype=np.int8)
    for m in range(1, 13):
        rows = np.flatnonzero(month == m)
        sub = W[rows]
        q1 = np.quantile(sub, 1 / 3, axis=0)
        q2 = np.quantile(sub, 2 / 3, axis=0)
        ter[rows] = (sub > q1[None, :]).astype(np.int8) + (sub > q2[None, :]).astype(np.int8)
    np.savez_compressed(WORK / "moisture_tercile.npz", sections=sections, ter=ter)
    bincnt = np.bincount(ter.ravel(), minlength=3)
    log(f"tercile occupancy over the whole grid: "
        + "  ".join(f"{TER_NAME[i]} {bincnt[i]/bincnt.sum():.3%}" for i in range(3)))

    ter_onset = ter[steps, sec_idx]
    ob = np.bincount(ter_onset, minlength=3)
    log("onset occupancy by tercile: "
        + "  ".join(f"{TER_NAME[i]} {ob[i]:,} ({ob[i]/len(ev):.2%})" for i in range(3)))
    binrows = [{"tercile": TER_NAME[i], "grid_share": bincnt[i] / bincnt.sum(),
                "n_onsets": int(ob[i]), "onset_share": ob[i] / len(ev)} for i in range(3)]
    pd.DataFrame(binrows).to_csv(OUT / "table_moisture_binning.csv", index=False,
                                 encoding="utf-8-sig")

    # ---- activity mask (read from chains/, not rebuilt) --------------------
    za = np.load(CHAINS / "work" / "active.npz", allow_pickle=True)
    assert (za["stations"] == sections).all(), "activity mask section order differs"
    active = za["active"]
    log(f"activity mask {active.shape}, active fraction {active.mean():.4f}")

    # ---- pools: (section, month, tercile) and (section, month, -1) ---------
    t = time.time()
    pools = {}
    for i, s in enumerate(sections):
        idx = np.flatnonzero(active[i]).astype(np.int32)
        if len(idx) == 0:
            for m in range(1, 13):
                for tt in (-1, 0, 1, 2):
                    pools[(int(s), m, tt)] = np.empty(0, np.int32)
            continue
        km = month[idx].astype(np.int32)
        kt = ter[idx, i].astype(np.int32)
        for m in range(1, 13):
            sel = idx[km == m]
            pools[(int(s), m, -1)] = sel
            kts = ter[sel, i]
            for tt in (0, 1, 2):
                pools[(int(s), m, tt)] = sel[kts == tt]
    log(f"pools built in {time.time()-t:.0f} s ({len(pools):,} pools); "
        f"median (section,month,tercile) pool size "
        f"{np.median([len(v) for k, v in pools.items() if k[2] >= 0]):.0f} steps")

    # ---- regional onset intensity, for N6 ---------------------------------
    basin = ev.basin.to_numpy().astype(str)
    var = ev.variable.to_numpy().astype(str)
    inten = {}
    for b in np.unique(basin):
        for v in np.unique(var):
            m = (basin == b) & (var == v)
            if m.any():
                inten[(b, v)] = np.bincount(steps[m], minlength=N_STEPS).astype(float)
    wmap = np.empty(len(ev), dtype=object)
    for i in range(len(ev)):
        wmap[i] = None
    weight_lookup = {}
    for i, (b, v) in enumerate(zip(basin, var)):
        weight_lookup[i] = inten[(b, v)]

    class WeightView:
        def __getitem__(self, i):
            return weight_lookup[i]

    # ---- observed ---------------------------------------------------------
    nts, dep_obs = {}, {}
    for cname, spec in CRITS:
        nt = criterion_mask(ev, spec)
        nts[cname] = nt
        for wname, win in WINDOWS:
            d = g.depths(steps, nt, order=order0, window=win)
            dep_obs[(cname, wname)] = d
            if wname == "admissible":
                c = depth_counts(d, nt)
                log(f"observed {cname:22s} eligible {c['n_eligible']:6,}  "
                    f">=1 {c['n_depth_ge_1']:6,}  >=2 {c['n_depth_ge_2']:5,}  "
                    f">=3 {c['n_depth_ge_3']:4,}  max {c['max_depth']}")
    # reproduction check against chains/
    c1 = depth_counts(dep_obs[("C1_dominant_upstream", "admissible")],
                      nts["C1_dominant_upstream"])
    c2 = depth_counts(dep_obs[("C2_ushare_ge_0.30", "admissible")],
                      nts["C2_ushare_ge_0.30"])
    assert (c1["n_eligible"], c1["n_depth_ge_2"], c1["n_depth_ge_3"], c1["max_depth"]) \
        == (10432, 556, 138, 6), c1
    assert (c2["n_eligible"], c2["n_depth_ge_2"]) == (19494, 1072), c2
    log("reproduction check against chains/: PASS (556/138/31/max6 at C1, 1072 at C2)")

    # ---- generators -------------------------------------------------------
    rng = np.random.default_rng(20260814)
    gens = [
        Gen("N1_month_stratified", ev, g.grp, pools, month, ter_onset, False, rng),
        Gen("N5_month_x_moisture", ev, g.grp, pools, month, ter_onset, True, rng),
        Gen("N6_month_x_moisture_x_synchrony", ev, g.grp, pools, month, ter_onset,
            True, rng, weights=WeightView()),
    ]
    log(f"generators: " + ", ".join(f"{x.name} ({len(x.tasks):,} strata)" for x in gens))

    # ---- permutations -----------------------------------------------------
    groups = [("all", np.ones(len(ev), bool))] + \
             [(TER_NAME[i], ter_onset == i) for i in (0, 1, 2)]
    acc = {}
    for gen in gens:
        for cname, _ in CRITS:
            for wname, _ in WINDOWS:
                for lev in (1, 2):
                    for gname, _ in groups:
                        acc[(gen.name, cname, wname, lev, gname)] = \
                            np.zeros(len(sections))
    rep_rows = []
    for gen in gens:
        t0 = time.time()
        for p in range(N_PERM):
            s = gen.draw()
            o = g.sort_perm(s)
            for cname, _ in CRITS:
                nt = nts[cname]
                for wname, win in WINDOWS:
                    d = g.depths(s, nt, order=o, window=win)
                    if wname == "admissible":
                        cnt = depth_counts(d, nt)
                        cnt.update({"generator": gen.name, "criterion": cname,
                                    "window": wname, "perm": p})
                        rep_rows.append(cnt)
                    for lev in (1, 2):
                        hit = d >= lev
                        for gname, gm in groups:
                            acc[(gen.name, cname, wname, lev, gname)] += \
                                np.bincount(sec_idx[hit & gm], minlength=len(sections))
            if (p + 1) % 50 == 0:
                log(f"  {gen.name} {p+1}/{N_PERM} "
                    f"({(time.time()-t0)/(p+1):.2f} s/perm)")
        log(f"  {gen.name} done in {(time.time()-t0)/60:.1f} min")
    for k in acc:
        acc[k] /= N_PERM

    rep = pd.DataFrame(rep_rows)
    rep.to_csv(OUT / "table_null_replicates_precip.csv", index=False,
               encoding="utf-8-sig")

    # ---- permutation p-values --------------------------------------------
    srows = []
    for gen in gens:
        for cname, _ in CRITS:
            r = rep[(rep.generator == gen.name) & (rep.criterion == cname)]
            o = depth_counts(dep_obs[(cname, "admissible")], nts[cname])
            for stat in ("n_depth_ge_1", "n_depth_ge_2", "n_depth_ge_3", "p1", "p2"):
                nv = r[stat].to_numpy(dtype=float)
                ov = float(o[stat])
                ge = int((nv >= ov).sum())
                srows.append({"generator": gen.name, "criterion": cname,
                              "statistic": stat, "observed": ov,
                              "null_mean": float(nv.mean()),
                              "null_sd": float(nv.std(ddof=1)),
                              "null_p05": float(np.percentile(nv, 5)),
                              "null_p95": float(np.percentile(nv, 95)),
                              "ratio_obs_over_null": ov / nv.mean() if nv.mean() else np.nan,
                              "excess": ov - float(nv.mean()), "n_perm": N_PERM,
                              "p_perm_onesided": (1 + ge) / (1 + N_PERM),
                              "p_reported": ("< %.4f" % (1 / (1 + N_PERM))) if ge == 0
                                            else "%.4f" % ((1 + ge) / (1 + N_PERM))})
    pd.DataFrame(srows).to_csv(OUT / "table_null_summary_precip.csv", index=False,
                               encoding="utf-8-sig")

    # ---- bootstrap --------------------------------------------------------
    boot = ClusterBoot(sections, b=B_BOOT, seed=SEED)
    log(f"ClusterBoot: {boot.b:,} replicates over {len(sections):,} sections")

    def per_sec(mask, arr=None):
        return np.bincount(sec_idx[mask], minlength=len(sections)).astype(float)

    orows, mrows, wrows, prows = [], [], [], []
    for cname, _ in CRITS:
        nt = nts[cname]
        for gname, gm in groups:
            D = per_sec(nt & gm)
            for wname, _ in WINDOWS:
                dep = dep_obs[(cname, wname)]
                for lev in (1, 2):
                    N = per_sec((dep >= lev) & gm)
                    for gen in gens:
                        M = acc[(gen.name, cname, wname, lev, gname)]
                        k = D > 0
                        s, d, n, m = sections[k], D[k], N[k], M[k]
                        o_est, o_lo, o_hi, ns = boot.ratio(s, n, d)
                        nl_est, nl_lo, nl_hi, _ = boot.ratio(s, m, d)
                        x_est, x_lo, x_hi, _ = boot.ratio(s, n - m, d)
                        row = {"criterion": cname, "moisture": gname, "window": wname,
                               "depth_level": lev, "generator": gen.name,
                               "n_sections": int(ns), "n_eligible": int(d.sum()),
                               "n_chain": int(n.sum()), "null_n_chain": float(m.sum()),
                               "p_obs": o_est, "p_obs_lo": o_lo, "p_obs_hi": o_hi,
                               "p_null": nl_est, "p_null_lo": nl_lo, "p_null_hi": nl_hi,
                               "excess": x_est, "excess_lo": x_lo, "excess_hi": x_hi,
                               "excess_verdict": verdict(x_est, x_lo, x_hi),
                               "ratio_obs_over_null": o_est / nl_est if nl_est else np.nan}
                        if gname == "all":
                            orows.append(row)
                        else:
                            mrows.append(row)
                        if wname == "admissible" and lev == 2:
                            log(f"  {cname:22s} {gname:4s} {gen.name:32s} "
                                f"obs {o_est:.4f} null {nl_est:.4f} "
                                f"excess {x_est:+.4f} [{x_lo:+.4f},{x_hi:+.4f}] "
                                f"{row['excess_verdict']}")

        # ---- wet minus dry, on one shared resample -------------------------
        for wname, _ in WINDOWS:
            dep = dep_obs[(cname, wname)]
            for lev in (1, 2):
                for gen in gens:
                    parts = {}
                    for gi in (0, 2):
                        gn = TER_NAME[gi]
                        gm = ter_onset == gi
                        D = per_sec(nt & gm)
                        N = per_sec((dep >= lev) & gm)
                        M = acc[(gen.name, cname, wname, lev, gn)]
                        parts[gn] = (D, N - M)
                    k = (parts["wet"][0] > 0) & (parts["dry"][0] > 0)
                    est, lo, hi = diff_of_ratios(
                        boot, sections[k], parts["wet"][1][k], parts["wet"][0][k],
                        parts["dry"][1][k], parts["dry"][0][k])
                    wrows.append({"criterion": cname, "window": wname,
                                  "depth_level": lev, "generator": gen.name,
                                  "n_sections": int(k.sum()),
                                  "excess_wet_minus_dry": est,
                                  "lo": lo, "hi": hi, "verdict": verdict(est, lo, hi)})

        # ---- placebo, before and after ------------------------------------
        for gname, gm in groups:
            D = per_sec(nt & gm)
            for lev in (1, 2):
                Na = per_sec((dep_obs[(cname, "admissible")] >= lev) & gm)
                for pl in ("future", "beyond_matched"):
                    Np = per_sec((dep_obs[(cname, pl)] >= lev) & gm)
                    k = D > 0
                    s, d = sections[k], D[k]
                    a_est, a_lo, a_hi, ns = boot.ratio(s, Na[k], d)
                    p_est, p_lo, p_hi, _ = boot.ratio(s, Np[k], d)
                    df_est, df_lo, df_hi, _ = boot.ratio(s, Na[k] - Np[k], d)
                    base = {"criterion": cname, "moisture": gname, "placebo": pl,
                            "depth_level": lev, "n_sections": int(ns),
                            "n_eligible": int(d.sum()),
                            "n_admissible": int(Na[k].sum()),
                            "n_placebo": int(Np[k].sum()),
                            "p_admissible": a_est, "p_admissible_lo": a_lo,
                            "p_admissible_hi": a_hi, "p_placebo": p_est,
                            "p_placebo_lo": p_lo, "p_placebo_hi": p_hi,
                            "difference_observed": df_est, "difference_lo": df_lo,
                            "difference_hi": df_hi,
                            "verdict_observed": verdict(df_est, df_lo, df_hi),
                            "ratio_observed": a_est / p_est if p_est else np.nan}
                    for gen in gens:
                        Ma = acc[(gen.name, cname, "admissible", lev, gname)]
                        Mp = acc[(gen.name, cname, pl, lev, gname)]
                        xa, xa_lo, xa_hi, _ = boot.ratio(s, Na[k] - Ma[k], d)
                        xp, xp_lo, xp_hi, _ = boot.ratio(s, Np[k] - Mp[k], d)
                        xd, xd_lo, xd_hi, _ = boot.ratio(
                            s, (Na[k] - Ma[k]) - (Np[k] - Mp[k]), d)
                        r = dict(base)
                        r.update({"generator": gen.name,
                                  "excess_admissible": xa, "excess_admissible_lo": xa_lo,
                                  "excess_admissible_hi": xa_hi,
                                  "excess_placebo": xp, "excess_placebo_lo": xp_lo,
                                  "excess_placebo_hi": xp_hi,
                                  "ratio_of_excesses": xa / xp if xp else np.nan,
                                  "excess_difference": xd, "excess_difference_lo": xd_lo,
                                  "excess_difference_hi": xd_hi,
                                  "excess_difference_verdict": verdict(xd, xd_lo, xd_hi)})
                        prows.append(r)

    pd.DataFrame(orows).to_csv(OUT / "table_excess_overall_precip.csv", index=False,
                               encoding="utf-8-sig")
    pd.DataFrame(mrows).to_csv(OUT / "table_excess_by_moisture.csv", index=False,
                               encoding="utf-8-sig")
    pd.DataFrame(wrows).to_csv(OUT / "table_wet_minus_dry.csv", index=False,
                               encoding="utf-8-sig")
    pd.DataFrame(prows).to_csv(OUT / "table_placebo_before_after.csv", index=False,
                               encoding="utf-8-sig")
    log(f"03 done in {(time.time()-t_all)/60:.1f} min")
    (LOGS / "03_null.log").write_text("\n".join(LINES), encoding="utf-8")


if __name__ == "__main__":
    main()
