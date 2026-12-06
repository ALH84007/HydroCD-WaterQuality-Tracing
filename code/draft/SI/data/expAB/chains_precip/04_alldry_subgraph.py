"""Step 4 - the stricter, secondary test: chains every node of which is dry.

Section 5 of `00_PREREGISTRATION.md`, "all-dry chains". The chain graph is
rebuilt on the subset of onsets whose own step falls in the `dry` tercile of the
moisture index, so that a depth >= 2 chain requires the terminal node, its
supporter, and its supporter's supporter all to have occurred under the driest
third of that section's conditions for that month. The null is N5 restricted to
the same stratum: each dry onset is redrawn from the active steps of its own
section in its own month-of-year that are also in the dry tercile.

Declared SECONDARY in the pre-registration, because it changes the eligible
population and so is not comparable term-by-term with the headline `p2`.

The mirror `all-wet` subgraph is computed by the identical code so that the two
are not asymmetric in construction, and is reported beside it.

Writes:
  table_alldry_subgraph.csv
  logs/04_alldry.log
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CHAINS = Path(__file__).resolve().parents[5] / 'draft' / 'SI' / 'data' / 'expAB' / 'chains'
sys.path.insert(0, str(CHAINS))

from chains_lib import (B_BOOT, ChainGraph, ClusterBoot, SEED, WIN_ADMISSIBLE,
                        WIN_BEYOND_MATCHED, WIN_FUTURE, criterion_mask,
                        depth_counts, load_edges, load_onsets, verdict)

OUT = Path(__file__).resolve().parents[5] / 'draft' / 'SI' / 'data' / 'expAB' / 'chains_precip'
WORK = OUT / "work"
LOGS = OUT / "logs"

N_STEPS = 9046
T0 = pd.Timestamp("2021-01-12 20:00:00")
WIN_STEPS = 43
# argv: [tercile source key] [n_perm].  "moisture" = the humidity proxy of 03
# (whole record); "apcp" / "chm" = the real-precipitation terciles of 06.
KEY = sys.argv[1] if len(sys.argv) > 1 else "moisture"
N_PERM = int(sys.argv[2]) if len(sys.argv) > 2 else 500
CRITS = [("C1_dominant_upstream", "dominance"), ("C2_ushare_ge_0.30", 0.30)]
WINDOWS = [("admissible", WIN_ADMISSIBLE), ("future", WIN_FUTURE),
           ("beyond_matched", WIN_BEYOND_MATCHED)]

LINES: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LINES.append(msg)


def main() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    ev_all = load_onsets()
    edges = load_edges()
    sections_all = np.array(sorted(ev_all.station.unique()))
    pos_all = {int(s): i for i, s in enumerate(sections_all)}

    grid = T0 + pd.to_timedelta(np.arange(N_STEPS) * 4.0, unit="h")
    month = grid.month.to_numpy().astype(np.int8)
    sec_idx_all = np.array([pos_all[int(s)] for s in ev_all.station])

    if KEY == "moisture":
        z = np.load(WORK / "moisture_tercile.npz", allow_pickle=True)
        assert (z["sections"] == sections_all).all()
        ter = z["ter"]
        inwin = np.ones(N_STEPS, bool)
        label = "humidity PROXY, whole record (NOT precipitation)"
    else:
        zp = np.load(WORK / f"precip_{KEY}.npz", allow_pickle=True)
        p_sections = zp["sections"].astype(int)
        colmap = {int(s): i for i, s in enumerate(p_sections)}
        P_all = zp["precip"]
        v = np.asarray(P_all, dtype=np.float64)
        ok = np.isfinite(v).astype(np.float64)
        v = np.where(np.isfinite(v), v, 0.0)
        cs = np.cumsum(np.vstack([np.zeros((1, v.shape[1])), v]), axis=0)
        cn = np.cumsum(np.vstack([np.zeros((1, v.shape[1])), ok]), axis=0)
        hiix = np.arange(1, len(v) + 1)
        loix = np.maximum(hiix - WIN_STEPS, 0)
        cnt = cn[hiix] - cn[loix]
        R_all = np.where(cnt > 0, (cs[hiix] - cs[loix]) / np.where(cnt == 0, 1, cnt),
                         np.nan)
        inwin = np.zeros(N_STEPS, bool)
        inwin[int(zp["step_lo"]) + WIN_STEPS - 1: int(zp["step_hi"]) + 1] = True
        inwin &= np.isfinite(R_all).all(axis=1)
        R = R_all[:, np.array([colmap[int(s)] for s in sections_all])]
        ter = np.full(R.shape, -1, dtype=np.int8)
        for m in range(1, 13):
            rows = np.flatnonzero((month == m) & inwin)
            if len(rows) == 0:
                continue
            sub = R[rows]
            q1 = np.quantile(sub, 1 / 3, axis=0)
            q2 = np.quantile(sub, 2 / 3, axis=0)
            ter[rows] = ((sub > q1[None, :]).astype(np.int8)
                         + (sub > q2[None, :]).astype(np.int8))
        label = f"{str(zp['source'])} (native {float(zp['resolution_native_h']):.0f} h)"
    log(f"tercile source '{KEY}': {label}")

    keep_win = inwin[ev_all.step.to_numpy()]
    ev_all = ev_all[keep_win].reset_index(drop=True)
    sec_idx_all = sec_idx_all[keep_win]
    log(f"onsets inside the covered window: {len(ev_all):,}")
    ter_onset = ter[ev_all.step.to_numpy(), sec_idx_all]

    za = np.load(CHAINS / "work" / "active.npz", allow_pickle=True)
    active = za["active"]

    rows = []
    for tname, tval in (("dry", 0), ("wet", 2)):
        sub = ev_all[ter_onset == tval].reset_index(drop=True)
        log(f"\n=== {tname} subgraph: {len(sub):,} onsets "
            f"({len(sub)/len(ev_all):.2%} of all), "
            f"{sub.station.nunique():,} sections ===")
        g = ChainGraph(sub, edges)
        steps = sub.step.to_numpy()
        order0 = g.sort_perm(steps)
        sections = np.array(sorted(sub.station.unique()))
        pos = {int(s): i for i, s in enumerate(sections)}
        sec_idx = np.array([pos[int(s)] for s in sub.station])

        # pools: active steps of the section, same month-of-year, same tercile
        pools = {}
        for s in sections:
            i = pos_all[int(s)]
            idx = np.flatnonzero(active[i] & inwin & (ter[:, i] == tval)).astype(np.int32)
            km = month[idx]
            for m in range(1, 13):
                pools[(int(s), m)] = idx[km == m]
        empty = sum(1 for v in pools.values() if len(v) == 0)
        log(f"  pools {len(pools):,} ({empty} empty), median size "
            f"{np.median([len(v) for v in pools.values()]):.0f} steps")

        st = sub.station.to_numpy()
        mo = month[steps]
        key = pd.DataFrame({"g": g.grp, "m": mo})
        tasks = []
        for (gg, m), idx in key.groupby(["g", "m"]).groups.items():
            r = np.asarray(idx, dtype=np.int64)
            cand = pools[(int(st[r[0]]), int(m))]
            if len(cand) == 0:
                cand = np.flatnonzero(month == m).astype(np.int32)
            tasks.append((r, cand))

        nts, dep_obs = {}, {}
        for cname, spec in CRITS:
            nt = criterion_mask(sub, spec)
            nts[cname] = nt
            for wname, win in WINDOWS:
                dep_obs[(cname, wname)] = g.depths(steps, nt, order=order0, window=win)
            c = depth_counts(dep_obs[(cname, "admissible")], nt)
            log(f"  observed {cname:22s} eligible {c['n_eligible']:6,}  "
                f">=1 {c['n_depth_ge_1']:5,}  >=2 {c['n_depth_ge_2']:4,}  "
                f">=3 {c['n_depth_ge_3']:3,}  max {c['max_depth']}  p2 {c['p2']:.4f}")

        rng = np.random.default_rng(20260814)
        acc = {(cn, wn, lv): np.zeros(len(sections))
               for cn, _ in CRITS for wn, _ in WINDOWS for lv in (1, 2)}
        obs_ge = {(cn, "n_depth_ge_2"): [] for cn, _ in CRITS}
        t0 = time.time()
        for p in range(N_PERM):
            s = np.empty(len(sub), dtype=np.int64)
            for r, cand in tasks:
                k = len(r)
                if k == 1:
                    s[r[0]] = cand[rng.integers(0, len(cand))]
                elif k >= len(cand):
                    s[r] = rng.choice(cand, k, replace=k > len(cand))
                else:
                    for _ in range(4):
                        pick = cand[rng.integers(0, len(cand), k)]
                        if len(np.unique(pick)) == k:
                            break
                    else:
                        pick = rng.choice(cand, k, replace=False)
                    s[r] = pick
            o = g.sort_perm(s)
            for cname, _ in CRITS:
                nt = nts[cname]
                for wname, win in WINDOWS:
                    d = g.depths(s, nt, order=o, window=win)
                    if wname == "admissible":
                        obs_ge[(cname, "n_depth_ge_2")].append(int((d >= 2).sum()))
                    for lv in (1, 2):
                        acc[(cname, wname, lv)] += np.bincount(
                            sec_idx[d >= lv], minlength=len(sections))
            if (p + 1) % 100 == 0:
                log(f"    {p+1}/{N_PERM} ({(time.time()-t0)/(p+1):.2f} s/perm)")
        for k in acc:
            acc[k] /= N_PERM

        boot = ClusterBoot(sections, b=B_BOOT, seed=SEED)
        for cname, _ in CRITS:
            nt = nts[cname]
            D = np.bincount(sec_idx[nt], minlength=len(sections)).astype(float)
            nv = np.array(obs_ge[(cname, "n_depth_ge_2")], dtype=float)
            ov = float((dep_obs[(cname, "admissible")] >= 2).sum())
            ge = int((nv >= ov).sum())
            for wname, _ in WINDOWS:
                for lv in (1, 2):
                    N = np.bincount(sec_idx[dep_obs[(cname, wname)] >= lv],
                                    minlength=len(sections)).astype(float)
                    M = acc[(cname, wname, lv)]
                    k = D > 0
                    sarr, d, n, m = sections[k], D[k], N[k], M[k]
                    o_est, o_lo, o_hi, ns = boot.ratio(sarr, n, d)
                    nl, nl_lo, nl_hi, _ = boot.ratio(sarr, m, d)
                    x, x_lo, x_hi, _ = boot.ratio(sarr, n - m, d)
                    r = {"source": KEY, "subgraph": tname,
                         "criterion": cname, "window": wname,
                         "depth_level": lv, "n_sections": int(ns),
                         "n_eligible": int(d.sum()), "n_chain": int(n.sum()),
                         "null_n_chain": float(m.sum()),
                         "p_obs": o_est, "p_obs_lo": o_lo, "p_obs_hi": o_hi,
                         "p_null": nl, "p_null_lo": nl_lo, "p_null_hi": nl_hi,
                         "excess": x, "excess_lo": x_lo, "excess_hi": x_hi,
                         "excess_verdict": verdict(x, x_lo, x_hi),
                         "ratio_obs_over_null": o_est / nl if nl else np.nan,
                         "n_perm": N_PERM}
                    if wname == "admissible" and lv == 2:
                        r["p_perm_onesided"] = (1 + ge) / (1 + N_PERM)
                        r["p_reported"] = ("< %.4f" % (1 / (1 + N_PERM))) if ge == 0 \
                            else "%.4f" % ((1 + ge) / (1 + N_PERM))
                        log(f"  {cname:22s} depth>=2  obs {o_est:.4f}  null {nl:.4f}  "
                            f"excess {x:+.4f} [{x_lo:+.4f},{x_hi:+.4f}] "
                            f"{r['excess_verdict']}  p {r['p_reported']}")
                    rows.append(r)
            # admissible vs placebo, within this subgraph
            for pl in ("future", "beyond_matched"):
                for lv in (1, 2):
                    Na = np.bincount(sec_idx[dep_obs[(cname, "admissible")] >= lv],
                                     minlength=len(sections)).astype(float)
                    Np = np.bincount(sec_idx[dep_obs[(cname, pl)] >= lv],
                                     minlength=len(sections)).astype(float)
                    k = D > 0
                    a_est, _, _, _ = boot.ratio(sections[k], Na[k], D[k])
                    p_est, _, _, _ = boot.ratio(sections[k], Np[k], D[k])
                    df, lo, hi = boot.ratio(sections[k], Na[k] - Np[k], D[k])[:3]
                    rows.append({"source": KEY, "subgraph": tname, "criterion": cname,
                                 "window": f"admissible_vs_{pl}", "depth_level": lv,
                                 "n_eligible": int(D[k].sum()),
                                 "p_obs": a_est, "p_null": p_est,
                                 "excess": df, "excess_lo": lo, "excess_hi": hi,
                                 "excess_verdict": verdict(df, lo, hi),
                                 "ratio_obs_over_null": a_est / p_est if p_est else np.nan,
                                 "n_perm": N_PERM})

    pd.DataFrame(rows).to_csv(OUT / f"table_alldry_subgraph_{KEY}.csv", index=False,
                              encoding="utf-8-sig")
    log(f"\n04 [{KEY}] done in {(time.time()-t_all)/60:.1f} min")
    (LOGS / f"04_alldry_{KEY}.log").write_text("\n".join(LINES), encoding="utf-8")


if __name__ == "__main__":
    main()
