r"""Follow-up Task 2: variable composition of forward chains and chain excess
without DO.

Frozen inputs only: the observed onset-level U/L/R table, the admissible-edge
geometry and the chain graph already built by `01_build_observed_chains.py`
(`work/onset_depth_C1_dominant_upstream.npy`, `work/onsets_index.csv`). No
retraining, re-inference or threshold change. Criterion C1
(`dominant_source == "upstream"`, 10,432 eligible onsets) only, matching the
population Supplementary Text 7 reports its headline under.

  1. Variable composition of the chain-length distribution.
  2. p2 excess over the pre-registered primary null (N1, month-stratified
     within-series resample, 500 permutations), separately for DO and
     non-DO onsets. Reimplements N1 verbatim from `02_null_permutations.py`
     with the identical seed (20260814) so the 500 draws are bit-identical
     to the published run; only the final aggregation is split by variable,
     which `depths()` already supports without re-deriving anything, because
     a link requires the same variable at both ends (L3), so no onset's
     depth depends on onsets of a different variable.
  3. The same excess, under the discharge-matched generator of
     `chains_discharge/02_discharge_conditioned_null.py` (arm "q",
     Q2_month_x_discharge against its own Q1_month_stratified reference).
     Reuses that script's `Gen`, `terciles`, `window_mean` unchanged and
     copies its arm-"q" data assembly verbatim; adds a DO/non-DO group to the
     same generic per-section accumulator the script already uses for its
     own discharge-tercile and rising/falling groups. This arm covers only
     the 2021-2024 discharge record, so its eligible count (10,258) is NOT
     the published 10,432; comparisons are internal to the arm, exactly as
     the discharge script itself states.
  4. Admissible-minus-backward (WIN_FUTURE) window contrast, DO vs non-DO,
     on the full published population (no discharge restriction, matching
     how Supplementary Text 7 itself reports this contrast, before Text 8's
     covariate matching).

Writes into this directory: followup_t2_composition.csv,
followup_t2_do_vs_nondo.csv, followup_t2_window_contrast.csv,
followup_t2_SUMMARY.md
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chains_lib import (ChainGraph, ClusterBoot, WIN_ADMISSIBLE, WIN_FUTURE,
                        criterion_mask, depth_counts, load_edges, load_onsets,
                        log, read, verdict, OUT, WORK, HYDRO, AVAIL, N_STEPS,
                        DELTA_T_H, B_BOOT, SEED)

CRIT_NAME, CRIT_SPEC = "C1_dominant_upstream", "dominance"
N_PERM = 500
NULL_SEED = 20260814

DISCHARGE_DIR = Path(__file__).resolve().parents[5] / 'draft' / 'SI' / 'data' / 'expAB' / 'chains_discharge'
sys.path.insert(0, str(DISCHARGE_DIR))


# ============================================================================
# Task 1 -- variable composition of the chain-length distribution
# ============================================================================
def task1() -> pd.DataFrame:
    idx = read(WORK / "onsets_index.csv")
    dep = np.load(WORK / f"onset_depth_{CRIT_NAME}.npy")
    assert len(idx) == len(dep)
    nt = criterion_mask(idx.rename(columns={"target_station_id": "station"})
                        .assign(u_norm=idx.u_norm), CRIT_SPEC)
    assert int(nt.sum()) == 10432, int(nt.sum())

    df = idx.assign(depth=dep, eligible=nt)
    elig = df[df.eligible]
    n_ge2_total = int((elig.depth >= 2).sum())
    assert n_ge2_total == 556, n_ge2_total

    rows = []
    for v, g in elig.groupby("variable"):
        n_e = len(g)
        n1, n2, n3, n4 = [int((g.depth >= k).sum()) for k in (1, 2, 3, 4)]
        share_of_2link = n2 / n_ge2_total
        share_of_eligible = n_e / len(elig)
        rows.append(dict(
            variable=v, n_eligible=n_e, n_depth_ge1=n1, n_depth_ge2=n2,
            n_depth_ge3=n3, n_depth_ge4=n4,
            share_of_556_two_link_chains=share_of_2link,
            share_of_eligible_onsets=share_of_eligible,
            enrichment_ratio=share_of_2link / share_of_eligible if share_of_eligible else np.nan,
        ))
    table = pd.DataFrame(rows).sort_values("n_eligible", ascending=False)
    table.to_csv(OUT / "followup_t2_composition.csv", index=False)
    return table


# ============================================================================
# Task 2 -- N1 primary null, DO vs non-DO, 500 permutations
# ============================================================================
def build_active(ev: pd.DataFrame):
    cache = WORK / "active.npz"
    z = np.load(cache, allow_pickle=True)
    t0 = ev.attrs["t0"]
    grid = t0 + pd.to_timedelta(np.arange(N_STEPS) * DELTA_T_H, unit="h")
    month = grid.month.to_numpy().astype(np.int8)
    return z["active"], {int(s): i for i, s in enumerate(z["stations"])}, month


class N1:
    """Verbatim from chains/02_null_permutations.py."""
    name = "N1_month_stratified"

    def __init__(self, ev, active, pos, month, rng):
        self.rng = rng
        self.n = len(ev)
        st = ev.station.to_numpy()
        sp = ev.step.to_numpy()
        mo = month[sp]
        key = pd.DataFrame({"g": ev.attrs["grp"], "m": mo, "s": st})
        self.tasks = []
        self.pool = {}
        for (g, m), idx in key.groupby(["g", "m"]).groups.items():
            rows = np.asarray(idx, dtype=np.int64)
            s = int(st[rows[0]])
            k = (s, int(m))
            if k not in self.pool:
                cand = np.flatnonzero(active[pos[s]] & (month == m))
                if len(cand) == 0:
                    cand = np.flatnonzero(month == m)
                self.pool[k] = cand.astype(np.int32)
            self.tasks.append((rows, self.pool[k]))

    def draw(self):
        out = np.empty(self.n, dtype=np.int64)
        rng = self.rng
        for rows, cand in self.tasks:
            k = len(rows)
            if k == 1:
                out[rows[0]] = cand[rng.integers(0, len(cand))]
                continue
            if k >= len(cand):
                out[rows] = rng.permutation(cand)[:k] if k <= len(cand) else \
                    rng.choice(cand, k, replace=True)
                continue
            for _ in range(4):
                pick = cand[rng.integers(0, len(cand), k)]
                if len(np.unique(pick)) == k:
                    break
            else:
                pick = rng.choice(cand, k, replace=False)
            out[rows] = pick
        return out


def per_sec(sec_idx, mask, n_sections):
    return np.bincount(sec_idx[mask], minlength=n_sections).astype(float)


def task2_n1() -> pd.DataFrame:
    ev = load_onsets()
    edges = load_edges()
    g = ChainGraph(ev, edges)
    ev.attrs["grp"] = g.grp
    active, pos, month = build_active(ev)
    steps = ev.step.to_numpy()
    order0 = g.sort_perm(steps)
    nt = criterion_mask(ev, CRIT_SPEC)

    sections = np.array(sorted(ev.station.unique()))
    sec_pos = {int(s): i for i, s in enumerate(sections)}
    sec_idx = np.array([sec_pos[int(s)] for s in ev.station])

    is_do = (ev.variable.to_numpy() == "DO")
    groups = [("DO", is_do), ("non_DO", ~is_do)]

    dep_obs = g.depths(steps, nt, order=order0)
    assert (dep_obs >= 2).sum() == 556

    rng = np.random.default_rng(NULL_SEED)
    gen = N1(ev, active, pos, month, rng)
    log(f"[T2.2] N1 built; {len(gen.tasks):,} (section,variable,month) tasks")

    acc = {gn: np.zeros(len(sections)) for gn, _ in groups}
    t0 = time.time()
    for p in range(N_PERM):
        s = gen.draw()
        o = g.sort_perm(s)
        d = g.depths(s, nt, order=o)
        hit = d >= 2
        for gn, gm in groups:
            acc[gn] += per_sec(sec_idx, hit & gm, len(sections))
        if (p + 1) % 100 == 0:
            log(f"  N1 {p + 1}/{N_PERM} ({(time.time() - t0) / (p + 1):.2f} s/perm)")
    for gn in acc:
        acc[gn] /= N_PERM
    log(f"[T2.2] N1 done in {(time.time() - t0) / 60:.1f} min")

    boot = ClusterBoot(sections, b=B_BOOT, seed=SEED)
    rows = []
    for gn, gm in groups:
        D = per_sec(sec_idx, nt & gm, len(sections))
        N = per_sec(sec_idx, (dep_obs >= 2) & gm, len(sections))
        M = acc[gn]
        k = D > 0
        s_, d_, n_, m_ = sections[k], D[k], N[k], M[k]
        o_est, o_lo, o_hi, ns = boot.ratio(s_, n_, d_)
        nl, nl_lo, nl_hi, _ = boot.ratio(s_, m_, d_)
        x, x_lo, x_hi, _ = boot.ratio(s_, n_ - m_, d_)
        rows.append(dict(
            generator="N1_month_stratified", group=gn, n_sections=int(ns),
            n_eligible=int(d_.sum()), n_chain_ge2=int(n_.sum()),
            null_n_chain_ge2=float(m_.sum()),
            p2_obs=o_est, p2_obs_lo=o_lo, p2_obs_hi=o_hi,
            p2_null=nl, p2_null_lo=nl_lo, p2_null_hi=nl_hi,
            excess=x, excess_lo=x_lo, excess_hi=x_hi,
            excess_verdict=verdict(x, x_lo, x_hi),
            ratio_obs_over_null=o_est / nl if nl else np.nan))
        log(f"  [T2.2] {gn:8s} p2_obs={o_est:.4f} p2_null={nl:.4f} "
            f"excess={x:+.4f} [{x_lo:+.4f},{x_hi:+.4f}] {verdict(x, x_lo, x_hi)}")
    return pd.DataFrame(rows)


# ============================================================================
# Task 3 -- discharge-matched generator (arm q), DO vs non-DO, 500 permutations
# ============================================================================
def task3_discharge() -> pd.DataFrame:
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "discharge_null", DISCHARGE_DIR / "02_discharge_conditioned_null.py")
    dn = importlib.util.module_from_spec(spec)
    sys.modules["discharge_null"] = dn
    # module-level code reads sys.argv; called with none of ours, so it
    # defaults to KEY="q", N_PERM=500, matching what this task needs.
    old_argv = sys.argv[:]
    sys.argv = [old_argv[0]]
    try:
        spec.loader.exec_module(dn)
    finally:
        sys.argv = old_argv
    log("[T2.3] chains_discharge/02_discharge_conditioned_null.py imported "
        f"(KEY={dn.KEY!r}, N_PERM={dn.N_PERM})")

    WIN_STEPS = dn.WIN_STEPS
    T0 = dn.T0

    grid = T0 + pd.to_timedelta(np.arange(N_STEPS) * DELTA_T_H, unit="h")
    month = pd.DatetimeIndex(grid).month.to_numpy().astype(np.int8)

    zq = np.load(dn.WORK / "discharge.npz", allow_pickle=True)
    Q_all = zq["discharge"]
    q_sections = zq["sections"].astype(int)
    q_lo, q_hi = int(zq["step_lo"]), int(zq["step_hi"])
    lo, hi = q_lo + WIN_STEPS - 1, q_hi
    sections_all = q_sections

    RQ_all = dn.window_mean(Q_all, WIN_STEPS)
    inwin = np.zeros(N_STEPS, bool)
    inwin[lo:hi + 1] = True
    sec_ok = np.isfinite(RQ_all[inwin]).all(axis=0)
    ok_sections = set(int(s) for s in sections_all[sec_ok])
    inwin &= np.isfinite(RQ_all[:, sec_ok]).all(axis=1)
    log(f"[T2.3] usable steps [{lo},{hi}] = {int(inwin.sum()):,} of {hi - lo + 1:,}")

    ev_all = load_onsets()
    edges = load_edges()
    keep = inwin[ev_all.step.to_numpy()] & ev_all.station.isin(ok_sections).to_numpy()
    ev = ev_all[keep].reset_index(drop=True)
    log(f"[T2.3] onsets in discharge window: {len(ev):,} of {len(ev_all):,} "
        f"({len(ev) / len(ev_all):.1%})")

    g = ChainGraph(ev, edges)
    steps = ev.step.to_numpy()
    order0 = g.sort_perm(steps)
    sections = np.array(sorted(ev.station.unique()))
    sec_pos = {int(s): i for i, s in enumerate(sections)}
    sec_idx = np.array([sec_pos[int(s)] for s in ev.station])
    colmap = {int(s): i for i, s in enumerate(sections_all)}
    cidx = np.array([colmap[int(s)] for s in sections])

    RQ = RQ_all[:, cidx]
    terq = dn.terciles(RQ, inwin, month)
    q_onset = terq[steps, sec_idx]
    assert (q_onset >= 0).all()

    nt = criterion_mask(ev, CRIT_SPEC)
    dep_obs = g.depths(steps, nt, order=order0, window=WIN_ADMISSIBLE)
    c = depth_counts(dep_obs, nt)
    log(f"[T2.3] observed (discharge-window population) eligible {c['n_eligible']:,} "
        f">=2 {c['n_depth_ge_2']:,} p2 {c['p2']:.4f} "
        f"(internal to this arm; NOT the published 10,432 / 556)")

    za = np.load(dn.CHAINS / "work" / "active.npz", allow_pickle=True)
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

    mo = month[steps]
    rng = np.random.default_rng(NULL_SEED)
    ZERO = np.zeros(len(ev), np.int8) - 1
    stn = ev.station.to_numpy()
    specs = [
        ("Q1_month_stratified", [("A", ZERO)]),
        ("Q2_month_x_discharge", [("Q", q_onset), ("A", ZERO)]),
    ]
    gens = [dn.Gen(n, len(ev), g.grp, stn, mo, lv, pools, rng) for n, lv in specs]

    is_do = (ev.variable.to_numpy() == "DO")
    groups = [("DO", is_do), ("non_DO", ~is_do)]

    acc = {(gen.name, gn): np.zeros(len(sections)) for gen in gens for gn, _ in groups}
    for gen in gens:
        t0 = time.time()
        for p in range(N_PERM):
            s = gen.draw(steps)
            o = g.sort_perm(s)
            d = g.depths(s, nt, order=o, window=WIN_ADMISSIBLE)
            hit = d >= 2
            for gn, gm in groups:
                acc[(gen.name, gn)] += per_sec(sec_idx, hit & gm, len(sections))
            if (p + 1) % 100 == 0:
                log(f"  [T2.3] {gen.name} {p + 1}/{N_PERM} "
                    f"({(time.time() - t0) / (p + 1):.2f} s/perm)")
        log(f"  [T2.3] {gen.name} done in {(time.time() - t0) / 60:.1f} min")
    for k in acc:
        acc[k] /= N_PERM

    boot = ClusterBoot(sections, b=B_BOOT, seed=SEED)
    rows = []
    for gen in gens:
        for gn, gm in groups:
            D = per_sec(sec_idx, nt & gm, len(sections))
            N = per_sec(sec_idx, (dep_obs >= 2) & gm, len(sections))
            M = acc[(gen.name, gn)]
            k = D > 0
            s_, d_, n_, m_ = sections[k], D[k], N[k], M[k]
            o_est, o_lo, o_hi, ns = boot.ratio(s_, n_, d_)
            nl, nl_lo, nl_hi, _ = boot.ratio(s_, m_, d_)
            x, x_lo, x_hi, _ = boot.ratio(s_, n_ - m_, d_)
            rows.append(dict(
                generator=gen.name, group=gn, n_sections=int(ns),
                n_eligible=int(d_.sum()), n_chain_ge2=int(n_.sum()),
                null_n_chain_ge2=float(m_.sum()),
                p2_obs=o_est, p2_obs_lo=o_lo, p2_obs_hi=o_hi,
                p2_null=nl, p2_null_lo=nl_lo, p2_null_hi=nl_hi,
                excess=x, excess_lo=x_lo, excess_hi=x_hi,
                excess_verdict=verdict(x, x_lo, x_hi),
                ratio_obs_over_null=o_est / nl if nl else np.nan))
            log(f"  [T2.3] {gen.name:24s} {gn:8s} p2_obs={o_est:.4f} "
                f"p2_null={nl:.4f} excess={x:+.4f} [{x_lo:+.4f},{x_hi:+.4f}] "
                f"{verdict(x, x_lo, x_hi)}")
    return pd.DataFrame(rows)


# ============================================================================
# Task 4 -- admissible minus backward (WIN_FUTURE) window contrast, DO vs non-DO
# full published population, no permutation
# ============================================================================
def task4_window_contrast() -> pd.DataFrame:
    ev = load_onsets()
    edges = load_edges()
    g = ChainGraph(ev, edges)
    steps = ev.step.to_numpy()
    order = g.sort_perm(steps)
    nt = criterion_mask(ev, CRIT_SPEC)

    dep_admissible = np.load(WORK / f"onset_depth_{CRIT_NAME}.npy")
    dep_future = g.depths(steps, nt, order=order, window=WIN_FUTURE)

    sections = np.array(sorted(ev.station.unique()))
    sec_pos = {int(s): i for i, s in enumerate(sections)}
    sec_idx = np.array([sec_pos[int(s)] for s in ev.station])
    is_do = (ev.variable.to_numpy() == "DO")
    groups = [("all", np.ones(len(ev), bool)), ("DO", is_do), ("non_DO", ~is_do)]

    boot = ClusterBoot(sections, b=B_BOOT, seed=SEED)
    rows = []
    for lv in (1, 2):
        for gn, gm in groups:
            D = per_sec(sec_idx, nt & gm, len(sections))
            N = per_sec(sec_idx, (dep_admissible >= lv) & gm, len(sections))
            P = per_sec(sec_idx, (dep_future >= lv) & gm, len(sections))
            k = D > 0
            s_, d_, n_, p_ = sections[k], D[k], N[k], P[k]
            a_est, a_lo, a_hi, ns = boot.ratio(s_, n_, d_)
            p_est, p_lo, p_hi, _ = boot.ratio(s_, p_, d_)
            x_est, x_lo, x_hi, _ = boot.ratio(s_, n_ - p_, d_)
            rows.append(dict(
                depth_level=lv, group=gn, n_sections=int(ns), n_eligible=int(d_.sum()),
                n_admissible=int(n_.sum()), n_backward=int(p_.sum()),
                p_admissible=a_est, p_admissible_lo=a_lo, p_admissible_hi=a_hi,
                p_backward=p_est, p_backward_lo=p_lo, p_backward_hi=p_hi,
                difference=x_est, difference_lo=x_lo, difference_hi=x_hi,
                verdict=verdict(x_est, x_lo, x_hi)))
            log(f"  [T2.4] level={lv} {gn:8s} admissible={a_est:.4f} "
                f"backward={p_est:.4f} diff={x_est:+.4f} [{x_lo:+.4f},{x_hi:+.4f}] "
                f"{verdict(x_est, x_lo, x_hi)}")
    return pd.DataFrame(rows)


# ============================================================================
def main() -> None:
    t_all = time.time()
    log("=== Follow-up Task 2 ===")

    comp = task1()
    log(f"[T2.1] composition table written, {len(comp)} variables")

    n1 = task2_n1()
    disc = task3_discharge()
    both = pd.concat([n1, disc], ignore_index=True)
    both.to_csv(OUT / "followup_t2_do_vs_nondo.csv", index=False)

    win = task4_window_contrast()
    win.to_csv(OUT / "followup_t2_window_contrast.csv", index=False)

    # ---------------------------------------------------------------- summary
    lines = []
    P = lines.append
    P("# Follow-up Task 2 — variable composition of forward chains and chain excess without DO")
    P("")
    P("Criterion C1 (`dominant_source == \"upstream\"`), 10,432 eligible onsets. Frozen chain "
      "graph and depth arrays from `01_build_observed_chains.py`; no retraining or re-inference.")
    P("")
    P("## 1. Composition table (C1, 556 two-link chains)")
    P("")
    P("| variable | eligible | >=1 link | >=2 links | >=3 links | >=4 links | "
      "share of 556 | share of eligible | enrichment |")
    P("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in comp.iterrows():
        P(f"| {r.variable} | {r.n_eligible:,} | {r.n_depth_ge1:,} | {r.n_depth_ge2:,} | "
          f"{r.n_depth_ge3:,} | {r.n_depth_ge4:,} | {r.share_of_556_two_link_chains:.4f} | "
          f"{r.share_of_eligible_onsets:.4f} | {r.enrichment_ratio:.2f}x |")
    P("")

    P("## 2. DO vs non-DO excess over the primary (N1) and discharge-matched (Q2) nulls")
    P("")
    P("N1: full published population (10,432 eligible), 500 permutations, seed 20260814, "
      "bit-identical draws to `chains/02_null_permutations.py`. Discharge arm: the 2021-2024 "
      "discharge-covered subperiod only (10,258 eligible under C1 in this arm, not the "
      "published 10,432); comparisons are internal to the arm, as "
      "`chains_discharge/02_discharge_conditioned_null.py` itself states.")
    P("")
    P("| generator | group | eligible | p2 obs | p2 null | excess | 95% CI | verdict |")
    P("|---|---|---:|---:|---:|---:|---|---|")
    for _, r in both.iterrows():
        P(f"| {r.generator} | {r.group} | {r.n_eligible:,} | {r.p2_obs:.4f} | "
          f"{r.p2_null:.4f} | {r.excess:+.4f} | [{r.excess_lo:+.4f}, {r.excess_hi:+.4f}] | "
          f"{r.excess_verdict} |")
    P("")

    P("## 3. Admissible-minus-backward window contrast, DO vs non-DO (full population)")
    P("")
    P("| depth level | group | eligible | p(admissible) | p(backward) | difference | "
      "95% CI | verdict |")
    P("|---|---|---:|---:|---:|---:|---|---|")
    for _, r in win.iterrows():
        P(f"| >={r.depth_level} | {r.group} | {r.n_eligible:,} | {r.p_admissible:.4f} | "
          f"{r.p_backward:.4f} | {r.difference:+.4f} | "
          f"[{r.difference_lo:+.4f}, {r.difference_hi:+.4f}] | {r.verdict} |")
    P("")

    n1_nondo = n1[n1.group == "non_DO"].iloc[0]
    disc_nondo = disc[(disc.group == "non_DO") & (disc.generator == "Q2_month_x_discharge")].iloc[0]
    win_nondo_l2 = win[(win.group == "non_DO") & (win.depth_level == 2)].iloc[0]
    P("## Verdict")
    P("")
    holds_n1 = n1_nondo.excess_verdict == "PASS"
    holds_disc = disc_nondo.excess_verdict == "PASS"
    holds_win = win_nondo_l2.verdict == "PASS"
    P(f"Among non-DO onsets alone, the forward chain excess over the primary N1 null is "
      f"{'resolved' if holds_n1 else n1_nondo.excess_verdict} at {n1_nondo.excess:+.4f} "
      f"[{n1_nondo.excess_lo:+.4f}, {n1_nondo.excess_hi:+.4f}]; under the discharge-matched "
      f"generator (internal to its 2021-2024 subperiod) it is "
      f"{'resolved' if holds_disc else disc_nondo.excess_verdict} at {disc_nondo.excess:+.4f} "
      f"[{disc_nondo.excess_lo:+.4f}, {disc_nondo.excess_hi:+.4f}]; and the admissible-window "
      f"advantage over the backward window at depth>=2 is "
      f"{'resolved' if holds_win else win_nondo_l2.verdict} at {win_nondo_l2.difference:+.4f} "
      f"[{win_nondo_l2.difference_lo:+.4f}, {win_nondo_l2.difference_hi:+.4f}] — so the forward "
      f"excess {'does' if (holds_n1 and holds_win) else 'does not uniformly'} hold among "
      f"non-DO onsets on its own.")
    (OUT / "followup_t2_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    log(f"=== total {(time.time() - t_all) / 60:.1f} min ===")


if __name__ == "__main__":
    main()
