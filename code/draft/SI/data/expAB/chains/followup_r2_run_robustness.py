r"""Run-to-run robustness of the two chain results (criterion C1):
  (1) excess of chains ending at an onset (depth >= 2) over the primary
      within-site, calendar-month time shuffle (N1, 500 permutations);
  (2) admissible-minus-backward window contrast at depth >= 2.

Frozen inputs only. What changes across runs is which onsets are
upstream-dominant (link condition L1). Admissible edges, k_min, the event set,
same-variable pairing (L3) and the lag band (L4) are geometry or record
properties and do not depend on the run, so the chain graph is built once from
the baseline event table and only the eligibility mask is replaced by each
run's own `u_norm != 0 & dominant_source == "upstream"`.

N1 does not depend on the eligibility mask, so the same 500 permuted time
assignments (seed 20260814, bit-identical to the published run) are reused for
all eight runs; only the depth recursion is repeated per run. The baseline row
must reproduce the published p2 = 0.0533, excess +0.0144 [+0.0080, +0.0215] and
backward-window difference +0.0151 [+0.0096, +0.0215]; the script stops if it
does not.

Writes into this directory: followup_r2_per_run.csv,
followup_r2_dispersion.csv, followup_r2_SUMMARY.md
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from chains_lib import (ChainGraph, ClusterBoot, WIN_ADMISSIBLE, WIN_FUTURE, B_BOOT, SEED,
                        criterion_mask, load_edges, load_onsets, log, verdict)
from followup_t2_variable_composition import N1, build_active, per_sec

RUNS = ["baseline", "seed52", "seed62", "seed72", "sparse005", "sparse02", "temp03", "temp07"]
GROUPS = {"seed": RUNS[1:4], "parameter": RUNS[4:], "all": RUNS}
EVENTS = HERE.parent.parent / "robust8_refresh" / "per_run_events"
N_PERM = 500


def main() -> None:
    ev = load_onsets()
    edges = load_edges()
    g = ChainGraph(ev, edges)
    ev.attrs["grp"] = g.grp
    active, pos, month = build_active(ev)
    steps = ev.step.to_numpy()
    order0 = g.sort_perm(steps)
    sections = np.array(sorted(ev.station.unique()))
    sec_pos = {int(s): i for i, s in enumerate(sections)}
    sec_idx = np.array([sec_pos[int(s)] for s in ev.station])
    boot = ClusterBoot(sections, b=B_BOOT, seed=SEED)

    nt, dep_adm, dep_fut = {}, {}, {}
    for run in RUNS:
        d = pd.read_parquet(EVENTS / f"events_{run}.parquet",
                            columns=["event_id", "u_norm", "dominant_source"])
        d = d.set_index("event_id").reindex(ev.event_id)
        assert d.u_norm.notna().all(), f"{run}: event ids do not align"
        nt[run] = ((d.u_norm.to_numpy() != 0) & (d.dominant_source.to_numpy() == "upstream"))
        dep_adm[run] = g.depths(steps, nt[run], order=order0, window=WIN_ADMISSIBLE)
        dep_fut[run] = g.depths(steps, nt[run], order=order0, window=WIN_FUTURE)
        log(f"{run:10s} eligible {int(nt[run].sum()):6,}  chains>=2 {int((dep_adm[run] >= 2).sum()):4,}  "
            f"backward>=2 {int((dep_fut[run] >= 2).sum()):4,}")
    assert int(nt["baseline"].sum()) == 10432 and int((dep_adm["baseline"] >= 2).sum()) == 556

    rng = np.random.default_rng(20260814)
    gen = N1(ev, active, pos, month, rng)
    acc = {r: np.zeros(len(sections)) for r in RUNS}
    t0 = time.time()
    for p in range(N_PERM):
        s = gen.draw()
        o = g.sort_perm(s)
        for run in RUNS:
            d = g.depths(s, nt[run], order=o, window=WIN_ADMISSIBLE)
            acc[run] += per_sec(sec_idx, d >= 2, len(sections))
        if (p + 1) % 25 == 0:
            log(f"  perm {p + 1}/{N_PERM}  {(time.time() - t0) / 60:.1f} min elapsed")
    for r in acc:
        acc[r] /= N_PERM

    rows = []
    for run in RUNS:
        D = per_sec(sec_idx, nt[run], len(sections))
        N = per_sec(sec_idx, dep_adm[run] >= 2, len(sections))
        P = per_sec(sec_idx, dep_fut[run] >= 2, len(sections))
        M = acc[run]
        k = D > 0
        s_, d_, n_, m_, p_ = sections[k], D[k], N[k], M[k], P[k]
        o_est, _, _, ns = boot.ratio(s_, n_, d_)
        nl, _, _, _ = boot.ratio(s_, m_, d_)
        x, xlo, xhi, _ = boot.ratio(s_, n_ - m_, d_)
        b_est, _, _, _ = boot.ratio(s_, p_, d_)
        y, ylo, yhi, _ = boot.ratio(s_, n_ - p_, d_)
        rows.append(dict(run=run, n_sections=int(ns), n_eligible=int(d_.sum()),
                         n_chain_ge2=int(n_.sum()), p2_obs=o_est, p2_null=nl,
                         excess=x, excess_lo=xlo, excess_hi=xhi, excess_verdict=verdict(x, xlo, xhi),
                         p2_backward=b_est, fwd_minus_bwd=y, fwd_minus_bwd_lo=ylo,
                         fwd_minus_bwd_hi=yhi, fwd_minus_bwd_verdict=verdict(y, ylo, yhi)))
        log(f"{run:10s} p2 {o_est:.4f} null {nl:.4f} excess {x:+.4f} [{xlo:+.4f},{xhi:+.4f}] "
            f"{verdict(x, xlo, xhi)} | fwd-bwd {y:+.4f} [{ylo:+.4f},{yhi:+.4f}] {verdict(y, ylo, yhi)}")
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "followup_r2_per_run.csv", index=False)

    b = R[R.run == "baseline"].iloc[0]
    assert abs(b.excess - 0.0144) < 5e-5 and abs(b.fwd_minus_bwd - 0.0151) < 5e-5, \
        "baseline does not reproduce the published chain numbers"

    drows = []
    for q, col in (("p2 (fraction of eligible onsets ending a chain of >=2 links)", "p2_obs"),
                   ("Excess over N1 time shuffle", "excess"),
                   ("Admissible minus backward window", "fwd_minus_bwd")):
        for grp, members in GROUPS.items():
            v = R.loc[R.run.isin(members), col].to_numpy()
            drows.append(dict(quantity=q, group=grp, runs=len(v), baseline=b[col],
                              mean=v.mean(), sd=v.std(ddof=1), minimum=v.min(), maximum=v.max()))
    Dm = pd.DataFrame(drows)
    Dm.to_csv(HERE / "followup_r2_dispersion.csv", index=False)

    L = ["# Run-to-run robustness of the chain results (R2)", "",
         "Criterion C1 (upstream-dominant), each run on its own upstream-dominant onsets. Chain graph, "
         "admissible edges and the 500 N1 permutations are shared across runs; only the set of "
         "upstream-dominant onsets changes. Intervals are site-clustered 95% (4,000 replicates) "
         "within each run. Dispersion across runs is a standard deviation (ddof 1), not a "
         "confidence interval.", "",
         "| run | eligible | chains >=2 | p2 | null p2 | excess | 95% CI | verdict | fwd - bwd | 95% CI | verdict |",
         "|---|---:|---:|---:|---:|---:|---|---|---:|---|---|"]
    for _, r in R.iterrows():
        L.append(f"| {r.run} | {r.n_eligible:,} | {r.n_chain_ge2} | {r.p2_obs:.4f} | {r.p2_null:.4f} | "
                 f"{r.excess:+.4f} | [{r.excess_lo:+.4f}, {r.excess_hi:+.4f}] | {r.excess_verdict} | "
                 f"{r.fwd_minus_bwd:+.4f} | [{r.fwd_minus_bwd_lo:+.4f}, {r.fwd_minus_bwd_hi:+.4f}] | "
                 f"{r.fwd_minus_bwd_verdict} |")
    L += ["", "| Quantity | Group | Runs | Baseline | Mean across runs | s.d. | Min | Max |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for _, r in Dm.iterrows():
        L.append(f"| {r.quantity} | {r.group} | {r.runs} | {r.baseline:.4f} | {r['mean']:.4f} | "
                 f"{r.sd:.4f} | {r.minimum:.4f} | {r.maximum:.4f} |")
    L += ["", f"Excess interval excludes zero in {int((R.excess_verdict == 'PASS').sum())} of 8 runs; "
          f"forward-minus-backward interval excludes zero in "
          f"{int((R.fwd_minus_bwd_verdict == 'PASS').sum())} of 8 runs."]
    (HERE / "followup_r2_SUMMARY.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
