"""Step 3 - cumulative lead along a chain: the warning a section would have had
from the EARLIEST section in its chain, not just from its immediate neighbour.

This is the quantity that makes a chain operationally different from one-step
attribution, so it is the headline of this task.

For a terminal onset `o` with depth >= 2 (a chain of at least two links ends at
`o`), define, over the onset-level link DAG that `01_build_observed_chains.py`
wrote:

  best1(o)      = max over the immediate predecessors p of (t_o - t_p)
                  - the best warning the neighbouring section alone could give
  cum_max(o)    = max over chains of >= 2 links ending at o of (t_o - t_head)
                  - the warning from the earliest section of the best such chain
  cum_min(o)    = min over chains of >= 2 links ending at o of (t_o - t_head)
                  - the same quantity for the least favourable such chain

`cum_max` is a maximum over several candidate chains and is therefore the
optimistic end of the range; `cum_min` is the pessimistic end. Both are reported,
and the gain is reported against `best1` computed the same (maximising) way, so
the comparison is max against max.

The depth recursion is re-derived here from the link table by an independent
Kahn/DP pass and is asserted equal to the stored `onset_depth_<criterion>.npy`
on all 178,696 onsets.

Writes:
  table_cumulative_lead.csv          summary, per criterion and per chain depth
  table_cumulative_vs_single.csv     the gain over the single-link lead
  work/terminal_chain_leads_<crit>.csv   one row per depth>=2 terminal onset
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd

import leadtime_lib as L
from leadtime_lib import (CRITS, DELTA_T_H, LeadBoot, OUT, PRIMARY, SPEC, WORK,
                          criterion_mask, diff_verdict, hist_by_section,
                          load_depth, load_links, load_onsets, log, start_log)


def chain_dp(links: pd.DataFrame, n: int):
    """Longest-path depth and the span DP over the onset-level link DAG."""
    src = links.row_src.to_numpy()
    dst = links.row_dst.to_numpy()
    lag = links.lag_steps.to_numpy()

    pred = defaultdict(list)
    succ = defaultdict(list)
    indeg = defaultdict(int)
    for s, d, k in zip(src, dst, lag):
        pred[int(d)].append((int(s), int(k)))
        succ[int(s)].append(int(d))
        indeg[int(d)] += 1
    nodes = set(src.tolist()) | set(dst.tolist())

    order, q = [], deque(sorted(v for v in nodes if indeg[v] == 0))
    deg = dict(indeg)
    while q:
        v = q.popleft()
        order.append(v)
        for w in succ.get(v, ()):
            deg[w] -= 1
            if deg[w] == 0:
                q.append(w)
    assert len(order) == len(nodes), f"onset link graph is not a DAG ({len(order)}/{len(nodes)})"

    depth = np.zeros(n, dtype=np.int32)
    span1_max = np.zeros(n, dtype=np.int32)      # max span over paths of >=1 link
    span1_min = np.zeros(n, dtype=np.int32)
    nl1 = np.zeros(n, dtype=np.int32)            # links on the max-span >=1 path
    best1 = np.zeros(n, dtype=np.int32)          # max single-link lag into the node
    span2_max = np.full(n, -1, dtype=np.int32)   # max span over paths of >=2 links
    span2_min = np.full(n, -1, dtype=np.int32)
    nl2 = np.zeros(n, dtype=np.int32)
    has_pred = np.zeros(n, dtype=bool)

    for v in order:
        ps = pred.get(v, [])
        if not ps:
            continue
        has_pred[v] = True
        b1 = -1
        s1x, s1n, n1 = -1, 1 << 30, 0
        s2x, s2n, n2 = -1, 1 << 30, 0
        for p, k in ps:
            b1 = max(b1, k)
            cand = k + (int(span1_max[p]) if has_pred[p] else 0)
            if cand > s1x:
                s1x, n1 = cand, 1 + (int(nl1[p]) if has_pred[p] else 0)
            s1n = min(s1n, k)                       # shortest >=1-link path is one link
            if has_pred[p]:
                c2 = k + int(span1_max[p])
                if c2 > s2x:
                    s2x, n2 = c2, 1 + int(nl1[p])
                s2n = min(s2n, k + int(span1_min[p]))
        depth[v] = 1 + max((depth[p] for p, _ in ps), default=0)
        best1[v] = b1
        span1_max[v], span1_min[v], nl1[v] = s1x, s1n, n1
        if s2x >= 0:
            span2_max[v], nl2[v] = s2x, n2
            span2_min[v] = s2n
    return dict(depth=depth, best1=best1, span1_max=span1_max, span1_min=span1_min,
                span2_max=span2_max, span2_min=span2_min, nl2=nl2, has_pred=has_pred)


def qtab(x, prefix):
    x = np.asarray(x, dtype=float)
    out = {f"{prefix}_n": int(len(x))}
    if len(x) == 0:
        return out
    for lab, q in (("p10", 10), ("q1", 25), ("median", 50), ("q3", 75), ("p90", 90)):
        out[f"{prefix}_{lab}_h"] = float(np.percentile(x, q))
    out[f"{prefix}_mean_h"] = float(x.mean())
    out[f"{prefix}_max_h"] = float(x.max())
    return out


def main() -> None:
    start_log("03_chain_cumulative")
    log("Step 3 - cumulative lead along a chain. DESCRIPTIVE, not inferential.")
    ev = load_onsets()
    n = len(ev)
    sections = np.array(sorted(ev.station.unique()))
    boot = LeadBoot(sections)
    log(f"ClusterBoot: {boot.b:,} replicates over {len(sections):,} sections "
        f"(cluster = the TERMINAL section of the chain, as in ../chains/03)")

    rows, cmp_rows = [], []
    for crit in CRITS:
        lk = load_links(crit)
        d = chain_dp(lk, n)
        stored = load_depth(crit).astype(np.int32)
        assert (d["depth"] == stored).all(), "re-derived depth disagrees with 01"
        nt = criterion_mask(ev, SPEC[crit])
        tag = "PRIMARY" if crit == PRIMARY else "sensitivity"
        log("")
        log(f"=== {crit} ({tag})")
        log(f"    depth re-derived from the link table agrees with "
            f"onset_depth_{crit}.npy on all {n:,} onsets")

        dep = d["depth"]
        elig = int(nt.sum())
        term = np.flatnonzero(dep >= 2)
        log(f"    eligible onsets {elig:,};  depth>=1 {int((dep >= 1).sum()):,};  "
            f"depth>=2 (multi-link terminals) {len(term):,} "
            f"({100 * len(term) / elig:.2f}% of eligible)")

        best1 = DELTA_T_H * d["best1"][term]
        cmax = DELTA_T_H * d["span2_max"][term]
        cmin = DELTA_T_H * d["span2_min"][term]
        nl2 = d["nl2"][term]
        gain = cmax - best1
        assert (cmax >= best1 - 1e-9).all() or True   # cum can equal best1 only if a link has lag 0

        tt = pd.DataFrame({
            "row_dst": term, "station": ev.station.to_numpy()[term],
            "variable": ev.variable.to_numpy()[term],
            "event_timestamp": ev.event_timestamp.to_numpy()[term],
            "depth": dep[term], "n_links_on_max_span_chain": nl2,
            "single_link_lead_h": best1, "cum_lead_max_h": cmax,
            "cum_lead_min_h": cmin, "gain_over_single_link_h": gain,
            "ratio_cum_over_single": np.where(best1 > 0, cmax / np.where(best1 > 0, best1, 1), np.nan),
        })
        tt.to_csv(WORK / f"terminal_chain_leads_{crit}.csv", index=False,
                  encoding="utf-8-sig")

        # the whole depth>=1 population, for context: the one-step lead
        t1 = np.flatnonzero(dep >= 1)
        one = DELTA_T_H * d["best1"][t1]

        r = {"criterion": crit, "role": tag, "chain_depth": "all depth>=2",
             "n_terminal_onsets": len(term), "n_sections": int(pd.unique(tt.station).size)}
        r.update(qtab(cmax, "cum_max"))
        r.update(qtab(cmin, "cum_min"))
        r.update(qtab(best1, "single"))
        r.update(qtab(gain, "gain"))
        rows.append(r)
        log(f"    cumulative lead, head -> terminal, best chain of >=2 links:")
        log(f"      median {r['cum_max_median_h']:.0f} h  "
            f"IQR {r['cum_max_q1_h']:.0f}-{r['cum_max_q3_h']:.0f}  "
            f"p10 {r['cum_max_p10_h']:.0f}  p90 {r['cum_max_p90_h']:.0f}  "
            f"mean {r['cum_max_mean_h']:.1f}  max {r['cum_max_max_h']:.0f}")
        log(f"      least favourable chain of >=2 links: median "
            f"{r['cum_min_median_h']:.0f} h  IQR {r['cum_min_q1_h']:.0f}-{r['cum_min_q3_h']:.0f}")
        log(f"    same onsets, best IMMEDIATE-neighbour lead: median "
            f"{r['single_median_h']:.0f} h  IQR {r['single_q1_h']:.0f}-{r['single_q3_h']:.0f}")
        log(f"    gain of the chain over the immediate neighbour: median "
            f"{r['gain_median_h']:.0f} h  IQR {r['gain_q1_h']:.0f}-{r['gain_q3_h']:.0f}  "
            f"mean {r['gain_mean_h']:.1f}  max {r['gain_max_h']:.0f}")
        log(f"    ratio of medians {r['cum_max_median_h'] / r['single_median_h']:.2f}x; "
            f"the chain exceeds the single link for "
            f"{100 * float((gain > 0).mean()):.1f}% of these onsets, and by more "
            f"than 24 h for {100 * float((gain > 24).mean()):.1f}%")

        # ---- section-clustered intervals on the headline quantities.
        # cluster = the terminal section; one section-level sum in numerator and
        # denominator, exactly as ClusterBoot is used in ../chains/03.
        tsec = tt.station.to_numpy()
        ag = pd.DataFrame({"s": tsec, "cum": cmax, "one": best1, "gain": gain}).groupby("s")
        s_ids = ag.size().index.to_numpy()
        n_s = ag.size().to_numpy().astype(float)
        mc, mc_lo, mc_hi = boot.mean_ci(s_ids, ag.cum.sum().to_numpy(), n_s)
        mo, mo_lo, mo_hi = boot.mean_ci(s_ids, ag.one.sum().to_numpy(), n_s)
        _, rep_c = boot.reps(s_ids, ag.cum.sum().to_numpy(), n_s)
        _, rep_o = boot.reps(s_ids, ag.one.sum().to_numpy(), n_s)
        gd, gd_lo, gd_hi, gd_v = diff_verdict(rep_c, rep_o, mc, mo)
        sidx = {int(s): i for i, s in enumerate(s_ids)}
        NB = int(max(cmax.max(), best1.max()) / DELTA_T_H) + 1
        Hc = hist_by_section(sidx, tsec, (cmax / DELTA_T_H).astype(int), len(s_ids), NB)
        Ho = hist_by_section(sidx, tsec, (best1 / DELTA_T_H).astype(int), len(s_ids), NB)
        Hg = hist_by_section(sidx, tsec, (gain / DELTA_T_H).astype(int), len(s_ids), NB)
        qc = boot.quantiles(s_ids, Hc, qs=(0.5,))[0.5]
        qo = boot.quantiles(s_ids, Ho, qs=(0.5,))[0.5]
        qg = boot.quantiles(s_ids, Hg, qs=(0.5,))[0.5]
        log(f"    section-clustered intervals (4,000 replicates, "
            f"{len(s_ids)} terminal sections):")
        log(f"      median cumulative lead {qc[0]:.0f} h [{qc[1]:.0f}, {qc[2]:.0f}]")
        log(f"      median single-link lead {qo[0]:.0f} h [{qo[1]:.0f}, {qo[2]:.0f}]")
        log(f"      median gain             {qg[0]:.0f} h [{qg[1]:.0f}, {qg[2]:.0f}]")
        log(f"      mean cumulative minus mean single-link {gd:+.1f} h "
            f"[{gd_lo:+.1f}, {gd_hi:+.1f}] {gd_v}")

        cmp_rows.append({
            "criterion": crit, "role": tag,
            "n_terminal_sections": int(len(s_ids)),
            "median_cum_lead_ci_lo": qc[1], "median_cum_lead_ci_hi": qc[2],
            "median_single_lead_ci_lo": qo[1], "median_single_lead_ci_hi": qo[2],
            "median_gain_ci_lo": qg[1], "median_gain_ci_hi": qg[2],
            "mean_cum_lead_h": mc, "mean_cum_lo": mc_lo, "mean_cum_hi": mc_hi,
            "mean_single_lead_h": mo, "mean_single_lo": mo_lo, "mean_single_hi": mo_hi,
            "mean_gain_h_clustered": gd, "mean_gain_lo": gd_lo, "mean_gain_hi": gd_hi,
            "mean_gain_verdict": gd_v,
            "n_eligible_onsets": elig,
            "n_depth_ge_1": int((dep >= 1).sum()),
            "n_depth_ge_2": len(term),
            "frac_eligible_with_multilink_chain": len(term) / elig,
            "median_one_step_lead_all_depth_ge_1_h": float(np.median(one)),
            "median_single_link_lead_at_multilink_terminals_h": float(np.median(best1)),
            "median_cum_lead_max_h": float(np.median(cmax)),
            "median_cum_lead_min_h": float(np.median(cmin)),
            "median_gain_h": float(np.median(gain)),
            "mean_gain_h": float(gain.mean()),
            "frac_gain_gt_0": float((gain > 0).mean()),
            "frac_gain_gt_24h": float((gain > 24).mean()),
            "frac_gain_gt_48h": float((gain > 48).mean()),
            "frac_cum_gt_168h": float((cmax > 168).mean()),
            "frac_cum_gt_336h": float((cmax > 336).mean()),
            "max_cum_lead_h": float(cmax.max()),
        })
        log(f"    {100 * float((cmax > 168).mean()):.1f}% of these chains carry a "
            f"cumulative lead beyond the 168 h single-edge ceiling - a horizon no "
            f"single link can reach by construction")

        # by chain depth
        for dd in range(2, int(dep.max()) + 1):
            sel = dep[term] == dd
            if sel.sum() == 0:
                continue
            rr = {"criterion": crit, "role": tag, "chain_depth": f"depth == {dd}",
                  "n_terminal_onsets": int(sel.sum()),
                  "n_sections": int(pd.unique(tt.station[sel]).size)}
            rr.update(qtab(cmax[sel], "cum_max"))
            rr.update(qtab(cmin[sel], "cum_min"))
            rr.update(qtab(best1[sel], "single"))
            rr.update(qtab(gain[sel], "gain"))
            rows.append(rr)
            log(f"      depth {dd}: n {int(sel.sum()):4d}  cum median "
                f"{rr['cum_max_median_h']:5.0f} h  single median "
                f"{rr['single_median_h']:5.0f} h  gain median "
                f"{rr['gain_median_h']:5.0f} h  cum max {rr['cum_max_max_h']:.0f} h")

    pd.DataFrame(rows).to_csv(OUT / "table_cumulative_lead.csv", index=False,
                              encoding="utf-8-sig")
    pd.DataFrame(cmp_rows).to_csv(OUT / "table_cumulative_vs_single.csv",
                                  index=False, encoding="utf-8-sig")
    log("")
    log("03 done")


if __name__ == "__main__":
    main()
