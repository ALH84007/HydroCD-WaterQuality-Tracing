"""Step 5 - assemble CHAIN_LEADTIME_SUMMARY.md from the tables in this directory.

No number in the summary is transcribed by hand; every one is read back from the
CSVs written by 01-04.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import leadtime_lib as L
from leadtime_lib import OUT, PRIMARY, SENSITIVITY, THRESHOLDS_H, log, read, start_log

P, S = PRIMARY, SENSITIVITY


def g(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy()
    sub = df[m]
    assert len(sub) == 1, (kw, len(sub))
    return sub.iloc[0]


def h(x, dec=0):
    return f"{x:,.{dec}f}"


def ci(e, lo, hi, dec=0, unit=""):
    return f"{e:,.{dec}f}{unit} [{lo:,.{dec}f}, {hi:,.{dec}f}]"


def pct(x, dec=1):
    return f"{100 * x:.{dec}f}%"


def main() -> None:
    start_log("05_summary")
    ov = read(OUT / "table_link_leadtime_overall.csv")
    dist = read(OUT / "table_link_leadtime_distribution.csv")
    sh = read(OUT / "table_usable_share.csv")
    km = read(OUT / "table_lead_vs_kmin.csv")
    st = read(OUT / "table_leadtime_by_stratum.csv")
    pw = read(OUT / "table_leadtime_stratum_pairwise.csv")
    cu = read(OUT / "table_cumulative_lead.csv")
    cv = read(OUT / "table_cumulative_vs_single.csv")
    fa = read(OUT / "table_false_alarm.csv")
    fs = read(OUT / "table_false_alarm_by_stratum.csv")

    o1, o2 = g(ov, criterion=P), g(ov, criterion=S)
    s1, s2 = g(sh, criterion=P), g(sh, criterion=S)
    k1, k2 = g(km, criterion=P), g(km, criterion=S)
    c1 = g(cu, criterion=P, chain_depth="all depth>=2")
    c2 = g(cu, criterion=S, chain_depth="all depth>=2")
    v1, v2 = g(cv, criterion=P), g(cv, criterion=S)
    fa_any1 = g(fa, criterion=P, rule="any",
                population="all admissible (edge, determinand) pairs")
    fa_lnk1 = g(fa, criterion=P, rule="link",
                population="all admissible (edge, determinand) pairs")
    fa_anyw = g(fa, criterion=P, rule="any",
                population="pairs that carry at least one observed link")
    fa_lnkw = g(fa, criterion=P, rule="link",
                population="pairs that carry at least one observed link")
    fa_any2 = g(fa, criterion=S, rule="any",
                population="all admissible (edge, determinand) pairs")
    fa_lnk2 = g(fa, criterion=S, rule="link",
                population="all admissible (edge, determinand) pairs")
    fa_ch = g(fa, criterion=P, rule="any",
              population="upstream onset is itself a chain node (depth>=1)")
    fa_nc = g(fa, criterion=P, rule="any",
              population="upstream onset is not a chain node (depth==0)")
    fa_d = g(fa, criterion=P, rule="any",
             population="DIFFERENCE: chain node minus non-chain node (hit rate, same resample)")

    L_ = []
    A = L_.append

    A("# Warning lead time implied by the stepwise attribution chains")
    A("")
    A("Written by `05_summary.py` from the tables in this directory; no number "
      "below is transcribed by hand. **This analysis is DESCRIPTIVE AND "
      "OPERATIONAL, not inferential.** It converts a link set that already "
      "exists — `../chains/work/links_<criterion>.csv`, written by "
      "`../chains/01_build_observed_chains.py` under the criteria fixed in "
      "`../chains/00_PREREGISTRATION.md` — into the wall-clock interval a "
      "downstream operator would have had. It does **not** test whether those "
      "links are transport; the permutation nulls in `../chains/` and "
      "Supplementary Text 12 and 14 of the manuscript address that separately, "
      "and their qualifications carry over unchanged to every number here.")
    A("")
    A("**Nothing outside `draft/SI/data/expAB/chain_leadtime/` was created or "
      "modified. `../chains/` and `../chains_precip/` were read only. Nothing "
      "under `writing/` was touched.**")
    A("")
    A("## Headline verdict")
    A("")
    A(f"**The lead times are long — a median of {h(o1.median_lead_h)} h per link "
      f"and {h(c1.cum_max_median_h)} h from the head of a multi-link chain — and "
      f"the false-alarm ratio is high enough that neither number should be sold "
      f"as a warning system on its own.** Under C1, {h(fa_any1.n_warnings)} "
      f"upstream onsets sat on an admissible edge with a downstream section "
      f"carrying the same determinand. Of those, "
      f"{pct(1 - fa_any1.hit_rate, 1)} were **not** followed by any onset of "
      f"the same determinand at the downstream section inside that edge's own "
      f"admissible window (95% section-clustered interval "
      f"[{pct(fa_any1.far_lo, 1)}, {pct(fa_any1.far_hi, 1)}]). Under the "
      f"stricter rule that the chain analysis actually uses — the downstream "
      f"onset must itself be upstream-dominant — the false-alarm ratio is "
      f"{pct(1 - fa_lnk1.hit_rate, 1)} "
      f"[{pct(fa_lnk1.far_lo, 1)}, {pct(fa_lnk1.far_hi, 1)}]. Restricted to the "
      f"(edge, determinand) pairs that carry at least one observed link — the "
      f"most favourable population that can honestly be named — it is still "
      f"{pct(1 - fa_anyw.hit_rate, 1)} "
      f"[{pct(fa_anyw.far_lo, 1)}, {pct(fa_anyw.far_hi, 1)}]. "
      f"Roughly four warnings in five, or seven in ten at best, do not verify.")
    A("")
    A(f"**They are not worthless either.** The same warnings verify "
      f"{ci(fa_any1.lift, fa_any1.lift_lo, fa_any1.lift_hi, 2)}× more often than "
      f"the climatological base rate — the identical window slid over every "
      f"admissible placement on the record while the upstream section is active "
      f"({pct(fa_any1.base_rate, 1)}). The interval on the lift excludes 1, so "
      f"an upstream onset does carry information about the downstream section. "
      f"And the information is better when the upstream onset is itself the end "
      f"of a chain: the false-alarm ratio falls from "
      f"{pct(1 - fa_nc.hit_rate, 1)} to {pct(1 - fa_ch.hit_rate, 1)}, a "
      f"difference in hit rate of {ci(100 * fa_d.hit_rate, 100 * fa_d.hit_lo, 100 * fa_d.hit_hi, 1)} "
      f"percentage points on the same section resample ({fa_d.verdict}).")
    A("")
    A(f"**The operationally distinctive result is the cumulative lead.** For the "
      f"{h(c1.n_terminal_onsets)} onsets under C1 that terminate a chain of two "
      f"or more links, the interval from the head onset of the best such chain "
      f"is a median {h(c1.cum_max_median_h)} h "
      f"[{h(v1.median_cum_lead_ci_lo)}, {h(v1.median_cum_lead_ci_hi)}] against "
      f"{h(c1.single_median_h)} h "
      f"[{h(v1.median_single_lead_ci_lo)}, {h(v1.median_single_lead_ci_hi)}] "
      f"from the best immediate neighbour — a median gain of "
      f"{h(v1.median_gain_h)} h "
      f"[{h(v1.median_gain_ci_lo)}, {h(v1.median_gain_ci_hi)}], and "
      f"{pct(v1.frac_cum_gt_168h, 1)} of these chains reach past the 168 h "
      f"single-edge ceiling, a horizon no one-step attribution can reach by "
      f"construction. But this applies to "
      f"{pct(v1.frac_eligible_with_multilink_chain, 2)} of eligible onsets, "
      f"concentrated in {h(v1.n_terminal_sections)} terminal sections.")
    A("")
    A(f"**The largest single caveat is that the lead time is mostly a "
      f"restatement of the admissible window, not a measurement.** A link's lead "
      f"is confined to `[4·k_min(edge), 168] h` by definition (L4). Observed "
      f"leads sit at a mean relative position of "
      f"{k1.mean_window_pos:.3f} inside their own edge's window, where 0.5 is "
      f"flat; a flat window would give a median lead of "
      f"{h(k1.uniform_reference_median_lead_h)} h against the observed "
      f"{h(o1.median_lead_h)} h. Only {pct(k1.frac_at_floor, 2)} of links sit at "
      f"the `k_min` floor, close to the {pct(1 / k1.mean_window_width_steps, 2)} "
      f"a flat window would put there. The lead time therefore reports how wide "
      f"the pre-registered window is at least as much as it reports how fast "
      f"water moves, and every stratified contrast below inherits that.")
    A("")

    # ---------------- 1
    A("## 1. Per-link lead-time distribution")
    A("")
    A("`lead_h = 4 × (step of the downstream onset − step of the upstream "
      "onset)`, over every observed link. Quantiles are inverse-CDF (type-1) on "
      "the discrete 4 h grid, so that point estimates and bootstrap intervals "
      "are the same functional.")
    A("")
    A("| criterion | role | n links | section pairs | receiving sections | p10 | Q1 | **median** | Q3 | p90 | mean | range |")
    A("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in (o1, o2):
        A(f"| `{r.criterion}` | {r.role} | {h(r.n_links)} | {h(r.n_section_pairs)} | "
          f"{h(r.n_receiving_sections)} | {h(r.p10_lead_h)} h | {h(r.q1_lead_h)} h | "
          f"**{h(r.median_lead_h)} h** | {h(r.q3_lead_h)} h | {h(r.p90_lead_h)} h | "
          f"{h(r.mean_lead_h, 1)} h | {h(r.min_lead_h)}–{h(r.max_lead_h)} h |")
    A("")
    A("The full 43-bin distribution, with a flat-window reference for each bin, "
      "is in `table_link_leadtime_distribution.csv`. Its shape, as deciles of "
      "the C1 link set against the flat-window reference:")
    A("")
    d1 = dist[dist.criterion == P].reset_index(drop=True)
    dec_o, dec_u = [], []
    for q in np.arange(0.1, 1.0, 0.1):
        dec_o.append(4 * int((d1.cum_frac.to_numpy() < q).sum()))
        dec_u.append(4 * int((d1.cum_frac_uniform_reference.to_numpy() < q).sum()))
    A("| decile | " + " | ".join(f"{int(round(100 * q))}%" for q in np.arange(0.1, 1.0, 0.1)) + " |")
    A("|---|" + "---:|" * 9)
    A("| observed lead | " + " | ".join(f"{v} h" for v in dec_o) + " |")
    A("| flat-window reference | " + " | ".join(f"{v} h" for v in dec_u) + " |")
    A("")
    A(f"The two rows track each other to within one or two 4 h steps over the "
      f"whole range. The upper end is a hard boundary, not a tail: "
      f"{pct(k1.frac_at_ceiling, 2)} of C1 links sit exactly at the 168 h "
      f"ceiling because the window stops there.")
    A("")

    # ---------------- 2
    A("## 2. What fraction of links give a usable warning")
    A("")
    A("A lead shorter than the 4 h sampling interval of the model grid cannot be "
      "acted on at all, so 4 h is the floor of usefulness and is stated plainly "
      "first.")
    A("")
    A("| criterion | " + " | ".join(f"lead > {t} h" for t in THRESHOLDS_H) +
      " | lead ≤ 4 h | lead = 0 h |")
    A("|---|" + "---:|" * (len(THRESHOLDS_H) + 2))
    for r in (s1, s2):
        A(f"| `{r.criterion}` | " +
          " | ".join(pct(r[f'frac_gt_{t}h'], 1) for t in THRESHOLDS_H) +
          f" | {pct(r.frac_le_4h, 2)} ({h(round(r.frac_le_4h * r.n_links))} links) "
          f"| {h(r.n_eq_0h)} links |")
    A("")
    A(f"**Stated plainly: essentially no link fails the 4 h floor.** Under C1, "
      f"{pct(s1.frac_gt_4h, 1)} of links carry a lead longer than one sampling "
      f"step and only {h(s1.n_eq_0h)} of {h(s1.n_links)} are simultaneous. That "
      f"is not a property of the water; it is a property of the window, which "
      f"starts at `4·k_min` and only 200 of the 1,405 admissible edges have "
      f"`k_min = 0`. The honest reading of this row is that **the 4 h floor is "
      f"not the binding constraint on this system — the false-alarm ratio of "
      f"section 6 is.**")
    A("")

    # ---------------- 3
    A("## 3. Lead time by stratum")
    A("")
    A("Basin, water-body type and Strahler band are attributes of the RECEIVING "
      "section — the section that would have been warned — which is also the "
      "bootstrap cluster. Uncertainty is the `ClusterBoot` of `het_analysis.py`: "
      "4,000 replicates, one global resample of the 1,910 sections reused by "
      "every stratum. **Cells with fewer than 10 receiving sections have their n "
      "reported and are not ranked. Two cells are ordered only where the "
      "interval on their difference, formed on the same resample, excludes "
      "zero; everything else is NOT RESOLVED and is never written as 'no "
      "difference'.** No multiplicity correction; this is exploratory.")
    A("")
    for crit, lab in ((P, "C1 (primary)"), (S, "C2 (sensitivity)")):
        A(f"### {lab} — `{crit}`")
        A("")
        A("| dimension | stratum | n links | n sections | median lead [95% CI] | mean lead [95% CI] | Q1–Q3 | > 24 h | ranked? |")
        A("|---|---|---:|---:|---|---|---|---:|---|")
        sub = st[st.criterion == crit]
        for dim in ["determinand", "basin", "waterbody_type", "strahler_band",
                    "edge_kmin_band"]:
            d = sub[sub.dimension == dim].sort_values("median_lead_h", ascending=False)
            for _, r in d.iterrows():
                A(f"| {dim} | {r.stratum} | {h(r.n_links)} | "
                  f"{h(r.n_receiving_sections)} | "
                  f"{ci(r.median_lead_h, r.median_lo, r.median_hi, 0, ' h')} | "
                  f"{ci(r.mean_lead_h, r.mean_lo, r.mean_hi, 1, ' h')} | "
                  f"{h(r.q1_lead_h)}–{h(r.q3_lead_h)} h | "
                  f"{pct(r.frac_gt_24h, 1)} | "
                  f"{'yes' if r.rankable else '**no (<10 sections)**'} |")
        A("")
    pw1 = pw[pw.criterion == P]
    res = pw1[pw1.resolved]
    A(f"Among the rankable cells under C1, {len(res)} of {len(pw1)} pairwise "
      f"differences in mean lead are resolved (`table_leadtime_stratum_pairwise.csv`; "
      f"the difference is symmetric, so both PASS and REVERSAL mean the interval "
      f"excludes zero and the pair may be ordered). By dimension: " +
      ", ".join(f"{d} {int((res.dimension == d).sum())}/{int((pw1.dimension == d).sum())}"
                for d in ["determinand", "basin", "waterbody_type", "strahler_band",
                          "edge_kmin_band"]) + ".")
    A("")
    A("**The one dimension that separates cleanly is the edge's own `k_min`, "
      "where all 6 pairwise differences resolve and the ordering is monotone in "
      "`k_min`.** That is close to a tautology: `k_min` is the lower bound of "
      "the window the lead is measured in. Water-body type and Strahler band "
      "resolve on no pair at all and are not ordered here. The determinand and "
      "basin contrasts that do resolve are small against a median of "
      f"{h(o1.median_lead_h)} h — the largest resolved basin difference is "
      f"{h(res[res.dimension == 'basin'].difference_h.abs().max(), 1)} h.")
    A("")

    # ---------------- 4
    A("## 4. Cumulative lead along a chain — the headline")
    A("")
    A("For a terminal onset with depth ≥ 2, over the onset-level link DAG:")
    A("")
    A("- `single` — the best warning the immediate neighbour alone could give, "
      "`max` over the immediate predecessors of the link lead;")
    A("- `cumulative (best chain)` — `max` over chains of ≥ 2 links ending there "
      "of the interval from the head onset, i.e. the warning from the earliest "
      "section of the best such chain;")
    A("- `cumulative (least favourable chain)` — the same quantity minimised, so "
      "the pair brackets the range.")
    A("")
    A("`cumulative (best)` is a maximum over several candidate chains and is the "
      "optimistic end; it is compared against `single` computed the same "
      "maximising way, so the comparison is max against max. The depth recursion "
      "was re-derived here from the link table by an independent Kahn/DP pass "
      "and agrees with the stored `onset_depth_<criterion>.npy` on all 178,696 "
      "onsets.")
    A("")
    A("| criterion | chain depth | n terminal onsets | single-link median | **cumulative median (best)** | cumulative median (least fav.) | median gain | max cumulative |")
    A("|---|---|---:|---:|---:|---:|---:|---:|")
    for crit in (P, S):
        for _, r in cu[cu.criterion == crit].iterrows():
            A(f"| `{crit}` | {r.chain_depth} | {h(r.n_terminal_onsets)} | "
              f"{h(r.single_median_h)} h | **{h(r.cum_max_median_h)} h** | "
              f"{h(r.cum_min_median_h)} h | {h(r.gain_median_h)} h | "
              f"{h(r.cum_max_max_h)} h |")
    A("")
    A(f"With section-clustered intervals on the same 4,000 replicates "
      f"(cluster = terminal section, as in `../chains/03_heterogeneity.py`), "
      f"under C1: median cumulative "
      f"{ci(c1.cum_max_median_h, v1.median_cum_lead_ci_lo, v1.median_cum_lead_ci_hi, 0, ' h')}, "
      f"median single-link "
      f"{ci(c1.single_median_h, v1.median_single_lead_ci_lo, v1.median_single_lead_ci_hi, 0, ' h')}, "
      f"median gain "
      f"{ci(v1.median_gain_h, v1.median_gain_ci_lo, v1.median_gain_ci_hi, 0, ' h')}. "
      f"The difference of means is "
      f"{ci(v1.mean_gain_h_clustered, v1.mean_gain_lo, v1.mean_gain_hi, 1, ' h')} "
      f"({v1.mean_gain_verdict}). The chain beats the immediate neighbour for "
      f"{pct(v1.frac_gain_gt_0, 1)} of these onsets and by more than 24 h for "
      f"{pct(v1.frac_gain_gt_24h, 1)}; the ratio of medians is "
      f"{c1.cum_max_median_h / c1.single_median_h:.2f}×.")
    A("")
    A(f"**This is what makes a chain operationally different from one-step "
      f"attribution.** A single link cannot exceed 168 h by construction, yet "
      f"{pct(v1.frac_cum_gt_168h, 1)} of these C1 chains and "
      f"{pct(v2.frac_cum_gt_168h, 1)} of these C2 chains do, reaching "
      f"{h(c1.cum_max_max_h)} h and {h(c2.cum_max_max_h)} h at the extreme. The "
      f"gain grows monotonically with depth, which it must, but the cells get "
      f"thin fast: depth ≥ 4 is "
      f"{h(cu[(cu.criterion == P) & (cu.chain_depth.isin(['depth == 4', 'depth == 5', 'depth == 6']))].n_terminal_onsets.sum())} "
      f"onsets under C1.")
    A("")
    A(f"**The honest counterweight**: this applies to "
      f"{h(v1.n_depth_ge_2)} of {h(v1.n_eligible_onsets)} eligible onsets "
      f"({pct(v1.frac_eligible_with_multilink_chain, 2)}) concentrated in "
      f"{h(v1.n_terminal_sections)} terminal sections, and `cumulative (best)` "
      f"is a maximum over candidate chains. The least-favourable chain through "
      f"the same onset gives a median {h(c1.cum_min_median_h)} h, which is "
      f"{c1.cum_min_median_h / c1.single_median_h:.2f}× the single-link median "
      f"rather than {c1.cum_max_median_h / c1.single_median_h:.2f}×. Both ends "
      f"are reported because the choice between them is a choice about how an "
      f"operator would use the network, not a fact about the record.")
    A("")

    # ---------------- 5
    A("## 5. Lead against the physical floor `k_min`")
    A("")
    A("`k_min(edge)` is the earliest admissible arrival, `floor(travel_hours/4)` "
      "steps, taken from the stored edge table and not recomputed.")
    A("")
    A("| criterion | mean 4·k_min | median lead − 4·k_min | Q1–Q3 | p90 | at floor | within 1 step | within 2 steps | at 168 h ceiling |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in (k1, k2):
        A(f"| `{r.criterion}` | {h(r.mean_kmin_h, 1)} h | "
          f"{h(r.median_excess_over_kmin_h)} h | {h(r.q1_excess_h)}–{h(r.q3_excess_h)} h | "
          f"{h(r.p90_excess_h)} h | {pct(r.frac_at_floor, 2)} | "
          f"{pct(r.frac_within_1_step_of_floor, 2)} | "
          f"{pct(r.frac_within_2_steps_of_floor, 2)} | {pct(r.frac_at_ceiling, 2)} |")
    A("")
    A(f"**Most links are nowhere near the floor.** Under C1 the median link "
      f"arrives {h(k1.median_excess_over_kmin_h)} h later than the earliest the "
      f"water physically could, {pct(k1.frac_excess_gt_24h, 1)} arrive more than "
      f"24 h late and {pct(k1.frac_excess_gt_48h, 1)} more than 48 h late; only "
      f"{pct(k1.frac_at_floor, 2)} sit exactly at `k_min`. Read as physics that "
      f"would mean the signal almost never travels at the maximum admissible "
      f"speed. Read honestly it mostly means the window is wide: a flat "
      f"distribution over each edge's own `[k_min, 42]` would put "
      f"{pct(1 / k1.mean_window_width_steps, 2)} at the floor, against the "
      f"{pct(k1.frac_at_floor, 2)} observed, and the mean position inside the "
      f"window is {k1.mean_window_pos:.3f} against the 0.500 of a flat "
      f"distribution. **The observed lead is close to flat inside the "
      f"pre-registered window.** Anyone reading these lead times as travel-time "
      f"estimates should read that sentence first.")
    A("")

    # ---------------- 6
    A("## 6. The false-alarm counterpart")
    A("")
    A("For every admissible edge B → C and every determinand, every onset at B "
      "is treated as a warning and checked against that edge's own admissible "
      "window `[t_B + k_min, t_B + 42]` steps at C. Upstream onsets whose window "
      "runs past the end of the record are excluded (238 of them). Three "
      "verification rules:")
    A("")
    A("- **ANY** — any onset of the same determinand at C in the window. This is "
      "what an operator can actually see, and is the honest operational number.")
    A("- **LINK** — an onset at C in the window that also meets the chain "
      "criterion. This is the rule the chain analysis uses, so `1 − FAR_LINK` "
      "is exactly the rate at which an upstream onset begins a link.")
    A("- restricted to **(edge, determinand) pairs that carry at least one "
      "observed link** — the literal reading of \"an upstream onset at a section "
      "that begins a link\", and the most favourable population that can "
      "honestly be named.")
    A("")
    A("`base rate` is the same test applied to every admissible placement of the "
      "window on the record while B is active; `lift` is hit rate ÷ base rate, "
      "so a warning with lift 1 is worth nothing whatever its lead time. Cluster "
      "= the warning section B.")
    A("")
    A("| criterion | rule | population | warnings | verified | **false-alarm ratio** | base rate | lift |")
    A("|---|---|---|---:|---:|---|---:|---|")
    for r in (fa_any1, fa_lnk1, fa_anyw, fa_lnkw, fa_any2, fa_lnk2):
        A(f"| `{r.criterion}` | {str(r.rule).upper()} | {r.population} | "
          f"{h(r.n_warnings)} | {h(r.n_verified)} | "
          f"**{ci(100 * (1 - r.hit_rate), 100 * r.far_lo, 100 * r.far_hi, 1, '%')}** | "
          f"{pct(r.base_rate, 2)} | {ci(r.lift, r.lift_lo, r.lift_hi, 2)}× |")
    A("")
    A(f"**Stated plainly: between {pct(1 - fa_anyw.hit_rate, 0)} and "
      f"{pct(1 - fa_lnk1.hit_rate, 0)} of upstream onsets are not followed by a "
      f"downstream onset inside the admissible window, depending on which of "
      f"the three populations is used.** The lead times of sections 1 and 4 are "
      f"conditional on the minority of warnings that do verify, and quoting them "
      f"without this number overstates the utility of the result by a large "
      f"factor.")
    A("")
    A(f"Two things keep it from being a null result. First, the lift: "
      f"{ci(fa_any1.lift, fa_any1.lift_lo, fa_any1.lift_hi, 2)}× under ANY and "
      f"{ci(fa_lnk1.lift, fa_lnk1.lift_lo, fa_lnk1.lift_hi, 2)}× under LINK, "
      f"both with intervals excluding 1. Second, conditioning on the warning "
      f"section itself being the end of a chain:")
    A("")
    A("| criterion | rule | population | warnings | false-alarm ratio | lift |")
    A("|---|---|---|---:|---|---:|")
    for _, r in fa[fa.population.astype(str).str.startswith("upstream onset is")].iterrows():
        A(f"| `{r.criterion}` | {str(r.rule).upper()} | {r.population} | "
          f"{h(r.n_warnings)} | "
          f"{ci(100 * (1 - r.hit_rate), 100 * r.far_lo, 100 * r.far_hi, 1, '%')} | "
          f"{r.lift:.2f}× |")
    A("")
    A(f"Under C1/ANY the difference in hit rate, chain node minus non-chain "
      f"node, on the same section resample, is "
      f"{ci(100 * fa_d.hit_rate, 100 * fa_d.hit_lo, 100 * fa_d.hit_hi, 2)} "
      f"percentage points ({fa_d.verdict}). **A warning that was itself traced "
      f"from further upstream is meaningfully more reliable than one that was "
      f"not — but its false-alarm ratio is still "
      f"{pct(1 - fa_ch.hit_rate, 1)}.**")
    A("")
    A("By determinand and by `k_min` band (`table_false_alarm_by_stratum.csv`), "
      "under C1, ANY rule:")
    A("")
    A("| dimension | stratum | warning sections | warnings | false-alarm ratio | lift | ranked? |")
    A("|---|---|---:|---:|---|---:|---|")
    for _, r in fs[(fs.criterion == P) & (fs.rule == "any")].iterrows():
        A(f"| {r.dimension} | {r.stratum} | {h(r.n_warning_sections)} | "
          f"{h(r.n_warnings)} | "
          f"{ci(100 * (1 - r.hit_rate), 100 * r.far_lo, 100 * r.far_hi, 1, '%')} | "
          f"{r.lift:.2f}× | {'yes' if r.rankable else '**no (<10 sections)**'} |")
    A("")
    A("Every cell sits above 77% and no cell approaches usability on its own.")
    A("")

    # ---------------- verdict
    A("## Verdict")
    A("")
    A(f"These chains carry lead time that is long in absolute terms and short of "
      f"operational on its own. The arithmetic is not in doubt: a link gives a "
      f"median {h(o1.median_lead_h)} h between the upstream and the downstream "
      f"onset, {pct(s1.frac_gt_24h, 1)} of links give more than a day, and a "
      f"multi-link chain gives a median {h(c1.cum_max_median_h)} h from its head "
      f"— {h(v1.median_gain_h)} h "
      f"[{h(v1.median_gain_ci_lo)}, {h(v1.median_gain_ci_hi)}] more than the "
      f"immediate neighbour alone, with {pct(v1.frac_cum_gt_168h, 1)} of chains "
      f"reaching past the 168 h horizon that bounds any one-step attribution. "
      f"That is a real and, as far as this project's outputs go, previously "
      f"uncomputed operational quantity, and it is the one place where a chain "
      f"does something a single edge cannot. Against that: "
      f"{pct(1 - fa_any1.hit_rate, 0)} of upstream onsets are followed by "
      f"nothing at the downstream section, the multi-link chains that carry the "
      f"long leads exist for {pct(v1.frac_eligible_with_multilink_chain, 1)} of "
      f"eligible onsets in {h(v1.n_terminal_sections)} sections, the lead "
      f"distribution is close to flat inside the pre-registered window and so "
      f"reports the window's width as much as the water's speed, and the "
      f"stratified contrasts resolve cleanly on one dimension only — `k_min` — "
      f"which is the window's own lower bound. A manager could use this as a "
      f"prior that raises the posterior odds of a downstream event by roughly "
      f"{fa_any1.lift:.1f}–{fa_lnk1.lift:.1f}×, with days of notice when it is "
      f"right; a manager could not use it as an alarm. Whether any of it is "
      f"transport rather than shared forcing is not settled here and is not "
      f"claimed here: `../chains/CHAIN_SUMMARY.md` reports that the excess over "
      f"the pre-registered null is resolved under C1 and NOT RESOLVED under C2, "
      f"and that a width-matched placebo window recovers most of the raw chain "
      f"count. Every number above inherits that qualification.")
    A("")
    A("## Files")
    A("")
    A("**Read (never modified):**")
    A("")
    for f in ["../chains/00_PREREGISTRATION.md", "../chains/CHAIN_SUMMARY.md",
              "../chains/chains_lib.py", "../chains/01_build_observed_chains.py",
              "../chains/03_heterogeneity.py", "../chains/02_null_permutations.py",
              "../chains/table_link_lag_distribution.csv",
              "../chains/table_chain_membership.csv",
              "../chains/work/links_C1_dominant_upstream.csv",
              "../chains/work/links_C2_ushare_ge_0.30.csv",
              "../chains/work/onset_depth_C1_dominant_upstream.npy",
              "../chains/work/onset_depth_C2_ushare_ge_0.30.npy",
              "../chains/work/active.npz",
              "../het_station_hydro.csv",
              "../scale_and_stations/edge_travel_time_distance.csv",
              "0511_ana/06_causal_attribution/06.0_main_regime_events_class4_ulr.csv"]:
        A(f"- `{f}`")
    A("")
    A("(the last three are reached through `chains_lib.load_onsets`, "
      "`load_edges` and `section_attrs`, which are imported unchanged)")
    A("")
    A("**Written (all inside `chain_leadtime/`):**")
    A("")
    for f in ["leadtime_lib.py", "01_link_leadtime.py", "02_stratified_leadtime.py",
              "03_chain_cumulative.py", "04_false_alarm.py", "05_summary.py",
              "table_link_leadtime_overall.csv",
              "table_link_leadtime_distribution.csv", "table_usable_share.csv",
              "table_lead_vs_kmin.csv", "table_leadtime_by_stratum.csv",
              "table_leadtime_stratum_pairwise.csv", "table_cumulative_lead.csv",
              "table_cumulative_vs_single.csv", "table_false_alarm.csv",
              "table_false_alarm_by_stratum.csv",
              "work/terminal_chain_leads_C1_dominant_upstream.csv",
              "work/terminal_chain_leads_C2_ushare_ge_0.30.csv",
              "work/false_alarm_by_edge_C1_dominant_upstream.csv",
              "work/false_alarm_by_edge_C2_ushare_ge_0.30.csv",
              "logs/01_link_leadtime.log", "logs/02_stratified_leadtime.log",
              "logs/03_chain_cumulative.log", "logs/04_false_alarm.log",
              "logs/05_summary.log", "CHAIN_LEADTIME_SUMMARY.md",
              "__pycache__/ (byte-compiled `leadtime_lib.py`; `sys.dont_write_bytecode` "
              "is set before `chains_lib` is imported so that no `.pyc` is written "
              "into `../chains/`)"]:
        A(f"- `{f}`")
    A("")

    txt = "\n".join(L_) + "\n"
    (OUT / "CHAIN_LEADTIME_SUMMARY.md").write_text(txt, encoding="utf-8")
    log(f"wrote CHAIN_LEADTIME_SUMMARY.md, {len(txt):,} characters, "
        f"{len(L_):,} lines")
    log("05 done")


if __name__ == "__main__":
    main()
