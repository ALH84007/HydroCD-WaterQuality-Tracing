#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Recompute every event-bootstrapped confidence interval in the live manuscript
on the correct resampling unit: the monitoring section.

Audit 32_AUDIT_code.md finding A1: every bootstrap in
    summarize_basin_variable_matrix.py:98-103
    run_edge_lag_validation.py:134-138
    run_incremental_upstream_value.py:1089-1094   (consumer side)
draws rng.integers(0, n_events, size=n_events) over event rows. Events cluster
heavily on sections (37,041 W>0 events at 661 sections; 2,306 TN events at 67
sections), so the published intervals are several-fold too narrow.

Method, matched to the already-correct reference implementation het_analysis.py
(the stratified heterogeneity analysis, draft/SI/data/expAB/het_analysis.py):

  * ONE global resample of sections, B = 4000, seed 20260806, drawn once over the
    full section universe (all 1,910 sections carrying any onset event) and reused
    by every quantity, so that every interval in the paper is mutually consistent
    and any two quantities can be differenced on common replicates.
  * Every statistic is written as a ratio of two section-level sums,
    stat = sum_s c_s N_s / sum_s c_s D_s, where c_s is how many times section s was
    drawn. D_s = n_s gives the event-weighted mean (the estimator the manuscript
    reports) with correctly clustered uncertainty; D_s = 1 gives the unweighted
    mean over sections.
  * 95% percentile intervals.

The event-level bootstrap is also run, at the same B, purely to confirm that the
published intervals are reproduced and are therefore event-level.

Nothing is edited outside draft/SI/data/expAB/.

Outputs (all under draft/SI/data/expAB/):
    ci_variable_ordering.csv          Fig. 2a / Supp. Table 29 variable marginals
    ci_variable_pairwise.csv          all 10 pairwise verdicts, both criteria
    ci_edge_lag.csv                   Text 19 rank quantities
    ci_edge_lag_pairwise.csv          rule-vs-rule and band verdicts
    ci_incremental.csv                Text 25 increment quantities
    ci_incremental_pairwise.csv       by-variable and by-W verdicts
    boundary_crossing_definitions.csv Fig. 4b/4c under both definitions
    ci_master_table.csv               every interval, old vs new, width ratio
"""
from __future__ import annotations

import io
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "draft" / "SI" / "data" / "expAB"
CAUSAL = ROOT / "0511_ana" / "06_causal_attribution"
EV = CAUSAL / "06.0_main_regime_events_class4_ulr.csv"
DECOMP = CAUSAL / "06.10_high_u_event_decomposition.csv"
RANK = OUT / "table_edge_lag_candidate_rank.csv"
INCR = OUT / "table_incremental_event_level.csv"

B = 4000
SEED = 20260806
ALPHA = 0.05
VAR_ORDER = ["TN", "DO", "IMN", "TP", "NH_N"]


# ---------------------------------------------------------------------------
# bootstrap machinery (ClusterBoot copied from het_analysis.py, plus .reps)
# ---------------------------------------------------------------------------
class ClusterBoot:
    """One global resample of sections, reused by every quantity."""

    def __init__(self, station_ids: np.ndarray, b: int = B, seed: int = SEED) -> None:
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

    def reps(self, stations, num, den):
        """Replicate series of sum(num)/sum(den) over sections, on the common draws."""
        stations = np.asarray(stations)
        num = np.asarray(num, dtype=float)
        den = np.asarray(den, dtype=float)
        good = np.isfinite(num) & np.isfinite(den)
        stations, num, den = stations[good], num[good], den[good]
        if len(stations) == 0 or den.sum() == 0:
            return np.full(self.b, np.nan), np.nan, 0
        cols = np.array([self.pos[s] for s in stations])
        Cs = self.C[:, cols]
        d = Cs @ den
        rep = (Cs @ num) / np.where(d == 0, np.nan, d)
        return rep, float(num.sum() / den.sum()), int(len(stations))

    def ratio(self, stations, num, den):
        rep, est, ns = self.reps(stations, num, den)
        if not np.isfinite(est):
            return np.nan, np.nan, np.nan, 0
        lo, hi = np.nanpercentile(rep, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
        return est, float(lo), float(hi), ns


class EventBoot:
    """Event-level bootstrap, run only to confirm the published intervals."""

    def __init__(self, n_max: int, b: int = B, seed: int = SEED + 1) -> None:
        self.rng = np.random.default_rng(seed)
        self.b = b

    def mean_ci(self, x: np.ndarray):
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        if len(x) < 2:
            return np.nan, np.nan, np.nan
        idx = self.rng.integers(0, len(x), size=(self.b, len(x)))
        m = x[idx].mean(axis=1)
        return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

    def ratio_ci(self, num: np.ndarray, den: np.ndarray):
        num = np.asarray(num, dtype=float)
        den = np.asarray(den, dtype=float)
        n = len(num)
        idx = self.rng.integers(0, n, size=(self.b, n))
        r = num[idx].sum(axis=1) / den[idx].sum(axis=1)
        return (float(num.sum() / den.sum()),
                float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5)))


def pct_ci(rep: np.ndarray):
    lo, hi = np.nanpercentile(rep, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return float(lo), float(hi)


def verdict(est, lo, hi) -> str:
    """An interval covering zero is NOT RESOLVED. It is never 'no difference'."""
    if not np.isfinite(est) or not np.isfinite(lo):
        return "INSUFFICIENT"
    if lo > 0:
        return "PASS"
    if hi < 0:
        return "REVERSAL"
    return "NOT RESOLVED"


def sep(est, lo, hi) -> str:
    """Direction-neutral verdict on a difference A - B. Never 'no difference'."""
    if not np.isfinite(est) or not np.isfinite(lo):
        return "INSUFFICIENT"
    if lo > 0:
        return "A > B"
    if hi < 0:
        return "A < B"
    return "NOT RESOLVED"


def boot_p(rep: np.ndarray) -> float:
    """Two-sided bootstrap p for H0: quantity = 0, with the +1 correction, so the
    floor is 1/(B+1) rather than an uninterpretable 0.0000."""
    r = np.asarray(rep, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return np.nan
    lo = (np.sum(r <= 0) + 1) / (len(r) + 1)
    hi = (np.sum(r >= 0) + 1) / (len(r) + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def holm(p: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, order preserved."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for i, k in enumerate(order):
        running = max(running, (m - i) * p[k])
        adj[k] = min(1.0, running)
    return list(adj)


def overlap(lo_a, hi_a, lo_b, hi_b) -> tuple[bool, float]:
    """Marginal-interval criterion, which is the one the manuscript states.
    Returns (disjoint, gap); gap < 0 means the intervals overlap."""
    gap = max(lo_a, lo_b) - min(hi_a, hi_b)
    return bool(gap > 0), float(gap)


MASTER: list[dict] = []


def record(block, quantity, est, old_lo, old_hi, ev_lo, ev_hi, se_lo, se_hi,
           n_events, n_sections, note=""):
    old_w = (old_hi - old_lo) if (old_lo is not None and np.isfinite(old_lo)) else np.nan
    new_w = se_hi - se_lo
    MASTER.append(dict(
        block=block, quantity=quantity, estimate=est,
        published_lo=old_lo, published_hi=old_hi,
        repro_event_lo=ev_lo, repro_event_hi=ev_hi,
        section_lo=se_lo, section_hi=se_hi,
        published_width=old_w, section_width=new_w,
        width_ratio=(new_w / old_w) if (old_w and np.isfinite(old_w) and old_w > 0) else np.nan,
        n_events=n_events, n_sections=n_sections, note=note))


# ===========================================================================
# 1. variable ordering, concentration space  (Fig. 2a, Supp. Table 29)
# ===========================================================================
PUB_VAR = {  # as printed in 2_MANUSCRIPT.md:96 and 3_SI.md:1307-1313
    "TN":   (0.3978, 0.3879, 0.4075),
    "DO":   (0.3641, 0.3604, 0.3675),
    "IMN":  (0.2748, 0.2697, 0.2802),
    "TP":   (0.2299, 0.2236, 0.2358),
    "NH_N": (0.1490, 0.1403, 0.1576),
}


def block_variable_ordering(boot: ClusterBoot, eb: EventBoot):
    print("\n" + "=" * 78)
    print("1. VARIABLE ORDERING, concentration space (Fig. 2a / Supp. Table 29)")
    print("=" * 78)
    ev = pd.read_csv(EV, encoding="utf-8-sig",
                     usecols=["event_id", "target_station_id", "variable",
                              "u_norm", "u_share_pos", "dominant_source"])
    ev["target_station_id"] = ev.target_station_id.astype(int)
    sub = ev[ev.u_norm != 0].copy()
    sub["dom_up"] = (sub.dominant_source == "upstream").astype(float)
    print(f"[pop] {len(sub):,} events at {sub.target_station_id.nunique()} sections "
          f"(of {len(ev):,} onsets at {ev.target_station_id.nunique()} sections)")

    rows, reps = [], {}
    for v in VAR_ORDER:
        g = sub[sub.variable == v]
        a = g.groupby("target_station_id").agg(n=("u_share_pos", "size"),
                                               s=("u_share_pos", "sum"),
                                               sd=("dom_up", "sum")).reset_index()
        s = a.target_station_id.values
        r, est, ns = boot.reps(s, a.s.values, a.n.values)
        lo, hi = pct_ci(r)
        reps[v] = r
        _, elo, ehi = eb.mean_ci(g.u_share_pos.values)
        rd, dest, _ = boot.reps(s, a.sd.values, a.n.values)
        dlo, dhi = pct_ci(rd)
        p = PUB_VAR[v]
        rows.append(dict(variable=v, n_events=len(g), n_sections=ns, mean_U=est,
                         published_lo=p[1], published_hi=p[2],
                         event_lo=elo, event_hi=ehi, section_lo=lo, section_hi=hi,
                         width_ratio=(hi - lo) / (p[2] - p[1]),
                         upstream_dominant=dest,
                         updom_section_lo=dlo, updom_section_hi=dhi))
        record("Fig2a variable ordering", f"mean upstream support, {v}", est,
               p[1], p[2], elo, ehi, lo, hi, len(g), ns)
        print(f"  {v:5s} n={len(g):6,} sec={ns:4d} mean={est:.4f} "
              f"published [{p[1]:.4f},{p[2]:.4f}] event [{elo:.4f},{ehi:.4f}] "
              f"SECTION [{lo:.4f},{hi:.4f}] x{(hi-lo)/(p[2]-p[1]):.2f}")
    vo = pd.DataFrame(rows)
    vo.to_csv(OUT / "ci_variable_ordering.csv", index=False, encoding="utf-8-sig")

    # pairwise: (a) the criterion the manuscript states - marginal intervals disjoint
    #           (b) the paired difference on common replicates, which is more powerful
    pw = []
    idx = {v: i for i, v in enumerate(VAR_ORDER)}
    for a, b_ in itertools.combinations(VAR_ORDER, 2):
        ra, rb = reps[a], reps[b_]
        ea = vo.loc[vo.variable == a].iloc[0]
        ebb = vo.loc[vo.variable == b_].iloc[0]
        d = ra - rb
        dest = ea.mean_U - ebb.mean_U
        dlo, dhi = pct_ci(d)
        pub_dj, pub_gap = overlap(ea.published_lo, ea.published_hi,
                                  ebb.published_lo, ebb.published_hi)
        sec_dj, sec_gap = overlap(ea.section_lo, ea.section_hi,
                                  ebb.section_lo, ebb.section_hi)
        pw.append(dict(
            pair=f"{a} vs {b_}", adjacent=abs(idx[a] - idx[b_]) == 1,
            diff=dest,
            published_disjoint=pub_dj, published_gap=pub_gap,
            section_disjoint=sec_dj, section_gap=sec_gap,
            marginal_verdict="RESOLVED" if sec_dj else "NOT RESOLVED",
            paired_diff_lo=dlo, paired_diff_hi=dhi,
            paired_verdict=sep(dest, dlo, dhi), paired_p=boot_p(d)))
    pwd = pd.DataFrame(pw)
    pwd["paired_p_holm10"] = holm(list(pwd.paired_p))
    adj = pwd.adjacent.values
    ha = holm(list(pwd.loc[adj, "paired_p"]))
    pwd.loc[adj, "paired_p_holm4_adjacent"] = ha
    pwd["paired_verdict_holm10"] = np.where(
        pwd.paired_p_holm10 < 0.05, "PASS (Holm over 10)", "NOT RESOLVED (Holm over 10)")
    pwd.to_csv(OUT / "ci_variable_pairwise.csv", index=False, encoding="utf-8-sig")
    print("\n  adjacent pairs (the manuscript claims all four are disjoint):")
    for _, r in pwd[pwd.adjacent].iterrows():
        print(f"    {r['pair']:14s} published gap {r.published_gap:+.4f} -> "
              f"section gap {r.section_gap:+.4f}  {r.marginal_verdict:12s} | "
              f"paired diff {r['diff']:+.4f} [{r.paired_diff_lo:+.4f},"
              f"{r.paired_diff_hi:+.4f}] {r.paired_verdict:12s} "
              f"p={r.paired_p:.4f} Holm4={r.paired_p_holm4_adjacent:.4f} "
              f"Holm10={r.paired_p_holm10:.4f}")
    em = pwd[pwd.pair == "TN vs NH_N"].iloc[0]
    print(f"    END MEMBERS TN vs NH_N: section gap {em.section_gap:+.4f} -> "
          f"{em.marginal_verdict}")
    return vo, pwd


# ===========================================================================
# 2. edge-lag validation (Text 19; 2_MANUSCRIPT.md:76,78,80)
# ===========================================================================
PUB_RANK = {
    "random, all evaluable":        (0.5013, 0.4948, 0.5084),
    "travel-time, all evaluable":   (0.4437, 0.4369, 0.4506),
    "learned, all evaluable":       (0.4294, 0.4227, 0.4364),
    "learned - travel-time, paired": (-0.0143, -0.0186, -0.0098),
    "travel-time, disagree subset": (0.4979, 0.4820, 0.5126),
    "learned, disagree subset":     (0.4129, 0.3980, 0.4284),
    "learned, band 0.30-0.40":      (0.4655, 0.4500, 0.4809),
    "learned, band 0.40-0.50":      (0.4286, 0.4161, 0.4413),
    "learned, band 0.50-0.70":      (0.4222, 0.4112, 0.4325),
    "learned, band 0.70-1.00":      (0.3819, 0.3588, 0.4045),
    "learned, NH_N":                (0.3399, 0.3034, 0.3767),
    "learned, DO":                  (0.4191, 0.4097, 0.4285),
    "learned, IMN":                 (0.4332, 0.4176, 0.4483),
    "learned, TP":                  (0.4424, 0.4247, 0.4597),
    "learned, TN":                  (0.4918, 0.4704, 0.5128),
}


def block_edge_lag(boot: ClusterBoot, eb: EventBoot):
    print("\n" + "=" * 78)
    print("2. EDGE-LAG VALIDATION (Text 19)")
    print("=" * 78)
    df = pd.read_csv(RANK)
    df["target_station_id"] = df.event_id.str.split("|").str[2].astype(int)
    df["d_mt"] = df.rank_model - df.rank_traveltime
    print(f"[pop] {len(df):,} evaluable events at "
          f"{df.target_station_id.nunique()} sections")

    def band(u):
        if u < 0.40:
            return "0.30-0.40"
        if u < 0.50:
            return "0.40-0.50"
        if u < 0.70:
            return "0.50-0.70"
        return "0.70-1.00"

    df["band"] = df.u_share_pos.map(band)

    rows, reps = [], {}

    def one(label, d, col, key=None):
        a = d.groupby("target_station_id").agg(n=(col, "size"),
                                               s=(col, "sum")).reset_index()
        s = a.target_station_id.values
        r, est, ns = boot.reps(s, a.s.values, a.n.values)
        lo, hi = pct_ci(r)
        _, elo, ehi = eb.mean_ci(d[col].values)
        p = PUB_RANK.get(label, (np.nan, np.nan, np.nan))
        reps[key or label] = r
        wr = ((hi - lo) / (p[2] - p[1])) if np.isfinite(p[1]) else np.nan
        rows.append(dict(quantity=label, n_events=len(d), n_sections=ns, estimate=est,
                         published_lo=p[1], published_hi=p[2],
                         event_lo=elo, event_hi=ehi,
                         section_lo=lo, section_hi=hi, width_ratio=wr))
        record("Text 19 edge-lag", label, est, p[1], p[2], elo, ehi, lo, hi,
               len(d), ns)
        print(f"  {label:32s} n={len(d):6,} sec={ns:4d} est={est:+.4f} "
              f"published [{p[1]:.4f},{p[2]:.4f}] SECTION [{lo:+.4f},{hi:+.4f}] "
              f"x{wr:.2f}" if np.isfinite(p[1]) else
              f"  {label:32s} n={len(d):6,} sec={ns:4d} est={est:+.4f} "
              f"SECTION [{lo:+.4f},{hi:+.4f}]")

    one("random, all evaluable", df, "rank_random", key="rand_all")
    one("travel-time, all evaluable", df, "rank_traveltime", key="tt_all")
    one("learned, all evaluable", df, "rank_model", key="model_all")
    one("learned - travel-time, paired", df, "d_mt", key="d_all")
    dis = df[df.disagree > 0]
    one("travel-time, disagree subset", dis, "rank_traveltime", key="tt_dis")
    one("learned, disagree subset", dis, "rank_model", key="model_dis")
    one("random, disagree subset", dis, "rank_random", key="rand_dis")
    for b_ in ["0.30-0.40", "0.40-0.50", "0.50-0.70", "0.70-1.00"]:
        g = df[df.band == b_]
        one(f"learned, band {b_}", g, "rank_model", key=f"model_{b_}")
        one(f"travel-time, band {b_}", g, "rank_traveltime", key=f"tt_{b_}")
        one(f"random, band {b_}", g, "rank_random", key=f"rand_{b_}")
    for v in ["NH_N", "DO", "IMN", "TP", "TN"]:
        g = df[df.variable == v]
        one(f"learned, {v}", g, "rank_model", key=f"model_{v}")
        one(f"random, {v}", g, "rank_random", key=f"rand_{v}")

    el = pd.DataFrame(rows)
    el.to_csv(OUT / "ci_edge_lag.csv", index=False, encoding="utf-8-sig")

    # verdicts that the text rests on
    pw = []

    def cmp_zero(label, key, target=0.0):
        r = reps[key]
        est = el.loc[el.quantity.str.startswith(label.split(" | ")[0]), "estimate"]
        d = r - target
        lo, hi = pct_ci(d)
        pw.append(dict(comparison=label, estimate=float(np.nanmean(r)),
                       lo=lo + target, hi=hi + target,
                       verdict=("excludes " + str(target)) if (lo > 0 or hi < 0)
                       else ("covers " + str(target))))

    def cmp_pair(label, ka, kb):
        d = reps[ka] - reps[kb]
        est = float(np.nanmean(d))
        lo, hi = pct_ci(d)
        pw.append(dict(comparison=label, estimate=est, lo=lo, hi=hi,
                       verdict=sep(est, lo, hi), p=boot_p(d)))

    cmp_pair("learned vs travel-time, all evaluable", "model_all", "tt_all")
    cmp_pair("learned vs random, all evaluable", "model_all", "rand_all")
    cmp_pair("travel-time vs random, all evaluable", "tt_all", "rand_all")
    cmp_pair("learned vs travel-time, disagree subset", "model_dis", "tt_dis")
    cmp_pair("travel-time vs random, disagree subset", "tt_dis", "rand_dis")
    cmp_zero("travel-time on disagree subset vs 0.5", "tt_dis", 0.5)
    cmp_zero("learned, TN, vs 0.5", "model_TN", 0.5)
    cmp_zero("learned, all evaluable, vs 0.5", "model_all", 0.5)
    cmp_pair("learned: lowest band vs highest band", "model_0.30-0.40",
             "model_0.70-1.00")
    cmp_pair("learned vs travel-time, lowest band", "model_0.30-0.40", "tt_0.30-0.40")
    cmp_pair("learned vs travel-time, highest band", "model_0.70-1.00", "tt_0.70-1.00")
    cmp_pair("learned vs random, lowest band", "model_0.30-0.40", "rand_0.30-0.40")
    cmp_pair("learned NH_N vs learned TN", "model_NH_N", "model_TN")
    pwd = pd.DataFrame(pw)
    pwd.to_csv(OUT / "ci_edge_lag_pairwise.csv", index=False, encoding="utf-8-sig")
    print("\n  comparisons on the common section replicates:")
    for _, r in pwd.iterrows():
        print(f"    {r.comparison:44s} {r.estimate:+.4f} "
              f"[{r.lo:+.4f},{r.hi:+.4f}]  {r.verdict}")
    return el, pwd


# ===========================================================================
# 3. incremental predictive value (Text 25)
# ===========================================================================
PUB_INCR = {  # 3_SI.md:1057-1063, event-bootstrap column
    "increment 1-MSE_F/MSE_N":      (0.03021, 0.02712, 0.03342),
    "increment, MAE form":          (0.08210, 0.08010, 0.08410),
    "MSE_N - MSE_F":                (0.11165, 0.10545, 0.11762),
    "win rate F over N":            (0.70036, 0.69563, 0.70480),
    "mixing cost 1-MSE_N/MSE_P":    (-0.09584, -0.11004, -0.07962),
    "framework 1-MSE_F/MSE_P":      (-0.06274, -0.07482, -0.04851),
}
PUB_INCR_VAR = {  # 3_SI.md:1074-1078
    "DO":   (0.1736, 0.1671, 0.1802),
    "TN":   (0.0900, 0.0437, 0.1694),
    "NH_N": (0.0128, 0.0095, 0.0172),
    "TP":   (0.0101, 0.0071, 0.0134),
    "IMN":  (0.0095, 0.0062, 0.0133),
}


def block_incremental(boot: ClusterBoot, eb: EventBoot):
    print("\n" + "=" * 78)
    print("3. INCREMENTAL PREDICTIVE VALUE (Text 25)")
    print("=" * 78)
    d = pd.read_csv(INCR, encoding="utf-8-sig",
                    usecols=["event_id", "target_station_id", "variable",
                             "station_group", "w_positive", "wsum_band",
                             "dominant_source", "prev_observed",
                             "se_persistence", "se_no_upstream", "se_full",
                             "err_persistence", "err_no_upstream", "err_full",
                             "win_upstream"])
    d["target_station_id"] = d.target_station_id.astype(int)
    for a in ("persistence", "no_upstream", "full"):
        d[f"ae_{a}"] = d[f"err_{a}"].abs()
    wp = d[d.w_positive].copy()
    print(f"[pop] {len(wp):,} W>0 events at {wp.target_station_id.nunique()} sections")

    def agg(g):
        return g.groupby("target_station_id").agg(
            n=("se_full", "size"),
            se_p=("se_persistence", "sum"), se_n=("se_no_upstream", "sum"),
            se_f=("se_full", "sum"),
            ae_p=("ae_persistence", "sum"), ae_n=("ae_no_upstream", "sum"),
            ae_f=("ae_full", "sum"), win=("win_upstream", "sum")).reset_index()

    rows, reps = [], {}

    def one(label, g, pub_map=None, key=None):
        a = agg(g)
        s = a.target_station_id.values
        C = boot.C[:, np.array([boot.pos[x] for x in s])]
        n = C @ a.n.values
        sp, sn, sf = C @ a.se_p.values, C @ a.se_n.values, C @ a.se_f.values
        ap, an, af = C @ a.ae_p.values, C @ a.ae_n.values, C @ a.ae_f.values
        w = C @ a.win.values
        stats = {
            "increment 1-MSE_F/MSE_N": (1 - sf / sn, 1 - a.se_f.sum() / a.se_n.sum()),
            "increment, MAE form": (1 - af / an, 1 - a.ae_f.sum() / a.ae_n.sum()),
            "MSE_N - MSE_F": ((sn - sf) / n, (a.se_n.sum() - a.se_f.sum()) / a.n.sum()),
            "win rate F over N": (w / n, a.win.sum() / a.n.sum()),
            "mixing cost 1-MSE_N/MSE_P": (1 - sn / sp, 1 - a.se_n.sum() / a.se_p.sum()),
            "framework 1-MSE_F/MSE_P": (1 - sf / sp, 1 - a.se_f.sum() / a.se_p.sum()),
        }
        for k, (rep, est) in stats.items():
            lo, hi = pct_ci(rep)
            if key is not None and k == "increment 1-MSE_F/MSE_N":
                reps[key] = rep
            p = (pub_map or {}).get(k, (np.nan, np.nan, np.nan))
            # event-level reproduction for the same statistic
            elo = ehi = np.nan
            if k == "increment 1-MSE_F/MSE_N":
                _, elo, ehi = eb.ratio_ci(g.se_full.values, g.se_no_upstream.values)
                elo, ehi = 1 - ehi, 1 - elo
            wr = ((hi - lo) / (p[2] - p[1])) if np.isfinite(p[1]) else np.nan
            rows.append(dict(stratum=label, quantity=k, n_events=len(g),
                             n_sections=len(a), estimate=est,
                             published_lo=p[1], published_hi=p[2],
                             event_lo=elo, event_hi=ehi,
                             section_lo=lo, section_hi=hi, width_ratio=wr))
            if np.isfinite(p[1]):
                record("Text 25 incremental", f"{k} | {label}", est, p[1], p[2],
                       elo, ehi, lo, hi, len(g), len(a))
        print(f"  {label:30s} n={len(g):6,} sec={len(a):4d} "
              f"incr={stats['increment 1-MSE_F/MSE_N'][1]:+.5f} "
              f"SECTION [{pct_ci(stats['increment 1-MSE_F/MSE_N'][0])[0]:+.5f},"
              f"{pct_ci(stats['increment 1-MSE_F/MSE_N'][0])[1]:+.5f}]")

    one("all W>0 events", wp, PUB_INCR, key="overall")
    for v in VAR_ORDER:
        one(f"variable {v}", wp[wp.variable == v],
            {"increment 1-MSE_F/MSE_N": PUB_INCR_VAR[v]}, key=f"var_{v}")
    for wb in sorted(wp.station_group.dropna().unique()):
        one(f"waterbody {wb}", wp[wp.station_group == wb], key=f"wb_{wb}")
    for b_ in ["W in [1, 1]", "W in (1, 2]", "W in (2, 3]", "W > 3"]:
        g = wp[wp.wsum_band == b_]
        if len(g):
            one(f"wsum {b_}", g, key=f"w_{b_}")
    one("W>0, prev step observed", wp[wp.prev_observed], key="prevobs")
    one("W>0, upstream-dominant", wp[wp.dominant_source == "upstream"], key="updom")
    # the W = 0 self-check (3_SI.md:1049): the increment must be exactly zero
    one("W=0 self-check set",
        d[~d.w_positive],
        {"increment 1-MSE_F/MSE_N": (1.754e-10, -1.497e-10, 5.373e-10)},
        key="selfcheck")

    inc = pd.DataFrame(rows)
    inc.to_csv(OUT / "ci_incremental.csv", index=False, encoding="utf-8-sig")

    pw = []
    sec = inc[inc.quantity == "increment 1-MSE_F/MSE_N"].set_index("stratum")

    def pair(group, a, b_, ka, kb):
        ra, rb = reps[ka], reps[kb]
        est = sec.loc[a, "estimate"] - sec.loc[b_, "estimate"]
        lo, hi = pct_ci(ra - rb)
        pdj, pgap = overlap(sec.loc[a, "published_lo"], sec.loc[a, "published_hi"],
                            sec.loc[b_, "published_lo"], sec.loc[b_, "published_hi"])
        sdj, sgap = overlap(sec.loc[a, "section_lo"], sec.loc[a, "section_hi"],
                            sec.loc[b_, "section_lo"], sec.loc[b_, "section_hi"])
        pw.append(dict(group=group, pair=f"{a} vs {b_}", diff=est,
                       published_disjoint=pdj if np.isfinite(pgap) else None,
                       published_gap=pgap,
                       section_disjoint=sdj, section_gap=sgap,
                       marginal_verdict="RESOLVED" if sdj else "NOT RESOLVED",
                       paired_lo=lo, paired_hi=hi, paired_verdict=sep(est, lo, hi),
                       paired_p=boot_p(ra - rb)))

    for a, b_ in itertools.combinations(VAR_ORDER, 2):
        pair("by variable", f"variable {a}", f"variable {b_}", f"var_{a}", f"var_{b_}")
    bands = ["W in [1, 1]", "W in (1, 2]", "W in (2, 3]", "W > 3"]
    for a, b_ in itertools.combinations(bands, 2):
        pair("by upstream weight", f"wsum {a}", f"wsum {b_}", f"w_{a}", f"w_{b_}")
    wbs = sorted(wp.station_group.dropna().unique())
    for a, b_ in itertools.combinations(wbs, 2):
        pair("by water-body type", f"waterbody {a}", f"waterbody {b_}",
             f"wb_{a}", f"wb_{b_}")
    pwd = pd.DataFrame(pw)
    pwd["paired_p_holm"] = np.nan
    for gname, gi in pwd.groupby("group").groups.items():
        pwd.loc[gi, "paired_p_holm"] = holm(list(pwd.loc[gi, "paired_p"]))
    pwd.to_csv(OUT / "ci_incremental_pairwise.csv", index=False, encoding="utf-8-sig")
    for gname, claim in [("by variable", "SI 25.4 claims six are ordered"),
                         ("by upstream weight", "SI 25.4 claims four are separated"),
                         ("by water-body type", "SI 25.4 claims none is resolved")]:
        print(f"\n  {gname} pairs ({claim}):")
        for _, r in pwd[pwd.group == gname].iterrows():
            print(f"    {r['pair']:36s} section gap {r.section_gap:+.5f}  "
                  f"{r.marginal_verdict:12s} paired [{r.paired_lo:+.5f},"
                  f"{r.paired_hi:+.5f}] {r.paired_verdict:12s} "
                  f"p={r.paired_p:.4f} Holm={r.paired_p_holm:.4f}")
    return inc, pwd


# ===========================================================================
# 4. boundary crossing: cascade vs unconditional  (Fig. 4b, 4c)
# ===========================================================================
def block_boundary():
    print("\n" + "=" * 78)
    print("4. BOUNDARY CROSSING, Fig. 4b and 4c: cascade vs unconditional")
    print("=" * 78)
    d = pd.read_csv(DECOMP, encoding="utf-8-sig",
                    usecols=["event_id", "top1_u_share", "top3_u_share",
                             "effective_source_count", "long_lag_u_share",
                             "same_river_u_share", "cross_river_u_share",
                             "same_city_u_share", "cross_city_u_share",
                             "cross_province_u_share", "cross_basin_u_share",
                             "cross_boundary_u_share", "dominant_u_pattern"])
    n = len(d)
    print(f"[pop] {n:,} high-upstream events (u_share_pos >= 0.3)")
    rows = []

    def add(panel, item, definition, count, note=""):
        rows.append(dict(panel=panel, item=item, definition=definition,
                         count=int(count), pct=100.0 * count / n, n_subset=n,
                         note=note))

    # ---- panel c, boundary classes -------------------------------------
    # published: the priority cascade edge_boundary_class() aggregated to
    # cross_<X>_u_share, thresholded at 0.5. A cross_city event is one whose
    # support crosses a city line and NEITHER a province NOR a basin line.
    for lab, col in [("between rivers", "cross_river_u_share"),
                     ("between cities", "cross_city_u_share"),
                     ("between provinces", "cross_province_u_share"),
                     ("between basins", "cross_basin_u_share")]:
        add("c", lab, "cascade (as published)", int((d[col] >= 0.5).sum()))
    # unconditional / nested: a province crossing is also a city crossing, and a
    # basin crossing is also a province and a city crossing.
    nested = {
        "between rivers": d.cross_river_u_share,
        "between cities": d[["cross_city_u_share", "cross_province_u_share",
                             "cross_basin_u_share"]].sum(axis=1),
        "between provinces": d[["cross_province_u_share",
                                "cross_basin_u_share"]].sum(axis=1),
        "between basins": d.cross_basin_u_share,
    }
    for lab, ser in nested.items():
        add("c", lab, "unconditional (nested)", int((ser >= 0.5).sum()))
    # sanity: the composite cross_boundary row as the file stores it
    add("c", "any administrative or hydrological boundary",
        "as stored (cross_boundary_u_share)",
        int((d.cross_boundary_u_share >= 0.5).sum()))

    # ---- panel b, dominant pattern -------------------------------------
    casc = d.dominant_u_pattern.value_counts()
    for lab in ["single_corridor", "cross_boundary", "diffuse",
                "local_river_chain", "long_lag", "multi_source"]:
        add("b", lab, "cascade (as published)", int(casc.get(lab, 0)))
    uncond = {
        "single_corridor": d.top1_u_share >= 0.6,
        "cross_boundary": d.cross_boundary_u_share >= 0.5,
        "long_lag": d.long_lag_u_share >= 0.5,
        "local_river_chain": d.same_river_u_share >= 0.7,
        "multi_source": d.effective_source_count >= 3.0,
    }
    for lab, m in uncond.items():
        add("b", lab, "unconditional (each test on all events)", int(m.sum()))
    add("b", "single_corridor AND cross_boundary", "joint (reassigned by cascade)",
        int(((d.top1_u_share >= 0.6) & (d.cross_boundary_u_share >= 0.5)).sum()))
    add("b", "neither single_corridor nor cross_boundary", "joint",
        int((~((d.top1_u_share >= 0.6) | (d.cross_boundary_u_share >= 0.5))).sum()))

    bt = pd.DataFrame(rows)
    bt.to_csv(OUT / "boundary_crossing_definitions.csv", index=False,
              encoding="utf-8-sig")
    for panel in ("c", "b"):
        print(f"\n  panel {panel}:")
        for _, r in bt[bt.panel == panel].iterrows():
            print(f"    {r['item']:44s} {r.definition:38s} "
                  f"{r['count']:6,}  {r.pct:6.2f}%")
    return bt


# ===========================================================================
def main() -> None:
    ev_ids = pd.read_csv(EV, encoding="utf-8-sig",
                         usecols=["target_station_id"]).target_station_id.astype(int)
    universe = np.sort(ev_ids.unique())
    print(f"[boot] global section universe: {len(universe)} sections; "
          f"B = {B}; seed = {SEED}")
    boot = ClusterBoot(universe)
    eb = EventBoot(0)

    block_variable_ordering(boot, eb)
    block_edge_lag(boot, eb)
    block_incremental(boot, eb)
    block_boundary()

    m = pd.DataFrame(MASTER)
    m.to_csv(OUT / "ci_master_table.csv", index=False, encoding="utf-8-sig")
    print(f"\n[done] {len(m)} intervals in ci_master_table.csv")
    print(f"       median width ratio (section / published) = "
          f"{m.width_ratio.median():.2f}, range "
          f"{m.width_ratio.min():.2f}-{m.width_ratio.max():.2f}")


if __name__ == "__main__":
    main()
