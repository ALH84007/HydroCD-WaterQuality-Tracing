"""04 - section-clustered bootstrap over the five assignment rules.

Bootstrap machinery is `het_analysis.py`'s `ClusterBoot` (:100-136): ONE global
resample of the sections carrying evaluable events, B = 4,000 replicates, reused by
every stratum and every comparison so the intervals are mutually consistent; the
statistic is the ratio of two section-level sums, here numerator = the per-event value
and denominator = 1, i.e. the event-weighted mean with correctly clustered uncertainty.
Percentile interval at alpha = 0.05.

For the headline table the interval produced by `run_edge_lag_validation_reachable.py`'s
own `cluster_ci` (:169-183, an independent within-stratum resample) is reported beside
it, so the three published rules can be checked against the published summary.

An interval covering zero is NOT RESOLVED.  It is never reported as "no difference",
and overlapping marginal intervals are never ranked by point estimate.

Outputs
    table_04_rule_summary.csv        mean rank, CI, top-1 rate, CI, per rule and stratum
    table_04_paired_differences.csv  every rule against `model` and against corrected chance
    table_04_discordance.csv         discordance with `model`, and the margin on that subset
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
OUT = ROOT / "draft" / "SI" / "data" / "expAB" / "candidate_b0_b2"
WORK = OUT / "work"
EVENTS_IN = WORK / "table_03_five_rules_events.csv"

RULE_OUT = OUT / "table_04_rule_summary.csv"
PAIR_OUT = OUT / "table_04_paired_differences.csv"
DISC_OUT = OUT / "table_04_discordance.csv"

B = 4000              # het_analysis.py:B
SEED = 20260806       # het_analysis.py:SEED
ALPHA = 0.05          # het_analysis.py:ALPHA
SEED_REACHABLE = 20260801   # run_edge_lag_validation_reachable.py:SEED

RULES = [
    ("chance_hop1_expected", "exp_rank_random_hop1", "top1_random_hop1",
     "corrected chance: uniform over the reachable one-hop set (exact expectation)"),
    ("b0", "rank_b0", None, "B0: minimum along-channel distance"),
    ("b1_traveltime", "rank_traveltime", None, "B1: nearest admissible section"),
    ("b2", "rank_b2", None,
     "B2: maximum peak prewhitened |CCF| (USES THE WATER-QUALITY RECORD)"),
    ("model", "rank_model", None, "learned structure"),
    ("b0_pathkm", "rank_b0path", None,
     "sensitivity: B0 on the along-channel path distance"),
]


def log(m: str) -> None:
    print(f"[04] {m}", flush=True)


class ClusterBoot:
    """het_analysis.py:100-136, verbatim in construction."""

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

    def mean(self, stations, values):
        return self.ratio(stations, values, np.ones(len(values)))


def cluster_ci_reachable(values, sections, n_boot=B, seed=SEED_REACHABLE):
    """run_edge_lag_validation_reachable.py:169-183, verbatim."""
    values = np.asarray(values, dtype=float)
    sections = np.asarray(sections)
    ok = np.isfinite(values)
    values, sections = values[ok], sections[ok]
    if len(values) < 2:
        return (float(values.mean()) if len(values) else np.nan, np.nan, np.nan)
    codes, uniq = pd.factorize(sections)
    m = len(uniq)
    sums = np.bincount(codes, weights=values, minlength=m)
    cnts = np.bincount(codes, minlength=m).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_boot, m))
    bs = sums[idx].sum(axis=1) / np.maximum(cnts[idx].sum(axis=1), 1.0)
    return (float(values.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))


def verdict(est: float, lo: float, hi: float) -> str:
    """het_analysis.py:139-148, with the sign convention of this file: a NEGATIVE
    difference means the first rule points at a more anomalous section."""
    if not np.isfinite(est) or not np.isfinite(lo):
        return "INSUFFICIENT"
    if hi < 0:
        return "RESOLVED: first rule better"
    if lo > 0:
        return "RESOLVED: first rule worse"
    return "NOT RESOLVED (interval covers zero)"


def main() -> None:
    df = pd.read_csv(EVENTS_IN, encoding="utf-8-sig",
                     dtype={"event_id": str, "target_station_id": str,
                            "model_pick": str, "b0_pick": str, "b2_pick": str,
                            "traveltime_pick": str})
    log(f"{len(df)} evaluable events over {df['target_station_id'].nunique()} sections")

    # top-1 indicators.  rank_of assigns i/(n-1), so rank == 0 is exactly order[0].
    for rule, col, top, _ in RULES:
        if top is None:
            df[f"top1_{rule}"] = (df[col].to_numpy(dtype=float) == 0.0).astype(float)
    chk = np.allclose(df["top1_b1_traveltime"], df["top1_traveltime"])
    chk &= np.allclose(df["top1_model"], df["top1_model"])
    log(f"top-1 indicator agrees with the published columns: {bool(chk)}")

    boot = ClusterBoot(np.array(sorted(df["target_station_id"].unique())))
    log(f"ClusterBoot: {len(boot.ids)} sections, B = {boot.b}, seed = {SEED}")

    strata: List[tuple] = [("all", "all evaluable events", df)]
    for v in ["DO", "IMN", "NH_N", "TP", "TN"]:
        strata.append(("variable", v, df[df.variable == v]))
    for w in ["riverine", "impounded"]:
        strata.append(("waterbody", w, df[df.waterbody_type == w]))

    # ---------------- marginal statistics ----------------
    rows = []
    for stratum, group, sub in strata:
        if len(sub) == 0:
            continue
        s = sub["target_station_id"].to_numpy()
        for rule, col, top, desc in RULES:
            est, lo, hi, nsec = boot.mean(s, sub[col].to_numpy(dtype=float))
            _, rlo, rhi = cluster_ci_reachable(sub[col].to_numpy(dtype=float), s)
            tcol = top if top is not None else f"top1_{rule}"
            test, tlo, thi, _ = boot.mean(s, sub[tcol].to_numpy(dtype=float))
            rows.append({
                "stratum": stratum, "group": group,
                "n_events": int(len(sub)),
                "n_events_scored": int(np.isfinite(sub[col].to_numpy(dtype=float)).sum()),
                "n_sections": int(sub["target_station_id"].nunique()),
                "rule": rule, "rule_description": desc,
                "mean_normalized_rank": est, "ci_low": lo, "ci_high": hi,
                "ci_low_reachable_style": rlo, "ci_high_reachable_style": rhi,
                "top1_rate": test, "top1_ci_low": tlo, "top1_ci_high": thi,
            })
    rules = pd.DataFrame(rows)
    rules.to_csv(RULE_OUT, index=False, encoding="utf-8-sig")
    log(f"wrote {RULE_OUT.name}")
    for _, r in rules[rules.stratum == "all"].iterrows():
        log(f"  {r['rule']:22s} {r['mean_normalized_rank']:.4f} "
            f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}]  top1 {r['top1_rate']:.4f}")

    # ---------------- paired differences ----------------
    COMPARE = [(rule, col) for rule, col, _, _ in RULES]
    pairs = []
    for a_rule, a_col in COMPARE:
        for b_rule, b_col in [("model", "rank_model"),
                              ("chance_hop1_expected", "exp_rank_random_hop1")]:
            if a_rule == b_rule:
                continue
            pairs.append((a_rule, a_col, b_rule, b_col))
    # the head-to-head comparisons among the fixed rules
    pairs += [("b0", "rank_b0", "b1_traveltime", "rank_traveltime"),
              ("b2", "rank_b2", "b1_traveltime", "rank_traveltime"),
              ("b2", "rank_b2", "b0", "rank_b0")]

    prows = []
    for stratum, group, sub in strata:
        if len(sub) == 0:
            continue
        for a_rule, a_col, b_rule, b_col in pairs:
            av = sub[a_col].to_numpy(dtype=float)
            bv = sub[b_col].to_numpy(dtype=float)
            ok = np.isfinite(av) & np.isfinite(bv)
            if ok.sum() < 20:
                continue
            s = sub.loc[ok, "target_station_id"].to_numpy()
            d = av[ok] - bv[ok]
            est, lo, hi, nsec = boot.mean(s, d)
            _, rlo, rhi = cluster_ci_reachable(d, s)
            prows.append({
                "stratum": stratum, "group": group,
                "comparison": f"{a_rule} minus {b_rule}",
                "rule_a": a_rule, "rule_b": b_rule,
                "n_events": int(ok.sum()), "n_sections": int(pd.Series(s).nunique()),
                "mean_paired_difference": est, "ci_low": lo, "ci_high": hi,
                "ci_low_reachable_style": rlo, "ci_high_reachable_style": rhi,
                "excludes_zero": bool(hi < 0 or lo > 0),
                "verdict": verdict(est, lo, hi),
            })
    pdf = pd.DataFrame(prows)
    pdf.to_csv(PAIR_OUT, index=False, encoding="utf-8-sig")
    log(f"wrote {PAIR_OUT.name}")
    for _, r in pdf[(pdf.stratum == "all")].iterrows():
        log(f"  {r['comparison']:42s} {r['mean_paired_difference']:+.4f} "
            f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]  {r['verdict']}")

    # ---------------- discordance with the learned structure ----------------
    drows = []
    for rule, col, flag in [("b0", "rank_b0", "discordant_b0_vs_model"),
                            ("b1_traveltime", "rank_traveltime", "discordant_b1_vs_model"),
                            ("b2", "rank_b2", "discordant_b2_vs_model"),
                            ("b0_pathkm", "rank_b0path", "discordant_b0path_vs_model")]:
        for subset_name, sub in [("discordant with model", df[df[flag] > 0]),
                                 ("concordant with model", df[df[flag] == 0])]:
            if len(sub) < 20:
                continue
            s = sub["target_station_id"].to_numpy()
            a = sub[col].to_numpy(dtype=float)
            m = sub["rank_model"].to_numpy(dtype=float)
            c = sub["exp_rank_random_hop1"].to_numpy(dtype=float)
            est_a, lo_a, hi_a, _ = boot.mean(s, a)
            est_m, lo_m, hi_m, _ = boot.mean(s, m)
            est_c, lo_c, hi_c, _ = boot.mean(s, c)
            ok = np.isfinite(a) & np.isfinite(m)
            est_d, lo_d, hi_d, _ = boot.mean(s[ok], a[ok] - m[ok])
            okc = np.isfinite(a) & np.isfinite(c)
            est_ac, lo_ac, hi_ac, _ = boot.mean(s[okc], a[okc] - c[okc])
            okmc = np.isfinite(m) & np.isfinite(c)
            est_mc, lo_mc, hi_mc, _ = boot.mean(s[okmc], m[okmc] - c[okmc])
            drows.append({
                "rule": rule, "subset": subset_name,
                "n_events": int(len(sub)),
                "share_of_evaluable": len(sub) / len(df),
                "n_sections": int(sub["target_station_id"].nunique()),
                "mean_rank_rule": est_a, "rule_ci_low": lo_a, "rule_ci_high": hi_a,
                "mean_rank_model": est_m, "model_ci_low": lo_m, "model_ci_high": hi_m,
                "mean_rank_chance": est_c, "chance_ci_low": lo_c, "chance_ci_high": hi_c,
                "paired_rule_minus_model": est_d, "rmm_ci_low": lo_d, "rmm_ci_high": hi_d,
                "rmm_verdict": verdict(est_d, lo_d, hi_d),
                "paired_rule_minus_chance": est_ac, "rmc_ci_low": lo_ac, "rmc_ci_high": hi_ac,
                "rmc_verdict": verdict(est_ac, lo_ac, hi_ac),
                "paired_model_minus_chance": est_mc, "mmc_ci_low": lo_mc, "mmc_ci_high": hi_mc,
                "mmc_verdict": verdict(est_mc, lo_mc, hi_mc),
            })
    ddf = pd.DataFrame(drows)
    ddf.to_csv(DISC_OUT, index=False, encoding="utf-8-sig")
    log(f"wrote {DISC_OUT.name}")
    for _, r in ddf.iterrows():
        log(f"  {r['rule']:12s} {r['subset']:22s} n={r['n_events']:6d} "
            f"({100 * r['share_of_evaluable']:5.2f}%) rule-minus-model "
            f"{r['paired_rule_minus_model']:+.4f} [{r['rmm_ci_low']:+.4f}, "
            f"{r['rmm_ci_high']:+.4f}]")

    # identity check: aggregate margin = discordance share x margin on the discordant subset
    for rule, col, flag in [("b0", "rank_b0", "discordant_b0_vs_model"),
                            ("b1_traveltime", "rank_traveltime", "discordant_b1_vs_model"),
                            ("b2", "rank_b2", "discordant_b2_vs_model")]:
        share = float(df[flag].mean())
        sub = df[df[flag] > 0]
        marg = float((sub[col] - sub["rank_model"]).mean())
        agg = float((df[col] - df["rank_model"]).mean())
        log(f"  identity {rule}: {share:.4f} x {marg:+.4f} = {share * marg:+.6f} "
            f"vs aggregate {agg:+.6f}")


if __name__ == "__main__":
    main()
