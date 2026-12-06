"""Step 3 - collate the headline numbers of both arms into one digest.

Reads only the tables `02_discharge_conditioned_null.py` wrote in this directory,
plus, for the pre-stated comparison, `chains_precip/table_placebo_before_after_apcp.csv`
and `chains/table_excess_overall.csv` (READ ONLY).

Writes  table_headline.csv
        logs/03_collate.log
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[5] / 'draft' / 'SI' / 'data' / 'expAB' / 'chains_discharge'
PRECIP = Path(__file__).resolve().parents[5] / 'draft' / 'SI' / 'data' / 'expAB' / 'chains_precip'
CHAINS = Path(__file__).resolve().parents[5] / 'draft' / 'SI' / 'data' / 'expAB' / 'chains'
LINES: list[str] = []


def log(m: str = "") -> None:
    print(m, flush=True)
    LINES.append(m)


def fmt(e, lo, hi, v):
    return f"{e:+.4f} [{lo:+.4f}, {hi:+.4f}] {v}"


rows = []
for key in ("q", "pq"):
    o = pd.read_csv(OUT / f"table_excess_overall_{key}.csv", encoding="utf-8-sig")
    o = o[(o.window == "admissible") & (o.depth_level == 2)]
    log(f"\n=== arm {key}: overall excess, depth>=2, admissible window ===")
    for _, r in o.iterrows():
        log(f"  {r.criterion:22s} {r.generator:32s} n_elig {r.n_eligible:6,} "
            f"obs {r.p_obs:.4f} null {r.p_null:.4f} "
            f"excess {fmt(r.excess, r.excess_lo, r.excess_hi, r.excess_verdict)}")
        rows.append({"block": "overall", "arm": key, "criterion": r.criterion,
                     "generator": r.generator, "stratum": "all",
                     "est": r.excess, "lo": r.excess_lo, "hi": r.excess_hi,
                     "verdict": r.excess_verdict})

    s = pd.read_csv(OUT / f"table_excess_by_stratum_{key}.csv", encoding="utf-8-sig")
    s = s[(s.window == "admissible") & (s.depth_level == 2)]
    log(f"\n=== arm {key}: by stratum, depth>=2 ===")
    for st in ("low", "mid", "high", "rising", "falling_or_flat"):
        for _, r in s[s.stratum == st].iterrows():
            log(f"  {r.criterion:22s} {st:15s} {r.generator:32s} "
                f"n_elig {r.n_eligible:6,} obs {r.p_obs:.4f} null {r.p_null:.4f} "
                f"excess {fmt(r.excess, r.excess_lo, r.excess_hi, r.excess_verdict)}")
            rows.append({"block": "stratum", "arm": key, "criterion": r.criterion,
                         "generator": r.generator, "stratum": st,
                         "est": r.excess, "lo": r.excess_lo, "hi": r.excess_hi,
                         "verdict": r.excess_verdict})

    c = pd.read_csv(OUT / f"table_contrasts_{key}.csv", encoding="utf-8-sig")
    c = c[(c.window == "admissible") & (c.depth_level == 2)]
    log(f"\n=== arm {key}: contrasts on one shared section resample ===")
    for _, r in c.iterrows():
        log(f"  {r.criterion:22s} {r.contrast:22s} {r.generator:32s} "
            f"{fmt(r.excess_difference, r.lo, r.hi, r.verdict)}")
        rows.append({"block": "contrast", "arm": key, "criterion": r.criterion,
                     "generator": r.generator, "stratum": r.contrast,
                     "est": r.excess_difference, "lo": r.lo, "hi": r.hi,
                     "verdict": r.verdict})

    p = pd.read_csv(OUT / f"table_placebo_before_after_{key}.csv", encoding="utf-8-sig")
    p = p[(p.stratum == "all") & (p.depth_level == 2)]
    log(f"\n=== arm {key}: placebo, each window against its OWN null ===")
    for _, r in p.iterrows():
        adm = fmt(r.excess_admissible, r.excess_admissible_lo, r.excess_admissible_hi,
                  "")
        pla = fmt(r.excess_placebo, r.excess_placebo_lo, r.excess_placebo_hi, "")
        dif = fmt(r.excess_difference, r.excess_difference_lo,
                  r.excess_difference_hi, r.excess_difference_verdict)
        log(f"  {r.criterion:22s} {r.placebo:15s} {r.generator:32s}\n"
            f"      admissible {adm}\n"
            f"      placebo    {pla}\n"
            f"      difference {dif}   | observed ratio adm/pla {r.ratio_observed:.3f}")
        rows.append({"block": f"placebo_{r.placebo}", "arm": key,
                     "criterion": r.criterion, "generator": r.generator,
                     "stratum": "all", "est": r.excess_difference,
                     "lo": r.excess_difference_lo, "hi": r.excess_difference_hi,
                     "verdict": r.excess_difference_verdict})

    n = pd.read_csv(OUT / f"table_null_summary_{key}.csv", encoding="utf-8-sig")
    n = n[n.statistic == "p2"]
    log(f"\n=== arm {key}: permutation p-values on p2 ===")
    for _, r in n.iterrows():
        log(f"  {r.criterion:22s} {r.generator:32s} obs {r.observed:.4f} "
            f"null {r.null_mean:.4f} sd {r.null_sd:.4f} p {r.p_reported} "
            f"(n_perm {r.n_perm})")

log("\n=== the pre-stated comparison from chains_precip (READ ONLY) ===")
pp = pd.read_csv(PRECIP / "table_placebo_before_after_apcp.csv", encoding="utf-8-sig")
pp = pp[(pp.precip == "all") & (pp.depth_level == 2) & (pp.placebo == "future")
        & (pp.criterion == "C1_dominant_upstream")
        & (pp.generator == "R5_month_x_precip")]
for _, r in pp.iterrows():
    log(f"  arm P, C1, future, R5: admissible-minus-placebo "
        f"{r.excess_difference:+.4f} [{r.excess_difference_lo:+.4f}, "
        f"{r.excess_difference_hi:+.4f}] {r.excess_difference_verdict}")
cc = pd.read_csv(CHAINS / "table_excess_overall.csv", encoding="utf-8-sig")
cc = cc[(cc.depth_level == 2) & (cc.generator == "N1_month_stratified")
        & (cc.stratum == "ALL") & (cc.criterion.isin(
            ["C1_dominant_upstream", "C2_ushare_ge_0.30"]))]
for _, r in cc.iterrows():
    log(f"  chains/ full record, {r.criterion}, N1: "
        f"{r.excess:+.4f} [{r.excess_lo:+.4f}, {r.excess_hi:+.4f}] {r.excess_verdict}")

pd.DataFrame(rows).to_csv(OUT / "table_headline.csv", index=False, encoding="utf-8-sig")
(OUT / "logs" / "03_collate.log").write_text("\n".join(LINES), encoding="utf-8")
print("\nwrote table_headline.csv")
