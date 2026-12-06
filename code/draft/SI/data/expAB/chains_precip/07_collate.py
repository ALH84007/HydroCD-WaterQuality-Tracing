"""Step 7 - print every headline number, compactly, for the summary."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[5] / 'draft' / 'SI' / 'data' / 'expAB' / 'chains_precip'
CH = Path(__file__).resolve().parents[5] / 'draft' / 'SI' / 'data' / 'expAB' / 'chains'
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)

C1, C2 = "C1_dominant_upstream", "C2_ushare_ge_0.30"


def rd(p):
    return pd.read_csv(p, encoding="utf-8-sig") if Path(p).exists() else None


def fmt(r):
    return (f"{r.excess:+.4f} [{r.excess_lo:+.4f},{r.excess_hi:+.4f}] "
            f"{r.excess_verdict}")


def arm(key, ov_name, mo_name, wd_name, pl_name, gens):
    print("\n" + "=" * 100)
    print(f"ARM {key}")
    print("=" * 100)
    ov = rd(OUT / ov_name)
    mo = rd(OUT / mo_name)
    wd = rd(OUT / wd_name)
    pl = rd(OUT / pl_name)
    if ov is None:
        print("  (not run)")
        return
    print("\n-- OVERALL excess in p2, depth>=2, admissible window --")
    d = ov[(ov.depth_level == 2) & (ov.window == "admissible")]
    for c in (C1, C2):
        for gname in gens:
            r = d[(d.criterion == c) & (d.generator == gname)]
            if len(r):
                r = r.iloc[0]
                print(f"  {c:22s} {gname:32s} n_elig {int(r.n_eligible):6,} "
                      f"n_chain {int(r.n_chain):5,} obs {r.p_obs:.4f} "
                      f"null {r.p_null:.4f} excess {fmt(r)}")

    print("\n-- WET/DRY SPLIT, depth>=2, admissible window --")
    d = mo[(mo.depth_level == 2) & (mo.window == "admissible")]
    col = "precip" if "precip" in mo.columns else "moisture"
    for c in (C1, C2):
        for gname in gens:
            for t in ("dry", "mid", "wet"):
                r = d[(d.criterion == c) & (d.generator == gname) & (d[col] == t)]
                if len(r):
                    r = r.iloc[0]
                    print(f"  {c:22s} {gname:32s} {t:3s} n_elig {int(r.n_eligible):6,} "
                          f"n_chain {int(r.n_chain):4,} obs {r.p_obs:.4f} "
                          f"null {r.p_null:.4f} excess {fmt(r)}")
            print()

    print("-- WET MINUS DRY difference of excesses, depth>=2, admissible --")
    if wd is not None:
        d = wd[(wd.depth_level == 2) & (wd.window == "admissible")]
        for c in (C1, C2):
            for gname in gens:
                r = d[(d.criterion == c) & (d.generator == gname)]
                if len(r):
                    r = r.iloc[0]
                    print(f"  {c:22s} {gname:32s} wet-dry "
                          f"{r.excess_wet_minus_dry:+.4f} [{r.lo:+.4f},{r.hi:+.4f}] "
                          f"{r.verdict}")

    print("\n-- PLACEBO, depth>=2 --")
    if pl is not None:
        col = "precip" if "precip" in pl.columns else "moisture"
        d = pl[pl.depth_level == 2]
        for c in (C1, C2):
            print(f"  {c}")
            for pb in ("future", "beyond_matched"):
                sub = d[(d.criterion == c) & (d.placebo == pb)]
                for t in ("all", "dry", "mid", "wet"):
                    s = sub[(sub[col] == t) & (sub.generator == gens[0])]
                    if len(s):
                        s = s.iloc[0]
                        print(f"    OBSERVED   {pb:15s} {t:3s} adm {s.p_admissible:.4f} "
                              f"pla {s.p_placebo:.4f} ratio {s.ratio_observed:.3f} "
                              f"diff {s.difference_observed:+.4f} "
                              f"[{s.difference_lo:+.4f},{s.difference_hi:+.4f}] "
                              f"{s.verdict_observed}")
                for gname in gens:
                    s = sub[(sub[col] == "all") & (sub.generator == gname)]
                    if len(s):
                        s = s.iloc[0]
                        print(f"    EXCESSES/{gname:32s} {pb:15s} "
                              f"adm {s.excess_admissible:+.4f} "
                              f"[{s.excess_admissible_lo:+.4f},{s.excess_admissible_hi:+.4f}] "
                              f"pla {s.excess_placebo:+.4f} "
                              f"[{s.excess_placebo_lo:+.4f},{s.excess_placebo_hi:+.4f}] "
                              f"ratio {s.ratio_of_excesses:.3f} "
                              f"diff {s.excess_difference:+.4f} "
                              f"[{s.excess_difference_lo:+.4f},{s.excess_difference_hi:+.4f}] "
                              f"{s.excess_difference_verdict}")


def main():
    print("=" * 100)
    print("BASELINE from chains/ (unmodified, for reference)")
    print("=" * 100)
    b = rd(CH / "table_excess_overall.csv")
    b = b[(b.depth_level == 2) & (b.criterion.isin([C1, C2]))]
    for _, r in b.iterrows():
        print(f"  {r.criterion:22s} {r.generator:24s} excess {r.excess:+.4f} "
              f"[{r.excess_lo:+.4f},{r.excess_hi:+.4f}] {r.excess_verdict}")
    p = rd(CH / "table_window_placebo_ci.csv")
    p = p[(p.depth_level == 2) & (p.criterion.isin([C1, C2]))]
    print("  placebo (observed ratios):")
    for _, r in p.iterrows():
        print(f"    {r.criterion:22s} {r.placebo:15s} adm {r.p_admissible:.4f} "
              f"pla {r.p_placebo:.4f} ratio {r.ratio:.3f}")

    arm("apcp  (REAL precipitation, 4-hourly / 6 h native, 2023-2024)",
        "table_excess_overall_apcp.csv", "table_excess_by_precip_apcp.csv",
        "table_wet_minus_dry_apcp.csv", "table_placebo_before_after_apcp.csv",
        ["R1_month_stratified", "R5_month_x_precip", "R6_month_x_precip_x_synchrony"])
    arm("chm   (REAL precipitation, DAILY, gauge-based, 2021-2022)",
        "table_excess_overall_chm.csv", "table_excess_by_precip_chm.csv",
        "table_wet_minus_dry_chm.csv", "table_placebo_before_after_chm.csv",
        ["R1_month_stratified", "R5_month_x_precip", "R6_month_x_precip_x_synchrony"])
    arm("humidity PROXY (whole record, NOT precipitation)",
        "table_excess_overall_precip.csv", "table_excess_by_moisture.csv",
        "table_wet_minus_dry.csv", "table_placebo_before_after.csv",
        ["N1_month_stratified", "N5_month_x_moisture",
         "N6_month_x_moisture_x_synchrony"])

    for key in ("apcp", "chm", "moisture"):
        a = rd(OUT / f"table_alldry_subgraph_{key}.csv")
        if a is None:
            continue
        print("\n" + "=" * 100)
        print(f"ALL-DRY / ALL-WET SUBGRAPH (secondary), source {key}")
        print("=" * 100)
        d = a[(a.depth_level == 2) & (a.window == "admissible")]
        for _, r in d.iterrows():
            print(f"  {r.subgraph:3s} {r.criterion:22s} n_elig {int(r.n_eligible):6,} "
                  f"n_chain {int(r.n_chain):4,} obs {r.p_obs:.4f} null {r.p_null:.4f} "
                  f"excess {fmt(r)}")
        d = a[(a.depth_level == 2) & (a.window.astype(str).str.startswith("admissible_vs"))]
        for _, r in d.iterrows():
            print(f"  {r.subgraph:3s} {r.criterion:22s} {r.window:28s} "
                  f"adm {r.p_obs:.4f} pla {r.p_null:.4f} "
                  f"ratio {r.ratio_obs_over_null:.3f} diff {fmt(r)}")


if __name__ == "__main__":
    main()
