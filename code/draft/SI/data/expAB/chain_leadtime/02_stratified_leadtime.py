"""Step 2 - warning lead time by stratum, with section-clustered intervals.

Five pre-stated cuts: determinand, first-level water-resource region (basin),
water-body type, Strahler band, and the edge's own `k_min` band. Basin, type and
Strahler band are attributes of the RECEIVING section - the section that would
have been warned - which is also the bootstrap cluster.

Uncertainty is the `ClusterBoot` of `het_analysis.py`: 4,000 replicates, one
global resample of sections reused by every stratum. Two cells are only ordered
if the interval on their DIFFERENCE, formed on the same resample, excludes zero;
an interval covering zero is NOT RESOLVED and is never written as "no
difference". Cells with fewer than 10 receiving sections have their n reported
and are not ranked.

DESCRIPTIVE. No multiplicity correction; 5 dimensions and 22 cells.

Writes:
  table_leadtime_by_stratum.csv
  table_leadtime_stratum_pairwise.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import leadtime_lib as L
from leadtime_lib import (CRITS, DELTA_T_H, LeadBoot, N_LAGS, OUT, PRIMARY,
                          diff_verdict, hist_by_section, kmin_band, load_links,
                          load_onsets, log, section_attrs, start_log)

MIN_SECTIONS_TO_RANK = 10


def cell_row(boot, sec_index, sub, label, dim, crit):
    sec = sub.dst.to_numpy()
    lead = sub.lead_h.to_numpy()
    u = np.unique(sec)
    # per-section sums, so every statistic is a ratio of two section-level sums
    agg = pd.DataFrame({"s": sec, "lead": lead})
    g = agg.groupby("s")
    s_ids = g.size().index.to_numpy()
    n_s = g.size().to_numpy().astype(float)
    sum_lead = g.lead.sum().to_numpy()
    n_gt24 = g.lead.apply(lambda x: (x > 24).sum()).to_numpy().astype(float)
    n_gt48 = g.lead.apply(lambda x: (x > 48).sum()).to_numpy().astype(float)

    m_est, m_rep = boot.reps(s_ids, sum_lead, n_s)
    m_lo, m_hi = np.nanpercentile(m_rep, [2.5, 97.5])
    g24, r24 = boot.reps(s_ids, n_gt24, n_s)
    g24_lo, g24_hi = np.nanpercentile(r24, [2.5, 97.5])
    g48, r48 = boot.reps(s_ids, n_gt48, n_s)
    g48_lo, g48_hi = np.nanpercentile(r48, [2.5, 97.5])

    H = hist_by_section({int(s): i for i, s in enumerate(s_ids)},
                        sec, sub.lag_steps.to_numpy(), len(s_ids))
    q = boot.quantiles(s_ids, H, qs=(0.10, 0.25, 0.50, 0.75, 0.90))

    row = {
        "criterion": crit, "dimension": dim, "stratum": label,
        "n_links": len(sub), "n_receiving_sections": int(len(u)),
        "n_section_pairs": int(sub.groupby(["src", "dst"]).ngroups),
        "median_lead_h": q[0.50][0], "median_lo": q[0.50][1], "median_hi": q[0.50][2],
        "q1_lead_h": q[0.25][0], "q3_lead_h": q[0.75][0],
        "p10_lead_h": q[0.10][0], "p90_lead_h": q[0.90][0],
        "mean_lead_h": m_est, "mean_lo": float(m_lo), "mean_hi": float(m_hi),
        "frac_gt_24h": g24, "frac_gt_24h_lo": float(g24_lo), "frac_gt_24h_hi": float(g24_hi),
        "frac_gt_48h": g48, "frac_gt_48h_lo": float(g48_lo), "frac_gt_48h_hi": float(g48_hi),
        "mean_kmin_h": float(sub.kmin_h.mean()),
        "median_excess_over_kmin_h": float(np.median(sub.excess_over_kmin_h)),
        "rankable": bool(len(u) >= MIN_SECTIONS_TO_RANK),
    }
    return row, (m_est, m_rep)


def main() -> None:
    start_log("02_stratified_leadtime")
    log("Step 2 - lead time by stratum. DESCRIPTIVE, section-clustered "
        "intervals, 4,000 replicates.")

    ev = load_onsets()
    sections = np.array(sorted(ev.station.unique()))
    boot = LeadBoot(sections)
    log(f"ClusterBoot: {boot.b:,} replicates over {len(sections):,} sections "
        f"(cluster = the RECEIVING section of a link)")
    attrs = section_attrs()

    rows, pairs = [], []
    for crit in CRITS:
        lk = load_links(crit)
        lk = lk.merge(attrs.rename(columns={"station": "dst"}), on="dst", how="left")
        assert lk.basin_en.notna().all(), "a receiving section has no basin"
        lk["kmin_band"] = kmin_band(lk.k_min.to_numpy())
        tag = "PRIMARY" if crit == PRIMARY else "sensitivity"
        log("")
        log(f"=== {crit} ({tag}) : {len(lk):,} links")

        dims = [("determinand", "variable"), ("basin", "basin_en"),
                ("waterbody_type", "type_en"), ("strahler_band", "strahler_band"),
                ("edge_kmin_band", "kmin_band")]
        for dim, col in dims:
            log(f"  -- {dim}")
            reps = {}
            labs = sorted(lk[col].dropna().unique())
            for lab in labs:
                sub = lk[lk[col] == lab]
                if len(sub) == 0:
                    continue
                r, mr = cell_row(boot, sections, sub, str(lab), dim, crit)
                rows.append(r)
                reps[str(lab)] = mr
                flag = "" if r["rankable"] else "   [<10 sections: NOT RANKED]"
                log(f"     {str(lab):24s} n_links {r['n_links']:6,}  "
                    f"sections {r['n_receiving_sections']:4d}  "
                    f"median {r['median_lead_h']:5.0f} h "
                    f"[{r['median_lo']:.0f},{r['median_hi']:.0f}]  "
                    f"mean {r['mean_lead_h']:6.1f} h "
                    f"[{r['mean_lo']:.1f},{r['mean_hi']:.1f}]{flag}")
            # pairwise differences of the MEAN lead, on the same resample
            rank_ok = {r["stratum"] for r in rows
                       if r["criterion"] == crit and r["dimension"] == dim and r["rankable"]}
            ks = [k for k in reps if k in rank_ok]
            n_res = 0
            for i in range(len(ks)):
                for j in range(i + 1, len(ks)):
                    a, b = ks[i], ks[j]
                    est, lo, hi, vd = diff_verdict(reps[a][1], reps[b][1],
                                                   reps[a][0], reps[b][0])
                    pairs.append({"criterion": crit, "dimension": dim,
                                  "cell_a": a, "cell_b": b,
                                  "mean_a_h": reps[a][0], "mean_b_h": reps[b][0],
                                  "difference_h": est, "diff_lo": lo, "diff_hi": hi,
                                  # the difference is symmetric, so PASS and
                                  # REVERSAL both mean "interval excludes zero,
                                  # the pair may be ordered"; NOT RESOLVED means
                                  # it may not, and is never "no difference"
                                  "verdict": vd,
                                  "resolved": vd in ("PASS", "REVERSAL")})
                    n_res += vd in ("PASS", "REVERSAL")
            if ks:
                log(f"     pairwise among the {len(ks)} rankable cells: "
                    f"{n_res} of {len(ks) * (len(ks) - 1) // 2} differences resolved "
                    f"(interval excludes zero); the rest are NOT RESOLVED and are "
                    f"not ordered")

    pd.DataFrame(rows).to_csv(OUT / "table_leadtime_by_stratum.csv", index=False,
                              encoding="utf-8-sig")
    pd.DataFrame(pairs).to_csv(OUT / "table_leadtime_stratum_pairwise.csv",
                               index=False, encoding="utf-8-sig")
    log("")
    log("02 done")


if __name__ == "__main__":
    main()
