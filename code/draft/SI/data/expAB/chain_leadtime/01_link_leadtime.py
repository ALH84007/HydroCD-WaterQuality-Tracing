"""Step 1 - the per-link warning lead time, the usable-warning shares, and the
comparison against the edge's own physical floor `k_min`.

DESCRIPTIVE AND OPERATIONAL. Nothing here tests whether a link is transport;
that is the job of the null permutations in `../chains/02_null_permutations.py`
and of Supplementary Text 12 and 14. This step only converts an already-computed
link set into the interval a downstream operator would have had.

Writes, into this directory:
  table_link_leadtime_overall.csv      moments and quantiles of the lead, per criterion
  table_link_leadtime_distribution.csv the full 43-bin distribution, per criterion
  table_usable_share.csv               share of links exceeding 4/8/12/24/48 h
  table_lead_vs_kmin.csv               lead minus 4*k_min, and the window-shape diagnostic
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import leadtime_lib as L
from leadtime_lib import (CRITS, DELTA_T_H, MAX_LAG, N_LAGS, OUT, PRIMARY,
                          THRESHOLDS_H, load_links, log, start_log)


def inv_cdf_quantile(lag: np.ndarray, q: float) -> float:
    """Inverse-CDF (type-1) quantile in hours, on the discrete 4 h lag grid.
    Used everywhere in this analysis so that point estimates and bootstrap
    intervals are the same functional."""
    h = np.bincount(np.asarray(lag, dtype=int), minlength=N_LAGS).astype(float)
    c = np.cumsum(h)
    return DELTA_T_H * int((c < q * c[-1]).sum())


def main() -> None:
    start_log("01_link_leadtime")
    log("Step 1 - per-link warning lead time. DESCRIPTIVE, not inferential.")
    log("lead_h = 4 * (downstream onset step - upstream onset step); by")
    log(f"construction lead lies in [4*k_min(edge), {4 * MAX_LAG}] h.")
    log("")

    over, dist, share, kmin_rows = [], [], [], []
    for crit in CRITS:
        lk = load_links(crit)
        lead = lk.lead_h.to_numpy()
        tag = "PRIMARY" if crit == PRIMARY else "sensitivity"
        log(f"--- {crit}  ({tag}) : {len(lk):,} links over "
            f"{lk.groupby(['src', 'dst']).ngroups:,} section pairs, "
            f"{lk.row_dst.nunique():,} distinct receiving onsets, "
            f"{lk.dst.nunique():,} receiving sections")

        qs = {q: inv_cdf_quantile(lk.lag_steps, q) for q in
              (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)}
        row = {
            "criterion": crit, "role": tag, "n_links": len(lk),
            "n_section_pairs": int(lk.groupby(["src", "dst"]).ngroups),
            "n_receiving_sections": int(lk.dst.nunique()),
            "n_receiving_onsets": int(lk.row_dst.nunique()),
            "mean_lead_h": float(lead.mean()), "sd_lead_h": float(lead.std(ddof=1)),
            "min_lead_h": float(lead.min()), "max_lead_h": float(lead.max()),
            "p05_lead_h": qs[0.05], "p10_lead_h": qs[0.10], "q1_lead_h": qs[0.25],
            "median_lead_h": qs[0.50], "q3_lead_h": qs[0.75],
            "p90_lead_h": qs[0.90], "p95_lead_h": qs[0.95],
            "iqr_lead_h": qs[0.75] - qs[0.25],
            "median_lead_h_numpy_interp": float(np.median(lead)),
        }
        over.append(row)
        log(f"    lead time (h): median {row['median_lead_h']:.0f}  "
            f"IQR {row['q1_lead_h']:.0f}-{row['q3_lead_h']:.0f}  "
            f"p10 {row['p10_lead_h']:.0f}  p90 {row['p90_lead_h']:.0f}  "
            f"mean {row['mean_lead_h']:.1f}  range {row['min_lead_h']:.0f}-{row['max_lead_h']:.0f}")

        h = np.bincount(lk.lag_steps.to_numpy(), minlength=N_LAGS).astype(float)
        cum = np.cumsum(h) / h.sum()
        for v in range(N_LAGS):
            dist.append({"criterion": crit, "lag_steps": v,
                         "lead_h": DELTA_T_H * v, "n_links": int(h[v]),
                         "frac": h[v] / h.sum(), "cum_frac": cum[v]})

        # ---- 2. usable-warning shares
        srow = {"criterion": crit, "role": tag, "n_links": len(lk)}
        for t in THRESHOLDS_H:
            srow[f"frac_gt_{t}h"] = float((lead > t).mean())
            srow[f"frac_ge_{t}h"] = float((lead >= t).mean())
            srow[f"n_gt_{t}h"] = int((lead > t).sum())
        srow["frac_eq_0h"] = float((lead == 0).mean())
        srow["n_eq_0h"] = int((lead == 0).sum())
        srow["frac_le_4h"] = float((lead <= 4).mean())
        share.append(srow)
        log("    usable share: " + "  ".join(
            f">{t} h {100 * srow[f'frac_gt_{t}h']:.1f}%" for t in THRESHOLDS_H))
        log(f"    links with lead <= 4 h (at or below one sampling step): "
            f"{int((lead <= 4).sum()):,} ({100 * srow['frac_le_4h']:.2f}%); "
            f"exactly 0 h: {srow['n_eq_0h']:,}")

        # ---- 5. against the physical floor
        ex = lk.excess_over_kmin_h.to_numpy()
        # uniform-over-window reference: if the model's admissible band carried no
        # information about WHEN the downstream onset falls, the lag would be flat
        # over each edge's own [k_min, 42].  This is a shape diagnostic, not a test.
        exp_h = np.zeros(N_LAGS)
        for k, n in zip(*np.unique(lk.k_min.to_numpy(), return_counts=True)):
            w = MAX_LAG - k + 1
            exp_h[k:MAX_LAG + 1] += n / w
        exp_cum = np.cumsum(exp_h) / exp_h.sum()
        exp_med = DELTA_T_H * int((np.cumsum(exp_h) < 0.5 * exp_h.sum()).sum())
        krow = {
            "criterion": crit, "role": tag, "n_links": len(lk),
            "mean_kmin_h": float(lk.kmin_h.mean()),
            "median_kmin_h": float(np.median(lk.kmin_h)),
            "mean_excess_over_kmin_h": float(ex.mean()),
            "median_excess_over_kmin_h": float(np.median(ex)),
            "p10_excess_h": float(np.percentile(ex, 10)),
            "q1_excess_h": float(np.percentile(ex, 25)),
            "q3_excess_h": float(np.percentile(ex, 75)),
            "p90_excess_h": float(np.percentile(ex, 90)),
            "frac_at_floor": float((lk.lag_steps == lk.k_min).mean()),
            "frac_within_1_step_of_floor": float((lk.lag_steps - lk.k_min <= 1).mean()),
            "frac_within_2_steps_of_floor": float((lk.lag_steps - lk.k_min <= 2).mean()),
            "frac_at_ceiling": float((lk.lag_steps == MAX_LAG).mean()),
            "frac_excess_gt_24h": float((ex > 24).mean()),
            "frac_excess_gt_48h": float((ex > 48).mean()),
            "mean_window_width_steps": float((MAX_LAG - lk.k_min + 1).mean()),
            "mean_window_pos": float(np.nanmean(lk.window_pos)),
            "median_window_pos": float(np.nanmedian(lk.window_pos)),
            "uniform_reference_median_lead_h": exp_med,
            "uniform_reference_frac_at_floor": float(exp_h[lk.k_min.min()] * 0 +
                                                     sum(n / (MAX_LAG - k + 1)
                                                         for k, n in zip(*np.unique(lk.k_min.to_numpy(),
                                                                                    return_counts=True))) / len(lk)),
        }
        kmin_rows.append(krow)
        log(f"    lead minus 4*k_min (h): median {krow['median_excess_over_kmin_h']:.0f}  "
            f"IQR {krow['q1_excess_h']:.0f}-{krow['q3_excess_h']:.0f}  "
            f"mean {krow['mean_excess_over_kmin_h']:.1f}")
        log(f"    at the floor (lag == k_min) {100 * krow['frac_at_floor']:.2f}%  "
            f"within 1 step {100 * krow['frac_within_1_step_of_floor']:.2f}%  "
            f"at the 168 h ceiling {100 * krow['frac_at_ceiling']:.2f}%")
        log(f"    WINDOW-SHAPE DIAGNOSTIC: mean position inside the edge's own "
            f"[k_min,42] window {krow['mean_window_pos']:.3f} (0.5 = flat); "
            f"a flat window would give a median lead of "
            f"{krow['uniform_reference_median_lead_h']:.0f} h against the "
            f"observed {row['median_lead_h']:.0f} h")

        # per-lag observed vs flat reference, appended to the distribution table
        for v in range(N_LAGS):
            dist[-N_LAGS + v]["frac_uniform_reference"] = exp_h[v] / exp_h.sum()
            dist[-N_LAGS + v]["cum_frac_uniform_reference"] = exp_cum[v]
        log("")

    pd.DataFrame(over).to_csv(OUT / "table_link_leadtime_overall.csv", index=False,
                              encoding="utf-8-sig")
    pd.DataFrame(dist).to_csv(OUT / "table_link_leadtime_distribution.csv",
                              index=False, encoding="utf-8-sig")
    pd.DataFrame(share).to_csv(OUT / "table_usable_share.csv", index=False,
                               encoding="utf-8-sig")
    pd.DataFrame(kmin_rows).to_csv(OUT / "table_lead_vs_kmin.csv", index=False,
                                   encoding="utf-8-sig")
    log("01 done")


if __name__ == "__main__":
    main()
