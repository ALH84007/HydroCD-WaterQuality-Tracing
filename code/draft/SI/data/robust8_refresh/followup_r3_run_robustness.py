r"""Run-to-run robustness of the three heterogeneity results in the main text:
  (a) upstream support by Strahler order (headwater pattern),
  (b) flood-minus-dry difference in upstream support (paired within site),
  (c) ordering of upstream support among the five variables.

Frozen per-run event tables only. Each run is read on its OWN onsets with a
non-zero upstream term (the population used in the stability insert). Season
definitions, the paired contrast, the site-clustered bootstrap and the
minimum of 5 events per season are those of `expAB/het_analysis.py`, imported
unchanged. Site is the unit throughout.

Writes: followup_r3_strahler.csv, followup_r3_season.csv,
        followup_r3_variable_order.csv, followup_r3_SUMMARY.md
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXPAB = HERE.parent / "expAB"
sys.path.insert(0, str(EXPAB))
import het_analysis as het  # noqa: E402


RUNS = ["baseline", "seed52", "seed62", "seed72", "sparse005", "sparse02", "temp03", "temp07"]
COLS = ["event_id", "target_station_id", "variable", "event_timestamp", "u_norm",
        "u_share_pos", "l_share_pos", "r_share_pos", "dominant_source"]
VARS = ["TN", "DO", "IMN", "TP", "NH_N"]


def main() -> None:
    st = pd.read_csv(EXPAB / "het_station_hydro.csv", encoding="utf-8-sig")
    st["station_id"] = st.station_id.astype(int)
    st = st[["station_id", "basin", "strahler_order", "type_id"]].rename(
        columns={"station_id": "target_station_id"})

    boot = None
    srows, wrows, vrows, dorows = [], [], [], []
    for run in RUNS:
        d = pd.read_parquet(HERE / "per_run_events" / f"events_{run}.parquet", columns=COLS)
        d["target_station_id"] = d.target_station_id.astype(int)
        if boot is None:
            boot = het.ClusterBoot(np.sort(d.target_station_id.unique()))
        d = d[d.u_norm != 0].merge(st, on="target_station_id", how="left")
        d["month"] = pd.to_datetime(d.event_timestamp).dt.month
        lo = d.basin.map(lambda b: het.BASIN_FLOOD.get(b, het.NATIONAL_FLOOD)[0])
        hi = d.basin.map(lambda b: het.BASIN_FLOOD.get(b, het.NATIONAL_FLOOD)[1])
        d["season_basin"] = np.where((d.month >= lo) & (d.month <= hi), "flood", "dry")
        d["dom_local"] = (d.dominant_source == "local_persistence").astype(float)
        d["dom_up"] = (d.dominant_source == "upstream").astype(float)

        # (a) Strahler, site-equal means
        site = d.groupby("target_station_id").agg(
            u=("u_share_pos", "mean"), l=("l_share_pos", "mean"),
            order=("strahler_order", "first"), n=("event_id", "size"))
        overall_u = site.u.mean()
        band = site[site.order <= 3]
        row = dict(run=run, n_sites=len(site), overall_U=overall_u,
                   n_sites_order_le3=len(band), U_order_le3=band.u.mean(),
                   U_order_le3_minus_overall=band.u.mean() - overall_u,
                   LU_order_le3=(band.l - band.u).mean(),
                   LU_overall=(site.l - site.u).mean(),
                   U_order_4_6=site[(site.order >= 4) & (site.order <= 6)].u.mean(),
                   U_order_ge7=site[site.order >= 7].u.mean())
        for o in range(1, 8):
            sel = site[site.order == o] if o < 7 else site[site.order >= 7]
            row[f"U_order{o}{'+' if o == 7 else ''}"] = sel.u.mean()
            row[f"n_order{o}{'+' if o == 7 else ''}"] = len(sel)
        srows.append(row)

        # (b) paired flood minus dry
        for label, sub in (("all variables", d), ("dissolved oxygen", d[d.variable == "DO"])):
            p = het.paired_season(boot, sub, "season_basin", het.MIN_PAIR)
            if p is None:
                continue
            wrows.append(dict(
                run=run, subset=label, n_sites_paired=p["n_sections"],
                dU=p["dU_flood_minus_dry"], dU_lo=p["dU_flood_minus_dry_lo"],
                dU_hi=p["dU_flood_minus_dry_hi"], dU_direction=p["dU_flood_minus_dry_direction"],
                dLU=p["d_LminusU_flood_minus_dry"], dLU_lo=p["d_LminusU_flood_minus_dry_lo"],
                dLU_hi=p["d_LminusU_flood_minus_dry_hi"]))

        # (c) variable ordering, event-weighted mean U (Supplementary Text 6 convention)
        g = d.groupby("variable").u_share_pos.agg(["mean", "size"])
        order = " > ".join(g.loc[[v for v in VARS if v in g.index]].sort_values(
            "mean", ascending=False).index)
        vr = dict(run=run, ordering=order)
        for v in VARS:
            vr[f"U_{v}"] = g.loc[v, "mean"] if v in g.index else np.nan
            vr[f"n_{v}"] = int(g.loc[v, "size"]) if v in g.index else 0
        vrows.append(vr)
        print(f"{run:10s} orders<=3 U={row['U_order_le3']:.4f} (overall {overall_u:.4f}) | "
              f"flood-dry dU={wrows[-2]['dU']:+.4f} ({wrows[-2]['n_sites_paired']} sites) | {order}",
              flush=True)

    S = pd.DataFrame(srows); W = pd.DataFrame(wrows); V = pd.DataFrame(vrows)
    S.to_csv(HERE / "followup_r3_strahler.csv", index=False)
    W.to_csv(HERE / "followup_r3_season.csv", index=False)
    V.to_csv(HERE / "followup_r3_variable_order.csv", index=False)

    def disp(x):
        return f"{x.mean():.4f} / {x.std(ddof=1):.4f} / {x.min():.4f} / {x.max():.4f}"

    L = ["# Run-to-run robustness of the three heterogeneity results (R3)", "",
         "Frozen per-run event tables; each run on its own onsets with a non-zero upstream term; "
         "site is the unit; season definition, paired contrast and bootstrap from "
         "`expAB/het_analysis.py` unchanged. Dispersion = mean / s.d. (ddof 1) / min / max "
         "across the eight runs, not a confidence interval.", "",
         "## (a) Strahler order: headwater pattern", "",
         "Site-equal mean upstream share. Orders 1-3 versus all sites.", "",
         "| run | sites | sites, orders 1-3 | U orders 1-3 | U all | difference | L-U orders 1-3 | L-U all | U orders 4-6 | U orders 7+ |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in S.iterrows():
        L.append(f"| {r.run} | {r.n_sites} | {r.n_sites_order_le3} | {r.U_order_le3:.4f} | {r.overall_U:.4f} | "
                 f"{r.U_order_le3_minus_overall:+.4f} | {r.LU_order_le3:+.4f} | {r.LU_overall:+.4f} | "
                 f"{r.U_order_4_6:.4f} | {r.U_order_ge7:.4f} |")
    L += ["", f"U (orders 1-3) minus U (all sites), across runs: {disp(S.U_order_le3_minus_overall)}. "
          f"Positive in {int((S.U_order_le3_minus_overall > 0).sum())} of 8 runs. "
          f"U(orders 1-3) > U(orders 4-6) > U(orders 7+) in "
          f"{int(((S.U_order_le3 > S.U_order_4_6) & (S.U_order_4_6 > S.U_order_ge7)).sum())} of 8 runs.", "",
          "Mean U by single Strahler order (sites in brackets):", "",
          "| run | 1 | 2 | 3 | 4 | 5 | 6 | 7+ |", "|---|---|---|---|---|---|---|---|"]
    for _, r in S.iterrows():
        cells = []
        for o in range(1, 8):
            suf = "+" if o == 7 else ""
            cells.append("%.3f (%d)" % (r["U_order%d%s" % (o, suf)], int(r["n_order%d%s" % (o, suf)])))
        L.append(f"| {r.run} | " + " | ".join(cells) + " |")

    L += ["", "## (b) Flood minus dry, paired within site (basin-specific season)", "",
          "| run | subset | sites paired | U flood - dry | 95% CI | direction | L-U flood - dry |",
          "|---|---|---:|---:|---|---|---:|"]
    for _, r in W.iterrows():
        L.append(f"| {r.run} | {r.subset} | {r.n_sites_paired} | {r.dU:+.4f} | "
                 f"[{r.dU_lo:+.4f}, {r.dU_hi:+.4f}] | {r.dU_direction} | {r.dLU:+.4f} |")
    for lab in ("all variables", "dissolved oxygen"):
        x = W[W.subset == lab]
        L += ["", f"{lab}: U flood - dry across runs {disp(x.dU)}; higher in flood with an interval "
              f"excluding zero in {int((x.dU_direction == 'higher in flood').sum())} of {len(x)} runs; "
              f"sites paired {int(x.n_sites_paired.min())} to {int(x.n_sites_paired.max())}."]

    L += ["", "## (c) Ordering of mean upstream share among variables (event-weighted)", "",
          "| run | ordering | TN | DO | IMN | TP | NH3-N |", "|---|---|---:|---:|---:|---:|---:|"]
    for _, r in V.iterrows():
        L.append(f"| {r.run} | {r.ordering} | {r.U_TN:.4f} | {r.U_DO:.4f} | {r.U_IMN:.4f} | "
                 f"{r.U_TP:.4f} | {r.U_NH_N:.4f} |")
    n_same = int((V.ordering == V.ordering.iloc[0]).sum())
    L += ["", f"Identical ordering to the baseline in {n_same} of 8 runs. "
          f"NH3-N lowest in {int((V.ordering.str.endswith('NH_N')).sum())} of 8; "
          f"TN highest in {int((V.ordering.str.startswith('TN')).sum())} of 8; "
          f"DO above IMN, TP and NH3-N in "
          f"{int(((V.U_DO > V.U_IMN) & (V.U_DO > V.U_TP) & (V.U_DO > V.U_NH_N)).sum())} of 8."]
    (HERE / "followup_r3_SUMMARY.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
