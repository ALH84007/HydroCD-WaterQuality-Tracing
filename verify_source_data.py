"""Cross-check every strict-cutoff panel and replacement supplemental table."""

import numpy as np
import pandas as pd


def check(actual, expected):
    pd.testing.assert_frame_equal(
        actual.reset_index(drop=True), expected[actual.columns].reset_index(drop=True),
        check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12)


def verify_updated_panels(source, derived):
    def workbook(name, sheet):
        return pd.read_excel(source / f"{name}.xlsx", sheet_name=sheet)

    def csv(name):
        return pd.read_csv(derived / f"{name}.csv")

    main = pd.read_parquet(derived/"main_analysis_onsets.parquet")
    comp = pd.read_parquet(derived/"composite_prefilter_onsets.parquet")
    pv = pd.read_parquet(derived/"variable_specific_onsets.parquet")
    histogram = main.groupby("duration_hours").size().rename("count").reset_index()
    check(workbook("Fig1","e"),histogram)
    dur=main.groupby("variable").duration_hours.agg(n_onsets="size",median_hours="median",mean_hours="mean")
    table5=workbook("Supplementary_Tables", "Table5")
    check(table5,dur.loc[table5.variable].reset_index())

    table3=workbook("Supplementary_Tables","Table3")
    rows=table3.variable
    inter=comp[comp.also_variable_specific].groupby("variable").size()
    recomputed=pd.DataFrame({"n_composite":comp.groupby("variable").size(),
                             "n_pv":pv.groupby("variable").size(), "n_survive":inter,
                             "N-SWALLOWED":pv.groupby("variable").concealed_by_open_composite.sum()})
    recomputed["n_new"]=recomputed.n_pv-recomputed.n_survive
    recomputed["n_lost"]=recomputed.n_composite-recomputed.n_survive
    recomputed["pct_new_swallowed"]=100*recomputed["N-SWALLOWED"]/recomputed.n_new
    recomputed["pct_pv_swallowed"]=100*recomputed["N-SWALLOWED"]/recomputed.n_pv
    check(table3[recomputed.columns],recomputed.loc[rows])
    assert table3[["N-SWALLOWED","N-BLANKROW","N-NOCROSS","N-SAMESTEP-OTHERLABEL"]].sum(axis=1).eq(table3.n_new).all()
    assert table3[["R-ALREADYOPEN","R-ISOLATED","R-FALLBACK"]].sum(axis=1).eq(table3.n_lost).all()
    fig5a=workbook("Fig5","a")
    check(fig5a,table3.set_index("variable").loc[fig5a.variable].reset_index())

    n1=csv("n1_permutations")
    depth=csv("observed_chain_depth")
    fig3a=workbook("Fig3","a")
    check(fig3a[fig3a.series.eq("observed")][depth.columns],depth)
    check(fig3a[fig3a.perm.notna()][n1.columns],n1)
    for depth_row in depth[depth.depth.between(1,5)].itertuples():
        col=n1[f"n_depth_ge_{depth_row.depth}"]
        np.testing.assert_allclose([col.mean(),col.quantile(.025),col.quantile(.975)],
                                   [depth_row.null_mean,depth_row.null_q025,depth_row.null_q975])
    assert depth.loc[depth.depth.eq(6),["null_mean","null_q025","null_q975"]].isna().all().all()
    supp1=workbook("Supplementary_Fig1","b")
    check(supp1[supp1.series.eq("N1")][n1.columns],n1)
    base=csv("depth2_baseline")
    check(supp1[supp1.series.eq("observed_and_backward")][base.columns],base)

    places=csv("placement_replicates")
    thinning=csv("thinning_replicates")
    check(workbook("Fig5","c"),places)
    check(workbook("Supplementary_Fig6","a"),thinning)
    assert places.n_original_onsets.eq(len(main)).all()
    np.testing.assert_allclose(places.attributable_frac,places.n_observable_onsets/places.n_original_onsets)
    np.testing.assert_allclose(thinning.attributable_frac_all,thinning.n_observable_onsets/thinning.n_events_retained)
    ref=places[places.scheme.eq("observed")].iloc[0]
    assert ref.n_observable_onsets==61869
    assert thinning[thinning.scheme.eq("baseline")].n_events_retained.item()==len(main)
    check(workbook("Supplementary_Fig7","a"),csv("fit_support_summary"))
    fits=csv("forward_backward_fits")
    for panel in ("b","c"):
        check(workbook("Supplementary_Fig7",panel),fits)
    draws=csv("n1_fit_permutations")
    assert len(draws)==5500 and draws.groupby("criterion").perm.nunique().eq(500).all()
    means=draws.groupby("criterion").p2.mean()
    labels=fits.run.replace({"baseline":"C1_dominant_upstream"})
    np.testing.assert_allclose(fits.p2_null,means.loc[labels].to_numpy())
    return {"duration_rows":int(histogram["count"].sum()),"table3_rows":len(table3),"table5_rows":len(table5),
            "strict_N1_draws":len(draws),"strict_placement_replicates":len(places)-1,
            "strict_thinning_replicates":len(thinning)-1}
