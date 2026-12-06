"""Check event inventories and chain depths in the released data."""
from collections import deque

import numpy as np
import pandas as pd


def rebuild_depths(events, links):
    """Rebuild observed chain depths from the released directed links."""
    assert links.columns.tolist() == ["source_onset", "receiver_onset"]
    assert not links.duplicated().any()
    keys = events.release_row.to_numpy()
    positions = {key: index for index, key in enumerate(keys)}
    src = links.source_onset.map(positions).to_numpy(dtype=int)
    dst = links.receiver_onset.map(positions).to_numpy(dtype=int)
    counts = np.bincount(dst, minlength=len(events))
    outgoing = [[] for _ in keys]
    variables = events.variable.to_numpy()
    assert np.array_equal(variables[src], variables[dst])
    for a, b in zip(src, dst):
        outgoing[a].append(b)
    queue = deque(np.flatnonzero(counts == 0))
    seen = 0
    depth = np.zeros(len(events), dtype=np.int16)
    while queue:
        a = queue.popleft()
        seen += 1
        for b in outgoing[a]:
            depth[b] = max(depth[b], depth[a] + 1)
            counts[b] -= 1
            if counts[b] == 0:
                queue.append(b)
    assert seen == len(events), "Observed link graph is cyclic"
    return depth


def verify_inventory(derived):
    def rows(name):
        return pd.read_parquet(derived / f"{name}.parquet")

    main = rows("main_analysis_onsets")
    comparison = rows("composite_prefilter_onsets")
    variable = rows("variable_specific_onsets")
    support = rows("reference_onset_support")
    assert [len(main),len(comparison),len(variable)] == [178695,179831,278691]
    for table in (main,comparison,variable):
        assert table.release_row.is_unique
        assert (table.duration_hours == table.raw_bad_steps*4).all()
    assert np.array_equal(main.release_row, support.release_row)
    keep = comparison.release_row.isin(main.release_row)
    assert np.array_equal(keep, comparison.retained_in_main_analysis)
    assert keep.sum() == len(main)
    assert np.array_equal(comparison.release_row.isin(variable.release_row), comparison.also_variable_specific)
    assert np.array_equal(variable.release_row.isin(comparison.release_row), variable.also_composite_prefilter)
    shared = int(comparison.also_variable_specific.sum())
    assert (shared,len(variable)-shared,len(comparison)-shared)==(133707,144984,46124)
    main_variable = int(main.release_row.isin(variable.release_row).sum())
    excluded_variable = int((~keep & comparison.also_variable_specific).sum())
    assert (main_variable, excluded_variable) == (132816, 891)
    nh = variable.query("variable == 'NH_N'")
    assert (len(nh), nh.concealed_by_open_composite.sum()) == (30570,14795)
    for criterion, field, eligible in [("C1","depth_c1",support.dominant_source.eq("upstream")),
                                         ("C2","depth_c2",support.u_share_pos.ge(.3))]:
        d = rebuild_depths(main, rows(f"observed_links_{criterion}"))
        assert np.array_equal(d, main[field]), criterion
        assert eligible[main[field]>0].all()
    assert main.depth_c2.ge(2).sum() == 1072
    assert main.depth_c1.ge(2).sum() == 556
    thresholds = [("depth_u_gt_0", None), ("depth_u_ge_010", .1),
                  ("depth_u_ge_020", .2), ("depth_u_ge_040", .4),
                  ("depth_u_ge_050", .5), ("depth_u_ge_060", .6)]
    table_path = derived.parent / "source_data/Supplementary_Tables.xlsx"
    recomputed = []
    for field, threshold in thresholds:
        eligible = support.u_share_pos.gt(0) if threshold is None else support.u_share_pos.ge(threshold)
        assert eligible[main[field]>0].all()
        recomputed.append([eligible.sum(), *[main[field].ge(k).sum() for k in range(1,5)], main[field].max()])
    t7 = pd.read_excel(table_path, sheet_name="Table7")
    np.testing.assert_array_equal(recomputed, t7[["n_eligible","n_depth_ge_1","n_depth_ge_2",
                                                 "n_depth_ge_3","n_depth_ge_4","max_depth"]])
    duration = main.groupby("variable").duration_hours.agg(["size","median","mean"])
    t5 = pd.read_excel(table_path, sheet_name="Table5").set_index("variable")
    np.testing.assert_allclose(duration.loc[t5.index], t5[["n_onsets","median_hours","mean_hours"]])
    comparable = support[support.w_positive]
    assert len(comparable) == 37041 and comparable.release_row.is_unique
    u_by_variable = comparable.groupby("variable").u_share_pos.agg(["size", "mean"])
    t2 = pd.read_excel(table_path, sheet_name="Table2").set_index("variable")
    np.testing.assert_allclose(u_by_variable.loc[t2.index], t2[["n_events","mean_U"]])
    ranks = rows("anonymous_candidate_ranks")
    assert len(ranks) == 12989 and ranks.nearest_disagrees.sum() == 2180
    b1 = ranks.rank_b1_check-ranks.rank_model
    b0 = ranks.rank_b0-ranks.rank_model
    for delta, want in [(b1,(1230,10809,950)),(b0,(1318,10628,1043))]:
        assert (delta.gt(1e-12).sum(),delta.abs().le(1e-12).sum(),delta.lt(-1e-12).sum()) == want
    np.testing.assert_allclose(b1[ranks.nearest_disagrees].mean(),.08504356198349936)
    t6 = pd.read_excel(table_path, sheet_name="Table6")
    assert t6.rule.tolist()[:4] == ["model","b1_traveltime","b0","b2"]
    np.testing.assert_allclose(ranks[["rank_model","rank_b1_check","rank_b0","rank_b2"]].mean(),
                               t6.mean_normalized_rank.iloc[:4], rtol=0, atol=1e-12)
    pair = pd.read_csv(derived/"static_feasible_lags.csv")
    assert (len(pair),pair.downstream_id.nunique(),pair.hop1.sum()) == (3167,751,1405)
    assert np.array_equal(pair.k_min,np.floor(pair.travel_hours/pair.step_hours))
    assert pair.k_min.between(0,42).all() and pair.k_max.eq(42).all()
    return {"row_inventories":dict(main=len(main),prefilter_composite=len(comparison),variable_specific=len(variable),
                                  matched_main_prefilter=int(keep.sum()), matched_main_variable=main_variable,
                                  matched_composite_variable=shared, matched_all_three=main_variable,
                                  prefilter_only_vs_variable=len(comparison)-shared,
                                  variable_only_vs_prefilter=len(variable)-shared,
                                  window_excluded=len(comparison)-len(main),
                                  window_excluded_also_variable=excluded_variable),
            "recomputed_DAG_depths":{"C1":len(main),"C2":len(main)},
            "static_admissible_pairs":len(pair),"anonymous_rank_rows":len(ranks)}
