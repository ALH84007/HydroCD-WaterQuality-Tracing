"""Recompute the main HydroCD results from the released data."""
import argparse
import os
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from openpyxl import load_workbook

from case_curves import verify_curves
from reproduce import RENDER
from verify_inventory import verify_inventory
from verify_source_data import verify_updated_panels

ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("HYDROCD_DATA_ROOT", ROOT.parent / "zenodo")).resolve()
SOURCE = DATA_ROOT / "source_data"
DERIVED = DATA_ROOT / "derived"
SHARES = ["l_share_pos", "u_share_pos", "r_share_pos"]


def csv(name):
    return pd.read_csv(DERIVED / name)


def workbook(name, sheet):
    return pd.read_excel(SOURCE / f"{name}.xlsx", sheet_name=sheet, engine="openpyxl")


def close(actual, expected, tolerance=1e-9):
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=0)


def verify_matched_forcing():
    records = workbook("Supplementary_Tables", "Table1")
    records = records[records.criterion.eq("C1_dominant_upstream")].set_index("arm")
    assert len(records) == 3
    result = {}
    for arm, generator, n, count, mean in [
        ("apcp", "R5_month_x_precip", 5403, 273, 213.734),
        ("q", "Q2_month_x_discharge", 10258, 554, 415.800),
        ("pq", "Q3_month_x_precip_x_discharge", 5403, 273, 227.160),
    ]:
        row = records.loc[arm]
        assert (row.generator, row.depth_level, row.n_eligible, row.n_chain) == (generator, 2, n, count)
        close(row.null_n_chain, mean)
        excess = (row.n_chain - row.null_n_chain) / row.n_eligible
        close(excess, row.excess)
        result[arm] = {"n_eligible": n, "n_observed": count, "archived_null_mean": mean,
                       "recomputed_excess_pp": excess * 100,
                       "archived_CI_pp": [row.excess_lo * 100, row.excess_hi * 100]}
    excesses = [row["recomputed_excess_pp"] for row in result.values()]
    assert [round(min(excesses), 2), round(max(excesses), 2)] == [.85, 1.35]
    return result


def verify_packaging():
    for name, (count, _) in RENDER.items():
        book = load_workbook(SOURCE / f"{name}.xlsx", read_only=True)
        expected = [chr(ord("a") + i) for i in range(count)] + ["metadata"]
        assert book.sheetnames == expected, name
        assert all(book[sheet].max_row > 1 for sheet in expected), name
        book.close()
    table = load_workbook(SOURCE / "Supplementary_Tables.xlsx", read_only=True)
    assert table.sheetnames == [f"Table{i}" for i in range(1,8)] + ["metadata"]
    table.close()
    png = SOURCE / "Supplementary_Fig2.png"
    assert hashlib.sha256(png.read_bytes()).hexdigest() == (
        "8a5d8c48c066f289da01a9a7395edb0573a3a5768f0840b73c9a007139ad9790"
    )
    config_manifest = pd.read_csv(ROOT / "run_configs.csv")
    assert len(config_manifest) == 8
    for row in config_manifest.itertuples():
        config = ROOT / "configs" / row.run_id / "config.json"
        assert hashlib.sha256(config.read_bytes()).hexdigest() == row.staged_config_sha256
        assert hashlib.sha256(config.with_name("split_manifest.json").read_bytes()).hexdigest() == row.split_manifest_sha256
        assert json.loads(config.read_text())["data_dir"] == "data"
    assert len(set(config_manifest.split_manifest_sha256)) == 1
    file = DERIVED / "reference_onset_support.parquet"
    assert pq.read_schema(file).names == [
        "release_row", "variable", "station_group", "w_positive", "dominant_source",
        "u_share_pos", "l_share_pos", "r_share_pos",
    ]


def verify():
    verify_packaging()
    inventory_result = verify_inventory(DERIVED)
    events = pd.read_parquet(DERIVED / "reference_onset_support.parquet")
    p = events[events.w_positive]
    assert len(events) == 178695 and len(p) == 37041
    assert events.release_row.is_unique
    assert p.dominant_source.eq("upstream").sum() == 10432
    assert int(events.u_share_pos.ge(.3).sum()) == 19494
    assert int(events.u_share_pos.gt(0).sum()) == 27236
    close(events[SHARES].sum(axis=1), np.ones(len(events)), 1e-12)
    dominance_values = p.dominant_source.value_counts()
    assert dominance_values.to_dict() == {"local_persistence": 18278, "upstream": 10432,
                                         "external_shock": 8331}
    normalized = p[SHARES].mean().to_numpy()
    close(normalized, [0.46492237278, 0.30749754986, 0.22758007737])
    all_fits = csv("fit_support_summary.csv")
    assert list(all_fits.n_comparable) == [37041, 29703, 35533, 37524, 31448, 27065, 35948, 23937]
    assert all_fits.n_onsets.eq(178695).all()
    close(all_fits[SHARES].mean(), [0.46379334284, 0.31147139668, 0.22473526048])
    close(all_fits[SHARES].std(), [0.00166682158, 0.00653154211, 0.00601719311])
    bound = csv("boundary_crossings.csv").query("row == 'Prefecture (city)'").iloc[0]
    assert (bound["count"], bound.n_events) == (6919,19494)
    crossing = bound["count"] / bound.n_events
    close(100 * crossing, 35.4929721965733)
    depth = csv("observed_chain_depth.csv")
    observed = depth.n_exact_eligible.iloc[::-1].cumsum().iloc[::-1].tolist()
    assert observed == [10432, 5044, 556, 138, 31, 10, 5]
    perm = csv("n1_permutations.csv")
    assert list(perm.perm) == list(range(500)) and perm.n_eligible.eq(10432).all()
    assert perm.generator.eq("N1_month_stratified").all()
    null_mean = perm.n_depth_ge_2.mean()
    close(null_mean, 405.218)
    excess = (observed[2] - null_mean) / observed[0]
    close(excess, .01445379601226994)
    back = csv("depth2_baseline.csv").iloc[0]
    assert back.n_placebo == 398
    close(back.n_placebo / back.n_eligible, .03815184049079755)
    fits = csv("forward_backward_fits.csv")
    delta = (fits.p2_obs - fits.p2_backward)*100
    close(delta, fits.fwd_minus_bwd*100)
    close([delta.min(), delta.max()], [.990099009901, 1.64078523293])
    no_do = csv("depth2_excluding_do.csv").iloc[0]
    assert (no_do.n_chain_ge2, no_do.n_eligible) == (117,4692)
    no_do_excess = (no_do.n_chain_ge2-no_do.null_n_chain_ge2)/no_do.n_eligible
    assert round(no_do_excess * 100, 1) == 1.2
    pv = workbook("Supplementary_Tables", "Table3")
    totals = [int(pv[k].sum()) for k in ["n_composite", "n_pv", "n_survive", "n_new", "n_lost"]]
    assert totals == [179831,278691,133707,144984,46124]
    growth = (totals[1]-totals[0])/totals[0]
    nh = pv.query("variable == 'NH_N'").iloc[0]
    swallowed = nh["N-SWALLOWED"]/nh.n_pv
    close([growth, swallowed], [98860/179831, 14795/30570])
    rank = workbook("Supplementary_Fig4", "c")
    differences = rank[rank.series.eq("discordant_event")].delta_rank
    assert len(differences) == 2180
    close(differences.mean(), .08504356198349936)
    outcomes = workbook("Supplementary_Fig4", "b")
    assert list(outcomes.rule) == ["b1_traveltime","b0","b2"]
    assert outcomes[["learned_better","tie","learned_worse"]].iloc[:2].values.tolist() == [
        [1230,10809,950],[1318,10628,1043]]
    place = csv("placement_replicates.csv")
    observed_geo = place.query("scheme == 'observed'").iloc[0]
    close(observed_geo.n_observable_onsets/observed_geo.n_original_onsets, observed_geo.attributable_frac)
    placement_summary = {}
    for name, group in place[place.scheme.ne("observed")].groupby("scheme"):
        assert group.n_sections.eq(1918).all()
        assert list(sorted(group.replicate.astype(int))) == list(range(500))
        placement_summary[name] = {"n": len(group), "median_pct": group.attributable_frac.median()*100}
    assert set(placement_summary) == {"R1_uniform", "R2_strahler"}
    lead = workbook("Supplementary_Fig5", "a")
    assert len(lead) == 556
    close(lead[["single_link_lead_h","cum_lead_max_h"]].median(), [140,256])
    corridor = workbook("Supplementary_Fig5", "c")
    assert len(corridor) == 19494 and corridor.top1_u_share.ge(.6).sum() == 18356
    thin = workbook("Supplementary_Fig6", "b")
    assert len(thin) == 253 and thin.events_orphaned.sum() == 24585
    assert (np.searchsorted(thin.events_orphaned.cumsum(), 24585*np.array([.5,.8,.9]))+1).tolist() == [58,118,155]
    signed = csv("published_signed_summary.csv").iloc[0]
    close([signed.L_event,signed.U_event,signed.R_event], [.37976213875,.35487221868,.26536564177])
    return {
        **inventory_result,
        "strict_source_data": verify_updated_panels(SOURCE, DERIVED),
        "observed_case_curves": verify_curves(SOURCE),
        "matched_forcing_C1_depth_ge_2": verify_matched_forcing(),
        "reference_onsets": len(events), "reference_comparable": len(p), "U_dominant_percent": 10432/len(p)*100,
        "S6_LUR_percent": (normalized*100).tolist(), "S6_fit_mean_percent": (all_fits[SHARES].mean()*100).tolist(),
        "S6_fit_sample_sd_pp": (all_fits[SHARES].std()*100).tolist(),
        "signed_C_over_Y_archived_percent": [signed[k]*100 for k in ("L_event","U_event","R_event")],
        "prefecture_crossing_percent": crossing*100, "depth_at_least_1_to_6": observed[1:],
        "timing_excess_pp": excess*100, "reverse_percent": back.n_placebo/back.n_eligible*100,
        "forward_minus_backward_range_pp": [delta.min(), delta.max()], "excluding_DO_excess_pp": no_do_excess*100,
        "variable_specific_count_increase_percent": growth*100,
        "NH3N_concealed_percent": swallowed*100, "discordant_rank_mean_difference": differences.mean(),
        "placement_groups": placement_summary, "placement_observed_percent": observed_geo.attributable_frac*100,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(verify(), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)
