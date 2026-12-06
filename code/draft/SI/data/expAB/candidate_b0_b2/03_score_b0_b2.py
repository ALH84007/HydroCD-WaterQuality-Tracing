"""03 - score the B0 and B2 assignment rules on the published candidate lists.

Rules, on the candidate list of every evaluable event (identical events, identical
candidate lists, identical anomaly ranks as `table_edge_lag_candidate_rank_reachable.csv`,
verified bit-identical by 01):

  B0  minimum along-channel distance.
      `run_zero_learning_baseline_b0.py:92-98` gives B0 the edge weight
          d = distance[src, dst];  d <- 1e6 where not finite or <= 0
          w = 1 / clamp(d, min=1e-6)
          per_lag = (w / n_allowed_lags) * lag_mask
      Summed over the admissible lags of an edge the `n_allowed_lags` division cancels,
      so B0's ordering of candidates is exactly descending 1/d, i.e. ASCENDING direct
      along-channel distance, with an unavailable distance sent to 1e6 km and therefore
      ranked last.  `distance` is the direct pair matrix, i.e. `station_distances.csv`
      (1,604 pairs); a multi-hop candidate has no entry and takes the 1e6 substitution.
      A sensitivity variant `b0_pathkm` instead uses the along-channel distance
      accumulated over the minimum-travel-time path, which is defined for every
      candidate.

  B2  maximum peak prewhitened |CCF| inside the admissible lag window, from
      `table_02_b2_correlation_edges.csv` (recomputed by 02 with B2's own functions).
      A candidate absent from B2's edge set scores 0, which is what the zero-initialised
      `corr_matrix` of `run_zero_learning_baseline_b2.py:373-377` gives it.
      B2 IS NOT A PHYSICS RULE: it reads the water-quality record itself.

  TIE-BREAKING, all rules.  Candidates are iterated in the insertion order of the
  Dijkstra result, which is ascending exact (continuous) travel time, and `min`/`max`
  return the first extremal element.  Every rule therefore breaks ties by ascending
  exact travel time.  This is the convention the published travel-time rule already
  uses (`run_edge_lag_validation_reachable.py:272`), applied unchanged to B0 and B2.

  RESTRICTED vs UNRESTRICTED.  The published travel-time rule selects among candidates
  carrying an observation (`min(scored, ...)`); B0 and B2 are given the same restricted
  form so that all five rules are scored on the same 12,989 events.  The unrestricted
  form of each rule - selecting over every admissible candidate, observed or not - is
  also computed, and the share of events on which its pick carries no observation is
  reported as that rule's unevaluable rate.

Outputs
    work/table_03_five_rules_events.csv    per-event ranks and picks for all rules
    table_03_rule_definitions.csv          machine-readable rule provenance
    table_03_unevaluable.csv               unevaluable rate per rule
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
OUT = ROOT / "draft" / "SI" / "data" / "expAB" / "candidate_b0_b2"
WORK = OUT / "work"

EVENTS_IN = WORK / "table_01_events.csv"
CANDS_IN = WORK / "table_01_candidates_long.csv"
B2_EDGES = OUT / "table_02_b2_correlation_edges.csv"

EVENTS_OUT = WORK / "table_03_five_rules_events.csv"
DEFS_OUT = OUT / "table_03_rule_definitions.csv"
UNEVAL_OUT = OUT / "table_03_unevaluable.csv"

MISSING_DISTANCE_KM = 1.0e6   # run_zero_learning_baseline_b0.py:93
B2_CORR_THRESHOLD = 0.30      # run_zero_learning_baseline_b2.py --corr-threshold default


def log(m: str) -> None:
    print(f"[03] {m}", flush=True)


def main() -> None:
    ev = pd.read_csv(EVENTS_IN, encoding="utf-8-sig",
                     dtype={"event_id": str, "target_station_id": str,
                            "model_pick": str, "traveltime_pick": str,
                            "traveltime_pick_unrestricted": str})
    cd = pd.read_csv(CANDS_IN, encoding="utf-8-sig",
                     dtype={"event_id": str, "src_id": str})
    b2 = pd.read_csv(B2_EDGES, encoding="utf-8-sig",
                     dtype={"src_id": str, "dst_id": str})
    log(f"events {len(ev)}, candidate rows {len(cd)}, b2 edges {len(b2)}")

    # the evaluable set is exactly the published one
    ev = ev[ev["model_pick_observed"] == 1].copy()
    cd = cd[cd["event_id"].isin(set(ev["event_id"]))].copy()
    log(f"evaluable events {len(ev)}, sections {ev['target_station_id'].nunique()}")

    corr = {(r.src_id, r.dst_id): float(r.peak_abs_ccf) for r in b2.itertuples(index=False)}
    dst_of = dict(zip(ev["event_id"], ev["target_station_id"]))

    # candidate rows keep the file order, which is the Dijkstra insertion order of
    # script 01, i.e. ascending exact travel time -> the tie-break of every rule
    cd["b0_distance_km"] = np.where(np.isfinite(cd["direct_distance_km"]) &
                                    (cd["direct_distance_km"] > 0),
                                    cd["direct_distance_km"], MISSING_DISTANCE_KM)
    cd["b0_path_km"] = np.where(np.isfinite(cd["path_distance_km"]) &
                                (cd["path_distance_km"] > 0),
                                cd["path_distance_km"], MISSING_DISTANCE_KM)
    cd["b2_corr"] = [corr.get((s, dst_of[e]), 0.0)
                     for e, s in zip(cd["event_id"], cd["src_id"])]
    log(f"candidate rows with a B2 edge: {int((cd['b2_corr'] > 0).sum())} of {len(cd)}; "
        f"hop-1 candidate rows: {int(cd['is_hop1'].sum())}")

    rows = []
    for eid, g in cd.groupby("event_id", sort=False):
        obs = g[g["observed"] == 1]
        rec = {"event_id": eid}
        # restricted picks (among observed candidates) - the scored form
        i0 = int(obs["b0_distance_km"].to_numpy().argmin())
        i0p = int(obs["b0_path_km"].to_numpy().argmin())
        i1 = int(obs["k_min"].to_numpy().argmin())
        i2 = int(obs["b2_corr"].to_numpy().argmax())
        rec["b0_pick"] = obs["src_id"].iloc[i0]
        rec["rank_b0"] = float(obs["rank"].iloc[i0])
        rec["b0_pick_is_hop1"] = float(obs["is_hop1"].iloc[i0])
        rec["b0_pick_distance_km"] = float(obs["b0_distance_km"].iloc[i0])
        rec["b0path_pick"] = obs["src_id"].iloc[i0p]
        rec["rank_b0path"] = float(obs["rank"].iloc[i0p])
        rec["b1_pick_check"] = obs["src_id"].iloc[i1]
        rec["rank_b1_check"] = float(obs["rank"].iloc[i1])
        rec["b2_pick"] = obs["src_id"].iloc[i2]
        rec["rank_b2"] = float(obs["rank"].iloc[i2])
        rec["b2_pick_is_hop1"] = float(obs["is_hop1"].iloc[i2])
        rec["b2_pick_corr"] = float(obs["b2_corr"].iloc[i2])
        rec["b2_pick_above_threshold"] = float(obs["b2_corr"].iloc[i2] >= B2_CORR_THRESHOLD)
        rec["b2_all_candidates_zero"] = float(obs["b2_corr"].max() <= 0.0)
        # unrestricted picks (over every admissible candidate) -> unevaluable rate
        a = g
        rec["b0_pick_unres"] = a["src_id"].iloc[int(a["b0_distance_km"].to_numpy().argmin())]
        rec["b0_unres_observed"] = float(a["observed"].iloc[int(a["b0_distance_km"].to_numpy().argmin())])
        rec["b1_pick_unres"] = a["src_id"].iloc[int(a["k_min"].to_numpy().argmin())]
        rec["b1_unres_observed"] = float(a["observed"].iloc[int(a["k_min"].to_numpy().argmin())])
        rec["b2_pick_unres"] = a["src_id"].iloc[int(a["b2_corr"].to_numpy().argmax())]
        rec["b2_unres_observed"] = float(a["observed"].iloc[int(a["b2_corr"].to_numpy().argmax())])
        rec["n_cand_observed"] = int(len(obs))
        rec["n_cand_admissible"] = int(len(a))
        rows.append(rec)

    pk = pd.DataFrame(rows)
    df = ev.merge(pk, on="event_id", how="left", validate="one_to_one")

    # B1 must come out identical to the published travel-time rule
    same_pick = bool((df["b1_pick_check"].astype(str) == df["traveltime_pick"].astype(str)).all())
    same_rank = bool(np.allclose(df["rank_b1_check"].to_numpy(dtype=float),
                                 df["rank_traveltime"].to_numpy(dtype=float), atol=1e-12))
    log(f"B1 re-derivation identical to the published travel-time rule: "
        f"picks={same_pick}, ranks={same_rank}")
    if not (same_pick and same_rank):
        raise RuntimeError("B1 re-derivation does not match the published rule")
    same_unres = bool((df["b1_pick_unres"].astype(str)
                       == df["traveltime_pick_unrestricted"].astype(str)).all())
    log(f"B1 unrestricted pick identical to the published unrestricted rule: {same_unres}")

    # discordance flags
    for r in ["b0", "b1", "b2", "b0path"]:
        col = "traveltime_pick" if r == "b1" else f"{r}_pick"
        df[f"discordant_{r}_vs_model"] = (df[col].astype(str)
                                          != df["model_pick"].astype(str)).astype(float)
    df["discordant_b0_vs_b1"] = (df["b0_pick"].astype(str)
                                 != df["traveltime_pick"].astype(str)).astype(float)
    df["discordant_b2_vs_b1"] = (df["b2_pick"].astype(str)
                                 != df["traveltime_pick"].astype(str)).astype(float)

    df.to_csv(EVENTS_OUT, index=False, encoding="utf-8-sig")
    log(f"wrote {EVENTS_OUT.name} ({len(df)} rows)")

    # ---------------- unevaluable rates ----------------
    n = len(df)
    ue = []
    ue.append({
        "rule": "model", "n_events": n,
        "unrestricted_pick_unobserved": 0,
        "unevaluable_rate": 0.0,
        "note": "the learned structure's assignment is read off the edge-contribution "
                "table, which only carries edges whose source is observed at the event; "
                "its pick is therefore inside the observed set by construction and it has "
                "no unrestricted form. Events where a model pick existed but fell outside "
                "the observed candidate set: 0 of 12,989 (script 01 log).",
    })
    for rule, col, lab in [("b0", "b0_unres_observed", "minimum along-channel distance"),
                           ("b1", "b1_unres_observed", "nearest admissible section"),
                           ("b2", "b2_unres_observed", "maximum peak prewhitened |CCF|")]:
        k = int((df[col] == 0).sum())
        ue.append({"rule": rule, "n_events": n, "unrestricted_pick_unobserved": k,
                   "unevaluable_rate": k / n,
                   "note": f"{lab}, applied to the full admissible candidate set without "
                           "regard to observation; the pick then carries no observation at "
                           "its own minimum feasible lag and cannot be ranked."})
    k = int((df["n_cand_hop1"] == 0).sum())
    ue.append({"rule": "chance_hop1", "n_events": n, "unrestricted_pick_unobserved": k,
               "unevaluable_rate": k / n,
               "note": "uniform selection over the reachable one-hop set is undefined on "
                       "events with no observed hop-1 candidate."})
    ued = pd.DataFrame(ue)
    ued.to_csv(UNEVAL_OUT, index=False, encoding="utf-8-sig")
    log("unevaluable rates: " +
        ", ".join(f"{r.rule}={r.unevaluable_rate:.4f}" for r in ued.itertuples(index=False)))

    # ---------------- rule definitions ----------------
    defs = pd.DataFrame([
        {"rule": "chance_hop1_expected",
         "definition": "uniform selection over the observed candidates that are direct "
                       "upstream neighbours of the event section; scored by its exact "
                       "expectation, mean of i/(n-1) over that subset",
         "provenance": "run_edge_lag_validation_reachable.py:274-288",
         "tie_breaking": "not applicable (an expectation over the subset)",
         "uses_water_quality_record": "no (the reference distribution is geometric)"},
        {"rule": "b0",
         "definition": "argmin over the observed admissible candidates of the direct "
                       "along-channel distance in km; a candidate with no direct-pair "
                       "distance takes 1e6 km and is therefore ranked last",
         "provenance": "run_zero_learning_baseline_b0.py:92-98 (weight 1/d with the 1e6 "
                       "substitution); distances from data/real/station_distances.csv",
         "tie_breaking": "first candidate in ascending exact travel time",
         "uses_water_quality_record": "no"},
        {"rule": "b1",
         "definition": "argmin over the observed admissible candidates of the minimum "
                       "feasible lag k_min = floor(travel_hours / 4)",
         "provenance": "run_edge_lag_validation_reachable.py:272",
         "tie_breaking": "first candidate in ascending exact travel time",
         "uses_water_quality_record": "no"},
        {"rule": "b2",
         "definition": "argmax over the observed admissible candidates of the peak "
                       "AR(1)-prewhitened |cross-correlation| over the admissible lag "
                       "window, aggregated over the five variables by max; a candidate "
                       "outside B2's edge set scores 0",
         "provenance": "run_zero_learning_baseline_b2.py:296-407 (graph), :198-268 "
                       "(prewhitening), recomputed by 02_b2_correlation_graph.py",
         "tie_breaking": "first candidate in ascending exact travel time",
         "uses_water_quality_record": "YES - fitted on the training-period water-quality "
                                      "record, so B2 is not a zero-information physics rule"},
        {"rule": "model",
         "definition": "the upstream section carrying the largest summed normalized edge "
                       "support in the learned structure at the event",
         "provenance": "run_edge_lag_validation_reachable.py:220-228 over "
                       "06.10_high_u_event_edge_contrib.csv",
         "tie_breaking": "largest edge_u_support_norm; ties resolved by the stable sort "
                         "of pandas",
         "uses_water_quality_record": "YES - the structure is learned"},
        {"rule": "b0_pathkm",
         "definition": "sensitivity variant of B0: argmin of the along-channel distance "
                       "accumulated over the minimum-travel-time path, defined for "
                       "multi-hop candidates as well",
         "provenance": "this script; not part of run_zero_learning_baseline_b0.py",
         "tie_breaking": "first candidate in ascending exact travel time",
         "uses_water_quality_record": "no"},
    ])
    defs.to_csv(DEFS_OUT, index=False, encoding="utf-8-sig")
    log(f"wrote {DEFS_OUT.name}")

    # a few descriptive numbers for the summary
    log(f"B0 picks the same section as B1 in {100 * (1 - df['discordant_b0_vs_b1'].mean()):.2f}% "
        f"of events; B2 agrees with B1 in {100 * (1 - df['discordant_b2_vs_b1'].mean()):.2f}%")
    log(f"B2 picks a candidate whose peak |CCF| clears the 0.30 threshold in "
        f"{100 * df['b2_pick_above_threshold'].mean():.2f}% of events; "
        f"{100 * df['b2_all_candidates_zero'].mean():.2f}% of events have no candidate "
        "with any B2 edge at all")
    log(f"mean rank: b0 {df['rank_b0'].mean():.4f}, b1 {df['rank_traveltime'].mean():.4f}, "
        f"b2 {df['rank_b2'].mean():.4f}, model {df['rank_model'].mean():.4f}, "
        f"chance {df['exp_rank_random_hop1'].mean():.4f}, "
        f"b0path {df['rank_b0path'].mean():.4f}")


if __name__ == "__main__":
    main()
