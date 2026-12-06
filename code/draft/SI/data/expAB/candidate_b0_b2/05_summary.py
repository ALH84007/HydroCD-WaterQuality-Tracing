"""05 - assemble CANDIDATE_B0_B2_SUMMARY.md from the tables written by 01-04."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
OUT = ROOT / "draft" / "SI" / "data" / "expAB" / "candidate_b0_b2"
WORK = OUT / "work"
SUMMARY = OUT / "CANDIDATE_B0_B2_SUMMARY.md"

RULE_LABEL = {
    "chance_hop1_expected": "corrected chance (uniform over the reachable one-hop set)",
    "b0": "**B0** minimum along-channel distance",
    "b1_traveltime": "**B1** nearest admissible section",
    "b2": "**B2** maximum peak prewhitened \\|CCF\\| †",
    "model": "**learned structure**",
    "b0_pathkm": "B0 sensitivity: along-channel path distance",
}
ORDER = ["chance_hop1_expected", "b0", "b1_traveltime", "b2", "model", "b0_pathkm"]
FIVE = ["chance_hop1_expected", "b0", "b1_traveltime", "b2", "model"]


def esc(x) -> str:
    """Escape a table cell taken from a CSV so a literal | does not break the row."""
    return str(x).replace("|", "\\|")


def main() -> None:
    ev = pd.read_csv(WORK / "table_03_five_rules_events.csv", encoding="utf-8-sig",
                     dtype={"event_id": str, "target_station_id": str})
    rules = pd.read_csv(OUT / "table_04_rule_summary.csv", encoding="utf-8-sig")
    pairs = pd.read_csv(OUT / "table_04_paired_differences.csv", encoding="utf-8-sig")
    disc = pd.read_csv(OUT / "table_04_discordance.csv", encoding="utf-8-sig")
    uneval = pd.read_csv(OUT / "table_03_unevaluable.csv", encoding="utf-8-sig")
    defs = pd.read_csv(OUT / "table_03_rule_definitions.csv", encoding="utf-8-sig")
    chk = pd.read_csv(OUT / "table_01_reproduction_check.csv", encoding="utf-8-sig")
    agree = pd.read_csv(OUT / "table_02_b2_summary_agreement.csv", encoding="utf-8-sig")

    n_ev = len(ev)
    n_sec = ev["target_station_id"].nunique()

    def R(rule, stratum="all", group="all evaluable events"):
        return rules[(rules.stratum == stratum) & (rules.group == group)
                     & (rules.rule == rule)].iloc[0]

    def P(a, b, stratum="all", group="all evaluable events"):
        m = pairs[(pairs.stratum == stratum) & (pairs.group == group)
                  & (pairs.rule_a == a) & (pairs.rule_b == b)]
        return m.iloc[0] if len(m) else None

    def ci(r, e="mean_normalized_rank", lo="ci_low", hi="ci_high"):
        return f"{r[e]:.4f} [{r[lo]:.4f}, {r[hi]:.4f}]"

    def pci(r):
        return (f"{r['mean_paired_difference']:+.4f} "
                f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]")

    L = []
    A = L.append

    A("# Candidate selection: B0 and B2 added to the HydroCD edge-lag test")
    A("")
    A("`run_edge_lag_validation_reachable.py` scores three assignment rules - the learned "
      "structure, B1 (nearest admissible section) and uniform selection over the reachable "
      "one-hop set - on 12,989 evaluable events over 379 sections. B0 (minimum along-channel "
      "distance) and B2 (maximum peak prewhitened cross-correlation) had never been scored on "
      "any performance criterion. They are scored here, on the same events, the same candidate "
      "lists, the same anomaly ranks and the same section clusters, so all five rules are "
      "paired event by event.")
    A("")
    A("**Nothing outside this directory was written. `run_edge_lag_validation_reachable.py` and "
      "every existing output are untouched; `writing/` is untouched.**")
    A("")
    A("† **B2 is not a physics rule.** Its edge weights are peak AR(1)-prewhitened "
      "cross-correlations estimated on the training-period water-quality record. It reads the "
      "same data the learned structure is trained on, over the same stations, and only the "
      "candidate set is fixed by geometry. B0 and B1 read no water quality at all. Every "
      "comparison involving B2 below therefore answers a different question from B0 and B1: "
      "not *how far does geometry alone get you*, but *how far does a correlational read of the "
      "record get you without a model*. This caveat is repeated wherever a B2 number appears.")
    A("")
    A("The two record-reading rules are fitted on the same window: B2's correlations use "
      "timestamps 1-6,407 of 9,121 (`compute_train_ts_end_idx`), which is the same training "
      "split the learned structure was trained on, so neither is advantaged by the split. The "
      "events being scored span the whole record.")
    A("")

    # ---------------- 1 rule definitions ----------------
    A("## 1. Rule definitions and provenance")
    A("")
    A("| rule | definition | provenance (file:line) | tie-breaking | reads the WQ record |")
    A("|---|---|---|---|---|")
    for _, d in defs.iterrows():
        A(f"| `{d['rule']}` | {esc(d['definition'])} | `{esc(d['provenance'])}` | "
          f"{esc(d['tie_breaking'])} | {esc(d['uses_water_quality_record'])} |")
    A("")
    A("**B0's weight rule, confirmed against `run_zero_learning_baseline_b0.py:78-100`.** "
      "B0 assigns each admissible edge")
    A("")
    A("```")
    A("d = distance[src, dst]                      # :92")
    A("d = 1e6  where d is not finite or d <= 0    # :93")
    A("w = 1 / clamp(d, min=1e-6)                  # :94")
    A("per_lag = (w / n_allowed_lags) * lag_mask   # :96-97")
    A("```")
    A("")
    A("Summed over an edge's admissible lags the `n_allowed_lags` division cancels, so B0's "
      "ordering over candidates is exactly descending `1/d`, i.e. **ascending direct "
      "along-channel distance**, with an unavailable distance sent to 1e6 km and therefore "
      "ranked last. `distance` is the direct-pair matrix, i.e. `data/real/station_distances.csv` "
      "(1,604 pairs); a multi-hop candidate has no entry and takes the 1e6 substitution. The "
      "sensitivity variant `b0_pathkm` instead uses the along-channel distance accumulated over "
      "the minimum-travel-time path, which is defined for every candidate. It changes nothing "
      "in aggregate (section 4); the single cell where the two variants differ in verdict is "
      "total phosphorus against the corrected chance level (section 7.1), where both sit on the "
      "boundary.")
    A("")
    A("**Tie-breaking, stated explicitly for all rules.** Candidates are iterated in the "
      "insertion order of the Dijkstra result, which is ascending *exact continuous* travel "
      "time, and `min`/`max` return the first extremal element. Every fixed rule therefore "
      "breaks ties by ascending exact travel time. This is not a new convention: it is the one "
      "the published B1 rule already uses at "
      "`run_edge_lag_validation_reachable.py:272`, applied unchanged to B0 and B2. It matters "
      "for B0 (equal-distance candidates are rare) and for B2 (candidates with no B2 edge all "
      "score exactly 0 and are tied).")
    A("")
    A("**Restricted vs unrestricted form.** The published B1 rule selects among candidates that "
      "carry an observation at their own minimum feasible lag (`min(scored, ...)`). B0 and B2 "
      "are given the same restricted form so that all five rules are scored on the same 12,989 "
      "events. The unrestricted form - selecting over every admissible candidate regardless of "
      "observation - is computed separately and is what section 6 reports.")
    A("")

    # ---------------- 2 reproduction ----------------
    A("## 2. Reproduction of the existing pipeline")
    A("")
    A(f"The candidate lists are not stored in `table_edge_lag_candidate_rank_reachable.csv`, so "
      f"the geometry, the 30-day centred seasonal anomaly and the per-event candidate scoring of "
      f"`run_edge_lag_validation_reachable.py` were re-executed (functions copied verbatim, not "
      f"re-derived) and then checked against the published table. All "
      f"{int(chk['identical'].sum())} of {len(chk)} checks pass, including the pseudo-random "
      f"draws `rank_random_all` and `rank_random_hop1`, which can only agree if the whole "
      f"pipeline is bit-identical: same event order, same RNG stream, same candidate sets, same "
      f"anomalies. The re-derived B1 rule reproduces the published `rank_traveltime` "
      f"pick-for-pick.")
    A("")
    A(f"B2's correlation graph was recomputed by calling "
      f"`run_zero_learning_baseline_b2.py`'s own `compute_correlation_graph` (:296-407) with its "
      f"own prewhitening (:198-268) over the same 1,405 admissible pairs x 5 variables, on CPU, "
      f"with no retraining and without loading the model checkpoint (the topology / distance / "
      f"velocity matrices come from `dataset.processor.get_matrices()`, which is where "
      f"`06.6_extract_ulr_decomposition.py:55` gets them). The recomputed graph agrees with the "
      f"persisted `table_ablation_b2_correlation_graph_summary.csv` on "
      f"**{int(agree['match'].sum())} of {len(agree)}** fields - every prewhitening phi "
      f"statistic and every per-variable and aggregate |CCF| statistic.")
    A("")
    A(f"The B2 edge set (1,405 pairs) is exactly the reachable one-hop admissible set of the "
      f"candidate test: 1,604 direct pairs in `station_distances.csv`, of which 199 exceed the "
      f"172-hour window. Of the {int(len(ev)):,} events' "
      f"70,751 candidate rows, 30,577 are hop-1 and 30,509 carry a non-zero B2 weight; the 68 "
      f"hop-1 rows with weight 0 are edges on which no finite correlation could be estimated at "
      f"any admissible lag.")
    A("")

    # ---------------- 3 five-rule table ----------------
    A("## 3. The five rules")
    A("")
    A(f"n = {n_ev:,} events over {n_sec} sections. Lower normalized rank is better; 0 means the "
      "rule picked the most anomalous observed admissible candidate. Intervals are 95% "
      "percentile intervals from one global section-clustered bootstrap, B = 4,000, matching "
      "`het_analysis.py`'s `ClusterBoot` (:100-136) - one resample of the 379 sections drawn "
      "once and reused by every stratum and every comparison. The interval produced by "
      "`run_edge_lag_validation_reachable.py`'s own `cluster_ci` (an independent "
      "within-stratum resample) is in `table_04_rule_summary.csv` beside it; over all "
      f"{len(rules)} rule-by-stratum cells the two constructions differ by at most "
      f"{max(abs(rules['ci_low'] - rules['ci_low_reachable_style']).max(), abs(rules['ci_high'] - rules['ci_high_reachable_style']).max()):.4f} "
      "on a bound, and the three published rules reproduce "
      "`edge_lag_validation_reachable_summary.md` exactly in the point estimate.")
    A("")
    A("| rule | mean normalized rank | 95% CI (sections) | top-1 rate | 95% CI |")
    A("|---|---|---|---|---|")
    for r in ORDER:
        m = R(r)
        A(f"| {RULE_LABEL[r]} | {m['mean_normalized_rank']:.4f} | "
          f"[{m['ci_low']:.4f}, {m['ci_high']:.4f}] | {m['top1_rate']:.4f} | "
          f"[{m['top1_ci_low']:.4f}, {m['top1_ci_high']:.4f}] |")
    A("")
    sep, ovl = [], []
    for i, a in enumerate(FIVE):
        for b in FIVE[i + 1:]:
            ra, rb = R(a), R(b)
            if ra["ci_high"] < rb["ci_low"] or rb["ci_high"] < ra["ci_low"]:
                sep.append(f"{a} vs {b}")
            else:
                ovl.append(f"{a} vs {b}")
    A(f"**{len(ovl)} of the {len(ovl) + len(sep)} pairs of marginal intervals overlap**"
      + (f", the only separated pair being {', '.join(sep)}." if sep else "."))
    A("")
    A("Overlapping marginal intervals do not order the rules and are not read as a ranking "
      "here. In particular B0, B1, B2 and the learned structure cannot be separated from one "
      "another on this table alone. The paired differences of section 4 are the only "
      "comparisons that resolve, because pairing removes the between-section variance that "
      "dominates these marginal intervals; the marginal table is reproduced only because it is "
      "the form the manuscript currently quotes.")
    A("")

    # ---------------- 4 paired ----------------
    A("## 4. Paired differences")
    A("")
    A("Negative means the first rule points at a *more* anomalous section. An interval covering "
      "zero is NOT RESOLVED - it is not a finding of no difference.")
    A("")
    A("| comparison | n | mean paired difference | 95% CI (sections) | verdict |")
    A("|---|---|---|---|---|")
    for a, b in [("b0", "model"), ("b1_traveltime", "model"), ("b2", "model"),
                 ("chance_hop1_expected", "model"),
                 ("b0", "chance_hop1_expected"), ("b1_traveltime", "chance_hop1_expected"),
                 ("b2", "chance_hop1_expected"), ("model", "chance_hop1_expected"),
                 ("b0", "b1_traveltime"), ("b2", "b1_traveltime"), ("b2", "b0"),
                 ("b0_pathkm", "model"), ("b0_pathkm", "chance_hop1_expected")]:
        r = P(a, b)
        if r is None:
            continue
        A(f"| {a} minus {b} | {int(r['n_events']):,} | {r['mean_paired_difference']:+.4f} | "
          f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | {r['verdict']} |")
    A("")
    r_b0m, r_b1m, r_b2m = P("b0", "model"), P("b1_traveltime", "model"), P("b2", "model")
    r_b0c, r_b1c, r_b2c = (P("b0", "chance_hop1_expected"),
                           P("b1_traveltime", "chance_hop1_expected"),
                           P("b2", "chance_hop1_expected"))
    r_mc = P("model", "chance_hop1_expected")
    r_b0b1, r_b2b1 = P("b0", "b1_traveltime"), P("b2", "b1_traveltime")
    A("What resolves:")
    A("")
    A(f"- The learned structure is ahead of **B0** by {pci(r_b0m)} and of **B2** by "
      f"{pci(r_b2m)}, both resolved, alongside the already-published margin over B1 of "
      f"{pci(r_b1m)}.")
    A(f"- **B0 clears the corrected chance level** by {pci(r_b0c)}, resolved, and is "
      f"indistinguishable from B1: {pci(r_b0b1)} - NOT RESOLVED, so B0 and B1 cannot be ranked "
      "against each other.")
    A(f"- **B2 does not clear the corrected chance level**: {pci(r_b2c)}, an interval covering "
      "zero. B2 is not resolved from uniform selection over the reachable one-hop set. It is "
      f"resolved as *worse* than B1 ({pci(r_b2b1)}) and worse than B0 ({pci(P('b2', 'b0'))}). "
      "† B2 reads the water-quality record, so this is a statement about a correlational rule, "
      "not about physics.")
    A(f"- The learned structure clears the corrected chance level by {pci(r_mc)}.")
    A("")

    # ---------------- 5 discordance ----------------
    A("## 5. Discordance with the learned structure")
    A("")
    A("The aggregate margins above are small because the rules mostly pick the same section. "
      "Each margin is exactly (discordance share) x (margin on the discordant subset); the "
      "identity is verified numerically in `logs/04_bootstrap.log`.")
    A("")
    A("| rule | discordant events | share | sections | rank of rule | rank of model | "
      "rank of chance | rule minus model | verdict |")
    A("|---|---|---|---|---|---|---|---|---|")
    for r in ["b0", "b1_traveltime", "b2", "b0_pathkm"]:
        d = disc[(disc.rule == r) & (disc.subset == "discordant with model")].iloc[0]
        A(f"| {r} | {int(d['n_events']):,} | {100 * d['share_of_evaluable']:.2f}% | "
          f"{int(d['n_sections'])} | "
          f"{d['mean_rank_rule']:.4f} [{d['rule_ci_low']:.4f}, {d['rule_ci_high']:.4f}] | "
          f"{d['mean_rank_model']:.4f} [{d['model_ci_low']:.4f}, {d['model_ci_high']:.4f}] | "
          f"{d['mean_rank_chance']:.4f} [{d['chance_ci_low']:.4f}, {d['chance_ci_high']:.4f}] | "
          f"{d['paired_rule_minus_model']:+.4f} [{d['rmm_ci_low']:+.4f}, {d['rmm_ci_high']:+.4f}] | "
          f"{d['rmm_verdict']} |")
    A("")
    A("On the discordant subset, each rule against the corrected chance level:")
    A("")
    A("| rule | n | rule minus chance | verdict | model minus chance | verdict |")
    A("|---|---|---|---|---|---|")
    for r in ["b0", "b1_traveltime", "b2", "b0_pathkm"]:
        d = disc[(disc.rule == r) & (disc.subset == "discordant with model")].iloc[0]
        A(f"| {r} | {int(d['n_events']):,} | "
          f"{d['paired_rule_minus_chance']:+.4f} [{d['rmc_ci_low']:+.4f}, {d['rmc_ci_high']:+.4f}] | "
          f"{d['rmc_verdict']} | "
          f"{d['paired_model_minus_chance']:+.4f} [{d['mmc_ci_low']:+.4f}, {d['mmc_ci_high']:+.4f}] | "
          f"{d['mmc_verdict']} |")
    A("")
    d0 = disc[(disc.rule == "b0") & (disc.subset == "discordant with model")].iloc[0]
    d2 = disc[(disc.rule == "b2") & (disc.subset == "discordant with model")].iloc[0]
    A("The published B1 result - 16.78% of events discordant, a margin of -0.0850 [-0.1208, "
      "-0.0517] for model-minus-B1 on that subset - reproduces exactly in the point estimate. "
      "The interval here is [-0.1213, -0.0501] with the sign convention reversed (B1 minus "
      "model, +0.0850 [+0.0501, +0.1213]); the third-decimal difference in the bounds is the "
      "global-versus-within-stratum resample, not a different quantity. The two new rules "
      "extend the same pattern and sharpen it: "
      f"on their own discordant events, **B0 is resolved as worse than the corrected chance "
      f"level** ({d0['paired_rule_minus_chance']:+.4f} "
      f"[{d0['rmc_ci_low']:+.4f}, {d0['rmc_ci_high']:+.4f}]) and so is **B2** "
      f"({d2['paired_rule_minus_chance']:+.4f} "
      f"[{d2['rmc_ci_low']:+.4f}, {d2['rmc_ci_high']:+.4f}]), exactly as B1 already was. Where "
      "the learned structure departs from a fixed rule, the fixed rule is not merely "
      "uninformative but adversely selected: it is pointing at a *less* anomalous candidate "
      "than a coin toss over the reachable neighbours would.")
    A("")
    d1 = disc[(disc.rule == "b1_traveltime") & (disc.subset == "discordant with model")].iloc[0]
    A(f"B2 disagrees with the learned structure on {100 * d2['share_of_evaluable']:.2f}% of "
      f"events, against B1's {100 * d1['share_of_evaluable']:.2f}% and B0's "
      f"{100 * d0['share_of_evaluable']:.2f}%. A rule that reads the record disagrees with the "
      "learned structure *more* than a rule that reads only the map, and is further behind it "
      "where they disagree. †")
    A("")
    A(f"Agreement between the fixed rules themselves: B0 and B1 select the same section in "
      f"{100 * (1 - ev['discordant_b0_vs_b1'].mean()):.2f}% of events; B2 agrees with B1 in "
      f"{100 * (1 - ev['discordant_b2_vs_b1'].mean()):.2f}%.")
    A("")

    # ---------------- 6 unevaluable ----------------
    A("## 6. Unevaluable rate per rule")
    A("")
    A("A rule applied to the *full* admissible candidate set can select a section that carries "
      "no observation at its own minimum feasible lag; that event is then unrankable for that "
      "rule. Rules that systematically prefer better-observed sections would be flattered by "
      "absorbing this into the common evaluable set, so it is reported separately. The "
      "headline table of section 3 uses the restricted form of every rule, which is the form "
      "the published B1 rule already uses, so section 3 is unaffected by these rates.")
    A("")
    A("| rule | unrestricted pick unobserved | rate | note |")
    A("|---|---|---|---|")
    for _, u in uneval.iterrows():
        A(f"| {u['rule']} | {int(u['unrestricted_pick_unobserved']):,} / "
          f"{int(u['n_events']):,} | {u['unevaluable_rate']:.4f} | {esc(u['note'])} |")
    A("")
    A("The spread is real and it runs against B2: applied without regard to observation, B2 "
      f"would fail to produce a rankable pick on "
      f"{float(uneval[uneval.rule == 'b2'].iloc[0]['unevaluable_rate']) * 100:.2f}% of events "
      f"against {float(uneval[uneval.rule == 'b0'].iloc[0]['unevaluable_rate']) * 100:.2f}% for "
      f"B0 and {float(uneval[uneval.rule == 'b1'].iloc[0]['unevaluable_rate']) * 100:.2f}% for "
      "B1. B2's correlation weights are estimated from the record, and a well-observed section "
      "gives a better-determined correlation, yet B2 still selects unobserved sections more "
      "often - because its argmax roams further from the event section than a distance or "
      "travel-time argmin does. †")
    A("")
    A("The learned structure has no unrestricted form. Its assignment is read from the "
      "edge-contribution table, which only carries edges whose source is observed at the "
      "event, so its pick lies inside the observed candidate set by construction (0 of 12,989 "
      "model picks were unobserved; see `logs/01_rebuild.log`). This is a genuine asymmetry in "
      "its favour and it is stated rather than absorbed: the learned structure is never asked "
      "to choose a section it cannot see, while B0, B1 and B2 in unrestricted form are. The "
      "restricted forms used in section 3 remove the asymmetry, at the cost of giving the three "
      "fixed rules an observation filter they do not natively have.")
    A("")
    A(f"B2 additionally has a threshold that the candidate-selection form does not use. The "
      f"deployed B2 baseline keeps only edges with peak |CCF| >= 0.30; the candidate rule here "
      f"is a pure argmax with no threshold. On "
      f"{100 * (1 - ev['b2_pick_above_threshold'].mean()):.2f}% of events B2's selected "
      f"candidate would not have survived its own 0.30 threshold, and on "
      f"{100 * ev['b2_all_candidates_zero'].mean():.2f}% of events no candidate carries any B2 "
      "edge at all, so the pick there is decided entirely by the tie-break (ascending exact "
      "travel time), i.e. by B1. †")
    A("")

    # ---------------- 7 strata ----------------
    A("## 7. Secondary strata")
    A("")
    A("### 7.1 By variable")
    A("")
    A("| variable | n | sections | rule | mean rank | 95% CI | top-1 |")
    A("|---|---|---|---|---|---|---|")
    for v in ["DO", "IMN", "NH_N", "TP", "TN"]:
        for r in ORDER:
            m = R(r, "variable", v)
            A(f"| {v} | {int(m['n_events']):,} | {int(m['n_sections'])} | {r} | "
              f"{m['mean_normalized_rank']:.4f} | [{m['ci_low']:.4f}, {m['ci_high']:.4f}] | "
              f"{m['top1_rate']:.4f} |")
    A("")
    A("Paired differences by variable:")
    A("")
    A("| variable | comparison | n | mean paired difference | 95% CI | verdict |")
    A("|---|---|---|---|---|---|")
    for v in ["DO", "IMN", "NH_N", "TP", "TN"]:
        for a, b in [("b0", "model"), ("b2", "model"),
                     ("b0", "chance_hop1_expected"), ("b2", "chance_hop1_expected"),
                     ("b1_traveltime", "chance_hop1_expected"),
                     ("model", "chance_hop1_expected")]:
            r = P(a, b, "variable", v)
            if r is None:
                continue
            A(f"| {v} | {a} minus {b} | {int(r['n_events']):,} | "
              f"{r['mean_paired_difference']:+.4f} | "
              f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | {r['verdict']} |")
    A("")
    A("B0 clears the corrected chance level in one variable only (dissolved oxygen); in "
      "permanganate index, ammonia nitrogen, total phosphorus and total nitrogen the interval "
      "covers zero and the comparison is NOT RESOLVED - which is non-resolution, not a null. "
      "This is the same pattern already reported for B1, which also clears it only in dissolved "
      "oxygen. B2 clears it in none of the five. The learned structure clears it in four of the "
      "five, failing only on total nitrogen. The `b0_pathkm` variant additionally clears it on "
      "total phosphorus, with an upper bound of -0.0015; B0 itself is at +0.0007 on the same "
      "cell. Nothing should be built on either. †")
    A("")
    A("### 7.2 By water-body type")
    A("")
    A("| type | n | sections | rule | mean rank | 95% CI | top-1 |")
    A("|---|---|---|---|---|---|---|")
    for w in ["riverine", "impounded"]:
        for r in ORDER:
            m = R(r, "waterbody", w)
            A(f"| {w} | {int(m['n_events']):,} | {int(m['n_sections'])} | {r} | "
              f"{m['mean_normalized_rank']:.4f} | [{m['ci_low']:.4f}, {m['ci_high']:.4f}] | "
              f"{m['top1_rate']:.4f} |")
    A("")
    A("| type | comparison | n | mean paired difference | 95% CI | verdict |")
    A("|---|---|---|---|---|---|")
    for w in ["riverine", "impounded"]:
        for a, b in [("b0", "model"), ("b1_traveltime", "model"), ("b2", "model"),
                     ("b0", "chance_hop1_expected"), ("b1_traveltime", "chance_hop1_expected"),
                     ("b2", "chance_hop1_expected"), ("model", "chance_hop1_expected")]:
            r = P(a, b, "waterbody", w)
            if r is None:
                continue
            A(f"| {w} | {a} minus {b} | {int(r['n_events']):,} | "
              f"{r['mean_paired_difference']:+.4f} | "
              f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | {r['verdict']} |")
    A("")
    imp = P("model", "chance_hop1_expected", "waterbody", "impounded")
    A(f"On impounded sections ({int(R('model', 'waterbody', 'impounded')['n_events']):,} events, "
      f"{int(R('model', 'waterbody', 'impounded')['n_sections'])} sections) **nothing resolves**: "
      f"not B0, not B1, not B2, and not the learned structure, whose margin over the corrected "
      f"chance level there is {pci(imp)}. Every result in this file is carried by riverine "
      "sections. The impounded cells are reported because they are informative about scope, not "
      "because they support a ranking; their intervals cover zero and must not be read as "
      "evidence of equality.")
    A("")

    # ---------------- 8 what it adds ----------------
    A("## 8. What the two new arms do and do not add")
    A("")
    A("**What they add.**")
    A("")
    A(f"- The claim that the learned structure beats a fixed physical rule no longer rests on a "
      f"single fixed rule. B0 is a different rule from B1 - it minimises distance, not travel "
      f"time, and disagrees with B1 on {100 * ev['discordant_b0_vs_b1'].mean():.2f}% of events "
      f"- and the learned structure is ahead of it by {pci(r_b0m)}, resolved. These are not two "
      f"*independent* physical rules: they agree on "
      f"{100 * (1 - ev['discordant_b0_vs_b1'].mean()):.2f}% of events, because in a forest the "
      "nearest section by travel time is usually the nearest by distance too. The B0 arm is a "
      "robustness check on the choice of physical metric, not a second independent piece of "
      "evidence.")
    A(f"- A rule that reads the water-quality record without a model (B2) is also behind, by "
      f"{pci(r_b2m)}, resolved. That is a stronger control than B0 or B1: it shows the margin "
      "is not simply the difference between using the record and not using it. †")
    A(f"- B2 fails to clear the corrected chance level at all ({pci(r_b2c)}, NOT RESOLVED), so "
      "the availability of the record is not by itself sufficient to identify the implicated "
      "section; the structure imposed on it matters. †")
    A(f"- The adverse-selection finding generalises. On its own discordant events every fixed "
      f"rule - B0, B1, B2 - is resolved as *worse* than uniform selection over the reachable "
      f"one-hop set, while the learned structure is resolved as better on the same events. This "
      f"was previously a single observation about B1 and is now a property of all three fixed "
      f"rules. B0's interval is the weakest of the three, reaching to "
      f"{d0['rmc_ci_low']:+.4f}, so that arm is resolved but only just.")
    A("")
    A("**What they do not add.**")
    A("")
    A("- They do not enlarge the effect. The learned structure's margin over the corrected "
      f"chance level is unchanged at {pci(r_mc)}, and its margins over the fixed rules remain "
      "one to three hundredths of a rank unit on a scale from 0 to 1. B0's margin behind the "
      "learned structure is essentially B1's.")
    A("- They do not disturb the adjacency decomposition already reported in "
      "`edge_lag_validation_reachable_summary.md`: most of the apparent above-chance gap is "
      "graph adjacency, and B0 and B2 are scored against the same corrected chance level, so "
      "they inherit that finding rather than change it.")
    A("- **B0 and B1 cannot be ranked against each other.** Their paired difference is "
      f"{pci(r_b0b1)}, covering zero. Nothing here says minimum distance is better or worse "
      "than minimum travel time.")
    A("- They add nothing on impounded water bodies, where no rule resolves, and nothing on "
      "total nitrogen, where no rule resolves.")
    A("- B2's arm is not a physics baseline and must never be quoted as one. Its comparison "
      "answers whether a correlational read of the record suffices, not whether geometry "
      "suffices. †")
    A("- The unevaluable-rate table (section 6) shows the learned structure enjoys a structural "
      "advantage the fixed rules do not: it is never asked to pick a section it cannot see. The "
      "restricted forms scored in section 3 equalise this by giving the fixed rules the same "
      "filter, which is a concession to the fixed rules, not to the model - but it means the "
      "headline comparison is between a model that cannot pick blind and rules that have been "
      "prevented from doing so.")
    A("")

    # ---------------- 9 files ----------------
    A("## 9. Files")
    A("")
    A("### Read")
    A("")
    for f in [
        r"draft\SI\data\expAB\run_edge_lag_validation_reachable.py (pipeline copied verbatim)",
        r"draft\SI\data\expAB\run_zero_learning_baseline_b0.py (B0 weight rule, :78-100)",
        r"draft\SI\data\expAB\run_zero_learning_baseline_b2.py (loaded as a module; "
        r"compute_correlation_graph :296-407, prewhitening :198-268)",
        r"draft\SI\data\expAB\het_analysis.py (ClusterBoot, :100-136)",
        r"draft\SI\data\expAB\table_edge_lag_candidate_rank_reachable.csv (reproduction target)",
        r"draft\SI\data\expAB\table_ablation_b2_correlation_graph_summary.csv (agreement check)",
        r"draft\SI\data\expAB\edge_lag_validation_reachable_summary.md (published numbers)",
        r"wq_causal\utils\constraints.py (get_dynamic_sparse_edges)",
        r"wq_causal\data\data_processor.py (wq_tensor / wq_mask / get_matrices)",
        r"0511_ana\06_causal_attribution\06.6_extract_ulr_decomposition.py",
        r"0511_ana\06_causal_attribution\06.10_high_u_event_edge_contrib.csv",
        r"0511_ana\06_causal_attribution\06.10_high_u_event_decomposition.csv",
        r"data\real\stations_info.csv, topology.csv, station_distances.csv, "
        r"flow_velocity.csv, water_quality.parquet",
        r"experiments\20260330_052703\ (config, split_manifest; the checkpoint was NOT loaded)",
    ]:
        A(f"- `{f}`")
    A("")
    A("### Written (all under `draft\\SI\\data\\expAB\\candidate_b0_b2\\`)")
    A("")
    for f in [
        "01_rebuild_candidates.py, 02_b2_correlation_graph.py, 03_score_b0_b2.py, "
        "04_bootstrap.py, 05_summary.py",
        "logs/01_rebuild.log, logs/02_b2_graph.log, logs/03_score.log, logs/04_bootstrap.log, "
        "logs/05_summary.log",
        "table_01_reproduction_check.csv",
        "table_02_b2_correlation_edges.csv, table_02_b2_graph_summary_recomputed.csv, "
        "table_02_b2_summary_agreement.csv",
        "table_03_rule_definitions.csv, table_03_unevaluable.csv",
        "table_04_rule_summary.csv, table_04_paired_differences.csv, table_04_discordance.csv",
        "work/table_01_events.csv, work/table_01_candidates_long.csv, "
        "work/table_03_five_rules_events.csv",
        "CANDIDATE_B0_B2_SUMMARY.md",
    ]:
        A(f"- `{f}`")
    A("")
    A("No file outside this directory was created, modified or deleted.")
    A("")

    SUMMARY.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[05] wrote {SUMMARY} ({len(L)} lines)", flush=True)


if __name__ == "__main__":
    main()
