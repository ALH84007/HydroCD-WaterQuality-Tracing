"""Random-placement null model for the attribution geometry (pre-registration 30).

Question. Is the exponent of the thinning curve, and the attribution capacity of
the present network, a property of *where the sections are*, or a generic
property of a tree-shaped channel network?

Design (fixed before any result was seen, writing/30_PREREG_nullmodel.md).
1,918 sections are re-sited at random on the same mapped channel network, the
network and the section count held fixed, and the admissible geometry and the
whole thinning curve are recomputed. Two placement schemes:

  R1  uniform-random over candidate channel reaches;
  R2  stratified-random preserving the observed Strahler-order distribution,
      which controls for the known fact that real sections favour main stems.

Pure topology. No model, no retraining, no learned graph, no GPU.

Geometry. The reachable-set traversal, the travel-time accumulation and the
admissibility window are `run_station_thinning.reachable_upstream` itself,
imported rather than reimplemented, and the thinning draws use
`run_station_thinning.draw_retained`. The only thing this script adds is the
construction of the section-to-section graph for a placement that is not the
observed one, which the published CSVs cannot supply; that is done from the
reach network by `build_reach_network.py`, which reproduces `velocity.py`.

Fitting. The observed exponent 0.5643 with 95% CI [0.5414, 0.5899] was fitted on
the **stratified** scheme and **includes the f = 1 point**; this was verified
against `thinning_summary.md` (the fit block reads
`strat_raw = curves[curves.scheme == "stratified"]`, `xs = [1.0] + [1-p ...]`,
`ys = [baseline] + [...]`) and against Supplementary Text 17.3 before any fit was
run here. Every replicate is fitted the same way.

Usage
    python run_null_placement.py [--replicates 200] [--inner 20]
"""
from __future__ import annotations

import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT_DIR = ROOT / "draft" / "SI" / "data" / "expAB"
STATIONS_PATH = ROOT / "data" / "real" / "stations_info.csv"
EVENTS_PATH = ROOT / "draft" / "SI" / "data" / "table_w_positive_event_details.csv"

REPS_OUT = OUT_DIR / "table_null_placement_replicates.csv"
CURVE_OUT = OUT_DIR / "table_null_placement_curves.csv"
SUMMARY_OUT = OUT_DIR / "null_placement_summary.md"

# the three published quantities the pre-registration tests against
OBS_EXPONENT = 0.5643
OBS_EXP_CI = (0.5414, 0.5899)
OBS_ATTRIBUTABLE = 0.3462
OBS_PCT_ZERO = 60.84

N_SECTIONS = 1918
BASE_SEED = 20260806

_spec = importlib.util.spec_from_file_location("thin", OUT_DIR / "run_station_thinning.py")
_thin = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_thin)

_spec2 = importlib.util.spec_from_file_location("reachnet", OUT_DIR / "build_reach_network.py")
_rn = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(_rn)

P_GRID = _thin.P_GRID


# --------------------------------------------------------------------------
# placement -> section graph -> reachable sets


def contract(net, sel: np.ndarray, coeff=None, s_min=None):
    """Section-to-section reverse adjacency for a placement `sel` of reaches.

    Each placed section is linked to the nearest placed section downstream of it,
    with the travel time of equation (3) evaluated on the reach path between
    them, exactly as velocity.py did for the observed pairs. The travel-time
    line is the one in run_station_thinning.build_reverse_adjacency:
        travel_hours = distance_km / (v_max * 3.6 + 1e-6)
    """
    coeff = _rn.BASE_COEFF if coeff is None else coeff
    s_min = _rn.S_MIN_DEFAULT if s_min is None else s_min

    mask = np.zeros(net.n, dtype=bool)
    mask[sel] = True
    nsa = net.nearest_selected_ancestor(mask)
    child = sel[nsa[sel] >= 0]
    parent = nsa[child]
    if len(child) == 0:
        return {}
    length_m, wslope, dom, qmax = net.path_totals(child, parent)
    v = _rn.velocity(qmax, wslope, dom, coeff, s_min)
    # station_distance.py measures from the section's position along its host
    # reach, not from the reach ends; a section sited on a reach sits at its
    # midpoint in expectation, so half of each terminal reach is removed. Over
    # the 1,604 published pairs this brings the median ratio of reconstructed to
    # published distance from 1.052 to 0.998 and the median absolute deviation
    # from 5.19% to 2.35%.
    dist_km = np.maximum(length_m - 0.5 * (net.length[child] + net.length[parent]),
                         1.0) / 1000.0
    travel = dist_km / (v * 3.6 + 1e-6)
    good = np.isfinite(travel) & (travel > 0)

    radj: dict[int, list[tuple[int, float]]] = {}
    for c, p, t in zip(child[good], parent[good], travel[good]):
        radj.setdefault(int(p), []).append((int(c), float(t)))
    return radj


def reachable_sets(sel: np.ndarray, radj, window_h: float | None = None):
    """Admissible upstream sections of every placed section.

    `run_station_thinning.reachable_upstream` is called unmodified, so the
    accumulation rule and the 172 h window are the published ones. When a
    different window is requested the module constant is set for the duration of
    the call and restored, so there is still exactly one implementation.
    """
    if window_h is None:
        return {int(s): _thin.reachable_upstream(int(s), radj) for s in sel}
    old = _thin.MAX_TRAVEL_HOURS
    _thin.MAX_TRAVEL_HOURS = window_h
    try:
        return {int(s): _thin.reachable_upstream(int(s), radj) for s in sel}
    finally:
        _thin.MAX_TRAVEL_HOURS = old


# --------------------------------------------------------------------------
# evaluation, event-weighted


def evaluate_weighted(retained: np.ndarray, reach: dict, weight: dict) -> dict:
    """Same quantities as run_station_thinning.evaluate, with event counts.

    A section carries the number of onsets observed at it. `evaluate` filters the
    event table to the retained sections and reports the share of the survivors
    whose section has at least one retained admissible upstream section; that is
    the weighted share computed here. Verified against `evaluate` on the observed
    network before use.
    """
    retained_set = set(retained.tolist())
    counts = {s: len(reach[s] & retained_set) for s in retained_set}
    vals = np.fromiter(counts.values(), dtype=float, count=len(counts))
    w = np.array([weight.get(s, 0.0) for s in counts], dtype=float)
    has = vals > 0
    tot = w.sum()
    return {
        "n_stations_retained": int(len(retained_set)),
        "mean_upstream": float(vals.mean()) if vals.size else np.nan,
        "median_upstream": float(np.median(vals)) if vals.size else np.nan,
        "pct_zero": float((~has).mean() * 100.0) if vals.size else np.nan,
        "n_events_retained": float(tot),
        "attributable_frac_all": float(w[has].sum() / tot) if tot > 0 else np.nan,
        "section_frac_all": float(has.mean()) if vals.size else np.nan,
    }


def fit_exponent(base_y: float, curve: dict[float, float]) -> float:
    """The published fit: power law through f = 1 and the nine thinned points."""
    xs = np.array([1.0] + [1.0 - p for p in P_GRID])
    ys = np.array([base_y] + [curve[p] for p in P_GRID])
    o = np.argsort(xs)
    xs, ys = xs[o], ys[o]
    keep = ys > 0
    if keep.sum() < 3:
        return np.nan
    return float(np.polyfit(np.log(xs[keep]), np.log(ys[keep]), 1)[0])


def thinning_curve(sel: np.ndarray, reach: dict, weight: dict, basins: np.ndarray,
                   inner: int, rng: np.random.Generator):
    curve, curve_pz, curve_sec = {}, {}, {}
    for p in P_GRID:
        a, pz, sf = [], [], []
        for _ in range(inner):
            ret = _thin.draw_retained(sel, basins, p, "stratified", rng)
            r = evaluate_weighted(ret, reach, weight)
            a.append(r["attributable_frac_all"])
            pz.append(r["pct_zero"])
            sf.append(r["section_frac_all"])
        curve[p] = float(np.nanmean(a))
        curve_pz[p] = float(np.nanmean(pz))
        curve_sec[p] = float(np.nanmean(sf))
    return curve, curve_pz, curve_sec


# --------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", type=int, default=200)
    ap.add_argument("--inner", type=int, default=50)   # as in the published run
    ap.add_argument("--reuse", action="store_true",
                    help="rebuild the summary from existing replicate CSVs")
    args = ap.parse_args()

    t_start = time.time()
    stations = pd.read_csv(STATIONS_PATH, dtype=str)
    stations.columns = [c.lstrip("\ufeff") for c in stations.columns]
    station_ids = stations["station_id"].astype(str).to_numpy()
    st_basins = stations["basin"].astype(str).to_numpy()

    events = pd.read_csv(EVENTS_PATH, dtype=str)
    events.columns = [c.lstrip("\ufeff") for c in events.columns]
    events = events[["event_id", "target_station_id", "variable", "station_group"]]
    ev_counts = events["target_station_id"].value_counts()
    w_obs = np.array([float(ev_counts.get(s, 0.0)) for s in station_ids])
    print(f"[null] sections={len(station_ids)} events={len(events)} "
          f"(sum of section counts {w_obs.sum():.0f})", flush=True)

    # ---------------- frame A: the published station graph ----------------
    radj_pub = _thin.build_reverse_adjacency()
    reach_pub = {s: _thin.reachable_upstream(s, radj_pub) for s in station_ids}
    ov, _, _ = _thin.evaluate(station_ids, reach_pub, events)
    wv = evaluate_weighted(station_ids, reach_pub,
                           {s: w for s, w in zip(station_ids, w_obs)})
    print(f"[null] frame A (published CSVs): pct_zero={ov['pct_zero']:.2f}% "
          f"attributable={ov['attributable_frac_all']:.4%} mean_up={ov['mean_upstream']:.4f}",
          flush=True)
    print(f"[null] weighted evaluator check: pct_zero={wv['pct_zero']:.2f}% "
          f"attributable={wv['attributable_frac_all']:.4%} "
          f"(must equal the line above)", flush=True)

    # ---------------- reach network and the observed placement -------------
    net = _rn.ReachNetwork()
    ver = _rn.verify(net)
    obs_reach = net.station_reach
    ok = obs_reach >= 0
    obs_sel = np.unique(obs_reach[ok])
    print(f"[null] observed placement occupies {len(obs_sel)} distinct reaches "
          f"of {ok.sum()} mapped sections", flush=True)

    # candidate pool
    cand = np.flatnonzero(
        np.isfinite(net.qmax) & np.isfinite(net.slope) & (net.length > 0)
        & (net.basin >= 0))
    print(f"[null] candidate reaches: {len(cand):,} of {net.n:,}", flush=True)
    cand_order = net.order[cand]

    # observed Strahler distribution, taken from the reaches the sections occupy
    obs_orders = net.order[obs_reach[ok]]
    order_counts = pd.Series(obs_orders).value_counts().sort_index()
    print(f"[null] observed Strahler distribution: {order_counts.to_dict()}", flush=True)

    # ---------------- frame B: observed placement through the reach network
    radj_b = contract(net, obs_sel)
    # does the contraction reproduce the published section-to-section topology?
    topo = pd.read_csv(ROOT / "data" / "real" / "topology.csv", dtype=str)
    topo.columns = [c.lstrip("﻿") for c in topo.columns]
    s2r = dict(zip(net.station_ids, net.station_reach))
    pub_pairs = {(int(s2r.get(a, -1)), int(s2r.get(b, -1)))
                 for a, b in zip(topo["upstream_id"], topo["downstream_id"])}
    pub_pairs = {(a, b) for a, b in pub_pairs if a >= 0 and b >= 0 and a != b}
    got_pairs = {(int(c), int(p)) for p, lst in radj_b.items() for c, _ in lst}
    print(f"[null] contraction reproduces {len(pub_pairs & got_pairs)} of "
          f"{len(pub_pairs)} published section pairs "
          f"({len(got_pairs)} contracted edges)", flush=True)
    edge_check = (len(pub_pairs & got_pairs), len(pub_pairs), len(got_pairs))
    reach_b = reachable_sets(obs_sel, radj_b)
    w_by_reach: dict[int, float] = {}
    for s, r, w in zip(station_ids, obs_reach, w_obs):
        if r >= 0:
            w_by_reach[int(r)] = w_by_reach.get(int(r), 0.0) + w
    base_b = evaluate_weighted(obs_sel, reach_b, w_by_reach)
    print(f"[null] frame B (reach reconstruction, observed placement): "
          f"pct_zero={base_b['pct_zero']:.2f}% "
          f"attributable={base_b['attributable_frac_all']:.4%} "
          f"mean_up={base_b['mean_upstream']:.4f}", flush=True)

    basins_b = net.basin[obs_sel]
    rng = np.random.default_rng(BASE_SEED)
    cb, pzb, sfb = thinning_curve(obs_sel, reach_b, w_by_reach, basins_b, args.inner, rng)
    exp_b = fit_exponent(base_b["attributable_frac_all"], cb)
    print(f"[null] frame B exponent = {exp_b:.4f}  (published 0.5643)", flush=True)

    # ---------------- null replicates ----------------
    rows, curve_rows = [], []
    weights_pool = w_obs.copy()

    if args.reuse:
        reps = pd.read_csv(REPS_OUT)
        curves = pd.read_csv(CURVE_OUT)
        args.replicates = int(reps.groupby("scheme")["replicate"].nunique().min())
        print(f"[null] reusing {len(reps)} stored replicates", flush=True)
        write_summary(reps, curves, args, ov, base_b, exp_b, ver, len(cand),
                      order_counts, cb, edge_check)
        print(f"[null] rewrote {SUMMARY_OUT.name}")
        return

    for scheme in ("R1_uniform", "R2_strahler"):
        for rep in range(args.replicates):
            rng = np.random.default_rng([BASE_SEED, 1 if scheme.startswith("R1") else 2, rep])
            if scheme.startswith("R1"):
                sel = np.sort(rng.choice(cand, size=N_SECTIONS, replace=False))
            else:
                parts = []
                for o, k in order_counts.items():
                    pool = cand[cand_order == o]
                    if len(pool) < k:
                        parts.append(pool)
                    else:
                        parts.append(rng.choice(pool, size=int(k), replace=False))
                sel = np.sort(np.concatenate(parts))
            # events carried to the new sites by a random permutation of the
            # observed per-section counts: the null is that where the events are
            # is independent of the placement geometry
            w = {int(s): float(x) for s, x in
                 zip(sel, rng.permutation(weights_pool)[:len(sel)])}

            radj = contract(net, sel)
            reach = reachable_sets(sel, radj)
            base = evaluate_weighted(sel, reach, w)
            basins = net.basin[sel]
            curve, curve_pz, curve_sec = thinning_curve(sel, reach, w, basins,
                                                        args.inner, rng)
            expo = fit_exponent(base["attributable_frac_all"], curve)
            expo_sec = fit_exponent(base["section_frac_all"], curve_sec)
            rows.append({
                "scheme": scheme, "replicate": rep,
                "n_sections": int(len(sel)),
                "n_edges": int(sum(len(v) for v in radj.values())),
                "pct_zero": base["pct_zero"],
                "mean_upstream": base["mean_upstream"],
                "attributable_frac": base["attributable_frac_all"],
                "section_frac": base["section_frac_all"],
                "exponent": expo,
                "exponent_section_weighted": expo_sec,
            })
            for p in P_GRID:
                curve_rows.append({"scheme": scheme, "replicate": rep, "p": p,
                                   "attributable_frac": curve[p],
                                   "pct_zero": curve_pz[p],
                                   "section_frac": curve_sec[p]})
            if (rep + 1) % 10 == 0 or rep == 0:
                d = pd.DataFrame([r for r in rows if r["scheme"] == scheme])
                print(f"[null] {scheme} {rep+1}/{args.replicates}  "
                      f"pct_zero={d['pct_zero'].mean():.2f}%  "
                      f"attributable={d['attributable_frac'].mean():.4%}  "
                      f"exponent={d['exponent'].mean():.4f}  "
                      f"({time.time()-t_start:.0f} s)", flush=True)

    reps = pd.DataFrame(rows)
    curves = pd.DataFrame(curve_rows)
    reps.to_csv(REPS_OUT, index=False)
    curves.to_csv(CURVE_OUT, index=False)
    print(f"[null] wrote {REPS_OUT.name}, {CURVE_OUT.name}", flush=True)

    write_summary(reps, curves, args, ov, base_b, exp_b, ver, len(cand),
                  order_counts, cb, edge_check)
    print(f"[null] wrote {SUMMARY_OUT.name}  ({time.time()-t_start:.0f} s total)")


# --------------------------------------------------------------------------


def _ci(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def _two_sided_p(null, obs):
    null = np.asarray(null, dtype=float)
    null = null[np.isfinite(null)]
    n = len(null)
    lo = (null <= obs).sum()
    hi = (null >= obs).sum()
    return float(min(1.0, 2.0 * min(lo, hi) / n)), n


def write_summary(reps, curves, args, ov, base_b, exp_b, ver, n_cand,
                  order_counts, cb, edge_check) -> None:
    L = [
        "# Random-placement null model",
        "",
        f"Pre-registration: `writing/30_PREREG_nullmodel.md`, experiment one. "
        f"Replicates completed: {args.replicates} per scheme, "
        f"{args.inner} thinning draws per removal fraction within each replicate.",
        "Pure topology: no model, no retraining, no learned graph.",
        "",
        "## What was held fixed",
        "",
        f"- the mapped channel network ({n_cand:,} candidate reaches carrying a "
        "finite discharge sample, a finite slope and a first-level region)",
        f"- the section count, {N_SECTIONS}",
        "- the admissibility window, 172 h, and the travel-time accumulation, both "
        "taken from `run_station_thinning.reachable_upstream` by import",
        "- the fitting procedure: power law through the f = 1 point and the nine "
        "thinned points of the **stratified** scheme, as in `thinning_summary.md`",
        "",
        "## Reproduction of the published geometry",
        "",
        "Equation (3) is re-evaluated from the reach network so that placements "
        "other than the observed one can be scored. Against the published "
        f"`flow_velocity.csv` and `station_distances.csv`, over {ver['n_compared']} "
        f"of {ver['n_edges']} section pairs resolvable as a reach path:",
        "",
        f"- velocity: correlation {ver['v_corr']:.4f}, median relative error "
        f"{ver['v_median_rel_err']:.3%}, 90th percentile {ver['v_p90_rel_err']:.3%}",
        f"- along-channel distance: correlation {ver['d_corr']:.4f}, median "
        f"relative error {ver['d_median_rel_err']:.3%}",
        f"- section-to-section topology: the contraction of the reach network "
        f"under the observed placement reproduces {edge_check[0]} of the "
        f"{edge_check[1]} published pairs, and produces {edge_check[2]} pairs in "
        f"total",
        "",
        "| frame | sections with no admissible upstream section | attributable "
        "fraction | thinning exponent |",
        "|---|---|---|---|",
        f"| published station graph (`run_station_thinning.py`) | "
        f"{ov['pct_zero']:.2f}% | {ov['attributable_frac_all']:.2%} | "
        f"{OBS_EXPONENT:.4f} |",
        f"| reach reconstruction, observed placement | {base_b['pct_zero']:.2f}% | "
        f"{base_b['attributable_frac_all']:.2%} | {exp_b:.4f} |",
        "",
        "The second row is the frame in which the null replicates are computed. "
        "Where it differs from the first, the difference is a property of the "
        "reconstruction and not of the placement, and the null distributions "
        "below should be read against both rows.",
        "",
        "## Observed Strahler distribution preserved by R2",
        "",
        "| Strahler order | " + " | ".join(str(int(o)) for o in order_counts.index) + " |",
        "|---" * (len(order_counts) + 1) + "|",
        "| sections | " + " | ".join(str(int(v)) for v in order_counts.values) + " |",
        "",
        "## Null distributions",
        "",
        "| scheme | quantity | null median | null 95% CI | observed | two-sided p |",
        "|---|---|---|---|---|---|",
    ]

    stats = {}
    for scheme, g in reps.groupby("scheme"):
        for key, obs, label in (
            ("exponent", OBS_EXPONENT, "thinning exponent"),
            ("attributable_frac", OBS_ATTRIBUTABLE, "attributable fraction"),
            ("pct_zero", OBS_PCT_ZERO, "no-upstream share (%)"),
        ):
            lo, hi = _ci(g[key])
            p, n = _two_sided_p(g[key], obs)
            med = float(np.nanmedian(g[key]))
            stats[(scheme, key)] = (med, lo, hi, p, n)
            fmt = "{:.4f}" if key == "exponent" else ("{:.2f}" if key == "pct_zero" else "{:.4f}")
            L.append(f"| {scheme} | {label} | {fmt.format(med)} | "
                     f"[{fmt.format(lo)}, {fmt.format(hi)}] | {fmt.format(obs)} | "
                     f"{p:.4f} (n={n}) |")

    L += ["", "The observed exponent carries its own interval, "
          f"[{OBS_EXP_CI[0]:.4f}, {OBS_EXP_CI[1]:.4f}]; criterion Q1 is read on "
          "whether that interval and the null interval overlap.", ""]

    # ---- criteria
    L += ["## Pre-registered criteria", ""]
    verdicts = {}
    for scheme in sorted(reps["scheme"].unique()):
        lo, hi = stats[(scheme, "exponent")][1], stats[(scheme, "exponent")][2]
        overlap = not (hi < OBS_EXP_CI[0] or lo > OBS_EXP_CI[1])
        verdicts[(scheme, "Q1")] = "FAIL" if overlap else "PASS"
        gap = (OBS_EXP_CI[0] - hi) if hi < OBS_EXP_CI[0] else (lo - OBS_EXP_CI[1])
        L.append(f"**Q1 ({scheme}) — {verdicts[(scheme,'Q1')]}.** Null exponent 95% CI "
                 f"[{lo:.4f}, {hi:.4f}] against the observed "
                 f"[{OBS_EXP_CI[0]:.4f}, {OBS_EXP_CI[1]:.4f}]: "
                 + ("they overlap, so the exponent is not resolved as a property of "
                    "the placement and must be reported as a property of "
                    "tree-shaped monitoring networks."
                    if overlap else
                    f"they do not overlap, so the exponent carries placement "
                    f"information. The separation between the interval edges is "
                    f"{gap:.4f}, so the verdict is close to the boundary and is "
                    f"reported as such. The two intervals are also of different "
                    f"kinds: the observed one is a bootstrap over thinning draws "
                    f"within one placement, the null one is the spread across "
                    f"placements."))
        L.append("")
    for scheme in sorted(reps["scheme"].unique()):
        med, lo, hi, p, n = stats[(scheme, "attributable_frac")]
        outside = OBS_ATTRIBUTABLE < lo or OBS_ATTRIBUTABLE > hi
        verdicts[(scheme, "Q2")] = "PASS" if (outside and p < 0.05) else "FAIL"
        direction = ("above" if OBS_ATTRIBUTABLE > med else "below")
        tail = (f"the observed value lies {direction} the null distribution and "
                f"outside its 95% interval."
                if outside else
                "the observed value lies inside the null 95% interval, so the "
                "difference is not resolved; the sign of the gap between the "
                "point estimates is not read as a direction.")
        L.append(f"**Q2 ({scheme}) — {verdicts[(scheme,'Q2')]}.** Observed "
                 f"{OBS_ATTRIBUTABLE:.2%} against a null median of {med:.2%} "
                 f"(95% CI [{lo:.2%}, {hi:.2%}], two-sided p = {p:.4f}, n = {n}); "
                 + tail)
        L.append("")
    q1s = {verdicts[(s, 'Q1')] for s in reps['scheme'].unique()}
    q2s = {verdicts[(s, 'Q2')] for s in reps['scheme'].unique()}
    dirs = {("above" if OBS_ATTRIBUTABLE > stats[(s, 'attributable_frac')][0] else "below")
            for s in reps['scheme'].unique()}
    same = len(q1s) == 1 and len(q2s) == 1 and len(dirs) == 1
    L.append(f"**Q3 — {'PASS' if same else 'FAIL'}.** R1 and R2 "
             f"{'give the same verdict on Q1 and Q2 and the same direction on the attributable fraction' if same else 'do not agree; both are reported side by side and neither is selected over the other'}.")
    L.append("")

    # the same two criteria read against the observed placement scored in the
    # frame the null itself is computed in, so that the frame offset cannot be
    # mistaken for a placement effect
    L += ["### Frame-matched control", "",
          "The criteria above use the published values, as pre-registered. The "
          "null replicates are scored in the reach-reconstruction frame, in which "
          f"the observed placement gives an attributable fraction of "
          f"{base_b['attributable_frac_all']:.2%}, a no-upstream share of "
          f"{base_b['pct_zero']:.2f}% and an exponent of {exp_b:.4f}. Reading the "
          "same criteria against those values instead:", "",
          "| scheme | quantity | observed (frame-matched) | null 95% CI | inside? |",
          "|---|---|---|---|---|"]
    for scheme in sorted(reps["scheme"].unique()):
        for key, obsv, label, fmt in (
            ("attributable_frac", base_b["attributable_frac_all"],
             "attributable fraction", "{:.2%}"),
            ("pct_zero", base_b["pct_zero"], "no-upstream share", "{:.2f}%"),
            ("exponent", exp_b, "thinning exponent", "{:.4f}"),
        ):
            lo, hi = stats[(scheme, key)][1], stats[(scheme, key)][2]
            inside = lo <= obsv <= hi
            f2 = fmt.replace("%%", "%")
            L.append(f"| {scheme} | {label} | {fmt.format(obsv)} | "
                     f"[{fmt.format(lo)}, {fmt.format(hi)}] | "
                     f"{'inside, not resolved' if inside else 'outside'} |")
    L += ["", "Where the frame-matched reading and the published reading differ, "
          "both are reported; neither is selected over the other.", ""]

    L += ["## Reading required by the pre-registration", ""]
    schemes = sorted(reps["scheme"].unique())
    for s in schemes:
        med, lo, hi, p, n = stats[(s, "attributable_frac")]
        if verdicts[(s, "Q2")] == "PASS":
            L.append(f"- **{s}**: the observed attributable fraction is resolved "
                     f"{'above' if OBS_ATTRIBUTABLE > med else 'below'} the null "
                     f"(p = {p:.4f}).")
        else:
            L.append(f"- **{s}**: the observed attributable fraction is not "
                     f"resolved against the null (p = {p:.4f}); it is reported as "
                     f"indistinguishable from random placement and no "
                     f"interpretation is attached to the sign of the difference.")
    L.append("")
    pzmeds = {s: stats[(s, "pct_zero")][0] for s in schemes}
    pzps = {s: stats[(s, "pct_zero")][3] for s in schemes}
    if all(OBS_PCT_ZERO < pzmeds[s] and pzps[s] < 0.05 for s in schemes):
        L += ["On the quantity that needs no event assignment — the share of "
              "sections with no admissible upstream section — the observed "
              f"network is at {OBS_PCT_ZERO:.2f}% against null medians of "
              + " and ".join(f"{pzmeds[s]:.2f}% ({s})" for s in schemes)
              + ", resolved in both schemes. The observed placement therefore "
              "carries more admissible upstream geometry per section than either "
              "random placement. This follows from the existing practice of "
              "siting sections along main stems and at administrative boundaries, "
              "which puts sections on shared channels; it is reported as a "
              "null-model control and is not a claim of this work.", ""]
        L += ["The event-weighted comparison behaves differently, and the reason "
              "is structural rather than substantive. Because the null carries "
              "events to the new sites by permutation, its event-weighted "
              "attributable fraction converges on its section share; the observed "
              "network's event-weighted fraction "
              f"({OBS_ATTRIBUTABLE:.2%}) is below its own section share "
              f"({1-OBS_PCT_ZERO/100:.2%}), because onsets are counted more often "
              "at sections that have no admissible upstream section. The two "
              "quantities are therefore not interchangeable and are reported "
              "separately.", ""]
    below = all(OBS_ATTRIBUTABLE < stats[(s, "attributable_frac")][0]
                for s in reps["scheme"].unique())
    above = all(OBS_ATTRIBUTABLE > stats[(s, "attributable_frac")][0]
                for s in reps["scheme"].unique())
    if below and all(verdicts[(s, "Q2")] == "PASS" for s in reps["scheme"].unique()):
        L += ["The observed attribution capacity is lower than that of the random "
              "placements. The pre-registration fixes the reading in advance: the "
              "sections exist to assess compliance with water-quality standards, "
              "and that objective — administrative boundaries, priority lakes and "
              "reservoirs, main-stem control points — is not the objective that "
              "upstream attribution geometry would optimise, which is pairing "
              "sections up and down a single channel. The two placements answer to "
              "two different targets, so the comparison measures the distance "
              "between the objectives and not a property of the siting. No "
              "relocation of any existing section follows from this experiment.", ""]
    elif above and all(verdicts[(s, "Q2")] == "PASS" for s in reps["scheme"].unique()):
        L += ["The observed attribution capacity is higher than that of the random "
              "placements. This is attributable to the existing practice of siting "
              "sections along main stems and at administrative boundaries, which "
              "places sections on shared channels. It is reported as a null-model "
              "control and is not a claim of this work.", ""]
    else:
        L += ["Taken as a whole the pre-registered comparison on the attributable "
              "fraction is not resolved: the two definitions of random placement "
              "do not agree, Q3 is failed, and the pre-registration then requires "
              "both to be reported side by side with neither selected. The null "
              "model therefore provides no basis for a siting statement, and the "
              "E-R7 block on siting claims stands.", ""]
    q1_verdicts = {s: verdicts[(s, "Q1")] for s in schemes}
    L += ["This experiment supports no statement about relocating existing "
          "sections, in any direction of the result.", ""]
    if all(v == "FAIL" for v in q1_verdicts.values()):
        L += ["The pre-registered disposition for a failed Q1 applies: the "
              "exponent is not resolved as a property of this placement and is to "
              "be described as the value and interval measured on a tree-shaped "
              "monitoring network, which remains the first such measurement. The "
              "title and the abstract must not suggest that a new law has been "
              "found. Statements about **additional** sections would require Q1 to "
              "pass, and it does not.", ""]
    elif all(v == "PASS" for v in q1_verdicts.values()):
        L += ["Q1 passes under both definitions of random placement, so the "
              "exponent may be reported as a result for this network, and the "
              "E-R7 block on siting claims may be re-examined.", ""]
    else:
        L += ["Q1 splits: "
              + ", ".join(f"{s} {v}" for s, v in q1_verdicts.items())
              + ". Under the pre-registered Q3 rule this means the answer depends "
                "on what 'random' is taken to mean, and both readings are reported "
                "side by side with neither selected. In consequence the exponent "
                "cannot be presented as an established property of this placement, "
                "and it also cannot be presented as an established generic property "
                "of tree-shaped networks; the defensible description is the value "
                "and interval measured on this network, together with the null "
                "distributions of both schemes. The title and the abstract must not "
                "suggest that a new law has been found, and no statement about "
                "**additional** sections is licensed while Q3 is failed.", ""]

    L += ["## Curves", "",
          "| scheme | " + " | ".join(f"f={1-p:.1f}" for p in P_GRID) + " |",
          "|---" * (len(P_GRID) + 1) + "|"]
    for scheme, g in curves.groupby("scheme"):
        row = [scheme]
        for p in P_GRID:
            row.append(f"{g[g['p']==p]['attributable_frac'].mean():.2%}")
        L.append("| " + " | ".join(row) + " |")
    L.append(f"| reach reconstruction, observed placement | "
             + " | ".join(f"{cb[p]:.2%}" for p in P_GRID) + " |")
    L += ["", "## Section-weighted control", "",
          "The attributable fraction is event-weighted, and events cannot be "
          "carried to sections that do not exist; the null assigns the observed "
          "per-section event counts to the new sites by a random permutation, "
          "which is the null hypothesis that where events occur is independent of "
          "the placement geometry. The share of **sections** with admissible "
          "upstream geometry needs no such assignment and is reported as a "
          "control:", ""]
    L += ["| scheme | null median section share | null 95% CI | null median exponent "
          "(section-weighted) |", "|---|---|---|---|"]
    for scheme, g in reps.groupby("scheme"):
        lo, hi = _ci(g["section_frac"])
        L.append(f"| {scheme} | {np.nanmedian(g['section_frac']):.2%} | "
                 f"[{lo:.2%}, {hi:.2%}] | "
                 f"{np.nanmedian(g['exponent_section_weighted']):.4f} |")
    L.append(f"| observed (published frame) | {1 - OBS_PCT_ZERO/100:.2%} | — | — |")
    L.append("")

    SUMMARY_OUT.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
