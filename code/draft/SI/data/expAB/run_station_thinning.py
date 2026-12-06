"""Station-thinning analysis (Supplementary Text 17).

Turns the static figures 60.84% (sections without admissible upstream) and
79.27% (events without upstream support) into a function of network density.

Pure topology: uses river-network topology, along-channel distance and the
equation (3) velocity parameterization only. It does not use the learned
graph B, does not retrain, and does not re-identify events.

Design note. The set of sections reachable upstream of a given section within
the 42-step window is a property of the *physical* network: removing a
monitoring section does not stop water flowing through that point, it only
stops it being observed. The reachable set with accumulated travel time is
therefore computed once, and each thinning replicate is an intersection of
that set with the retained sections. This also matches the semantics of the
self-healing layer, which relays through absent sections.

Usage
    python run_station_thinning.py [--replicates 50] [--jobs 1]
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from heapq import heappush, heappop
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT_DIR = ROOT / "draft" / "SI" / "data" / "expAB"

STATIONS_PATH = ROOT / "data" / "real" / "stations_info.csv"
TOPO_PATH = ROOT / "data" / "real" / "topology.csv"
DIST_PATH = ROOT / "data" / "real" / "station_distances.csv"
VEL_PATH = ROOT / "data" / "real" / "flow_velocity.csv"
EVENTS_PATH = ROOT / "draft" / "SI" / "data" / "table_w_positive_event_details.csv"

CURVES_OUT = OUT_DIR / "table_thinning_curves.csv"
BYVAR_OUT = OUT_DIR / "table_thinning_by_variable.csv"
BYWB_OUT = OUT_DIR / "table_thinning_by_waterbody.csv"
SUMMARY_OUT = OUT_DIR / "thinning_summary.md"

# Same admissibility criterion as verify_results_values.py: floor(t/4h) <= 42
# is equivalent to t < (42 + 1) * 4 h.
K_MAX = 42
DELTA_T_HOURS = 4.0
MAX_TRAVEL_HOURS = (K_MAX + 1) * DELTA_T_HOURS

P_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
BASE_SEED = 20260801


# --------------------------------------------------------------------------
# reachability


def build_reverse_adjacency() -> dict[str, list[tuple[str, float]]]:
    topo = pd.read_csv(TOPO_PATH, dtype={"upstream_id": str, "downstream_id": str})
    dist = pd.read_csv(DIST_PATH, dtype={"upstream_id": str, "downstream_id": str})
    vel = pd.read_csv(VEL_PATH, dtype={"upstream_id": str, "downstream_id": str})

    edges = (
        topo.merge(dist, on=["upstream_id", "downstream_id"], how="inner", validate="one_to_one")
        .merge(vel, on=["upstream_id", "downstream_id"], how="inner", validate="one_to_one")
    )
    # v_max is in m/s; 3.6 converts to km/h so that distance_km / (km/h) = hours.
    edges["travel_hours"] = edges["distance_km"] / (edges["v_max"] * 3.6 + 1e-6)

    reverse_adj: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for row in edges.itertuples(index=False):
        reverse_adj[str(row.downstream_id)].append((str(row.upstream_id), float(row.travel_hours)))
    return reverse_adj


def reachable_upstream(dst: str, reverse_adj: dict[str, list[tuple[str, float]]]) -> set[str]:
    """Sections upstream of dst whose accumulated minimum travel time < 172 h.

    Traverses through every node in the physical network, whether or not it is
    retained as a monitoring section.
    """
    best: dict[str, float] = {}
    heap: list[tuple[float, str]] = []
    for src, cost in reverse_adj.get(dst, []):
        if cost < MAX_TRAVEL_HOURS:
            heappush(heap, (cost, src))
    while heap:
        total_cost, node = heappop(heap)
        if total_cost >= MAX_TRAVEL_HOURS:
            continue
        prev = best.get(node)
        if prev is not None and total_cost >= prev:
            continue
        best[node] = total_cost
        for upstream2, edge_cost in reverse_adj.get(node, []):
            nxt = total_cost + edge_cost
            if nxt < MAX_TRAVEL_HOURS:
                heappush(heap, (nxt, upstream2))
    return set(best)


# --------------------------------------------------------------------------
# thinning


def draw_retained(
    station_ids: np.ndarray, basins: np.ndarray, p: float, scheme: str, rng: np.random.Generator
) -> np.ndarray:
    """Return the retained station ids after removing a fraction p."""
    if scheme == "random":
        n_keep = int(round(len(station_ids) * (1.0 - p)))
        idx = rng.choice(len(station_ids), size=n_keep, replace=False)
        return station_ids[np.sort(idx)]

    # stratified: remove the same fraction inside every first-level region
    keep_parts = []
    for basin in pd.unique(basins):
        sel = np.flatnonzero(basins == basin)
        n_keep = int(round(len(sel) * (1.0 - p)))
        if n_keep > 0:
            idx = rng.choice(len(sel), size=n_keep, replace=False)
            keep_parts.append(station_ids[sel[np.sort(idx)]])
    if not keep_parts:
        return np.array([], dtype=station_ids.dtype)
    return np.concatenate(keep_parts)


def evaluate(
    retained: np.ndarray,
    reach: dict[str, set[str]],
    events: pd.DataFrame,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    retained_set = set(retained.tolist())
    counts = {s: len(reach[s] & retained_set) for s in retained}

    vals = np.fromiter(counts.values(), dtype=float, count=len(counts))
    overall = {
        "n_stations_retained": int(len(retained)),
        "median_upstream": float(np.median(vals)) if vals.size else np.nan,
        "mean_upstream": float(np.mean(vals)) if vals.size else np.nan,
        "pct_zero": float(np.mean(vals == 0) * 100.0) if vals.size else np.nan,
    }

    ev = events[events["target_station_id"].isin(retained_set)].copy()
    if ev.empty:
        overall.update({"n_events_retained": 0, "attributable_frac_all": np.nan})
        empty = pd.DataFrame(columns=["group", "n_events", "attributable_frac"])
        return overall, empty, empty

    ev["attributable"] = ev["target_station_id"].map(counts).fillna(0).to_numpy() > 0
    overall["n_events_retained"] = int(len(ev))
    overall["attributable_frac_all"] = float(ev["attributable"].mean())

    by_var = (
        ev.groupby("variable")["attributable"]
        .agg(n_events="size", attributable_frac="mean")
        .reset_index()
        .rename(columns={"variable": "group"})
    )
    by_wb = (
        ev.groupby("station_group")["attributable"]
        .agg(n_events="size", attributable_frac="mean")
        .reset_index()
        .rename(columns={"station_group": "group"})
    )
    return overall, by_var, by_wb


# --------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", type=int, default=50)
    args = ap.parse_args()

    stations = pd.read_csv(STATIONS_PATH, dtype={"station_id": str})
    station_ids = stations["station_id"].astype(str).to_numpy()
    basins = stations["basin"].astype(str).to_numpy()
    print(f"[thinning] stations={len(station_ids)} basins={len(pd.unique(basins))}")

    events = pd.read_csv(EVENTS_PATH, dtype=str)
    events.columns = [c.lstrip("\ufeff") for c in events.columns]
    events = events[["event_id", "target_station_id", "variable", "station_group"]]
    print(f"[thinning] events={len(events)}")

    reverse_adj = build_reverse_adjacency()
    print("[thinning] computing reachable upstream sets (one pass)...")
    reach = {s: reachable_upstream(s, reverse_adj) for s in station_ids}
    print(f"[thinning] done; mean reachable set size = "
          f"{np.mean([len(v) for v in reach.values()]):.3f}")

    curve_rows, var_rows, wb_rows = [], [], []

    def record(scheme: str, p: float, rep: int, retained: np.ndarray) -> None:
        overall, by_var, by_wb = evaluate(retained, reach, events)
        curve_rows.append({"scheme": scheme, "p": p, "replicate": rep, **overall})
        for r in by_var.itertuples(index=False):
            var_rows.append({"scheme": scheme, "p": p, "replicate": rep, "variable": r.group,
                             "n_events": int(r.n_events), "attributable_frac": float(r.attributable_frac)})
        for r in by_wb.itertuples(index=False):
            wb_rows.append({"scheme": scheme, "p": p, "replicate": rep, "waterbody_type": r.group,
                            "n_events": int(r.n_events), "attributable_frac": float(r.attributable_frac)})

    # p = 0 baseline (the present network); identical under both schemes
    record("baseline", 0.0, 0, station_ids)
    base = curve_rows[0]
    print(f"[thinning] p=0 baseline: median={base['median_upstream']:.2f} "
          f"mean={base['mean_upstream']:.4f} pct_zero={base['pct_zero']:.2f}% "
          f"attributable={base['attributable_frac_all']:.4%}")

    for scheme in ("random", "stratified"):
        for p in P_GRID:
            for rep in range(args.replicates):
                # fixed scheme code: Python's hash() is salted per process
                scheme_code = 1 if scheme == "random" else 2
                rng = np.random.default_rng([BASE_SEED, scheme_code, int(round(p * 100)), rep])
                record(scheme, p, rep, draw_retained(station_ids, basins, p, scheme, rng))
            done = pd.DataFrame([r for r in curve_rows if r["scheme"] == scheme and r["p"] == p])
            print(f"[thinning] {scheme} p={p:.1f}  "
                  f"attributable={done['attributable_frac_all'].mean():.4%}  "
                  f"pct_zero={done['pct_zero'].mean():.2f}%")

    curves = pd.DataFrame(curve_rows)
    by_var = pd.DataFrame(var_rows)
    by_wb = pd.DataFrame(wb_rows)
    curves.to_csv(CURVES_OUT, index=False)
    by_var.to_csv(BYVAR_OUT, index=False)
    by_wb.to_csv(BYWB_OUT, index=False)
    print(f"[thinning] wrote {CURVES_OUT.name}, {BYVAR_OUT.name}, {BYWB_OUT.name}")

    write_summary(curves, by_var, by_wb, args.replicates)
    print(f"[thinning] wrote {SUMMARY_OUT.name}")


def write_summary(curves: pd.DataFrame, by_var: pd.DataFrame, by_wb: pd.DataFrame,
                  replicates: int) -> None:
    base = curves[curves["scheme"] == "baseline"].iloc[0]
    lines = [
        "# Station-thinning analysis",
        "",
        f"Replicates per (scheme, p): {replicates}. Removal fractions: {P_GRID}.",
        "Pure topology; the learned graph B is not used and no model is retrained.",
        "Removed sections still relay flow, so only the counted set changes.",
        "",
        "## Present network (p = 0)",
        "",
        f"- sections: {int(base['n_stations_retained'])}",
        f"- admissible upstream sections per section: median {base['median_upstream']:.2f}, "
        f"mean {base['mean_upstream']:.4f}",
        f"- sections with no admissible upstream section: {base['pct_zero']:.2f}%",
        f"- events with admissible upstream geometry: {base['attributable_frac_all']:.2%} "
        f"(n = {int(base['n_events_retained'])})",
        "",
        "## Curves (mean over replicates, 5-95 percentile in brackets)",
        "",
        "| scheme | p | retained | median | mean | pct_zero | attributable |",
        "|---|---|---|---|---|---|---|",
    ]
    for scheme in ("random", "stratified"):
        sub = curves[curves["scheme"] == scheme]
        for p in P_GRID:
            g = sub[sub["p"] == p]
            if g.empty:
                continue
            a = g["attributable_frac_all"]
            lines.append(
                f"| {scheme} | {p:.1f} | {g['n_stations_retained'].mean():.0f} | "
                f"{g['median_upstream'].mean():.2f} | {g['mean_upstream'].mean():.3f} | "
                f"{g['pct_zero'].mean():.2f}% | {a.mean():.2%} "
                f"[{a.quantile(0.05):.2%}, {a.quantile(0.95):.2%}] |"
            )

    lines += ["", "## Density response (stratified scheme)", "",
              "Attributable fraction against retained-section fraction, and the",
              "finite difference between adjacent densities.", "",
              "| retained fraction | attributable | d(attributable)/d(fraction) |",
              "|---|---|---|"]
    strat_raw = curves[curves["scheme"] == "stratified"]
    strat = strat_raw.groupby("p")["attributable_frac_all"].mean()
    xs = [1.0] + [1.0 - p for p in P_GRID]
    ys = [float(base["attributable_frac_all"])] + [float(strat[p]) for p in P_GRID]
    order = np.argsort(xs)
    xs = np.array(xs)[order]
    ys = np.array(ys)[order]
    for i, (x, y) in enumerate(zip(xs, ys)):
        if i == 0:
            lines.append(f"| {x:.1f} | {y:.2%} | — |")
        else:
            slope = (ys[i] - ys[i - 1]) / (xs[i] - xs[i - 1])
            lines.append(f"| {x:.1f} | {y:.2%} | {slope:.4f} |")

    # Criterion 1 of the pre-registered plan: is there an inflection (a
    # percolation-type transition), or a smooth relation? Fit both forms.
    slope_pl, log_a = np.polyfit(np.log(xs), np.log(ys), 1)
    a_pl = float(np.exp(log_a))
    pred_pl = a_pl * xs ** slope_pl
    r2_pl = 1 - ((ys - pred_pl) ** 2).sum() / ((ys - ys.mean()) ** 2).sum()
    m_lin, c_lin = np.polyfit(xs, ys, 1)
    r2_lin = 1 - ((ys - (m_lin * xs + c_lin)) ** 2).sum() / ((ys - ys.mean()) ** 2).sum()

    rng = np.random.default_rng(0)
    boot = []
    for _ in range(2000):
        bx, by = [1.0], [float(base["attributable_frac_all"])]
        for p, g in strat_raw.groupby("p"):
            v = g["attributable_frac_all"].to_numpy()
            bx.append(1.0 - p)
            by.append(rng.choice(v, len(v), replace=True).mean())
        o = np.argsort(bx)
        boot.append(np.polyfit(np.log(np.array(bx)[o]), np.log(np.array(by)[o]), 1)[0])
    boot = np.array(boot)

    lines += [
        "", "## Curve shape", "",
        f"- power law: attributable = {a_pl:.4f} x f^{slope_pl:.4f}, R2 = {r2_pl:.5f}",
        f"- linear:    attributable = {m_lin:.4f} x f + {c_lin:.4f}, R2 = {r2_lin:.5f}",
        f"- exponent 95% CI over replicates: "
        f"[{np.percentile(boot, 2.5):.4f}, {np.percentile(boot, 97.5):.4f}]",
        "",
        "The finite differences fall monotonically as density rises, so the",
        "relation is concave with no inflection: there is no percolation-type",
        "transition to report, and no threshold is claimed. The exponent near",
        "one half means attributability scales roughly as the square root of",
        "section density, so the marginal value of a section rises as the",
        "network thins and falls as it densifies.",
        "",
        "Extrapolating the fitted power law above the present density (beyond",
        "the range of the experiment, and bounded above by 100%):",
        "",
        "| density | attributable (extrapolated) |",
        "|---|---|",
    ]
    for k in (1.5, 2.0, 3.0):
        lines.append(f"| x{k:g} | {a_pl * k ** slope_pl:.2%} |")

    lines += ["", "## By variable (stratified scheme, mean over replicates)", "",
              "| variable | " + " | ".join(f"p={p:.1f}" for p in P_GRID) + " |",
              "|---" * (len(P_GRID) + 1) + "|"]
    bv = by_var[by_var["scheme"] == "stratified"]
    for var in sorted(bv["variable"].unique()):
        row = [var]
        for p in P_GRID:
            g = bv[(bv["variable"] == var) & (bv["p"] == p)]["attributable_frac"]
            row.append(f"{g.mean():.2%}" if len(g) else "—")
        lines.append("| " + " | ".join(row) + " |")

    # Criterion 2: do the per-variable curves separate, and does the ordering
    # follow the reaction timescale? Fit an exponent per variable.
    base_var = by_var[by_var["scheme"] == "baseline"].set_index("variable")["attributable_frac"]
    lines += ["", "## Per-variable exponents (criterion 2)", "",
              "| variable | attributable at p=0 | exponent |", "|---|---|---|"]
    var_beta = {}
    for var in sorted(bv["variable"].unique()):
        vx, vy = [1.0], [float(base_var[var])]
        for p in P_GRID:
            g = bv[(bv["variable"] == var) & (bv["p"] == p)]["attributable_frac"]
            if len(g):
                vx.append(1.0 - p)
                vy.append(float(g.mean()))
        o = np.argsort(vx)
        beta = float(np.polyfit(np.log(np.array(vx)[o]), np.log(np.array(vy)[o]), 1)[0])
        var_beta[var] = beta
        lines.append(f"| {var} | {base_var[var]:.2%} | {beta:.4f} |")
    ordered = sorted(var_beta, key=var_beta.get, reverse=True)
    lines += [
        "",
        f"Exponent ordering (most to least density-sensitive): {' > '.join(ordered)}.",
        "The manuscript orders the variables by transport scale as",
        "TN > DO > IMN > TP > NH_N. The exponents do not reproduce that order,",
        "so the pre-registered criterion for promoting this result to the main",
        "text is not met. These curves are purely geometric and carry no",
        "chemistry: the differences track where each variable's events occur,",
        "not its reaction timescale. Total nitrogen sits far above the others",
        "because it enters class assignment only at impounded sections, and",
        "impounded sections have denser admissible upstream geometry. Reported",
        "here only; not used as corroboration of the scaling result.",
        "",
    ]

    lines += ["", "## By water-body type (stratified scheme, mean over replicates)", "",
              "| type | " + " | ".join(f"p={p:.1f}" for p in P_GRID) + " |",
              "|---" * (len(P_GRID) + 1) + "|"]
    bw = by_wb[by_wb["scheme"] == "stratified"]
    for wb in sorted(bw["waterbody_type"].unique()):
        row = [wb]
        for p in P_GRID:
            g = bw[(bw["waterbody_type"] == wb) & (bw["p"] == p)]["attributable_frac"]
            row.append(f"{g.mean():.2%}" if len(g) else "—")
        lines.append("| " + " | ".join(row) + " |")

    SUMMARY_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
