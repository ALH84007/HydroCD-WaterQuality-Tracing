"""Sampling interval and the resolvability of upstream candidates (Text 20).

Specification: writing/18_EXPERIMENT_temporal_resolution.md.

Coarsening the sampling interval does not remove admissible edges: the physical
window is seven days and the criterion tau_min <~ 168 h does not depend on the
interval. What it removes is the ability to tell candidates apart. Two upstream
sections whose minimum travel times differ by a few hours occupy distinct lags
at four-hour resolution and the same lag at weekly resolution.

Pure topology, as in run_station_thinning.py: no retraining, no re-identified
events, no use of the learned graph.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT_DIR = ROOT / "draft" / "SI" / "data" / "expAB"
EVENTS_PATH = ROOT / "draft" / "SI" / "data" / "table_w_positive_event_details.csv"
STATIONS_PATH = ROOT / "data" / "real" / "stations_info.csv"

MAIN_OUT = OUT_DIR / "table_temporal_resolution.csv"
VAR_OUT = OUT_DIR / "table_temporal_by_variable.csv"
WB_OUT = OUT_DIR / "table_temporal_by_waterbody.csv"
SUMMARY_OUT = OUT_DIR / "temporal_resolution_summary.md"

WINDOW_H = 172.0                      # the admissibility window, as in Methods
DELTAS = [4, 8, 12, 24, 48, 168, 720]  # four-hourly to monthly

_spec = importlib.util.spec_from_file_location("thin", OUT_DIR / "run_station_thinning.py")
_thin = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_thin)


def reachable_times(dst: str, radj) -> dict[str, float]:
    """Upstream sections of dst with their minimum accumulated travel time."""
    from heapq import heappush, heappop
    best: dict[str, float] = {}
    heap = [(c, s) for s, c in radj.get(dst, []) if c < WINDOW_H]
    heap.sort()
    while heap:
        cost, node = heappop(heap)
        if cost >= WINDOW_H or (node in best and cost >= best[node]):
            continue
        best[node] = cost
        for s2, c2 in radj.get(node, []):
            if cost + c2 < WINDOW_H:
                heappush(heap, (cost + c2, s2))
    return best


def main() -> None:
    stations = pd.read_csv(STATIONS_PATH, dtype={"station_id": str})
    sids = stations["station_id"].astype(str).tolist()
    station_set = set(sids)

    radj = _thin.build_reverse_adjacency()
    print("[temporal] computing upstream travel times", flush=True)
    reach = {s: {k: v for k, v in reachable_times(s, radj).items() if k in station_set}
             for s in sids}

    ev = pd.read_csv(EVENTS_PATH, dtype=str)
    ev.columns = [c.lstrip("\ufeff") for c in ev.columns]
    ev = ev[["target_station_id", "variable", "station_group"]]
    print(f"[temporal] events={len(ev)}", flush=True)

    rows, var_rows, wb_rows = [], [], []
    for dt in DELTAS:
        per_station = {}
        for s, ups in reach.items():
            n = len(ups)
            if n == 0:
                per_station[s] = (0, 0, np.nan, False)
                continue
            lags = {int(np.floor(t / dt)) for t in ups.values()}
            d = len(lags)
            per_station[s] = (n, d, d / n, (d == 1 and n >= 2))

        vals = [v for v in per_station.values() if v[0] > 0]
        n_adm = np.array([v[0] for v in vals], dtype=float)
        n_dis = np.array([v[1] for v in vals], dtype=float)
        frac = np.array([v[2] for v in vals], dtype=float)
        collapsed = np.array([v[3] for v in vals], dtype=bool)
        multi = n_adm >= 2

        # event-weighted, since events are very unevenly distributed
        e = ev.assign(
            n_adm=ev["target_station_id"].map(lambda s: per_station.get(s, (0,))[0]),
            frac=ev["target_station_id"].map(lambda s: per_station.get(s, (0, 0, np.nan))[2]),
            collapsed=ev["target_station_id"].map(lambda s: per_station.get(s, (0, 0, np.nan, False))[3]),
        )
        em = e[e["n_adm"] >= 2]

        rows.append({
            "delta_t_h": dt,
            "n_sections_with_upstream": int(len(vals)),
            "mean_n_admissible": float(n_adm.mean()),
            "mean_n_distinct_lags": float(n_dis.mean()),
            "mean_resolvable_frac_section": float(np.nanmean(frac[multi])),
            "pct_fully_collapsed_section": float(collapsed[multi].mean() * 100),
            "n_events_multi_candidate": int(len(em)),
            "mean_resolvable_frac_event": float(em["frac"].mean()),
            "pct_fully_collapsed_event": float(em["collapsed"].mean() * 100),
        })
        for v, g in em.groupby("variable"):
            var_rows.append({"delta_t_h": dt, "variable": v, "n_events": len(g),
                             "mean_resolvable_frac": float(g["frac"].mean()),
                             "pct_fully_collapsed": float(g["collapsed"].mean() * 100)})
        for w, g in em.groupby("station_group"):
            wb_rows.append({"delta_t_h": dt, "waterbody_type": w, "n_events": len(g),
                            "mean_resolvable_frac": float(g["frac"].mean()),
                            "pct_fully_collapsed": float(g["collapsed"].mean() * 100)})
        print(f"[temporal] dt={dt:4d} h  resolvable {rows[-1]['mean_resolvable_frac_event']:.4f}  "
              f"fully collapsed {rows[-1]['pct_fully_collapsed_event']:.2f}%", flush=True)

    main_df = pd.DataFrame(rows)
    var_df = pd.DataFrame(var_rows)
    wb_df = pd.DataFrame(wb_rows)
    main_df.to_csv(MAIN_OUT, index=False)
    var_df.to_csv(VAR_OUT, index=False)
    wb_df.to_csv(WB_OUT, index=False)

    # criterion one is a self-check, not a finding
    spread = main_df["mean_n_admissible"].max() - main_df["mean_n_admissible"].min()
    ok = spread < 1e-9

    L = ["# Sampling interval and the resolvability of upstream candidates", "",
         "Pure topology. The admissible set is a property of the seven-day window and",
         "does not depend on the sampling interval; only the lag discretization does.", "",
         "## Criterion one, self-check", "",
         f"- mean admissible upstream sections across intervals: "
         f"{main_df['mean_n_admissible'].min():.6f} to {main_df['mean_n_admissible'].max():.6f}",
         f"- **{'PASS' if ok else 'FAIL'}**: admissibility is "
         f"{'invariant to the sampling interval, as it must be' if ok else 'NOT invariant; the implementation is wrong and nothing below is interpretable'}",
         "", "## Resolvability", "",
         "| interval | distinct lags | resolvable fraction | fully collapsed |",
         "|---|---|---|---|"]
    for r in main_df.itertuples(index=False):
        lab = {4: "4 h", 8: "8 h", 12: "12 h", 24: "daily", 48: "2-daily",
               168: "weekly", 720: "monthly"}.get(r.delta_t_h, f"{r.delta_t_h} h")
        L.append(f"| {lab} | {r.mean_n_distinct_lags:.2f} | "
                 f"{r.mean_resolvable_frac_event:.4f} | {r.pct_fully_collapsed_event:.2f}% |")
    L += ["", "Event-weighted, over the "
          f"{int(main_df['n_events_multi_candidate'].iloc[0]):,} events whose section has at "
          "least two admissible upstream sections, since only those admit a choice.", ""]

    wk = main_df[main_df.delta_t_h == 168].iloc[0]
    mo = main_df[main_df.delta_t_h == 720].iloc[0]
    L += ["## Criterion four, the position of routine monitoring", "",
          f"At weekly sampling {wk.pct_fully_collapsed_event:.1f}% of these events have all "
          f"their admissible upstream candidates collapsed into a single lag class, and at "
          f"monthly sampling {mo.pct_fully_collapsed_event:.1f}%. The candidates remain "
          f"admissible throughout; they cease to be distinguishable.", ""]

    L += ["## By variable (criterion three)", "",
          "| variable | " + " | ".join(str(d) for d in DELTAS) + " |",
          "|---" * (len(DELTAS) + 1) + "|"]
    piv = var_df.pivot(index="variable", columns="delta_t_h", values="mean_resolvable_frac")
    for v in piv.index:
        L.append("| " + v + " | " + " | ".join(f"{piv.loc[v, d]:.3f}" for d in DELTAS) + " |")
    L += ["", "Whether this stratification is ordered by reaction timescale is assessed in",
          "Text 20; the computation is geometric and carries no chemistry, so an ordering",
          "that does not match must be reported as such and not used as corroboration."]

    SUMMARY_OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:24]))
    print(f"[temporal] wrote {SUMMARY_OUT.name}")


if __name__ == "__main__":
    main()
