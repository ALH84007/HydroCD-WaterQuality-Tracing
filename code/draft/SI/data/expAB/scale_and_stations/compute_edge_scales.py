"""Job 1 — travel-time and along-channel-distance distributions over the station edge set.

Reuses the published parameterization by importing `run_station_thinning`
(the module that produced the thinning / admissibility figures in the SI):
the edge merge and `travel_hours = distance_km / (v_max * 3.6 + 1e-6)`
come from `build_reverse_adjacency` there, so nothing is reimplemented.

`flow_velocity.csv` is the stored output of equation (3),
v_max = alpha * Q_max^beta * S^0.5 with the three Strahler bands
((<=3, 0.6, 0.40), (4-6, 1.0, 0.35), (>=7, 1.5, 0.30)), C_EXP = 0.5 and
S_MIN = 1e-5 — see draft/SI/data/expAB/build_reach_network.py, which verifies
the reproduction against this file (r = 0.9996) over all 1,604 edges.

No model is run and nothing is refit.
"""
from __future__ import annotations

import importlib.util
import json
from collections import defaultdict
from heapq import heappush, heappop
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
EXPAB = ROOT / "draft" / "SI" / "data" / "expAB"
OUT = EXPAB / "scale_and_stations"
OUT.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location("rst", EXPAB / "run_station_thinning.py")
rst = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rst)

DELTA_T = rst.DELTA_T_HOURS      # 4.0 h
K_MAX = rst.K_MAX                # 42
MAX_TRAVEL = rst.MAX_TRAVEL_HOURS  # 172 h

# ---------------------------------------------------------------- edge table
rev = rst.build_reverse_adjacency()
rows = []
for dst, ups in rev.items():
    for src, hours in ups:
        rows.append((src, dst, hours))
edges = pd.DataFrame(rows, columns=["upstream_id", "downstream_id", "travel_hours"])

dist = pd.read_csv(rst.DIST_PATH, dtype={"upstream_id": str, "downstream_id": str})
vel = pd.read_csv(rst.VEL_PATH, dtype={"upstream_id": str, "downstream_id": str})
edges = edges.merge(dist, on=["upstream_id", "downstream_id"], how="left")
edges = edges.merge(vel, on=["upstream_id", "downstream_id"], how="left")
edges["k_min"] = np.floor(edges["travel_hours"] / DELTA_T).astype(int)
edges["admissible"] = edges["k_min"] <= K_MAX

topo_n = len(pd.read_csv(rst.TOPO_PATH))
print(f"topology rows={topo_n}  merged edges={len(edges)}")

stations = pd.read_csv(rst.STATIONS_PATH, dtype={"station_id": str})
sid = stations.columns[0]
stations = stations.rename(columns={sid: "station_id"})
print(f"stations={len(stations)}")


def q(s: pd.Series) -> dict:
    s = s.dropna()
    return {
        "n": int(len(s)),
        "min": float(s.min()), "p05": float(s.quantile(0.05)),
        "q1": float(s.quantile(0.25)), "median": float(s.median()),
        "q3": float(s.quantile(0.75)), "p95": float(s.quantile(0.95)),
        "max": float(s.max()), "mean": float(s.mean()),
        "iqr": float(s.quantile(0.75) - s.quantile(0.25)),
    }


res = {"delta_t_hours": DELTA_T, "k_max": K_MAX, "max_travel_hours": MAX_TRAVEL,
       "n_topology_rows": topo_n, "n_edges_merged": int(len(edges)),
       "n_stations": int(len(stations))}

t = edges["travel_hours"]
d = edges["distance_km"]
v = edges["v_max"]
res["travel_hours_all_edges"] = q(t)
res["distance_km_all_edges"] = q(d)
res["v_max_m_s_all_edges"] = q(v)

res["travel_hours_days"] = {k: (val / 24.0 if k not in ("n",) else val)
                            for k, val in res["travel_hours_all_edges"].items()}

# exceedance fractions
def frac(mask):
    return {"count": int(mask.sum()), "frac": float(mask.mean())}


res["exceedance"] = {
    "gt_1_step_4h": frac(t > DELTA_T),
    "gt_2_steps_8h": frac(t > 2 * DELTA_T),
    "gt_3_steps_12h": frac(t > 3 * DELTA_T),
    "gt_6_steps_24h": frac(t > 6 * DELTA_T),
    "gt_42_steps_172h": frac(t >= MAX_TRAVEL),
    "le_1_step_4h": frac(t <= DELTA_T),
}
res["k_min_edges"] = {
    "n": int(len(edges)),
    "k_min_eq_0": frac(edges["k_min"] == 0),
    "k_min_ge_1": frac(edges["k_min"] >= 1),
    "k_min_ge_2": frac(edges["k_min"] >= 2),
    "k_min_gt_42": frac(edges["k_min"] > K_MAX),
    "admissible_le_42": frac(edges["admissible"]),
    "quartiles": q(edges["k_min"].astype(float)),
    "median_kmin_admissible": float(edges.loc[edges["admissible"], "k_min"].median()),
}

# same statistics restricted to the admissible (<=42 step) subset, which is the
# edge set the framework's attribution actually uses
adm = edges[edges["admissible"]]
res["travel_hours_admissible_edges"] = q(adm["travel_hours"])
res["distance_km_admissible_edges"] = q(adm["distance_km"])
res["exceedance_admissible"] = {
    "gt_1_step_4h": frac(adm["travel_hours"] > DELTA_T),
    "gt_2_steps_8h": frac(adm["travel_hours"] > 2 * DELTA_T),
}

# ------------------------------------------------- multi-hop admissible pairs
rev_adj = rev
pairs = []
for dst in list(rev_adj.keys()):
    best: dict[str, float] = {}
    heap = []
    for src, cost in rev_adj.get(dst, []):
        if cost < MAX_TRAVEL:
            heappush(heap, (cost, src))
    while heap:
        tc, node = heappop(heap)
        if tc >= MAX_TRAVEL:
            continue
        prev = best.get(node)
        if prev is not None and tc >= prev:
            continue
        best[node] = tc
        for u2, ec in rev_adj.get(node, []):
            nxt = tc + ec
            if nxt < MAX_TRAVEL:
                heappush(heap, (nxt, u2))
    for src, tc in best.items():
        pairs.append((src, dst, tc))
pdf = pd.DataFrame(pairs, columns=["upstream_id", "downstream_id", "travel_hours"])
direct = set(zip(edges["upstream_id"], edges["downstream_id"]))
pdf["hop1"] = [(u, dn) in direct for u, dn in zip(pdf["upstream_id"], pdf["downstream_id"])]
pdf["k_min"] = np.floor(pdf["travel_hours"] / DELTA_T).astype(int)

res["admissible_pairs"] = {
    "n_pairs": int(len(pdf)),
    "n_hop1": int(pdf["hop1"].sum()),
    "hop1_frac": float(pdf["hop1"].mean()),
    "travel_hours": q(pdf["travel_hours"]),
    "k_min_quartiles": q(pdf["k_min"].astype(float)),
    "k_min_eq_0": frac(pdf["k_min"] == 0),
    "k_min_ge_1": frac(pdf["k_min"] >= 1),
    "k_min_ge_2": frac(pdf["k_min"] >= 2),
    "n_dst_with_ge1": int(pdf["downstream_id"].nunique()),
    "mean_upstream_over_dst_with_ge1": float(
        pdf.groupby("downstream_id").size().mean()),
}
counts = pdf.groupby("downstream_id").size()
allc = pd.Series(0, index=stations["station_id"].astype(str))
allc.loc[counts.index] = counts.values
res["admissible_pairs"]["mean_upstream_all_stations"] = float(allc.mean())
res["admissible_pairs"]["pct_zero_upstream"] = float((allc == 0).mean() * 100)
res["admissible_pairs"]["median_upstream_all_stations"] = float(allc.median())

# ---------------------------------------------------------------- histogram
hist_bins = [0, 4, 8, 12, 24, 48, 72, 120, 172, np.inf]
lab = ["<=4h (1 step)", "4-8h", "8-12h", "12-24h", "24-48h", "48-72h",
       "72-120h", "120-172h", ">=172h (inadmissible)"]
hb = pd.cut(t, bins=hist_bins, labels=lab, right=True, include_lowest=True)
res["travel_hours_histogram"] = {str(k): int(v) for k, v in hb.value_counts().reindex(lab).items()}

dist_bins = [0, 5, 10, 25, 50, 100, 200, 400, np.inf]
dlab = ["<5", "5-10", "10-25", "25-50", "50-100", "100-200", "200-400", ">=400"]
db = pd.cut(d, bins=dist_bins, labels=dlab, right=False)
res["distance_km_histogram"] = {str(k): int(v) for k, v in db.value_counts().reindex(dlab).items()}

edges.to_csv(OUT / "edge_travel_time_distance.csv", index=False)
pdf.to_csv(OUT / "admissible_pairs_travel_time.csv", index=False)
(OUT / "edge_scale_stats.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(res, indent=2))
