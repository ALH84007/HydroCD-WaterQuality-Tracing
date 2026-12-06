"""
Q1: LAG STRUCTURE.
For each high-U event, take the top-contributing (edge, lag) cell and compare the
assigned lag against the physical minimum travel time t_min = distance/(v_max*3.6).
Outputs mining_q1_* tables into draft/SI/data/expAB/.
"""
import os
import numpy as np
import pandas as pd
import heapq
from collections import defaultdict

ROOT = r""
OUT = os.path.join(ROOT, "draft", "SI", "data", "expAB")
EDGE = os.path.join(ROOT, "0511_ana", "06_causal_attribution",
                    "06.10_high_u_event_edge_contrib.csv")

rng = np.random.default_rng(12345)


def boot_ci(x, stat=np.median, n=2000, alpha=0.05):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return (np.nan, np.nan, np.nan, len(x))
    idx = rng.integers(0, len(x), size=(n, len(x)))
    vals = stat(x[idx], axis=1)
    return (float(stat(x)), float(np.quantile(vals, alpha / 2)),
            float(np.quantile(vals, 1 - alpha / 2)), len(x))


# ---------------------------------------------------------------- geometry
st = pd.read_csv(os.path.join(ROOT, "data", "real", "stations_info.csv"))
st["station_id"] = st["station_id"].astype(int)
topo = pd.read_csv(os.path.join(ROOT, "data", "real", "topology.csv"))
dist = pd.read_csv(os.path.join(ROOT, "data", "real", "station_distances.csv"))
vel = pd.read_csv(os.path.join(ROOT, "data", "real", "flow_velocity.csv"))

geo = topo.merge(dist, on=["upstream_id", "downstream_id"], how="left") \
          .merge(vel, on=["upstream_id", "downstream_id"], how="left")
geo["t_min_h"] = geo["distance_km"] / (geo["v_max"] * 3.6 + 1e-6)
geo = geo[np.isfinite(geo["t_min_h"])]
print("topology edges:", len(topo), "with finite t_min:", len(geo))
print("t_min_h describe:\n", geo["t_min_h"].describe())

# direct edge lookup
direct = {(int(a), int(b)): float(t) for a, b, t in
          zip(geo.upstream_id, geo.downstream_id, geo.t_min_h)}

# multi-hop min travel time (bypass of missing stations) via Dijkstra on t_min
adj = defaultdict(list)
for (a, b), t in direct.items():
    adj[a].append((b, t))


def dijkstra_from(src, max_hops=6):
    d = {src: 0.0}
    h = [(0.0, 0, src)]
    while h:
        cur, hops, u = heapq.heappop(h)
        if cur > d.get(u, np.inf) + 1e-12:
            continue
        if hops >= max_hops:
            continue
        for v, w in adj[u]:
            nd = cur + w
            if nd < d.get(v, np.inf) - 1e-12:
                d[v] = nd
                heapq.heappush(h, (nd, hops + 1, v))
    return d


# ---------------------------------------------------------------- top edge per event
usecols = ["event_id", "target_station_id", "variable", "event_timestamp",
           "src_id", "dst_id", "lag_step", "lag_hours", "edge_u_support_norm"]
parts = []
tot = 0
for ch in pd.read_csv(EDGE, usecols=usecols, chunksize=2_000_000):
    tot += len(ch)
    ch = ch[ch["edge_u_support_norm"] > 0]
    parts.append(ch)
edges = pd.concat(parts, ignore_index=True)
del parts
print("total edge rows:", tot, "nonzero support rows:", len(edges))
print("events with >0 support:", edges.event_id.nunique())

# per-event support-weighted stats + argmax cell
edges = edges.sort_values("edge_u_support_norm", ascending=False)
top = edges.drop_duplicates("event_id", keep="first").copy()
print("events with a top cell:", len(top))

# support-weighted mean lag per event (all cells)
wmean = (edges.assign(wl=edges.lag_hours * edges.edge_u_support_norm)
         .groupby("event_id")
         .agg(wl=("wl", "sum"), w=("edge_u_support_norm", "sum"),
              n_cells=("lag_step", "size")))
wmean["lag_hours_wmean"] = wmean.wl / wmean.w
top = top.merge(wmean[["lag_hours_wmean", "n_cells"]], on="event_id", how="left")

# ---------------------------------------------------------------- t_min for each top edge
pairs = top[["src_id", "dst_id"]].drop_duplicates()
pairs["src_id"] = pairs.src_id.astype(int)
pairs["dst_id"] = pairs.dst_id.astype(int)
tvals, kind = [], []
need_dij = [p for p in zip(pairs.src_id, pairs.dst_id) if (p[0], p[1]) not in direct]
srcs_needed = sorted(set(s for s, _ in need_dij))
print("unique top-edge pairs:", len(pairs), "| not direct topology edges:", len(need_dij))
dij_cache = {}
for s in srcs_needed:
    dij_cache[s] = dijkstra_from(s)
for a, b in zip(pairs.src_id, pairs.dst_id):
    if (a, b) in direct:
        tvals.append(direct[(a, b)]); kind.append("direct")
    else:
        t = dij_cache.get(a, {}).get(b, np.nan)
        tvals.append(t); kind.append("path" if np.isfinite(t) else "none")
pairs["t_min_h"] = tvals
pairs["pair_kind"] = kind
print(pd.Series(kind).value_counts())

top = top.merge(pairs, on=["src_id", "dst_id"], how="left")
top = top[np.isfinite(top.t_min_h) & (top.t_min_h > 0)].copy()
top["k_min"] = np.floor(top.t_min_h / 4.0)
top["excess_steps"] = top.lag_step - top.k_min
top["ratio"] = top.lag_hours / top.t_min_h
top["ratio_wmean"] = top.lag_hours_wmean / top.t_min_h
top["v_eff_kmh"] = np.nan
# effective velocity implied by assigned lag: distance / lag_hours
pd_dist = {(int(a), int(b)): float(d) for a, b, d in
           zip(dist.upstream_id, dist.downstream_id, dist.distance_km)}
top["distance_km"] = [pd_dist.get((int(a), int(b)), np.nan)
                      for a, b in zip(top.src_id, top.dst_id)]
top["v_max_ms"] = top["distance_km"] / (top["t_min_h"] * 3.6)
top.loc[top.lag_hours > 0, "v_eff_kmh"] = (
    top.loc[top.lag_hours > 0, "distance_km"] / top.loc[top.lag_hours > 0, "lag_hours"])
top["v_eff_ms"] = top["v_eff_kmh"] / 3.6

# metadata
meta = st[["station_id", "basin", "type", "strahler_order", "shreve_order", "upa", "river"]]
top = top.merge(meta.rename(columns={"station_id": "target_station_id"}),
                on="target_station_id", how="left")
top["month"] = pd.to_datetime(top.event_timestamp).dt.month
top["season"] = np.where(top.month.isin([6, 7, 8, 9]), "flood(Jun-Sep)", "dry(Oct-May)")
top["waterbody"] = np.where(top["type"].astype(str).str.contains("\u6e56|\u5e93"),
                            "Lake-Reservoir", "River")

top.to_csv(os.path.join(OUT, "mining_q1_event_lag_ratio.csv"), index=False)
print("\nSAVED event-level:", len(top))

# ---------------------------------------------------------------- distributions
def dist_row(g, label, group):
    m, lo, hi, n = boot_ci(g.ratio.values, np.median)
    mm, mlo, mhi, _ = boot_ci(g.ratio.values, np.mean)
    e, elo, ehi, _ = boot_ci(g.excess_steps.values, np.median)
    frac_at_kmin = float((g.excess_steps == 0).mean())
    frac_le1 = float((g.excess_steps <= 1).mean())
    q = g.ratio.quantile([.05, .1, .25, .5, .75, .9, .95]).values
    return dict(dim=label, group=group, n=n,
                ratio_median=m, ratio_median_lo=lo, ratio_median_hi=hi,
                ratio_mean=mm, ratio_mean_lo=mlo, ratio_mean_hi=mhi,
                ratio_p05=q[0], ratio_p10=q[1], ratio_p25=q[2], ratio_p50=q[3],
                ratio_p75=q[4], ratio_p90=q[5], ratio_p95=q[6],
                excess_steps_median=e, excess_lo=elo, excess_hi=ehi,
                frac_excess_eq0=frac_at_kmin, frac_excess_le1=frac_le1,
                tmin_median=float(g.t_min_h.median()),
                lag_hours_median=float(g.lag_hours.median()),
                veff_median_ms=float(g.v_eff_ms.median()),
                vmax_median_ms=float(g.v_max_ms.median()))


rows = [dist_row(top, "ALL", "all")]
for dim, col in [("variable", "variable"), ("waterbody", "waterbody"),
                 ("season", "season"), ("basin", "basin"),
                 ("strahler_order", "strahler_order"), ("month", "month")]:
    for g, sub in top.groupby(col):
        if len(sub) >= 30:
            rows.append(dist_row(sub, dim, str(g)))
summ = pd.DataFrame(rows)
summ.to_csv(os.path.join(OUT, "mining_q1_lag_ratio_summary.csv"), index=False)
print(summ[["dim", "group", "n", "ratio_median", "ratio_median_lo", "ratio_median_hi",
            "frac_excess_eq0", "excess_steps_median", "tmin_median"]].to_string())

# histogram of ratio and excess
h1 = pd.cut(top.ratio, bins=[0, .5, .9, 1.0, 1.1, 1.5, 2, 3, 5, 10, 1e9]).value_counts().sort_index()
h2 = top.excess_steps.clip(upper=20).value_counts().sort_index()
pd.DataFrame({"ratio_bin": h1.index.astype(str), "n": h1.values,
              "frac": h1.values / h1.values.sum()}).to_csv(
    os.path.join(OUT, "mining_q1_ratio_histogram.csv"), index=False)
pd.DataFrame({"excess_steps": h2.index, "n": h2.values,
              "frac": h2.values / h2.values.sum()}).to_csv(
    os.path.join(OUT, "mining_q1_excess_histogram.csv"), index=False)
print("\nratio histogram:\n", h1 / h1.sum())
print("\nexcess steps histogram:\n", (h2 / h2.sum()).head(12))

# confound check: t_min varies a lot; ratio is mechanically bounded by grid coarseness
top["tmin_bin"] = pd.cut(top.t_min_h, [0, 4, 8, 16, 32, 64, 128, 1e9])
cb = top.groupby("tmin_bin", observed=True).apply(
    lambda g: pd.Series(dict(n=len(g), ratio_median=g.ratio.median(),
                             excess_median=g.excess_steps.median(),
                             frac_eq0=(g.excess_steps == 0).mean(),
                             lag_median=g.lag_hours.median())))
cb.to_csv(os.path.join(OUT, "mining_q1_ratio_by_tmin_bin.csv"))
print("\nby t_min bin:\n", cb)

# variable x tmin_bin stratified (controls the grid-coarseness confound)
xv = top.groupby(["tmin_bin", "variable"], observed=True).apply(
    lambda g: pd.Series(dict(n=len(g), ratio_median=g.ratio.median(),
                             frac_eq0=(g.excess_steps == 0).mean())))
xv.to_csv(os.path.join(OUT, "mining_q1_ratio_variable_by_tmin.csv"))
print("\nvariable x tmin bin:\n", xv.to_string())
