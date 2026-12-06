"""01 - rebuild the candidate lists of `run_edge_lag_validation_reachable.py`.

The published per-event table `table_edge_lag_candidate_rank_reachable.csv` carries
the *ranks* of the three scored rules but not the candidate lists themselves, so the
two new rules (B0, B2) cannot be scored from it directly.  This script re-executes the
geometry, the seasonal-anomaly construction and the per-event candidate scoring of
`run_edge_lag_validation_reachable.py` verbatim (functions copied, not re-derived),
emits the candidate list of every event in long form, and then VERIFIES that it
reproduces the published table exactly, including the pseudo-random draws, which is
only possible if the whole pipeline is bit-identical.

Nothing outside this directory is written.

Outputs
    work/table_01_candidates_long.csv   one row per (event, admissible candidate)
    work/table_01_events.csv            one row per event
    table_01_reproduction_check.csv     column-by-column agreement with the published table
"""
from __future__ import annotations

from collections import defaultdict
from heapq import heappush, heappop
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
EXPAB = ROOT / "draft" / "SI" / "data" / "expAB"
OUT = EXPAB / "candidate_b0_b2"
WORK = OUT / "work"
WORK.mkdir(parents=True, exist_ok=True)
ANA = ROOT / "0511_ana" / "06_causal_attribution"

STATIONS_PATH = ROOT / "data" / "real" / "stations_info.csv"
TOPO_PATH = ROOT / "data" / "real" / "topology.csv"
DIST_PATH = ROOT / "data" / "real" / "station_distances.csv"
VEL_PATH = ROOT / "data" / "real" / "flow_velocity.csv"
WQ_PATH = ROOT / "data" / "real" / "water_quality.parquet"
EDGE_CONTRIB_PATH = ANA / "06.10_high_u_event_edge_contrib.csv"
HIGH_U_DECOMP_PATH = ANA / "06.10_high_u_event_decomposition.csv"
PUBLISHED_RANK = EXPAB / "table_edge_lag_candidate_rank_reachable.csv"

CAND_OUT = WORK / "table_01_candidates_long.csv"
EVENT_OUT = WORK / "table_01_events.csv"
CHECK_OUT = OUT / "table_01_reproduction_check.csv"

# identical to run_edge_lag_validation_reachable.py
K_MAX = 42
DELTA_T_H = 4.0
MAX_TRAVEL_H = (K_MAX + 1) * DELTA_T_H
VARIABLES = ["DO", "IMN", "NH_N", "TP", "TN"]
SEASONAL_WINDOW = "30D"
SEED = 20260801


def log(m: str) -> None:
    print(f"[01] {m}", flush=True)


# --------------------------------------------------------------------------
# geometry.  Copied from run_edge_lag_validation_reachable.py:93-133, with two
# additions that do not touch the returned candidate sets: the along-channel
# distance accumulated on the minimum-travel-time path (for the B0 sensitivity
# variant) and the direct pair distance (for B0 itself).


def admissible_upstream_with_lag(station_ids):
    topo = pd.read_csv(TOPO_PATH, dtype={"upstream_id": str, "downstream_id": str})
    dist = pd.read_csv(DIST_PATH, dtype={"upstream_id": str, "downstream_id": str})
    vel = pd.read_csv(VEL_PATH, dtype={"upstream_id": str, "downstream_id": str})
    edges = (topo.merge(dist, on=["upstream_id", "downstream_id"], validate="one_to_one")
                 .merge(vel, on=["upstream_id", "downstream_id"], validate="one_to_one"))
    edges["hours"] = edges["distance_km"] / (edges["v_max"] * 3.6 + 1e-6)

    radj: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
    direct: dict[str, dict[str, float]] = defaultdict(dict)
    direct_km: dict[str, dict[str, float]] = defaultdict(dict)
    for r in edges.itertuples(index=False):
        radj[str(r.downstream_id)].append((str(r.upstream_id), float(r.hours),
                                           float(r.distance_km)))
        direct[str(r.downstream_id)][str(r.upstream_id)] = float(r.hours)
        direct_km[str(r.downstream_id)][str(r.upstream_id)] = float(r.distance_km)

    out: dict[str, dict[str, int]] = {}
    out1: dict[str, dict[str, int]] = {}
    path_km: dict[str, dict[str, float]] = {}
    for dst in station_ids:
        best: dict[str, float] = {}
        km: dict[str, float] = {}
        heap: list[tuple[float, str, float]] = []
        for s, c, d in radj.get(dst, []):
            if c < MAX_TRAVEL_H:
                heappush(heap, (c, s, d))
        while heap:
            cost, node, dkm = heappop(heap)
            if cost >= MAX_TRAVEL_H or (node in best and cost >= best[node]):
                continue
            best[node] = cost
            km[node] = dkm
            for s2, c2, d2 in radj.get(node, []):
                if cost + c2 < MAX_TRAVEL_H:
                    heappush(heap, (cost + c2, s2, dkm + d2))
        out[dst] = {s: int(np.floor(c / DELTA_T_H)) for s, c in best.items()}
        out1[dst] = {s: int(np.floor(c / DELTA_T_H))
                     for s, c in direct.get(dst, {}).items() if c < MAX_TRAVEL_H}
        path_km[dst] = dict(km)
    return out, out1, path_km, {k: dict(v) for k, v in direct_km.items()}


def build_anomaly_lookup() -> dict:
    wq = pd.read_parquet(WQ_PATH, columns=["tm", "station_id", *VARIABLES])
    wq["station_id"] = wq["station_id"].astype(str)
    wq["tm"] = pd.to_datetime(wq["tm"])
    out = {}
    for sid, g in wq.groupby("station_id", sort=False):
        g = g.set_index("tm").sort_index()
        base = g[VARIABLES].rolling(SEASONAL_WINDOW, center=True, min_periods=24).mean()
        resid = g[VARIABLES] - base
        sd = resid.std()
        sd = sd.where(sd > 0, np.nan)
        out[sid] = (resid / sd).astype("float32")
    return out


def z_at(anom: dict, sid: str, var: str, ts: pd.Timestamp) -> float:
    df = anom.get(sid)
    if df is None or var not in df.columns:
        return np.nan
    try:
        return float(df.at[ts, var])
    except KeyError:
        return np.nan


def main() -> None:
    rng_pick = np.random.default_rng(SEED)

    stations = pd.read_csv(STATIONS_PATH, dtype={"station_id": str})
    sids = stations["station_id"].astype(str).tolist()
    log("building admissible upstream geometry (all hops and hop-1)")
    adm, adm1, path_km, direct_km = admissible_upstream_with_lag(sids)
    n_pairs_all = sum(len(v) for v in adm.values())
    n_pairs_hop1 = sum(len(v) for v in adm1.values())
    log(f"admissible pairs nationally: {n_pairs_all} total, {n_pairs_hop1} hop-1")
    log(f"direct pairs in station_distances.csv: {sum(len(v) for v in direct_km.values())}")

    log("building seasonal anomalies")
    anom = build_anomaly_lookup()

    log("loading model edge assignments")
    ec = pd.read_csv(EDGE_CONTRIB_PATH, dtype={"event_id": str, "src_id": str, "dst_id": str})
    ec.columns = [c.lstrip("\ufeff") for c in ec.columns]
    ec["edge_u_support_norm"] = ec["edge_u_support_norm"].astype(float)
    per_src = ec.groupby(["event_id", "target_station_id", "variable",
                          "event_timestamp", "src_id"], as_index=False)["edge_u_support_norm"].sum()
    pick = per_src.sort_values("edge_u_support_norm").groupby("event_id", as_index=False).tail(1)
    pick["target_station_id"] = pick["target_station_id"].astype(str)
    n_events_total = len(pick)
    log(f"events with a model assignment: {n_events_total}")

    ev_rows: List[Dict] = []
    cand_rows: List[Dict] = []
    skipped: Dict[str, int] = defaultdict(int)
    n_le1 = 0
    n_choice_exists = 0
    n_disagree_unrestricted = 0

    for r in pick.itertuples(index=False):
        dst, var = str(r.target_station_id), str(r.variable)
        ts = pd.Timestamp(r.event_timestamp)
        cands = adm.get(dst, {})
        hop1 = adm1.get(dst, {})
        if len(cands) < 2:
            n_le1 += 1
            skipped["fewer than two admissible candidates"] += 1
            continue
        n_choice_exists += 1
        t_pick_unres = min(cands, key=lambda s: cands[s])
        if str(r.src_id) != t_pick_unres:
            n_disagree_unrestricted += 1
        y = z_at(anom, dst, var, ts)
        direction = 1.0 if (np.isnan(y) or y >= 0) else -1.0

        scored = {}
        for src, kmin in cands.items():
            zi = z_at(anom, src, var, ts - pd.Timedelta(hours=kmin * DELTA_T_H))
            if not np.isnan(zi):
                scored[src] = direction * zi
        if len(scored) < 2:
            skipped["fewer than two candidates observed"] += 1
            continue

        order = sorted(scored, key=scored.get, reverse=True)
        n = len(order)
        rank_of = {s: i / (n - 1) for i, s in enumerate(order)}

        m_pick = str(r.src_id)
        model_pick_observed = m_pick in rank_of
        if not model_pick_observed:
            skipped["model pick unobserved"] += 1
        t_pick = min(scored, key=lambda s: cands[s])

        scored_hop1 = [s for s in order if s in hop1]
        n_h1 = len(scored_hop1)

        # the pseudo-random draws are reproduced only on the events the published
        # script reached them on, so the RNG stream stays aligned
        if model_pick_observed:
            r_all = order[int(rng_pick.integers(n))]
            exp_all = float(np.mean([rank_of[s] for s in order]))
            if n_h1 >= 1:
                r_h1 = scored_hop1[int(rng_pick.integers(n_h1))]
                rank_r_h1 = rank_of[r_h1]
                exp_h1 = float(np.mean([rank_of[s] for s in scored_hop1]))
                top1_r_h1 = float(np.mean([1.0 if s == order[0] else 0.0 for s in scored_hop1]))
            else:
                rank_r_h1 = np.nan
                exp_h1 = np.nan
                top1_r_h1 = np.nan
            rank_r_all = rank_of[r_all]
        else:
            exp_all = float(np.mean([rank_of[s] for s in order]))
            rank_r_all = np.nan
            rank_r_h1 = np.nan
            exp_h1 = (float(np.mean([rank_of[s] for s in scored_hop1])) if n_h1 >= 1 else np.nan)
            top1_r_h1 = (float(np.mean([1.0 if s == order[0] else 0.0 for s in scored_hop1]))
                         if n_h1 >= 1 else np.nan)

        ev_rows.append({
            "event_id": r.event_id,
            "target_station_id": dst,
            "variable": var,
            "event_timestamp": str(ts),
            "n_cand": n,
            "n_cand_hop1": n_h1,
            "n_cand_admissible_all": len(cands),
            "model_pick": m_pick,
            "model_pick_observed": int(model_pick_observed),
            "traveltime_pick": t_pick,
            "traveltime_pick_unrestricted": t_pick_unres,
            "rank_model": rank_of[m_pick] if model_pick_observed else np.nan,
            "rank_traveltime": rank_of[t_pick],
            "rank_random_all": rank_r_all,
            "rank_random_hop1": rank_r_h1,
            "exp_rank_random_all": exp_all,
            "exp_rank_random_hop1": exp_h1,
            "model_pick_is_hop1": float(m_pick in hop1),
            "traveltime_pick_is_hop1": float(t_pick in hop1),
            "top1_model": float(m_pick == order[0]) if model_pick_observed else np.nan,
            "top1_traveltime": float(t_pick == order[0]),
            "top1_random_all": 1.0 / n,
            "top1_random_hop1": top1_r_h1,
            "disagree": float(m_pick != t_pick),
        })
        for src, kmin in cands.items():
            cand_rows.append({
                "event_id": r.event_id,
                "src_id": src,
                "k_min": int(kmin),
                "is_hop1": int(src in hop1),
                "direct_distance_km": float(direct_km.get(dst, {}).get(src, np.nan)),
                "path_distance_km": float(path_km.get(dst, {}).get(src, np.nan)),
                "observed": int(src in scored),
                "oriented_z": float(scored[src]) if src in scored else np.nan,
                "rank": float(rank_of[src]) if src in scored else np.nan,
            })

    ev = pd.DataFrame(ev_rows)
    cd = pd.DataFrame(cand_rows)
    log(f"events reaching the scoring stage: {len(ev)}; skipped: {dict(skipped)}")
    log(f"events with the model pick observed (the published evaluable set): "
        f"{int(ev['model_pick_observed'].sum())}")
    log(f"choice exists: {n_choice_exists}, unrestricted disagreements: {n_disagree_unrestricted}")

    # upstream share band, as published
    wdet = pd.read_csv(HIGH_U_DECOMP_PATH, usecols=["event_id", "u_share_pos"],
                       dtype={"event_id": str})
    wdet.columns = [c.lstrip("\ufeff") for c in wdet.columns]
    ev = ev.merge(wdet, on="event_id", how="left", validate="one_to_one")
    bins = [0.30, 0.40, 0.50, 0.70, 1.0001]
    labels = ["0.30-0.40", "0.40-0.50", "0.50-0.70", "0.70-1.00"]
    ev["ushare_band"] = pd.cut(ev["u_share_pos"], bins=bins, labels=labels,
                               right=False, include_lowest=True).astype(object)

    # water body type
    st = pd.read_csv(STATIONS_PATH, dtype={"station_id": str})
    st["waterbody_type"] = np.where(st["type"].astype(str).eq("\u6e56\u5e93"), "impounded", "riverine")
    ev = ev.merge(st[["station_id", "waterbody_type"]].drop_duplicates()
                    .rename(columns={"station_id": "target_station_id"}),
                  on="target_station_id", how="left")
    ev["waterbody_type"] = ev["waterbody_type"].fillna("riverine")

    ev.to_csv(EVENT_OUT, index=False, encoding="utf-8-sig")
    cd.to_csv(CAND_OUT, index=False, encoding="utf-8-sig")
    log(f"wrote {EVENT_OUT.name} ({len(ev)} rows) and {CAND_OUT.name} ({len(cd)} rows)")

    # ---------------- reproduction check against the published table -------
    pub = pd.read_csv(PUBLISHED_RANK, encoding="utf-8-sig",
                      dtype={"event_id": str, "target_station_id": str})
    mine = ev[ev["model_pick_observed"] == 1].copy()
    rows = []
    rows.append({"quantity": "n_rows", "published": len(pub), "recomputed": len(mine),
                 "identical": bool(len(pub) == len(mine))})
    m = pub.merge(mine, on="event_id", suffixes=("_pub", "_new"), how="inner",
                  validate="one_to_one")
    rows.append({"quantity": "n_matched_event_ids", "published": len(pub),
                 "recomputed": len(m), "identical": bool(len(m) == len(pub))})
    for col in ["n_cand", "n_cand_hop1", "rank_model", "rank_traveltime",
                "rank_random_all", "rank_random_hop1", "exp_rank_random_all",
                "exp_rank_random_hop1", "model_pick_is_hop1", "traveltime_pick_is_hop1",
                "top1_model", "top1_traveltime", "top1_random_all", "top1_random_hop1",
                "disagree", "u_share_pos"]:
        a = pd.to_numeric(m[f"{col}_pub"], errors="coerce").to_numpy(dtype=float)
        b = pd.to_numeric(m[f"{col}_new"], errors="coerce").to_numpy(dtype=float)
        same = np.allclose(np.nan_to_num(a, nan=-999.0), np.nan_to_num(b, nan=-999.0),
                           rtol=0, atol=1e-12)
        rows.append({"quantity": f"column {col}",
                     "published": float(np.nanmean(a)), "recomputed": float(np.nanmean(b)),
                     "identical": bool(same)})
    chk = pd.DataFrame(rows)
    chk.to_csv(CHECK_OUT, index=False, encoding="utf-8-sig")
    log("reproduction check:")
    for _, rr in chk.iterrows():
        log(f"  {rr['quantity']}: identical={rr['identical']} "
            f"(pub {rr['published']}, new {rr['recomputed']})")
    if not bool(chk["identical"].all()):
        raise RuntimeError("pipeline does NOT reproduce the published table; stop here")
    log("exact reproduction confirmed")


if __name__ == "__main__":
    main()
