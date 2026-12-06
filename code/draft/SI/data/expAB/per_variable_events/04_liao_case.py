"""04 - The April 2021 Liao main-stem ammonia release under the per-determinand definition.

Asks the one question `ext2_301_liao_case_summary.md` leaves open: does an NH_N
onset occur at Zhuershan (1795), Mahushan (1783) and Juliuhe Bridge (1778) once the event is keyed
to ammonia's own GB 3838-2002 class rather than to the composite class?  For each
onset that fires, its U/L/R and the upstream section the model's own edge-level
decomposition puts its support on, with the lag.

Edge-level attribution reuses `06.10_decompose_high_u_support.py::compute_event_edge_lag_contrib`
loaded as a module, so it is the published code path, not a reimplementation.
These onsets are not in the stored `06.10_high_u_event_edge_contrib.csv` (that file
covers only composite-definition onsets with u_share_pos >= 0.30), so the
decomposition is recomputed directly from the frozen model.

Nothing outside this directory is written.
"""
from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[5]
OUT = ROOT / "draft" / "SI" / "data" / "expAB" / "per_variable_events"
EXPAB = ROOT / "draft" / "SI" / "data" / "expAB"
SRC66 = ROOT / "0511_ana" / "06_causal_attribution" / "06.6_extract_ulr_decomposition.py"
SRC610 = ROOT / "0511_ana" / "06_causal_attribution" / "06.10_decompose_high_u_support.py"
EDGES = EXPAB / "scale_and_stations" / "edge_travel_time_distance.csv"
STATIONS = ROOT / "data" / "real" / "stations_info.csv"

SECTIONS = ["1800", "1795", "1783", "1778"]
DEVICE = os.environ.get("LIAO_DEVICE", "cpu")
WINDOW = ("2021-04-01", "2021-05-15")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


m066 = _load(SRC66, "m066")
m610 = _load(SRC610, "m610")


def log(m: str) -> None:
    print(f"[04] {m}", flush=True)


def read(p, **kw):
    d = pd.read_csv(p, encoding="utf-8-sig", **kw)
    d.columns = [c.lstrip("\ufeff") for c in d.columns]
    return d


def main() -> None:
    pv = read(OUT / "01_pv_main_events_class4.csv")
    pv["target_station_id"] = pv.target_station_id.astype(str)
    pv["event_timestamp"] = pd.to_datetime(pv.event_timestamp)
    case = pv[(pv.target_station_id.isin(SECTIONS)) & (pv.variable == "NH_N")
              & (pv.event_timestamp >= WINDOW[0]) & (pv.event_timestamp < WINDOW[1])].copy()
    log(f"per-determinand NH_N onsets at {SECTIONS} in {WINDOW[0]}..{WINDOW[1]}: {len(case)}")
    print(case[["target_station_id", "event_timestamp", "regime_end_tm",
                "raw_bad_steps", "var_class", "water_quality_class"]].to_string(index=False))

    # which composite onsets exist at the same sections in the same window
    comp = read(ROOT / "0511_ana" / "06_causal_attribution"
                / "06.0_main_regime_events_class4.csv",
                usecols=["target_station_id", "variable", "event_timestamp"])
    comp["target_station_id"] = comp.target_station_id.astype(str)
    comp["event_timestamp"] = pd.to_datetime(comp.event_timestamp)
    compw = comp[(comp.target_station_id.isin(SECTIONS))
                 & (comp.event_timestamp >= "2021-04-01")
                 & (comp.event_timestamp < "2021-05-01")]
    log("composite-definition onsets at the same sections, April 2021:")
    print(compw.to_string(index=False))

    # taxonomy of the new onsets
    tax = read(OUT / "01_new_onsets_PV.csv",
               usecols=["station_id", "variable", "tm", "new_class",
                        "composite_class_at_step"])
    tax = tax.rename(columns={"station_id": "target_station_id", "tm": "event_timestamp"})
    tax["target_station_id"] = tax.target_station_id.astype(str)
    tax["event_timestamp"] = pd.to_datetime(tax.event_timestamp)
    case = case.merge(tax, on=["target_station_id", "variable", "event_timestamp"],
                      how="left")
    case["new_class"] = case.new_class.fillna("SURVIVING")

    # ------------------------------------------------- U/L/R and the edge level
    # Computed here directly from the frozen model rather than looked up, so this
    # case does not depend on the full-record extraction finishing.  Same code
    # path (`06.6` loaded as a module), so the numbers are the same object.
    log("decomposing these onsets directly from the frozen model")
    config, split_manifest, exp_dir = m066.load_experiment_state(
        exp_dir=str(ROOT / "experiments" / "20260330_052703"))
    exp_dir = Path(exp_dir or ROOT / "experiments" / "20260330_052703")
    dataset = m066.build_full_dataset(config, split_manifest)
    device = torch.device(DEVICE)
    model = m066.load_model(exp_dir, dataset, config, device)
    station_to_idx = {str(s): i for i, s in enumerate(dataset.station_ids)}
    var_to_idx = {str(v): i for i, v in enumerate(config.target_variables)}
    timestamp_to_idx = {pd.Timestamp(t): i
                        for i, t in enumerate(dataset.processor.timestamps)}
    station_meta = m610.load_station_meta()

    case = m066.prepare_events(case, timestamp_to_idx, station_to_idx, var_to_idx,
                               int(dataset.config.t_in))
    recs = []
    for _, row in case.iterrows():
        if not bool(row["eligible"]):
            log(f"  {row.target_station_id} {row.event_timestamp}: ineligible")
            continue
        fw = m066.forward_sample(dataset, int(row["sample_idx"]), model, device)
        if fw is None:
            continue
        _, batch, payload = fw
        got = m066.extract_event_ulr_from_precomputed(
            row=row, dataset=dataset, batch=batch, outputs=payload["outputs"],
            pieces=payload["pieces"], station_to_idx=station_to_idx,
            var_to_idx=var_to_idx, device=device)
        if got is not None:
            recs.append(got)
    dec = pd.DataFrame(recs)
    dec["target_station_id"] = dec.target_station_id.astype(str)
    dec["event_timestamp"] = pd.to_datetime(dec.event_timestamp)
    case = case.drop(columns=[c for c in ("sample_idx",) if c in case.columns])
    case = case.merge(dec, on=["target_station_id", "variable", "event_timestamp"],
                      how="left", suffixes=("", "_dec"))
    cols = ["target_station_id", "event_timestamp", "new_class", "raw_bad_steps",
            "var_class", "y_raw", "u_share_pos", "l_share_pos", "r_share_pos",
            "dominant_source", "u_norm", "sample_idx"]
    print(case[cols].to_string(index=False))
    log("recomputing the edge-level attribution for these onsets")

    edges = read(EDGES)
    edges["upstream_id"] = edges.upstream_id.astype(str)
    edges["downstream_id"] = edges.downstream_id.astype(str)
    kmin = {(r.upstream_id, r.downstream_id): (r.k_min, r.travel_hours, r.distance_km,
                                               r.admissible)
            for r in edges.itertuples(index=False)}

    all_edge = []
    for _, row in case.iterrows():
        if pd.isna(row.get("sample_idx")):
            log(f"  {row.target_station_id} {row.event_timestamp}: no decomposition row")
            continue
        fw = m066.forward_sample(dataset, int(row["sample_idx"]), model, device)
        if fw is None:
            continue
        _, batch, payload = fw
        r = row.copy()
        r["event_id"] = f"pv|{row.target_station_id}|NH_N|{row.event_timestamp}"
        r["history_pos"] = int(dataset.config.t_in) - 1
        ed = m610.compute_event_edge_lag_contrib(
            row=r, dataset=dataset, batch=batch, outputs=payload["outputs"],
            station_to_idx=station_to_idx, var_to_idx=var_to_idx,
            station_meta=station_meta, device=device)
        if ed.empty:
            log(f"  {row.target_station_id} {row.event_timestamp}: no incoming edge")
            continue
        ed["onset_station"] = row.target_station_id
        ed["onset_timestamp"] = str(row.event_timestamp)
        all_edge.append(ed)

    if all_edge:
        E = pd.concat(all_edge, ignore_index=True)
        E.to_csv(OUT / "04_liao_edge_lag_contrib.csv", index=False, encoding="utf-8-sig")
        log(f"04_liao_edge_lag_contrib.csv: {len(E):,} (edge, lag) rows")
        summ = (E.groupby(["onset_station", "onset_timestamp", "src_id"])
                 .agg(edge_u_support=("edge_u_support_norm", "sum"),
                      edge_weight=("edge_weight_norm", "sum"),
                      n_lags=("lag_step", "size"),
                      n_lags_active=("edge_weight_norm", lambda s: int((s != 0).sum())))
                 .reset_index())
        tot = summ.groupby(["onset_station", "onset_timestamp"]).edge_u_support.transform("sum")
        summ["edge_u_support_share"] = np.where(tot > 0, summ.edge_u_support / tot, np.nan)
        # the lag the model actually put its support on, per edge
        top = (E[E.edge_u_support_norm > 0]
               .sort_values("edge_u_support_norm", ascending=False)
               .groupby(["onset_station", "src_id"]).head(1)
               [["onset_station", "src_id", "lag_step", "lag_hours", "edge_u_support_norm"]]
               .rename(columns={"lag_step": "top_lag_step", "lag_hours": "top_lag_hours",
                                "edge_u_support_norm": "top_lag_u"}))
        summ = summ.merge(top, on=["onset_station", "src_id"], how="left")
        summ["k_min_steps"] = [kmin.get((s, d), (np.nan,)*4)[0]
                               for s, d in zip(summ.src_id, summ.onset_station)]
        summ["travel_hours"] = [kmin.get((s, d), (np.nan,)*4)[1]
                                for s, d in zip(summ.src_id, summ.onset_station)]
        summ["distance_km"] = [kmin.get((s, d), (np.nan,)*4)[2]
                               for s, d in zip(summ.src_id, summ.onset_station)]
        summ = summ.sort_values(["onset_station", "edge_u_support"], ascending=[True, False])
        summ.to_csv(OUT / "04_liao_edge_summary.csv", index=False, encoding="utf-8-sig")
        print(summ.to_string(index=False))

    # ------------------------------------------------- onset-to-onset lag check
    log("onset-to-onset lags along the channel, against each edge's own k_min:")
    chain = []
    o = {r.target_station_id: r.event_timestamp for r in case.itertuples(index=False)}
    for up, dn in (("1795", "1783"), ("1783", "1778"), ("1800", "1795")):
        if up in o and dn in o:
            dh = (o[dn] - o[up]).total_seconds() / 3600.0
            k = kmin.get((up, dn))
            chain.append(dict(edge=f"{up}->{dn}", onset_lag_hours=dh,
                              onset_lag_steps=dh / 4.0,
                              k_min_steps=None if k is None else k[0],
                              k_min_hours=None if k is None else k[0] * 4,
                              travel_hours=None if k is None else k[1],
                              distance_km=None if k is None else k[2],
                              admissible_lag=None if k is None
                              else bool(k[0] <= dh / 4.0 <= 42)))
        else:
            chain.append(dict(edge=f"{up}->{dn}", onset_lag_hours=None,
                              onset_lag_steps=None,
                              k_min_steps=None if kmin.get((up, dn)) is None
                              else kmin[(up, dn)][0],
                              k_min_hours=None, travel_hours=None, distance_km=None,
                              admissible_lag=None,
                              note=f"no NH_N onset at {up if up not in o else dn}"))
    cdf = pd.DataFrame(chain)
    cdf.to_csv(OUT / "04_liao_chain_lags.csv", index=False, encoding="utf-8-sig")
    print(cdf.to_string(index=False))

    case.to_csv(OUT / "04_liao_case_onsets.csv", index=False, encoding="utf-8-sig")
    with open(OUT / "04_liao_case.json", "w", encoding="utf-8") as fh:
        json.dump({"onsets": json.loads(case[cols].to_json(orient="records")),
                   "chain": json.loads(cdf.to_json(orient="records"))},
                  fh, ensure_ascii=False, indent=2)
    log("done")


if __name__ == "__main__":
    main()
