"""01 - Build the per-determinand event set beside the composite one.

Conventions are those fixed in `00_PREREGISTRATION.md` sections 4.1 (carried over
verbatim from `0511_ana/06_causal_attribution/06.0_generate_onset_events.py`) and
4.2 (decided here, with reasons).

Three event sets are produced from the same chemistry table:

  COMPOSITE  the stored definition, rebuilt inside this pipeline.  It is asserted
             equal to `06.0_main_regime_events_class4.csv` on the
             (station, variable, timestamp) key set.  That assertion is what
             licenses the claim that the per-determinand arm differs from the
             composite arm only in the stated way.
  PV         per determinand, primary: each determinand's own GB 3838-2002 class,
             on the rows where that determinand's own class exists (D1).
  PVS1       per determinand, sensitivity: the same, restricted to the composite
             definition's own row set, so both definitions see literally the same
             rows (D1s).

Nothing outside this directory is written.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
OUT = ROOT / "draft" / "SI" / "data" / "expAB" / "per_variable_events"
WQ = ROOT / "data" / "real" / "water_quality.csv"
STATIONS = ROOT / "data" / "real" / "stations_info.csv"
COMPOSITE_STORED = (ROOT / "0511_ana" / "06_causal_attribution"
                    / "06.0_main_regime_events_class4.csv")
CACHE = OUT / "_cache_wq.parquet"

VARS = ["DO", "IMN", "NH_N", "TP", "TN"]
THRESHOLD = 4
G_CLEAN = 1
L_BAD_MIN = 2


def log(msg: str) -> None:
    print(f"[01] {msg}", flush=True)


# ---------------------------------------------------------------------------
# class assignment -- C1/C2/C3, copied from 06.0_generate_onset_events.py
# ---------------------------------------------------------------------------
def _classify_leq(series: pd.Series, thresholds: List[float]) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    out = np.full(values.shape, np.nan)
    valid = np.isfinite(values)
    if valid.any():
        cls = np.searchsorted(np.array(thresholds, dtype=float), values[valid], side="left") + 1
        out[valid] = cls
    return out


def _classify_geq(series: pd.Series, thresholds_desc: List[float]) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    out = np.full(values.shape, np.nan)
    valid = np.isfinite(values)
    if valid.any():
        v = values[valid]
        out[valid] = np.select([v >= t for t in thresholds_desc], [1, 2, 3, 4, 5], default=6)
    return out


def add_variable_classes(df: pd.DataFrame) -> pd.DataFrame:
    is_lake = pd.to_numeric(df["type_id"], errors="coerce").fillna(0).eq(1).to_numpy()
    df["cls_DO"] = _classify_geq(df["DO"], [7.5, 6.0, 5.0, 3.0, 2.0])
    df["cls_IMN"] = _classify_leq(df["IMN"], [2.0, 4.0, 6.0, 10.0, 15.0])
    df["cls_NH_N"] = _classify_leq(df["NH_N"], [0.15, 0.5, 1.0, 1.5, 2.0])
    tp_river = _classify_leq(df["TP"], [0.02, 0.1, 0.2, 0.3, 0.4])
    tp_lake = _classify_leq(df["TP"], [0.01, 0.025, 0.05, 0.1, 0.2])
    df["cls_TP"] = np.where(is_lake, tp_lake, tp_river)
    tn_lake = _classify_leq(df["TN"], [0.2, 0.5, 1.0, 1.5, 2.0])
    df["cls_TN"] = np.where(is_lake, tn_lake, np.nan)   # C3: lakes/reservoirs only
    return df


# ---------------------------------------------------------------------------
# threshold-4 severity, for the composite `dominant_rule_variable` (C9 parity)
# ---------------------------------------------------------------------------
def dominant_rule_variable_4(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    is_lake = pd.to_numeric(df["type_id"], errors="coerce").fillna(0).eq(1).to_numpy()
    do = pd.to_numeric(df["DO"], errors="coerce").to_numpy(dtype=float)
    imn = pd.to_numeric(df["IMN"], errors="coerce").to_numpy(dtype=float)
    nh = pd.to_numeric(df["NH_N"], errors="coerce").to_numpy(dtype=float)
    tp = pd.to_numeric(df["TP"], errors="coerce").to_numpy(dtype=float)
    tn = pd.to_numeric(df["TN"], errors="coerce").to_numpy(dtype=float)
    sev = {
        "DO": np.maximum(0.0, 5.0 - do) / (5.0 - 3.0),
        "IMN": np.maximum(0.0, imn - 6.0) / (10.0 - 6.0),
        "NH_N": np.maximum(0.0, nh - 1.0) / (1.5 - 1.0),
        "TP": np.where(is_lake, np.maximum(0.0, tp - 0.05) / 0.05,
                       np.maximum(0.0, tp - 0.2) / 0.1),
        "TN": np.where(is_lake, np.maximum(0.0, tn - 1.0) / 0.5, np.nan),
    }
    names = list(sev.keys())
    mat = np.column_stack([sev[k] for k in names])
    mat_f = np.where(np.isnan(mat), -np.inf, mat)
    idx = mat_f.argmax(axis=1)
    return np.array(names, dtype=object)[idx], mat_f[np.arange(len(idx)), idx]


# ---------------------------------------------------------------------------
# regime segmentation -- C5/C6/C7, vectorised equivalent of 06.0
# ---------------------------------------------------------------------------
def bridge_and_segment(raw_bad: np.ndarray, g_clean: int) -> List[Tuple[int, int]]:
    """Bridge interior clean gaps of length <= g_clean, return merged segments.

    Vectorised equivalent of `bridge_short_clean_gaps` + `find_true_segments`.
    Checked against the reference implementation in `_selftest`.
    """
    n = len(raw_bad)
    if n == 0 or not raw_bad.any():
        return []
    b = raw_bad.astype(bool)
    # run-length encode
    change = np.flatnonzero(b[1:] != b[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [n]))
    vals = b[starts]
    merged = b.copy()
    interior_false = (~vals) & (starts > 0) & (ends < n) & ((ends - starts) <= g_clean)
    for s, e in zip(starts[interior_false], ends[interior_false]):
        merged[s:e] = True
    change2 = np.flatnonzero(merged[1:] != merged[:-1]) + 1
    s2 = np.concatenate(([0], change2))
    e2 = np.concatenate((change2, [n]))
    v2 = merged[s2]
    return list(zip(s2[v2].tolist(), e2[v2].tolist()))


def _bridge_reference(raw_bad: np.ndarray, g_clean: int) -> np.ndarray:
    merged = raw_bad.astype(bool).copy()
    n = len(merged)
    i = 0
    while i < n:
        if merged[i]:
            i += 1
            continue
        start = i
        while i < n and not merged[i]:
            i += 1
        end = i
        if start > 0 and end < n and raw_bad[start - 1] and raw_bad[end] and (end - start) <= g_clean:
            merged[start:end] = True
    return merged


def _selftest() -> None:
    rng = np.random.default_rng(0)
    for _ in range(300):
        a = rng.random(rng.integers(1, 60)) < rng.random()
        for g in (1, 2):
            ref = _bridge_reference(a, g)
            got = np.zeros(len(a), dtype=bool)
            for s, e in bridge_and_segment(a, g):
                got[s:e] = True
            assert (ref == got).all(), (a, g)
    log("segmentation self-test vs 06.0 reference implementation: OK")


# ---------------------------------------------------------------------------
def build_regimes(df: pd.DataFrame, bad_col: str, station_col: str = "station_id"
                  ) -> pd.DataFrame:
    """One row per regime: onset row index, span, raw bad steps, regime type."""
    rows = []
    order = np.argsort(df[station_col].to_numpy(), kind="stable")
    sid = df[station_col].to_numpy()[order]
    bad = df[bad_col].to_numpy(dtype=bool)[order]
    pos = df.index.to_numpy()[order]
    bounds = np.flatnonzero(sid[1:] != sid[:-1]) + 1
    starts = np.concatenate(([0], bounds))
    ends = np.concatenate((bounds, [len(sid)]))
    for a, b in zip(starts, ends):
        sub = bad[a:b]
        if not sub.any():
            continue
        for s, e in bridge_and_segment(sub, G_CLEAN):
            raw_idx = np.flatnonzero(sub[s:e])
            nbad = len(raw_idx)
            if nbad == 0:
                continue
            onset_off = s + int(raw_idx[0])
            last_off = s + int(raw_idx[-1])
            rows.append((sid[a], pos[a + onset_off], pos[a + last_off], nbad, e - s,
                         pos[a + s], pos[a + e - 1]))
    return pd.DataFrame(rows, columns=["station_id", "onset_row", "last_bad_row",
                                       "raw_bad_steps", "merged_span_steps",
                                       "merged_start_row", "merged_end_row"])


# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    _selftest()

    if CACHE.exists():
        log(f"loading cached chemistry {CACHE}")
        df = pd.read_parquet(CACHE)
    else:
        log(f"reading {WQ} (1.7 GB)")
        wq = pd.read_csv(WQ, usecols=["tm", "station_id", "water_quality_class",
                                      "DO", "IMN", "NH_N", "TP", "TN", "PH"])
        meta = pd.read_csv(STATIONS, usecols=["station_id", "basin", "river",
                                              "province", "city", "type_id"],
                           encoding="utf-8-sig")
        meta.columns = [c.lstrip("\ufeff") for c in meta.columns]
        wq["station_id"] = wq["station_id"].astype(str)
        meta["station_id"] = meta["station_id"].astype(str)
        wq["tm"] = pd.to_datetime(wq["tm"], errors="coerce")
        wq["water_quality_class"] = pd.to_numeric(wq["water_quality_class"], errors="coerce")
        df = wq.merge(meta, on="station_id", how="left")
        # C8: same dropna on tm/station_id as `load_inputs`; the composite class
        # dropna is NOT applied here -- it is an arm-specific filter (D1).
        df = df.dropna(subset=["tm", "station_id"]).copy()
        df = df.sort_values(["station_id", "tm"], kind="stable").reset_index(drop=True)
        df = add_variable_classes(df)
        dom_var, dom_sev = dominant_rule_variable_4(df)
        df["dominant_rule_variable"] = dom_var
        df["dominant_rule_severity"] = dom_sev
        df = df.drop(columns=["PH"])
        df.to_parquet(CACHE, index=False)
        log(f"cached {CACHE}")

    log(f"rows={len(df):,} sections={df.station_id.nunique():,} "
        f"period={df.tm.min()} .. {df.tm.max()}")
    n_blank = int(df.water_quality_class.isna().sum())
    log(f"rows with blank stored composite class: {n_blank:,} ({100*n_blank/len(df):.2f}%)")

    # ---------------------------------------------------------------- COMPOSITE
    comp_rows = df[df.water_quality_class.notna()].copy()
    comp_rows["_ci"] = np.arange(len(comp_rows))       # positional index in the arm
    comp_rows = comp_rows.set_index("_ci", drop=False)
    comp_rows["bad4"] = comp_rows.water_quality_class.ge(4.0)
    reg_c = build_regimes(comp_rows, "bad4")
    log(f"composite regimes={len(reg_c):,} "
        f"(main={int((reg_c.raw_bad_steps>=L_BAD_MIN).sum()):,})")

    cls_cols = [f"cls_{v}" for v in VARS]
    onset_c = comp_rows.loc[reg_c.onset_row.to_numpy()]
    trig = np.column_stack([onset_c[c].to_numpy() >= THRESHOLD for c in cls_cols])
    trig = np.where(np.isnan(np.column_stack([onset_c[c].to_numpy() for c in cls_cols])),
                    False, trig)
    ev = []
    dom = onset_c["dominant_rule_variable"].to_numpy()
    st = onset_c["station_id"].to_numpy()
    tm = onset_c["tm"].to_numpy()
    nbad = reg_c.raw_bad_steps.to_numpy()
    fallback = np.zeros(len(onset_c), dtype=bool)
    for i in range(len(onset_c)):
        hits = [VARS[j] for j in range(5) if trig[i, j]]
        if not hits:
            hits = [dom[i]]
            fallback[i] = True
        for v in hits:
            ev.append((st[i], v, tm[i], int(nbad[i]), int(fallback[i]),
                       "main_bad_regime" if nbad[i] >= L_BAD_MIN else "isolated_exceedance"))
    comp_ev = pd.DataFrame(ev, columns=["station_id", "variable", "tm",
                                        "raw_bad_steps", "is_fallback", "regime_type"])
    comp_main = comp_ev[comp_ev.regime_type == "main_bad_regime"].copy()
    log(f"composite events: all={len(comp_ev):,} main={len(comp_main):,} "
        f"fallback_rows={int(comp_main.is_fallback.sum()):,}")

    # ---- structural gate: reproduce the stored composite main event table -----
    stored = pd.read_csv(COMPOSITE_STORED, encoding="utf-8-sig",
                         usecols=["target_station_id", "variable", "event_timestamp"])
    stored["station_id"] = stored.target_station_id.astype(str)
    stored["tm"] = pd.to_datetime(stored.event_timestamp)
    key_stored = set(zip(stored.station_id, stored.variable, stored.tm))
    key_ours = set(zip(comp_main.station_id, comp_main.variable,
                       pd.to_datetime(comp_main.tm)))
    log(f"GATE-A structural: stored={len(key_stored):,} rebuilt={len(key_ours):,} "
        f"only_stored={len(key_stored-key_ours):,} only_rebuilt={len(key_ours-key_stored):,}")
    gate_a = (key_stored == key_ours)
    if not gate_a:
        log("GATE-A FAILED - composite rebuild does not reproduce the stored table")
        for k in list(key_stored - key_ours)[:10]:
            log(f"  only stored: {k}")
        for k in list(key_ours - key_stored)[:10]:
            log(f"  only rebuilt: {k}")
        sys.exit(2)
    log("GATE-A PASSED")

    # ------------------------------------------------------------------ PV/PVS1
    def build_pv(rowset: pd.DataFrame, tag: str) -> pd.DataFrame:
        out = []
        for v in VARS:
            sub = rowset[rowset[f"cls_{v}"].notna()].copy()
            if sub.empty:
                continue
            sub = sub.reset_index(drop=True)
            sub["_i"] = np.arange(len(sub))
            sub = sub.set_index("_i", drop=False)
            sub["bad"] = sub[f"cls_{v}"].ge(float(THRESHOLD))
            reg = build_regimes(sub, "bad")
            if reg.empty:
                continue
            o = sub.loc[reg.onset_row.to_numpy()]
            out.append(pd.DataFrame({
                "station_id": o.station_id.to_numpy(),
                "variable": v,
                "tm": o.tm.to_numpy(),
                "raw_bad_steps": reg.raw_bad_steps.to_numpy(),
                "merged_span_steps": reg.merged_span_steps.to_numpy(),
                "regime_end_tm": sub.loc[reg.last_bad_row.to_numpy()].tm.to_numpy(),
                "var_class": o[f"cls_{v}"].to_numpy(),
                "water_quality_class": o.water_quality_class.to_numpy(),
                "basin": o.basin.to_numpy(), "river": o.river.to_numpy(),
                "province": o.province.to_numpy(), "city": o.city.to_numpy(),
                "type_id": o.type_id.to_numpy(),
            }))
            log(f"  {tag} {v}: rows={len(sub):,} regimes={len(reg):,} "
                f"main={int((reg.raw_bad_steps>=L_BAD_MIN).sum()):,}")
        r = pd.concat(out, ignore_index=True)
        r["regime_type"] = np.where(r.raw_bad_steps >= L_BAD_MIN,
                                    "main_bad_regime", "isolated_exceedance")
        r["event_id"] = ("pv_" + r.regime_type + "|c4|" + r.station_id + "|"
                         + r.variable + "|" + pd.to_datetime(r.tm).astype(str))
        return r

    log("building PV (primary, D1: determinand's own completeness)")
    pv_all = build_pv(df, "PV")
    log("building PVS1 (sensitivity, D1s: composite row set)")
    pvs1_all = build_pv(comp_rows, "PVS1")

    pv = pv_all[pv_all.regime_type == "main_bad_regime"].copy()
    pvs1 = pvs1_all[pvs1_all.regime_type == "main_bad_regime"].copy()
    log(f"PV   main events={len(pv):,}  (all regimes {len(pv_all):,})")
    log(f"PVS1 main events={len(pvs1):,} (all regimes {len(pvs1_all):,})")

    # ---------------------------------------------------------------- taxonomy
    # composite regime membership, per section, over the composite row set
    comp_rows_pos = comp_rows[["station_id", "tm", "water_quality_class"]].copy()
    comp_rows_pos["arm_pos"] = np.arange(len(comp_rows_pos))
    # for each composite retained row, the onset tm of the merged bad regime it
    # sits in (NaT if it sits in no bad regime); and whether that regime is main
    seg_onset = np.full(len(comp_rows_pos), -1, dtype=np.int64)
    seg_main = np.zeros(len(comp_rows_pos), dtype=bool)
    for r in reg_c.itertuples(index=False):
        seg_onset[r.merged_start_row:r.merged_end_row + 1] = r.onset_row
        seg_main[r.merged_start_row:r.merged_end_row + 1] = (r.raw_bad_steps >= L_BAD_MIN)
    comp_rows_pos["seg_onset_row"] = seg_onset
    comp_rows_pos["seg_is_main"] = seg_main
    onset_tm = np.full(len(comp_rows_pos), np.datetime64("NaT"), dtype="datetime64[ns]")
    has = seg_onset >= 0
    onset_tm[has] = comp_rows_pos.tm.to_numpy()[seg_onset[has]]
    comp_rows_pos["seg_onset_tm"] = onset_tm

    lut = comp_rows_pos.set_index(["station_id", "tm"])[
        ["water_quality_class", "seg_onset_tm", "seg_is_main"]]

    def classify_new(new: pd.DataFrame) -> pd.DataFrame:
        idx = pd.MultiIndex.from_arrays([new.station_id.to_numpy(),
                                         pd.to_datetime(new.tm).to_numpy()])
        j = lut.reindex(idx)
        wqc = j.water_quality_class.to_numpy()
        so = pd.to_datetime(j.seg_onset_tm.to_numpy())
        smain = j.seg_is_main.to_numpy()
        t = pd.to_datetime(new.tm).to_numpy()
        cls = np.full(len(new), "N-OTHER", dtype=object)
        blank = np.isnan(wqc.astype(float))
        cls[blank] = "N-BLANKROW"
        inseg = (~blank) & pd.notna(so)
        cls[inseg & (so.to_numpy() < t)] = "N-SWALLOWED"
        cls[inseg & (so.to_numpy() == t)] = "N-SAMESTEP-OTHERLABEL"
        cls[(~blank) & pd.isna(so)] = "N-NOCROSS"
        out = new.copy()
        out["new_class"] = cls
        out["swallowing_regime_is_main"] = np.where(cls == "N-SWALLOWED", smain, np.nan)
        out["composite_class_at_step"] = wqc
        return out

    comp_key = set(zip(comp_main.station_id, comp_main.variable, pd.to_datetime(comp_main.tm)))

    def compare(pvset: pd.DataFrame, tag: str) -> Dict:
        k = set(zip(pvset.station_id, pvset.variable, pd.to_datetime(pvset.tm)))
        survive = comp_key & k
        lost = comp_key - k
        new = k - comp_key
        newdf = pvset[[t in new for t in zip(pvset.station_id, pvset.variable,
                                             pd.to_datetime(pvset.tm))]].copy()
        newdf = classify_new(newdf)
        newdf.to_csv(OUT / f"01_new_onsets_{tag}.csv", index=False, encoding="utf-8-sig")
        tax = newdf.new_class.value_counts().to_dict()
        tax_nh = newdf[newdf.variable == "NH_N"].new_class.value_counts().to_dict()
        sw = newdf[newdf.new_class == "N-SWALLOWED"]
        log(f"[{tag}] composite={len(comp_key):,} pv={len(k):,} survive={len(survive):,} "
            f"lost={len(lost):,} new={len(new):,}")
        log(f"[{tag}] new-onset taxonomy: {tax}")
        log(f"[{tag}] new-onset taxonomy, NH_N only: {tax_nh}")
        log(f"[{tag}] of N-SWALLOWED, swallowing regime was main_bad_regime: "
            f"{int(sw.swallowing_regime_is_main.fillna(0).sum()):,} / {len(sw):,}")
        # why composite onsets are lost
        lostdf = comp_main[[t in lost for t in zip(comp_main.station_id,
                                                   comp_main.variable,
                                                   pd.to_datetime(comp_main.tm))]].copy()
        pv_any = set(zip(pvset.station_id, pvset.variable))  # not used for reason, kept
        # reason: fallback label, else isolated per-determinand regime, else interior
        allkey = set(zip(pvall_lookup[tag].station_id, pvall_lookup[tag].variable,
                         pd.to_datetime(pvall_lookup[tag].tm)))
        reason = []
        for s, v, t, fb in zip(lostdf.station_id, lostdf.variable,
                               pd.to_datetime(lostdf.tm), lostdf.is_fallback):
            if fb:
                reason.append("R-FALLBACK")
            elif (s, v, t) in allkey:
                reason.append("R-ISOLATED")
            else:
                reason.append("R-ALREADYOPEN")
        lostdf["lost_reason"] = reason
        lostdf.to_csv(OUT / f"01_lost_composite_onsets_{tag}.csv", index=False,
                      encoding="utf-8-sig")
        log(f"[{tag}] lost-onset reasons: {lostdf.lost_reason.value_counts().to_dict()}")
        return dict(tag=tag, n_composite=len(comp_key), n_pv=len(k),
                    n_survive=len(survive), n_lost=len(lost), n_new=len(new),
                    taxonomy=tax, taxonomy_NH_N=tax_nh,
                    lost_reasons=lostdf.lost_reason.value_counts().to_dict())

    pvall_lookup = {"PV": pv_all, "PVS1": pvs1_all}
    res = {"n_rows": int(len(df)), "n_blank_composite_class": n_blank,
           "gate_a_structural": bool(gate_a),
           "n_composite_all_regimes": int(len(comp_ev)),
           "n_composite_main": int(len(comp_main)),
           "n_composite_fallback_main": int(comp_main.is_fallback.sum())}
    res["PV"] = compare(pv, "PV")
    res["PVS1"] = compare(pvs1, "PVS1")

    # -------------------------------------------------------------- write out
    comp_main = comp_main.rename(columns={"station_id": "target_station_id",
                                          "tm": "event_timestamp"})
    comp_main.to_csv(OUT / "01_composite_main_events_rebuilt.csv", index=False,
                     encoding="utf-8-sig")
    for name, t in (("PV", pv), ("PVS1", pvs1)):
        t = t.rename(columns={"station_id": "target_station_id", "tm": "event_timestamp"})
        t.to_csv(OUT / f"01_{name.lower()}_main_events_class4.csv", index=False,
                 encoding="utf-8-sig")
    pv_all.to_csv(OUT / "01_pv_all_regimes_class4.csv", index=False, encoding="utf-8-sig")

    # side-by-side breakdowns, before any decomposition
    def breakdown(t: pd.DataFrame, label: str) -> pd.DataFrame:
        t = t.copy()
        t["waterbody"] = np.where(pd.to_numeric(t.type_id, errors="coerce").fillna(0) == 1,
                                  "impounded", "riverine")
        rows = [dict(definition=label, dimension="OVERALL", stratum="all", n=len(t),
                     n_sections=t.station_id.nunique() if "station_id" in t
                     else t.target_station_id.nunique())]
        for dim, col in (("variable", "variable"), ("waterbody", "waterbody"),
                         ("basin", "basin")):
            g = t.groupby(col, dropna=False)
            for k, sub in g:
                rows.append(dict(definition=label, dimension=dim, stratum=str(k),
                                 n=len(sub),
                                 n_sections=sub["station_id"].nunique()
                                 if "station_id" in sub else sub["target_station_id"].nunique()))
        return pd.DataFrame(rows)

    comp_bd = comp_main.rename(columns={"target_station_id": "station_id"})
    # composite rebuilt has no basin/type columns -> attach from onset rows
    meta = df.groupby("station_id").agg(basin=("basin", "first"),
                                        type_id=("type_id", "first")).reset_index()
    comp_bd = comp_bd.merge(meta, on="station_id", how="left")
    bd = pd.concat([breakdown(comp_bd, "COMPOSITE"), breakdown(pv, "PV"),
                    breakdown(pvs1, "PVS1")], ignore_index=True)
    bd.to_csv(OUT / "01_event_set_breakdown.csv", index=False, encoding="utf-8-sig")
    log("event-set breakdown written")
    print(bd[bd.dimension.isin(["OVERALL", "variable", "waterbody"])].to_string(index=False))

    with open(OUT / "01_event_set_stats.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2, default=str)
    log(f"done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
