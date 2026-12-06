r"""Boundary-crossing classes and Fig. 5a corridor arcs under the adjudicated labels.

The audit (`writing/41_AUDIT_section_geometry.md` §5.4) found that the stored
region labels disagreed with a coordinate adjudication for 34 sites. This script
re-derives the event-level boundary rows, the Fig. 5b structure partition and
the Fig. 5a corridor classes from the adjudicated labels in one reproducible
computation. The raw edge-contribution file is retained as model provenance;
the corrected summary tables are the only tables used for reporting.

Method, unchanged from `06.10_decompose_high_u_support.py`:
  * `edge_boundary_class` is an EXCLUSIVE cascade, basin > province > city > same
    city, applied per edge;
  * an event is assigned to a class when that class carries >= 0.5 of the event's
    positive upstream support (`edge_u_support_norm`);
  * the published "province" row is the NESTED test province-or-region, so it
    inherits every region error; the province-only test is reported beside it;
  * `top1_u_share`, `long_lag_u_share`, `same_river_u_share` and
    `effective_source_count` are region-invariant and are read from
    `06.10_high_u_event_decomposition.csv` rather than recomputed;
  * Fig. 5a labels a corridor by the LARGEST boundary it crosses over all the
    edges it carries, on the corridor set `edge_u_support_share > 0`, exactly as
    `writing/fig/Fig5.py:load_corridors`.

Outputs (all new files):
    table_boundary_crossing_corrected.csv
    table_corridor_class_corrected.csv
    table_structure_split_corrected.csv
    recompute_corrected_boundary_and_corridors.log

    python recompute_corrected_boundary_and_corridors.py
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
CAUSAL = ROOT / "0511_ana" / "06_causal_attribution"
EDGES = CAUSAL / "06.10_high_u_event_edge_contrib.csv"
DECOMP = CAUSAL / "06.10_high_u_event_decomposition.csv"
CORRECTED = ROOT / "data" / "real" / "stations_info_corrected.csv"

LOG: list[str] = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


# ---------------------------------------------------------------------------
corr = pd.read_csv(CORRECTED, encoding="utf-8-sig", dtype=str, keep_default_na=False)
lab_p = dict(zip(corr["station_id"], corr["basin"]))
lab_c = dict(zip(corr["station_id"], corr["basin_adjudicated"]))
say(f"[labels] {sum(lab_p[k] != lab_c[k] for k in lab_p)} of {len(lab_p)} sections "
    "change region")

say(f"reading {EDGES.name}")
use = ["event_id", "src_id", "dst_id", "edge_u_support_norm", "edge_u_support_share",
       "same_river", "cross_city", "cross_province", "cross_basin"]
e = pd.read_csv(EDGES, usecols=use, dtype={"src_id": str, "dst_id": str},
                encoding="utf-8-sig")
say(f"  {len(e):,} edge contributions, {e.event_id.nunique():,} events, "
    f"{e.groupby(['src_id','dst_id']).ngroups:,} distinct section pairs")

# the stored cross_basin must be reproducible from the published labels, or the
# recomputation below is not comparable to the published table
cb_pub = e.src_id.map(lab_p).values != e.dst_id.map(lab_p).values
agree = float((cb_pub == e.cross_basin.astype(bool).values).mean())
say(f"[check] stored cross_basin reproduced from stations_info.basin on "
    f"{agree:.6%} of edges")
assert agree > 0.9999
e["cross_basin_pub"] = cb_pub
e["cross_basin_cor"] = e.src_id.map(lab_c).values != e.dst_id.map(lab_c).values
say(f"[labels] edges flagged cross-region under adjudicated labels: "
    f"{int(e.cross_basin_cor.sum()):,}")

# ---------------------------------------------------------------------------
# 1. event-level boundary classes  (Supplementary Table 22, MS L96, Fig 5c)
# ---------------------------------------------------------------------------
say("\n=== 1. event-level boundary crossing (>= 0.5 of positive upstream support) ===")
tot = e.groupby("event_id")["edge_u_support_norm"].sum().rename("total")
sr = (e[e.same_river.astype(bool)].groupby("event_id")["edge_u_support_norm"]
      .sum().rename("same_river"))


def shares(cb_col: str) -> pd.DataFrame:
    """Exclusive cascade basin > province > city > same-city, as a share of total."""
    cb = e[cb_col].astype(bool).values
    cp = e.cross_province.astype(bool).values & ~cb
    cc = e.cross_city.astype(bool).values & ~cb & ~cp
    d = pd.DataFrame({"event_id": e.event_id.values,
                      "w": e.edge_u_support_norm.values,
                      "b": cb, "p": cp, "c": cc})
    out = pd.DataFrame(index=tot.index)
    for k in "bpc":
        out[k] = d[d[k]].groupby("event_id")["w"].sum().reindex(tot.index).fillna(0.0)
    out = out.div(tot, axis=0)
    # province-only cascade: the region level removed, so a cross-region edge that
    # does not also cross a province line falls back to city / same city
    cp2 = e.cross_province.astype(bool).values
    cc2 = e.cross_city.astype(bool).values & ~cp2
    d2 = pd.DataFrame({"event_id": e.event_id.values,
                       "w": e.edge_u_support_norm.values, "p": cp2, "c": cc2})
    out["p_only"] = (d2[d2.p].groupby("event_id")["w"].sum()
                     .reindex(tot.index).fillna(0.0) / tot)
    out["cross_river"] = 1.0 - (sr.reindex(tot.index).fillna(0.0) / tot)
    out["boundary"] = out.b + out.p + out.c
    out["province_nested"] = out.b + out.p
    return out


ROWS = [("Different river", "cross_river"),
        ("Any administrative boundary", "boundary"),
        ("Prefecture (city)", "boundary"),
        ("Province (province-or-region, as published)", "province_nested"),
        ("Province only (region level removed)", "p_only"),
        ("First-level water-resource region", "b")]

bt = []
for tag, col in (("corrected", "cross_basin_cor"),):
    s = shares(col)
    n = len(s)
    for label, key in ROWS:
        k = int((s[key] >= 0.5).sum())
        bt.append(dict(labels=tag, row=label, count=k, pct=100.0 * k / n, n_events=n))
bt = pd.DataFrame(bt)
bt.to_csv(HERE / "table_boundary_crossing_corrected.csv", index=False,
           encoding="utf-8-sig")
for label, _ in ROWS:
    r = bt[bt.row == label]
    c = r[r.labels == "corrected"].iloc[0]
    say(f"  {label:<44} corrected {int(c['count']):>6} ({c['pct']:.2f}%)")

# ---------------------------------------------------------------------------
# 2. Fig. 5b structure partition
# ---------------------------------------------------------------------------
say("\n=== 2. Fig. 5b structure partition (exclusive cascade of dominant_u_pattern) ===")
dec = pd.read_csv(DECOMP, encoding="utf-8-sig",
                  usecols=["event_id", "top1_u_share", "long_lag_u_share",
                           "same_river_u_share", "effective_source_count",
                           "cross_boundary_u_share", "dominant_u_pattern"])
dec = dec.set_index("event_id").reindex(tot.index)
assert dec.top1_u_share.notna().all()


def pattern(boundary_share):
    out = np.where(boundary_share >= 0.5, "cross_boundary",
          np.where(dec.top1_u_share.values >= 0.6, "single_corridor",
          np.where(dec.long_lag_u_share.values >= 0.5, "long_lag",
          np.where(dec.same_river_u_share.values >= 0.7, "local_river_chain",
          np.where(dec.effective_source_count.values >= 3.0, "multi_source",
                   "diffuse")))))
    return pd.Series(out, index=tot.index)


st_rows = []
for tag, col in (("corrected", "cross_basin_cor"),):
    s = shares(col)
    pat = pattern(s["boundary"].values)
    vc = pat.value_counts()
    for k in ["single_corridor", "cross_boundary", "diffuse", "local_river_chain",
              "long_lag", "multi_source"]:
        st_rows.append(dict(labels=tag, pattern=k, count=int(vc.get(k, 0)),
                            pct=100.0 * vc.get(k, 0) / len(tot)))
    # unconditional single-corridor test and the joint cell
    unc = int((dec.top1_u_share >= 0.6).sum())
    both = int(((s["boundary"] >= 0.5) & (dec.top1_u_share >= 0.6)).sum())
    neither = int(((s["boundary"] < 0.5) & (dec.top1_u_share < 0.6)).sum())
    st_rows += [dict(labels=tag, pattern="single_corridor (unconditional)",
                     count=unc, pct=100.0 * unc / len(tot)),
                dict(labels=tag, pattern="single_corridor AND cross_boundary",
                     count=both, pct=100.0 * both / len(tot)),
                dict(labels=tag, pattern="neither", count=neither,
                     pct=100.0 * neither / len(tot))]
stt = pd.DataFrame(st_rows)
stt.to_csv(HERE / "table_structure_split_corrected.csv", index=False,
           encoding="utf-8-sig")
for k in stt.pattern.unique():
    c = stt[(stt.pattern == k) & (stt.labels == "corrected")].iloc[0]
    say(f"  {k:<38} corrected {int(c['count']):>6} ({c['pct']:.2f}%)")

# ---------------------------------------------------------------------------
# 3. Fig. 5a corridor arcs
# ---------------------------------------------------------------------------
say("\n=== 3. Fig. 5a corridor arcs (edge_u_support_share > 0, labelled by the "
    "largest boundary the corridor crosses) ===")
ec = e[e.edge_u_support_share > 0]
g = (ec.groupby(["src_id", "dst_id"])
       .agg(n=("event_id", "nunique"),
            same_river=("same_river", "max"),
            cross_city=("cross_city", "max"),
            cross_province=("cross_province", "max"),
            cb_pub=("cross_basin_pub", "max"),
            cb_cor=("cross_basin_cor", "max"))
       .reset_index())
say(f"  corridor set: {len(g)} corridors carrying "
    f"{ec.event_id.nunique():,} events")

ORDER = ["Within one river", "Between rivers", "Between cities",
         "Between provinces", "Between first-level regions"]
ct_rows = []
for tag, col in (("corrected", "cb_cor"),):
    cls = np.select(
        [g[col] > 0, g.cross_province > 0, g.cross_city > 0, g.same_river > 0],
        ["Between first-level regions", "Between provinces", "Between cities",
         "Within one river"], default="Between rivers")
    vc = pd.Series(cls).value_counts()
    ev = pd.Series(cls).groupby(cls).size()  # noqa: F841
    for k in ORDER:
        ct_rows.append(dict(labels=tag, corridor_class=k, n_corridors=int(vc.get(k, 0)),
                            pct=100.0 * vc.get(k, 0) / len(g)))
ct = pd.DataFrame(ct_rows)
ct.to_csv(HERE / "table_corridor_class_corrected.csv", index=False,
          encoding="utf-8-sig")
for k in ORDER:
    c = ct[(ct.corridor_class == k) & (ct.labels == "corrected")].iloc[0]
    say(f"  {k:<30} corrected {int(c.n_corridors):>4}")
say(f"  total corridors {len(g)} (invariant)")

# ---------------------------------------------------------------------------
say("\n=== 4. source-label audit ===")
say("  The raw edge-contribution file is retained as provenance. All reporting "
    "tables written by this script use coordinate-adjudicated labels.")

(HERE / "recompute_corrected_boundary_and_corridors.log").write_text(
    "\n".join(LOG) + "\n", encoding="utf-8")
print("\n[done] wrote 3 tables and recompute_corrected_boundary_and_corridors.log")
