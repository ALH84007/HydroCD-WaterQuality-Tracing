"""Step 1 — the observed chain graph and its length distribution.

Implements sections 3 and 4 of `00_PREREGISTRATION.md`: links B->C under
(L1) non-trivial upstream support at C, (L2) B a DIRECT admissible upstream
section of C, (L3) same variable, (L4) lag inside [k_min(B,C), 42] steps; and
`depth(o)` = the length in links of the longest chain terminating at o.

Writes, into this directory:
  table_chain_length_distribution.csv   depth histogram, per criterion
  table_chain_threshold_sensitivity.csv the full tau grid
  table_link_lag_distribution.csv       observed link lags against their k_min
  work/onset_depth_<criterion>.npy      per-onset depth, row order of the master
  work/onsets_index.csv                 the row key, so the .npy files are readable
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from chains_lib import (CRITERIA, ChainGraph, K_MAX, LOGS, OUT, WORK, criterion_mask,
                        depth_counts, load_edges, load_onsets, log)


def link_table(ev: pd.DataFrame, edges: pd.DataFrame, nt: np.ndarray) -> pd.DataFrame:
    """Every observed link under a given criterion, for the lag distribution."""
    idx_by_key: dict[tuple, np.ndarray] = {}
    st = ev.station.to_numpy()
    vr = ev.variable.to_numpy()
    sp = ev.step.to_numpy()
    order = np.lexsort((sp, vr, st))
    st_o, vr_o, sp_o = st[order], vr[order], sp[order]
    bounds: dict[tuple, tuple[int, int]] = {}
    keys = list(zip(st_o, vr_o))
    start = 0
    for i in range(1, len(keys) + 1):
        if i == len(keys) or keys[i] != keys[start]:
            bounds[keys[start]] = (start, i)
            start = i
    rows = []
    for s, d, k in zip(edges.src, edges.dst, edges.k_min):
        for v in np.unique(vr):
            bs, bd = bounds.get((s, v)), bounds.get((d, v))
            if bs is None or bd is None:
                continue
            tb = sp_o[bs[0]:bs[1]]
            ib = order[bs[0]:bs[1]]
            tc = sp_o[bd[0]:bd[1]]
            ic = order[bd[0]:bd[1]]
            keep = nt[ic]
            if not keep.any():
                continue
            tc, ic = tc[keep], ic[keep]
            lo = np.searchsorted(tb, tc - K_MAX, side="left")
            hi = np.searchsorted(tb, tc - int(k), side="right")
            for j in range(len(tc)):
                for p in range(lo[j], hi[j]):
                    rows.append((int(s), int(d), str(v), int(k), int(ib[p]), int(ic[j]),
                                 int(tc[j] - tb[p])))
    return pd.DataFrame(rows, columns=["src", "dst", "variable", "k_min",
                                       "row_src", "row_dst", "lag_steps"])


def downstream_depth(links: pd.DataFrame, n: int) -> np.ndarray:
    """Longest chain STARTING at each onset, on the same link set.

    `depth` counts links terminating at an onset, so it labels the last node of a
    chain. The question "what fraction of onsets are PART OF a chain of >= 2
    links" also counts the first and middle nodes, and needs the mirror image:
    onset i belongs to some chain of >= 2 links iff
    `depth(i) + downstream_depth(i) >= 2`.
    """
    src = links.row_src.to_numpy()
    dst = links.row_dst.to_numpy()
    out = np.zeros(n, dtype=np.int16)
    # Kahn over the onset sub-DAG induced by the links, from the sinks back
    from collections import defaultdict, deque
    fwd, outdeg = defaultdict(list), defaultdict(int)
    for s, d in zip(src, dst):
        fwd[d].append(s)          # traverse against the link direction
        outdeg[s] += 1
    q = deque([int(d) for d in np.unique(dst) if outdeg[d] == 0])
    seen = 0
    while q:
        v = q.popleft()
        seen += 1
        for u in fwd.get(v, ()):
            out[u] = max(out[u], out[v] + 1)
            outdeg[u] -= 1
            if outdeg[u] == 0:
                q.append(u)
    nodes = len(set(src.tolist()) | set(dst.tolist()))
    assert seen == nodes, f"onset link graph is not a DAG ({seen}/{nodes})"
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)

    ev = load_onsets()
    edges = load_edges()
    log(f"onsets {len(ev):,}  sections {ev.station.nunique():,}  "
        f"variables {sorted(ev.variable.unique())}")
    log(f"admissible edges {len(edges):,}  k_min median {edges.k_min.median():.0f} "
        f"steps  ceiling {K_MAX} steps = {K_MAX * 4} h")

    g = ChainGraph(ev, edges)
    log(f"chain graph: {g.n_grp:,} (section,variable) groups, "
        f"{g.n_plan_edges:,} (edge,variable) parent relations, "
        f"{len(g.plan):,} destination groups with >=1 admissible parent")

    ev[["event_id", "station", "variable", "event_timestamp", "step",
        "u_norm", "u_share_pos", "l_share_pos", "r_share_pos",
        "dominant_source"]].to_csv(WORK / "onsets_index.csv", index=False,
                                   encoding="utf-8-sig")

    order = g.sort_perm(ev.step.to_numpy())
    rows, dist = [], []
    for name, spec in CRITERIA:
        nt = criterion_mask(ev, spec)
        dep = g.depths(ev.step.to_numpy(), nt, order=order)
        np.save(WORK / f"onset_depth_{name}.npy", dep)
        c = depth_counts(dep, nt)
        c["criterion"] = name
        c["spec"] = str(spec)
        rows.append(c)
        log(f"  {name:24s} eligible {c['n_eligible']:6,}  "
            f">=1 {c['n_depth_ge_1']:6,}  >=2 {c['n_depth_ge_2']:5,}  "
            f">=3 {c['n_depth_ge_3']:4,}  >=4 {c['n_depth_ge_4']:3,}  "
            f"max {c['max_depth']}  p2 {c['p2']:.4f}")
        h = np.bincount(dep, minlength=6)
        for d in range(len(h)):
            dist.append({"criterion": name, "depth": d, "n_onsets": int(h[d]),
                         "n_eligible": c["n_eligible"]})

    sens = pd.DataFrame(rows)[["criterion", "spec", "n_eligible", "n_depth_ge_1",
                               "n_depth_ge_2", "n_depth_ge_3", "n_depth_ge_4",
                               "n_depth_ge_5", "max_depth", "p1", "p2", "p2_given_1"]]
    sens.to_csv(OUT / "table_chain_threshold_sensitivity.csv", index=False,
                encoding="utf-8-sig")
    pd.DataFrame(dist).to_csv(OUT / "table_chain_length_distribution.csv",
                              index=False, encoding="utf-8-sig")

    # observed link lags and chain membership, at the two primaries
    lag_rows, mem_rows = [], []
    for name, spec in CRITERIA:
        if name not in ("C1_dominant_upstream", "C2_ushare_ge_0.30"):
            continue
        nt = criterion_mask(ev, spec)
        lt = link_table(ev, edges, nt)
        lt.to_csv(WORK / f"links_{name}.csv", index=False, encoding="utf-8-sig")
        log(f"  links under {name}: {len(lt):,} over "
            f"{lt.groupby(['src', 'dst']).ngroups:,} section pairs")

        dep = np.load(WORK / f"onset_depth_{name}.npy")
        down = downstream_depth(lt, len(ev))
        member = (dep.astype(int) + down.astype(int)) >= 2
        n_elig = int(nt.sum())
        mem_rows.append({
            "criterion": name, "n_eligible": n_elig,
            "n_terminal_of_chain_ge2": int((dep >= 2).sum()),
            "frac_terminal_of_chain_ge2": (dep >= 2).sum() / n_elig,
            "n_member_of_chain_ge2": int(member.sum()),
            "n_member_of_chain_ge2_eligible": int((member & nt).sum()),
            "frac_eligible_member_of_chain_ge2": (member & nt).sum() / n_elig,
            "n_member_not_eligible": int((member & ~nt).sum()),
            "max_downstream_depth": int(down.max()),
        })
        log(f"    membership: {int(member.sum()):,} onsets lie somewhere in a "
            f"chain of >=2 links ({int((member & nt).sum()):,} of them eligible, "
            f"{100 * (member & nt).sum() / n_elig:.2f}% of the eligible set)")

        q = lt.lag_steps.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).to_dict()
        lag_rows.append({"criterion": name, "n_links": len(lt),
                         "n_pairs": int(lt.groupby(["src", "dst"]).ngroups),
                         "lag_steps_p05": q[0.05], "lag_steps_q1": q[0.25],
                         "lag_steps_median": q[0.5], "lag_steps_q3": q[0.75],
                         "lag_steps_p95": q[0.95],
                         "lag_hours_median": 4 * q[0.5],
                         "frac_at_floor": float((lt.lag_steps == lt.k_min).mean()),
                         "frac_at_ceiling": float((lt.lag_steps == K_MAX).mean()),
                         "mean_window_width_steps": float((K_MAX - lt.k_min + 1).mean())})
    pd.DataFrame(lag_rows).to_csv(OUT / "table_link_lag_distribution.csv",
                                  index=False, encoding="utf-8-sig")
    pd.DataFrame(mem_rows).to_csv(OUT / "table_chain_membership.csv",
                                  index=False, encoding="utf-8-sig")
    log("01 done")


if __name__ == "__main__":
    main()
