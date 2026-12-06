"""Step 4 - the false-alarm counterpart of the lead time.

A lead time is only half of an operational statement. The other half is: if an
upstream section deteriorates and you treat that as a warning, how often does
nothing arrive?

For every admissible edge B -> C and every determinand v, take every onset of v
at B and ask whether an onset of v appears at C inside that edge's own
admissible window `[t_B + k_min, t_B + 42]` steps. If none does, the warning did
not verify. The false-alarm ratio is

    FAR = 1 - (warnings that verified) / (warnings issued)

Three verification rules are reported, because they answer different questions:

  ANY     any onset of the same determinand at C in the window. This is what an
          operator can actually see, and is the honest operational number.
  LINK    an onset at C in the window that ALSO meets the chain criterion
          (`dominant_source == upstream` for C1). This is the rule the chain
          analysis uses, so 1 - FAR_LINK is the exact rate at which an upstream
          onset begins a link.
  ANY, edges that work: the ANY rule restricted to (edge, determinand) pairs
          that carry at least one observed link, i.e. the literal reading of
          "an upstream onset at a section that begins a link".

Each is set against its own CLIMATOLOGICAL BASE RATE - the same test applied to
every admissible placement of the window on the record while B is active. The
ratio of the two is the lift: a warning with lift 1.0 is worth exactly nothing,
whatever its lead time.

Uncertainty is the same section-clustered bootstrap, clustered on the WARNING
section B.

Writes:
  table_false_alarm.csv            headline rates, per criterion and rule
  table_false_alarm_by_stratum.csv by determinand and by k_min band
  work/false_alarm_by_edge_<crit>.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import leadtime_lib as L
from leadtime_lib import (CHAINS_WORK, CRITS, DELTA_T_H, K_MAX, LeadBoot, N_STEPS,
                          OUT, PRIMARY, SPEC, WORK, criterion_mask, diff_verdict,
                          kmin_band, load_edges, load_links, load_onsets, log,
                          start_log)


def series_index(ev, mask=None, with_rows=False):
    """(station, variable) -> sorted array of onset steps (and their row ids)."""
    st = ev.station.to_numpy()
    vr = ev.variable.to_numpy()
    sp = ev.step.to_numpy()
    rid = np.arange(len(ev))
    if mask is not None:
        st, vr, sp, rid = st[mask], vr[mask], sp[mask], rid[mask]
    o = np.lexsort((sp, vr, st))
    st, vr, sp, rid = st[o], vr[o], sp[o], rid[o]
    out, start = {}, 0
    keys = list(zip(st, vr))
    for i in range(1, len(keys) + 1):
        if i == len(keys) or keys[i] != keys[start]:
            out[keys[start]] = (sp[start:i], rid[start:i]) if with_rows else sp[start:i]
            start = i
    return out


def any_in_window(target_steps: np.ndarray, t: np.ndarray, k: int) -> np.ndarray:
    """Does `target_steps` contain a value in [t + k, t + K_MAX], elementwise in t?"""
    lo = np.searchsorted(target_steps, t + k, side="left")
    hi = np.searchsorted(target_steps, t + K_MAX, side="right")
    return hi > lo


def main() -> None:
    start_log("04_false_alarm")
    log("Step 4 - false-alarm ratio. DESCRIPTIVE, operational.")
    ev = load_onsets()
    edges = load_edges()
    sections = np.array(sorted(ev.station.unique()))
    boot = LeadBoot(sections)
    log(f"ClusterBoot: {boot.b:,} replicates over {len(sections):,} sections "
        f"(cluster = the WARNING section B)")

    z = np.load(CHAINS_WORK / "active.npz")
    active, act_sections = z["active"], z["stations"]
    act_pos = {int(s): i for i, s in enumerate(act_sections)}
    log(f"activity mask {active.shape}, active fraction {active.mean():.4f} "
        f"(read from ../chains/work/active.npz)")

    rows_series = series_index(ev, with_rows=True)
    all_series = {k: v[0] for k, v in rows_series.items()}
    all_rows = {k: v[1] for k, v in rows_series.items()}
    n_run = sum(int((np.diff(s) == 1).sum()) for s in all_series.values())
    log(f"onset record: {len(ev):,} onsets in {len(all_series):,} "
        f"(section, determinand) series, median "
        f"{np.median([len(s) for s in all_series.values()]):.0f} onsets per series "
        f"over {N_STEPS:,} steps; {n_run:,} of them ({100 * n_run / len(ev):.2f}%) "
        f"sit on the step immediately after another onset of the same series, so "
        f"these are episode onsets and not every step of an episode")
    outdeg = edges.groupby("src").size()
    log(f"network shape: every one of the {len(outdeg):,} sections with an "
        f"admissible outgoing edge has out-degree {int(outdeg.max())} - the "
        f"channel network is a tree, so a section has exactly one downstream "
        f"neighbour and 'does any downstream neighbour respond' is the same "
        f"question as 'does the downstream neighbour respond'")
    log("")

    t_last = N_STEPS - 1 - K_MAX          # last step whose whole window is in-record
    placements = np.arange(0, t_last + 1)

    rows, strat, edge_rows = [], [], []
    for crit in CRITS:
        nt = criterion_mask(ev, SPEC[crit])
        crit_series = series_index(ev, nt)
        lk = load_links(crit)
        linked_pairs = set(zip(lk.src, lk.dst, lk.variable))
        tag = "PRIMARY" if crit == PRIMARY else "sensitivity"
        log(f"=== {crit} ({tag})")

        recs = []
        for s, d, k in zip(edges.src, edges.dst, edges.k_min):
            s, d, k = int(s), int(d), int(k)
            for v in ("DO", "IMN", "NH_N", "TN", "TP"):
                up = all_series.get((s, v))
                dn_any = all_series.get((d, v))
                if up is None or dn_any is None:
                    continue
                dn_crit = crit_series.get((d, v), np.empty(0, dtype=np.int64))
                t = up[up <= t_last]
                n_drop = len(up) - len(t)
                if len(t) == 0:
                    continue
                hit_any = any_in_window(dn_any, t, k)
                hit_link = any_in_window(dn_crit, t, k)
                # climatological base rate: the same window slid over every step
                # on which B is active and the window is in-record
                act = active[act_pos[s], :t_last + 1]
                pl = placements[act]
                if len(pl) == 0:
                    pl = placements
                base_any = float(any_in_window(dn_any, pl, k).mean())
                base_link = float(any_in_window(dn_crit, pl, k).mean())
                recs.append({
                    "src": s, "dst": d, "variable": v, "k_min": k,
                    "n_warnings": len(t), "n_dropped_window_off_record": n_drop,
                    "n_hit_any": int(hit_any.sum()), "n_hit_link": int(hit_link.sum()),
                    "base_any": base_any, "base_link": base_link,
                    "exp_hit_any": base_any * len(t), "exp_hit_link": base_link * len(t),
                    "carries_link": (s, d, v) in linked_pairs,
                })
        E = pd.DataFrame(recs)
        E["kmin_band"] = kmin_band(E.k_min.to_numpy())
        E.to_csv(WORK / f"false_alarm_by_edge_{crit}.csv", index=False,
                 encoding="utf-8-sig")

        # the LINK rule must reproduce the link table exactly
        n_link_starts = int(lk.groupby(["src", "dst", "variable", "row_src"]).ngroups)
        log(f"    cross-check: (edge, determinand, upstream onset) triples that "
            f"begin at least one link = {int(E.n_hit_link.sum()):,} here vs "
            f"{n_link_starts:,} in the stored link table"
            + ("  MATCH" if int(E.n_hit_link.sum()) == n_link_starts else
               "  (difference is the window-off-record exclusion, "
               f"{int(E.n_dropped_window_off_record.sum()):,} triples dropped)"))
        log(f"    warnings issued (edge, determinand, upstream onset): "
            f"{int(E.n_warnings.sum()):,} over {E.groupby(['src','dst']).ngroups:,} "
            f"section pairs and {E.src.nunique():,} warning sections; "
            f"{int(E.n_dropped_window_off_record.sum()):,} upstream onsets excluded "
            f"because their window ran past the end of the record")

        def rate_block(sub, rule, label, extra=None):
            num = f"n_hit_{rule}"
            g = sub.groupby("src")
            s_ids = g.size().index.to_numpy()
            hits = g[num].sum().to_numpy().astype(float)
            warn = g.n_warnings.sum().to_numpy().astype(float)
            expd = g[f"exp_hit_{rule}"].sum().to_numpy().astype(float)
            hr, hr_lo, hr_hi = boot.mean_ci(s_ids, hits, warn)
            br, br_lo, br_hi = boot.mean_ci(s_ids, expd, warn)
            _, rh = boot.reps(s_ids, hits, warn)
            _, rb = boot.reps(s_ids, expd, warn)
            lift = hr / br if br else np.nan
            rl = rh / np.where(rb == 0, np.nan, rb)
            l_lo, l_hi = np.nanpercentile(rl, [2.5, 97.5])
            r = {"criterion": crit, "role": tag, "rule": rule, "population": label,
                 "n_warning_sections": int(len(s_ids)),
                 "n_warnings": int(sub.n_warnings.sum()),
                 "n_verified": int(sub[num].sum()),
                 "hit_rate": hr, "hit_lo": hr_lo, "hit_hi": hr_hi,
                 "false_alarm_ratio": 1 - hr, "far_lo": 1 - hr_hi, "far_hi": 1 - hr_lo,
                 "base_rate": br, "base_lo": br_lo, "base_hi": br_hi,
                 "lift": lift, "lift_lo": float(l_lo), "lift_hi": float(l_hi)}
            if extra:
                r.update(extra)
            return r

        for rule, label, sub in (
                ("any", "all admissible (edge, determinand) pairs", E),
                ("link", "all admissible (edge, determinand) pairs", E),
                ("any", "pairs that carry at least one observed link",
                 E[E.carries_link]),
                ("link", "pairs that carry at least one observed link",
                 E[E.carries_link])):
            r = rate_block(sub, rule, label)
            rows.append(r)
            log(f"    [{rule.upper():4s}] {label:48s} "
                f"warnings {r['n_warnings']:8,}  verified {r['n_verified']:7,}  "
                f"FAR {100 * r['false_alarm_ratio']:5.2f}% "
                f"[{100 * r['far_lo']:.2f},{100 * r['far_hi']:.2f}]  "
                f"base {100 * r['base_rate']:5.2f}%  "
                f"lift {r['lift']:.2f} [{r['lift_lo']:.2f},{r['lift_hi']:.2f}]")

        # ---- is a warning MORE reliable when the warning section is itself the
        # end of a chain?  Split the same warnings by the depth of the upstream
        # onset.  This is the operationally interesting conditioning: it asks
        # whether "the deterioration upstream of me was itself traced upstream"
        # is worth anything.
        dep = np.load(CHAINS_WORK / f"onset_depth_{crit}.npy")
        sub_rows = []
        for _, e in E.iterrows():
            s, d, v, k = int(e.src), int(e.dst), e.variable, int(e.k_min)
            st, rid = rows_series[(s, v)]
            keep = st <= t_last
            t, r = st[keep], rid[keep]
            if len(t) == 0:
                continue
            dcond = dep[r] >= 1
            for rule, tgt in (("any", all_series.get((d, v))),
                              ("link", crit_series.get((d, v), np.empty(0, np.int64)))):
                h = any_in_window(tgt, t, k) if tgt is not None and len(tgt) else \
                    np.zeros(len(t), bool)
                for lab, m in (("upstream onset is itself a chain node (depth>=1)", dcond),
                               ("upstream onset is not a chain node (depth==0)", ~dcond)):
                    if m.sum() == 0:
                        continue
                    sub_rows.append({"src": s, "rule": rule, "pop": lab,
                                     "w": int(m.sum()), "h": int(h[m].sum()),
                                     "e": float(e[f"base_{rule}"]) * int(m.sum())})
        S = pd.DataFrame(sub_rows)
        for rule in ("any", "link"):
            rr = {}
            for lab in sorted(S["pop"].unique()):
                q = S[(S.rule == rule) & (S["pop"] == lab)].groupby("src").sum(
                    numeric_only=True)
                hr, lo, hi = boot.mean_ci(q.index.to_numpy(),
                                          q.h.to_numpy().astype(float),
                                          q.w.to_numpy().astype(float))
                br, blo, bhi = boot.mean_ci(q.index.to_numpy(),
                                            q.e.to_numpy().astype(float),
                                            q.w.to_numpy().astype(float))
                rows.append({"criterion": crit, "role": tag, "rule": rule,
                             "population": lab, "n_warning_sections": int(len(q)),
                             "n_warnings": int(q.w.sum()), "n_verified": int(q.h.sum()),
                             "hit_rate": hr, "hit_lo": lo, "hit_hi": hi,
                             "false_alarm_ratio": 1 - hr, "far_lo": 1 - hi,
                             "far_hi": 1 - lo, "base_rate": br, "base_lo": blo,
                             "base_hi": bhi, "lift": hr / br if br else np.nan,
                             "lift_lo": np.nan, "lift_hi": np.nan})
                log(f"    [{rule.upper():4s}] {lab:52s} warnings "
                    f"{int(q.w.sum()):7,}  FAR {100 * (1 - hr):5.2f}% "
                    f"[{100 * (1 - hi):.2f},{100 * (1 - lo):.2f}]  "
                    f"lift {hr / br if br else float('nan'):.2f}")
                rr[lab] = boot.reps(q.index.to_numpy(), q.h.to_numpy().astype(float),
                                    q.w.to_numpy().astype(float))
            ka = "upstream onset is itself a chain node (depth>=1)"
            kb = "upstream onset is not a chain node (depth==0)"
            if ka in rr and kb in rr:
                est, lo, hi, vd = diff_verdict(rr[ka][1], rr[kb][1], rr[ka][0], rr[kb][0])
                rows.append({"criterion": crit, "role": tag, "rule": rule,
                             "population": "DIFFERENCE: chain node minus non-chain node "
                                           "(hit rate, same resample)",
                             "hit_rate": est, "hit_lo": lo, "hit_hi": hi,
                             "false_alarm_ratio": -est, "far_lo": -hi, "far_hi": -lo,
                             "verdict": vd})
                log(f"    [{rule.upper():4s}] DIFFERENCE in hit rate, chain node minus "
                    f"non-chain node, same resample: {100 * est:+.2f} pp "
                    f"[{100 * lo:+.2f}, {100 * hi:+.2f}] {vd}")

        # strata
        for dim, col in (("determinand", "variable"), ("edge_kmin_band", "kmin_band")):
            for lab in sorted(E[col].unique()):
                sub = E[E[col] == lab]
                for rule in ("any", "link"):
                    r = rate_block(sub, rule, f"{dim}={lab}",
                                   {"dimension": dim, "stratum": str(lab)})
                    r["rankable"] = bool(r["n_warning_sections"] >= 10)
                    strat.append(r)
                    if rule == "any":
                        log(f"      {dim:16s} {str(lab):24s} sections "
                            f"{r['n_warning_sections']:4d}  warnings {r['n_warnings']:8,}  "
                            f"FAR[ANY] {100 * r['false_alarm_ratio']:5.2f}% "
                            f"[{100 * r['far_lo']:.2f},{100 * r['far_hi']:.2f}]  "
                            f"lift {r['lift']:.2f}"
                            + ("" if r["rankable"] else "  [<10 sections: NOT RANKED]"))
        log("")

    pd.DataFrame(rows).to_csv(OUT / "table_false_alarm.csv", index=False,
                              encoding="utf-8-sig")
    pd.DataFrame(strat).to_csv(OUT / "table_false_alarm_by_stratum.csv", index=False,
                               encoding="utf-8-sig")
    log("04 done")


if __name__ == "__main__":
    main()
