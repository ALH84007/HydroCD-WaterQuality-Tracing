"""Step 2 — the critical null, and the anti-causal control.

Section 5 of `00_PREREGISTRATION.md`. Three generators, each destroying the
alignment between an onset's time and the times of onsets at its upstream
neighbours while holding fixed the topology, every `k_min`, every window, each
series' onset count, and each onset's own U/L/R labels:

  N1  month-stratified within-series resample   (primary; count and
      month-of-year distribution preserved exactly, drawn only from steps on
      which the section is active)
  N2  circular shift per series                 (within-series burst structure
      preserved, season not)
  N3  regional-synchrony-matched resample       (drawn from the pooled onset-time
      distribution of the same variable over the same first-level region, so a
      basin-wide storm still makes onsets happen everywhere at once)

plus the anti-causal control: the identical count with every edge reversed, on
the observed times.

Writes:
  table_null_summary.csv        observed vs null, p-values, per generator/criterion
  table_null_replicates.csv     the per-permutation statistic
  table_anticausal_control.csv
  work/null_section_counts_<gen>_<criterion>.npz   per-section null means, for 03
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from chains_lib import (AVAIL, ChainGraph, HYDRO, LOGS, N_PERM, N_STEPS,
                        NULL_CRITERIA, OUT, WORK, CRITERIA, criterion_mask,
                        depth_counts, load_edges, load_onsets, log, read,
                        DELTA_T_H)

SPEC = dict(CRITERIA)


# ---------------------------------------------------------------------------
def build_active(ev: pd.DataFrame) -> tuple[np.ndarray, dict, np.ndarray]:
    """Section-by-step activity mask on the model grid, and the grid's months."""
    cache = WORK / "active.npz"
    t0 = ev.attrs["t0"]
    grid = t0 + pd.to_timedelta(np.arange(N_STEPS) * DELTA_T_H, unit="h")
    month = grid.month.to_numpy().astype(np.int8)
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["active"], {int(s): i for i, s in enumerate(z["stations"])}, month
    log("  building activity mask from station_availability.csv (17.6M rows)")
    av = read(AVAIL, usecols=["tm", "station_id", "is_active"])
    av["tm"] = pd.to_datetime(av.tm)
    step = ((av.tm - t0) / pd.Timedelta(hours=DELTA_T_H)).to_numpy()
    ok = (np.abs(step - np.round(step)) < 1e-6) & (step >= 0) & (step < N_STEPS)
    av = av[ok].copy()
    av["step"] = np.round(step[ok]).astype(int)
    stations = np.array(sorted(ev.station.unique()))
    pos = {int(s): i for i, s in enumerate(stations)}
    active = np.zeros((len(stations), N_STEPS), dtype=bool)
    sid = av.station_id.astype(int).map(pos)
    m = sid.notna() & (av.is_active == 1)
    active[sid[m].astype(int).to_numpy(), av.step[m].to_numpy()] = True
    np.savez_compressed(cache, active=active, stations=stations)
    return active, pos, month


class N1:
    """Month-stratified within-series resample."""
    name = "N1_month_stratified"

    def __init__(self, ev, active, pos, month, rng):
        self.rng = rng
        self.n = len(ev)
        st = ev.station.to_numpy()
        sp = ev.step.to_numpy()
        mo = month[sp]
        key = pd.DataFrame({"g": ev.attrs["grp"], "m": mo, "s": st})
        self.tasks = []
        self.pool = {}
        for (g, m), idx in key.groupby(["g", "m"]).groups.items():
            rows = np.asarray(idx, dtype=np.int64)
            s = int(st[rows[0]])
            k = (s, int(m))
            if k not in self.pool:
                cand = np.flatnonzero(active[pos[s]] & (month == m))
                if len(cand) == 0:                       # never active that month
                    cand = np.flatnonzero(month == m)
                self.pool[k] = cand.astype(np.int32)
            self.tasks.append((rows, self.pool[k]))

    def draw(self):
        out = np.empty(self.n, dtype=np.int64)
        rng = self.rng
        for rows, cand in self.tasks:
            k = len(rows)
            if k == 1:
                out[rows[0]] = cand[rng.integers(0, len(cand))]
                continue
            if k >= len(cand):
                out[rows] = rng.permutation(cand)[:k] if k <= len(cand) else \
                    rng.choice(cand, k, replace=True)
                continue
            for _ in range(4):                            # fast path: reject dupes
                pick = cand[rng.integers(0, len(cand), k)]
                if len(np.unique(pick)) == k:
                    break
            else:
                pick = rng.choice(cand, k, replace=False)
            out[rows] = pick
        return out


class N2:
    """Circular shift per series."""
    name = "N2_circular_shift"

    def __init__(self, ev, active, pos, month, rng):
        self.rng = rng
        self.grp = ev.attrs["grp"]
        self.step = ev.step.to_numpy()
        self.n_grp = int(self.grp.max()) + 1

    def draw(self):
        sh = self.rng.integers(0, N_STEPS, self.n_grp)
        return (self.step + sh[self.grp]) % N_STEPS


class N3:
    """Regional-synchrony-matched resample: draw from the pooled onset-time
    distribution of the same variable over the same first-level region,
    restricted by rejection to steps on which the section is active."""
    name = "N3_regional_synchrony"

    def __init__(self, ev, active, pos, month, rng):
        self.rng = rng
        self.n = len(ev)
        self.active = active
        self.pos = pos
        st = ev.station.to_numpy()
        cls = np.array([f"{b}|{v}" for b, v in zip(ev.basin.astype(str),
                                                   ev.variable.astype(str))])
        self.cls = cls
        self.cdf, self.classes = {}, {}
        for c in np.unique(cls):
            rows = np.flatnonzero(cls == c)
            h = np.bincount(ev.step.to_numpy()[rows], minlength=N_STEPS).astype(float)
            self.cdf[c] = np.cumsum(h / h.sum())
            self.classes[c] = rows
        self.station_of = st
        self.row_pos = np.array([pos[int(s)] for s in st])
        self.act_idx = {}
        for s in np.unique(st):
            self.act_idx[int(s)] = np.flatnonzero(active[pos[int(s)]]).astype(np.int32)

    def draw(self):
        rng = self.rng
        out = np.empty(self.n, dtype=np.int64)
        for c, rows in self.classes.items():
            cdf = self.cdf[c]
            pick = np.searchsorted(cdf, rng.random(len(rows)))
            out[rows] = np.clip(pick, 0, N_STEPS - 1)
        # rejection onto active steps
        stn = self.station_of
        bad = ~self.active[self.row_pos, out]
        for _ in range(4):
            if not bad.any():
                break
            idx = np.flatnonzero(bad)
            for c in np.unique(self.cls[idx]):
                sub = idx[self.cls[idx] == c]
                out[sub] = np.clip(np.searchsorted(self.cdf[c], rng.random(len(sub))),
                                   0, N_STEPS - 1)
            bad = ~self.active[self.row_pos, out]
        if bad.any():                                     # last resort: uniform active
            for i in np.flatnonzero(bad):
                a = self.act_idx[int(stn[i])]
                out[i] = a[self.rng.integers(0, len(a))] if len(a) else out[i]
        return out


class N4:
    """POST-HOC, added after N1-N3 were run. NOT pre-registered.

    N1 preserves each series' own month-of-year concentration but not the fact
    that a regional episode makes onsets happen everywhere at once; N3 preserves
    the regional timing but dilutes each series' own seasonality across the whole
    basin. Neither preserves both, and which of the two binds is an empirical
    question that had to be looked at to be answered. N4 preserves both: an
    onset is redrawn from the active steps of its own section in its own calendar
    month-of-year, WEIGHTED by the pooled onset intensity of the same variable
    over the same first-level region at those steps.

    It is added because it is strictly harder than either, not because either
    gave an unwelcome answer; a post-hoc test that can only lower the result is
    not a test chosen for its result.
    """
    name = "N4_month_and_synchrony"

    def __init__(self, ev, active, pos, month, rng):
        self.rng = rng
        self.n = len(ev)
        st = ev.station.to_numpy()
        basin = ev.basin.to_numpy().astype(str)
        var = ev.variable.to_numpy().astype(str)
        step = ev.step.to_numpy()
        inten = {}
        for b in np.unique(basin):
            for v in np.unique(var):
                m = (basin == b) & (var == v)
                if m.any():
                    inten[(b, v)] = np.bincount(step[m], minlength=N_STEPS).astype(float)
        mo = month[step]
        key = pd.DataFrame({"g": ev.attrs["grp"], "m": mo})
        self.tasks = []
        for (g, m), idx in key.groupby(["g", "m"]).groups.items():
            rows = np.asarray(idx, dtype=np.int64)
            s, b, v = int(st[rows[0]]), basin[rows[0]], var[rows[0]]
            cand = np.flatnonzero(active[pos[s]] & (month == m))
            if len(cand) == 0:
                cand = np.flatnonzero(month == m)
            w = inten.get((b, v), np.zeros(N_STEPS))[cand]
            # a flat floor so a section is never confined to steps at which its
            # region happened to have an onset; the floor is one tenth of the
            # mean weight, so the regional profile still dominates
            w = w + max(w.mean() * 0.1, 1e-6)
            self.tasks.append((rows, cand.astype(np.int32), np.log(w)))

    def draw(self):
        out = np.empty(self.n, dtype=np.int64)
        rng = self.rng
        for rows, cand, logw in self.tasks:
            k = len(rows)
            # Gumbel top-k = weighted sampling without replacement
            g = logw - np.log(-np.log(rng.random(len(cand))))
            if k == 1:
                out[rows[0]] = cand[int(np.argmax(g))]
            else:
                out[rows] = cand[np.argpartition(-g, min(k, len(cand)) - 1)[:k]]
        return out


# ---------------------------------------------------------------------------
def main() -> None:
    n_perm = int(sys.argv[1]) if len(sys.argv) > 1 else N_PERM
    LOGS.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(exist_ok=True)

    ev = load_onsets()
    edges = load_edges()
    h = read(HYDRO)[["station_id", "basin"]]
    h["station_id"] = h.station_id.astype(int)
    ev = ev.merge(h.rename(columns={"station_id": "station"}), on="station", how="left")
    assert ev.basin.notna().all()
    ev.attrs["t0"] = load_onsets().attrs["t0"]

    g = ChainGraph(ev, edges)
    ev.attrs["grp"] = g.grp
    gr = ChainGraph(ev, edges, reverse=True)
    active, pos, month = build_active(ev)
    log(f"activity mask {active.shape}, active fraction {active.mean():.4f}")

    steps = ev.step.to_numpy()
    sections = np.array(sorted(ev.station.unique()))
    sec_pos = {int(s): i for i, s in enumerate(sections)}
    sec_idx = np.array([sec_pos[int(s)] for s in ev.station])

    nts = {c: criterion_mask(ev, SPEC[c]) for c in NULL_CRITERIA}
    obs, anti = {}, {}
    order0 = g.sort_perm(steps)
    for c in NULL_CRITERIA:
        d = g.depths(steps, nts[c], order=order0)
        obs[c] = (d, depth_counts(d, nts[c]))
        da = gr.depths(steps, nts[c], order=gr.sort_perm(steps))
        anti[c] = depth_counts(da, nts[c])

    t = time.time()
    _ = g.depths(steps, nts[NULL_CRITERIA[0]], order=order0)
    log(f"one depth pass {time.time() - t:.2f} s; {n_perm} permutations x 3 generators "
        f"x {len(NULL_CRITERIA)} criteria")

    rng = np.random.default_rng(20260814)
    # N4 is appended last so the N1-N3 draws are bit-identical to the run that
    # preceded it; none of the constructors consumes the generator
    gens = [G(ev, active, pos, month, rng) for G in (N1, N2, N3, N4)]

    rep_rows = []
    sec_sum = {(gen.name, c): np.zeros((len(sections), 2)) for gen in gens
               for c in NULL_CRITERIA}
    for gen in gens:
        t0 = time.time()
        for p in range(n_perm):
            s = gen.draw()
            o = g.sort_perm(s)
            for c in NULL_CRITERIA:
                d = g.depths(s, nts[c], order=o)
                cnt = depth_counts(d, nts[c])
                cnt.update({"generator": gen.name, "criterion": c, "perm": p})
                rep_rows.append(cnt)
                acc = sec_sum[(gen.name, c)]
                acc[:, 0] += np.bincount(sec_idx[d >= 1], minlength=len(sections))
                acc[:, 1] += np.bincount(sec_idx[d >= 2], minlength=len(sections))
            if (p + 1) % 50 == 0:
                log(f"  {gen.name} {p + 1}/{n_perm}  "
                    f"({(time.time() - t0) / (p + 1):.2f} s/perm)")
        log(f"  {gen.name} done in {(time.time() - t0) / 60:.1f} min")

    rep = pd.DataFrame(rep_rows)
    rep.to_csv(OUT / "table_null_replicates.csv", index=False, encoding="utf-8-sig")

    rows = []
    for gen in gens:
        for c in NULL_CRITERIA:
            r = rep[(rep.generator == gen.name) & (rep.criterion == c)]
            acc = sec_sum[(gen.name, c)] / n_perm
            np.savez_compressed(WORK / f"null_section_counts_{gen.name}_{c}.npz",
                                sections=sections, ge1=acc[:, 0], ge2=acc[:, 1])
            o = obs[c][1]
            for stat in ("n_depth_ge_1", "n_depth_ge_2", "n_depth_ge_3", "p1", "p2"):
                nv = r[stat].to_numpy(dtype=float)
                ov = float(o[stat])
                ge = int((nv >= ov).sum())
                rows.append({
                    "generator": gen.name, "criterion": c, "statistic": stat,
                    "observed": ov, "null_mean": float(nv.mean()),
                    "null_sd": float(nv.std(ddof=1)),
                    "null_p05": float(np.percentile(nv, 5)),
                    "null_p95": float(np.percentile(nv, 95)),
                    "null_max": float(nv.max()), "n_perm": n_perm,
                    "ratio_obs_over_null": ov / nv.mean() if nv.mean() else np.nan,
                    "excess": ov - float(nv.mean()),
                    "p_perm_onesided": (1 + ge) / (1 + n_perm),
                    "p_reported": ("< %.4f" % (1 / (1 + n_perm))) if ge == 0
                                  else "%.4f" % ((1 + ge) / (1 + n_perm)),
                    "anticausal": float(anti[c][stat]),
                })
    pd.DataFrame(rows).to_csv(OUT / "table_null_summary.csv", index=False,
                              encoding="utf-8-sig")

    arows = []
    for c in NULL_CRITERIA:
        o, a = obs[c][1], anti[c]
        arows.append({"criterion": c, "n_eligible": o["n_eligible"],
                      "obs_ge1": o["n_depth_ge_1"], "anti_ge1": a["n_depth_ge_1"],
                      "obs_ge2": o["n_depth_ge_2"], "anti_ge2": a["n_depth_ge_2"],
                      "obs_ge3": o["n_depth_ge_3"], "anti_ge3": a["n_depth_ge_3"],
                      "obs_p2": o["p2"], "anti_p2": a["p2"],
                      "obs_max_depth": o["max_depth"], "anti_max_depth": a["max_depth"]})
    pd.DataFrame(arows).to_csv(OUT / "table_anticausal_control.csv", index=False,
                               encoding="utf-8-sig")
    log("02 done")


if __name__ == "__main__":
    main()
