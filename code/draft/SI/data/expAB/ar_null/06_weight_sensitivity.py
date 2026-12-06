r"""Declared sensitivity: does holding the learned edge weights at their
observed-field values change either arm?

Arms A and B both hold `B_causal` at the values the frozen model returns on the
OBSERVED field, cached in step 1.  Refitting it on every synthetic field for twenty
replicates would cost about fourteen hours of this machine's GPU per generator.  The
cost of holding it fixed is therefore measured on a fixed 8% random subsample of
the timestamp grid, drawn once with a fixed seed, over three AAFT replicates - the
same four surrogate fields, the same events, the same sections, so the two versions
differ ONLY in where B_causal came from.

Writes: table_weight_sensitivity.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ar_null_lib as L  # noqa: E402
import surrogates as S  # noqa: E402

import importlib

N_REP = 3
SUB_FRAC = 0.08
SEED = 20260811
GEN = "AAFT"
GEN_SEED = {"AAFT": 101, "ARp": 202, "AR1": 303}
RULE_VARS = ["DO", "IMN", "NH_N", "TP", "TN"]


def boot_reps(boot, stations, num, den):
    stations = np.asarray(stations); num = np.asarray(num, float); den = np.asarray(den, float)
    ok = np.isfinite(num) & np.isfinite(den)
    stations, num, den = stations[ok], num[ok], den[ok]
    cols = np.array([boot.pos[s] for s in stations])
    Cs = boot.C[:, cols]
    d = Cs @ den
    return (Cs @ num) / np.where(d == 0, np.nan, d), num.sum() / den.sum()


def lu(sid, us, ls, boot):
    df = pd.DataFrame(dict(s=sid, u=us, l=ls)).groupby("s").mean().reset_index()
    r, e = boot_reps(boot, df.s.values, df.l.values - df.u.values, np.ones(len(df)))
    lo, hi = np.nanpercentile(r, [2.5, 97.5])
    return e, float(lo), float(hi), len(df)


def main() -> None:
    t_start = time.time()
    pipe = L.Pipeline()
    cache = np.load(L.WORK / "B_edge_cache.npz")
    blob, offsets, geo_at_read, K = (cache["blob"], cache["offsets"], cache["geo_at_read"],
                                     int(cache["K"]))
    E_of_geo = np.array([int(ei.shape[1]) for ei in pipe.EI])
    n_samples = len(pipe.dataset)

    z = pipe.proc.wq_tensor.numpy()
    present = pipe.mask.numpy()
    par = dict(np.load(L.WORK / "ar_params.npz"))
    var2j = {v: j for j, v in enumerate(pipe.var_names)}
    rule_cols = [var2j[v] for v in RULE_VARS]
    mu = pipe.tmean[rule_cols].astype(np.float32); sd = pipe.tstd[rule_cols].astype(np.float32)

    si = pd.read_csv(L.ROOT / "data" / "real" / "stations_info.csv", encoding="utf-8-sig")
    si["station_id"] = si["station_id"].astype(int)
    meta = si.set_index("station_id").reindex(pipe.station_ids)
    is_lake = (pd.to_numeric(meta["type_id"], errors="coerce").fillna(0) == 1).values

    rng = np.random.default_rng(SEED)
    sub = np.sort(rng.choice(n_samples, size=int(SUB_FRAC * n_samples), replace=False))
    sub_set = set(int(x) for x in sub)
    L.log(f"timestamp subsample: {len(sub)} of {n_samples}")

    # published events restricted to the subsample (arm B population)
    ev = pd.read_csv(L.PUB_ULR, encoding="utf-8-sig",
                     usecols=["target_station_id", "variable", "sample_idx", "u_norm",
                              "l_norm", "y_norm"])
    ev["target_station_id"] = ev.target_station_id.astype(int)
    sid2i = {s: i for i, s in enumerate(pipe.station_ids)}
    ev["i"] = ev.target_station_id.map(sid2i).astype(int)
    ev["j5"] = ev.variable.map({v: k for k, v in enumerate(RULE_VARS)}).astype(int)
    ev = ev[ev.sample_idx.isin(sub_set)].reset_index(drop=True)
    L.log(f"arm B events in subsample: {len(ev):,}")

    fac9 = S.SurrogateFactory(z, present, par, list(range(pipe.O)))
    fields = [fac9.draw(GEN, np.random.default_rng(SEED + 1000 * r + GEN_SEED[GEN]))
              for r in range(N_REP)]
    L.log("fields drawn")

    a5m = importlib.import_module("05_arm_full_replacement")
    ev_syn = []
    for r in range(N_REP):
        raw5 = fields[r][:, :, rule_cols] * sd[None, None, :] + mu[None, None, :]
        e = a5m.events_from_field(raw5, present, is_lake, RULE_VARS, n_samples, pipe.HP)
        e = e[np.isin(e[:, 2], sub)]
        ev_syn.append(e)
        L.log(f"arm A rep {r}: {len(e):,} events in subsample")

    psi5 = pipe.psi_full[rule_cols]
    F = torch.from_numpy(np.stack([f for f in fields], axis=0))     # (R, T, N, 9)
    del fields
    obs5 = torch.from_numpy(np.ascontiguousarray(z[:, :, rule_cols]))
    R = N_REP
    # accumulators
    B_u = {r: np.zeros(len(ev), np.float32) for r in range(R)}          # arm B, refit weights
    B_u0 = {r: np.zeros(len(ev), np.float32) for r in range(R)}         # arm B, frozen weights
    A_out = {r: [] for r in range(R)}
    ev_by_s = {int(s): g for s, g in ev.groupby("sample_idx")}
    evsyn_by_s = [{int(s): a[a[:, 2] == s] for s in np.unique(a[:, 2])} for a in ev_syn]

    t0 = time.time()
    for c, s in enumerate(sub):
        s = int(s)
        win9 = F[:, s:s + pipe.TIN].to(pipe.device)
        Bsyn = pipe.fast_forward(s, win9)                              # (R, E, K)
        g = geo_at_read[s]; E = E_of_geo[g]
        Bp = np.unpackbits(blob[offsets[s]:offsets[s + 1]])[:E * K]
        Bobs = torch.from_numpy(Bp.reshape(E, K).astype(np.float32)).to(pipe.device)
        Bobs = Bobs.unsqueeze(0).expand(R, -1, -1)
        win5 = win9[:, :, :, rule_cols]
        loc5 = obs5[s:s + pipe.TIN].unsqueeze(0).expand(R, -1, -1, -1).to(pipe.device)
        # ---- arm B: surrogate upstream values, observed L and Y
        if s in ev_by_s:
            gdf = ev_by_s[s]
            ii = gdf.i.values; jj = gdf.j5.values; pos = gdf.index.values
            for tag, BB, store in (("syn", Bsyn, B_u), ("obs", Bobs, B_u0)):
                u, _, _ = pipe.decompose(s, win5, BB, wq_window_local=loc5, psi=psi5)
                uu = u.cpu().numpy()
                for r in range(R):
                    store[r][pos] = uu[r, ii, jj]
        # ---- arm A: everything synthetic
        for r in range(R):
            arr = evsyn_by_s[r].get(s)
            if arr is None or len(arr) == 0:
                continue
            for tag, BB in (("syn", Bsyn[r:r + 1]), ("obs", Bobs[r:r + 1])):
                u, l, y = pipe.decompose(s, win5[r:r + 1], BB, psi=psi5)
                u = u[0].cpu().numpy(); l = l[0].cpu().numpy(); y = y[0].cpu().numpy()
                A_out[r].append((tag, arr[:, 0], u[arr[:, 0], arr[:, 3]],
                                 l[arr[:, 0], arr[:, 3]], y[arr[:, 0], arr[:, 3]]))
        if (c + 1) % 250 == 0:
            el = time.time() - t0
            L.log(f"  {c+1}/{len(sub)}  {el/60:.1f} min  eta {(el/(c+1)*(len(sub)-c-1))/60:.1f} min")

    rows = []
    sidB = ev.target_station_id.values
    bootB = L.ClusterBoot(np.sort(np.unique(sidB)))
    for r in range(R):
        for tag, store in (("frozen_observed_weights", B_u0), ("refit_on_surrogate", B_u)):
            us, ls, rs, dom = L.shares(store[r], ev.l_norm.values, ev.y_norm.values)
            m = store[r] != 0
            e, lo, hi, ns = lu(sidB[m], us[m], ls[m], bootB)
            rows.append(dict(arm="B_upstream_only", generator=GEN, replicate=r, weights=tag,
                             L_minus_U=e, lo=lo, hi=hi, n_sections=ns, n_events=int(m.sum())))
    for r in range(R):
        for tag in ("obs", "syn"):
            parts = [p for p in A_out[r] if p[0] == tag]
            if not parts:
                continue
            cols = np.concatenate([p[1] for p in parts])
            u = np.concatenate([p[2] for p in parts])
            l = np.concatenate([p[3] for p in parts])
            y = np.concatenate([p[4] for p in parts])
            us, ls, rs, dom = L.shares(u, l, y)
            sidA = np.array(pipe.station_ids)[cols]
            m = u != 0
            bt = L.ClusterBoot(np.sort(np.unique(sidA)))
            e, lo, hi, ns = lu(sidA[m], us[m], ls[m], bt)
            rows.append(dict(arm="A_full_replacement", generator=GEN, replicate=r,
                             weights=("frozen_observed_weights" if tag == "obs" else "refit_on_surrogate"),
                             L_minus_U=e, lo=lo, hi=hi, n_sections=ns, n_events=int(m.sum())))
    df = pd.DataFrame(rows)
    df.to_csv(L.OUT / "table_weight_sensitivity.csv", index=False)
    piv = df.pivot_table(index=["arm", "replicate"], columns="weights", values="L_minus_U")
    piv["difference"] = piv["refit_on_surrogate"] - piv["frozen_observed_weights"]
    print(piv.to_string(), flush=True)
    L.log(f"mean |difference| = {piv['difference'].abs().mean():.5f}")
    L.log(f"total {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
