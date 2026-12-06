r"""ARM A (the pre-registration's own design). Replace EVERY section's series with
an autocorrelation-matched surrogate, sections generated independently, then leave
the channel topology, the admissibility geometry, the event definition and the
decomposition code unchanged and run the pipeline on the synthetic values.

The event set is therefore re-identified on the synthetic series, which is what
makes this arm harder to read than arm B: any change in the margin mixes a change
in the decomposition with a change in the population.  Event counts and composition
are reported on both sides, as trap 2 of the pre-registration requires.

Class labels.  A synthetic series carries no disclosed `water_quality_class`, so the
composite class must be derived from the synthetic chemistry.  The derivation is the
published one - the worst of DO, IMN, NH_N, TP for every section and TN in addition
at impounded sections, no pH rule - as used by
`draft/SI/data/expAB/run_blank_class_consequence.py` for rows whose stored class is
absent.  Because that is not the label the published event set was built from, an
OBSERVED-MATCHED arm is computed as well: the same derivation, the same grid, the
same mask, applied to the observed values.  That is the like-for-like reference for
the event count and composition; the headline comparison remains against the
published +0.1891.

Edge weights.  `B_causal` is held at the values the frozen model returns on the
observed field, cached in step 1.  Recomputing it on each synthetic field would cost
about fourteen hours of this machine's GPU for twenty replicates.  The cost of
holding it fixed is measured rather than assumed: `06_weight_sensitivity.py` refits
it on the synthetic field for four replicates on a fixed 8% subsample of the
timestamp grid and reports the difference.

Writes: table_armA_replicates.csv, table_armA_summary.csv,
        table_event_counts.csv, table_event_composition.csv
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

N_REP = 20
R_BATCH = 4
SEED = 20260811
GENERATORS = ["AAFT", "ARp", "AR1"]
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


def section_stats(sid, us, ls, dom, boot):
    df = pd.DataFrame(dict(target_station_id=sid, u=us, l=ls,
                           dl=(dom == 1).astype(float), du=(dom == 0).astype(float)))
    g = df.groupby("target_station_id")
    a = pd.DataFrame({"u": g.u.mean(), "l": g.l.mean(), "dl": g.dl.mean(),
                      "du": g.du.mean()}).reset_index()
    s = a.target_station_id.values; one = np.ones(len(a))
    q = lambda r: (float(np.nanpercentile(r, 2.5)), float(np.nanpercentile(r, 97.5)))
    rlu, elu = boot_reps(boot, s, a.l.values - a.u.values, one)
    rd, ed = boot_reps(boot, s, a.dl.values - a.du.values, one)
    ru, eu = boot_reps(boot, s, a.u.values, one)
    rl, el = boot_reps(boot, s, a.l.values, one)
    return dict(n_sections=len(a), n_events=len(df),
                U_mean=eu, U_lo=q(ru)[0], U_hi=q(ru)[1],
                L_mean=el, L_lo=q(rl)[0], L_hi=q(rl)[1],
                L_minus_U=elu, LU_lo=q(rlu)[0], LU_hi=q(rlu)[1],
                LU_verdict=L.verdict(elu, *q(rlu)),
                domL_minus_domU=ed, dom_lo=q(rd)[0], dom_hi=q(rd)[1])


def events_from_field(field5_raw, present, is_lake, var_names5, n_valid_samples, HP):
    """Apply the published class rules and regime segmentation to a raw (T,N,5) field."""
    vals = {v: field5_raw[:, :, k] for k, v in enumerate(var_names5)}
    cls = L.variable_classes(vals, is_lake)
    stack = np.stack([cls[v] for v in L.RULE_VARS], axis=0).astype(np.float32)
    ev = L.identify_events(stack, present)
    rows = []
    for (n, t, hits) in ev:
        s = t - HP
        if s < 0 or s >= n_valid_samples:
            continue
        if hits.size == 0:
            continue
        for h in hits:
            rows.append((n, t, int(s), int(h)))
    return np.array(rows, dtype=np.int64).reshape(-1, 4)


def decompose_events(pipe, ev_arr, field5, blob, offsets, geo_at_read, E_of_geo, K, psi5):
    """ev_arr: (M,4) [station_col, t, sample_idx, rule_var_idx] for ONE replicate.
    field5: torch (T, N, 5).  Returns u, l, y arrays of length M."""
    M = len(ev_arr)
    u_out = np.zeros(M, np.float32); l_out = np.zeros(M, np.float32); y_out = np.zeros(M, np.float32)
    order = np.argsort(ev_arr[:, 2], kind="stable")
    sa = ev_arr[order]
    bounds = np.flatnonzero(np.r_[True, sa[1:, 2] != sa[:-1, 2], True])
    for bi in range(len(bounds) - 1):
        a, b = bounds[bi], bounds[bi + 1]
        s = int(sa[a, 2])
        win = field5[s:s + pipe.TIN].unsqueeze(0)
        g = geo_at_read[s]; E = E_of_geo[g]
        Bp = np.unpackbits(blob[offsets[s]:offsets[s + 1]])[:E * K]
        Bt = torch.from_numpy(Bp.reshape(E, K).astype(np.float32)).to(pipe.device).unsqueeze(0)
        u, l, y = pipe.decompose(s, win, Bt, psi=psi5)
        u = u[0].cpu().numpy(); l = l[0].cpu().numpy(); y = y[0].cpu().numpy()
        ii, jj = sa[a:b, 0], sa[a:b, 3]
        u_out[order[a:b]] = u[ii, jj]; l_out[order[a:b]] = l[ii, jj]; y_out[order[a:b]] = y[ii, jj]
    return u_out, l_out, y_out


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
    mu = pipe.tmean[rule_cols].astype(np.float32)
    sd = pipe.tstd[rule_cols].astype(np.float32)

    si = pd.read_csv(L.ROOT / "data" / "real" / "stations_info.csv", encoding="utf-8-sig")
    si["station_id"] = si["station_id"].astype(int)
    meta = si.set_index("station_id").reindex(pipe.station_ids)
    is_lake = (pd.to_numeric(meta["type_id"], errors="coerce").fillna(0) == 1).values
    basin = meta["basin"].values
    L.log(f"impounded sections: {int(is_lake.sum())} of {len(is_lake)}")

    # Only the five class-defining variables are needed: arm A holds the learned edge
    # weights at their cached observed-field values, so the model is not re-run and the
    # other four channels never enter.  06_weight_sensitivity.py, which does re-run the
    # model, builds the full nine-channel field.
    fac5 = S.SurrogateFactory(z, present, par, rule_cols)
    PART_R = L.WORK / "armA_partial_replicates.csv"
    PART_C = L.WORK / "armA_partial_composition.csv"
    done = set()
    if PART_R.exists():
        _d = pd.read_csv(PART_R)
        done = set(zip(_d.generator.astype(str), _d.replicate.astype(int)))
        L.log(f"resuming: {len(done)} replicate(s) already on disk")

    # ---------------- observed-matched reference ---------------------------
    obs_raw5 = z[:, :, rule_cols] * sd[None, None, :] + mu[None, None, :]
    t0 = time.time()
    ev_obs = events_from_field(obs_raw5, present, is_lake, RULE_VARS, n_samples, pipe.HP)
    L.log(f"observed-matched events: {len(ev_obs):,} at "
          f"{len(np.unique(ev_obs[:,0]))} sections ({time.time()-t0:.0f}s)")
    f5_obs = torch.from_numpy(np.ascontiguousarray(z[:, :, rule_cols])).to(pipe.device)
    psi5 = pipe.psi_full[rule_cols]
    u, l, y = decompose_events(pipe, ev_obs, f5_obs, blob, offsets, geo_at_read, E_of_geo,
                               K, psi5)
    us, ls, rs, dom = L.shares(u, l, y)
    sid_obs = np.array(pipe.station_ids)[ev_obs[:, 0]]
    pop = u != 0
    boot_obs = L.ClusterBoot(np.sort(np.unique(sid_obs)))
    st_obs = section_stats(sid_obs[pop], us[pop], ls[pop], dom[pop], boot_obs)
    st_obs.update(arm="observed_matched", generator="-", replicate=-1,
                  n_events_all=len(ev_obs), n_sections_all=len(np.unique(sid_obs)))
    L.log(f"OBSERVED-MATCHED  L-U = {st_obs['L_minus_U']:+.4f} "
          f"[{st_obs['LU_lo']:+.4f},{st_obs['LU_hi']:+.4f}] "
          f"on {st_obs['n_events']:,} events at {st_obs['n_sections']} sections")

    comp_rows = []

    def composition(tag, gen, rep, ev_arr, npop):
        sidc = np.array(pipe.station_ids)[ev_arr[:, 0]]
        r = dict(arm=tag, generator=gen, replicate=rep, n_events=len(ev_arr),
                 n_sections=len(np.unique(sidc)), n_events_upstream_present=int(npop))
        vc = pd.Series(ev_arr[:, 3]).value_counts()
        for k, v in enumerate(RULE_VARS):
            r[f"n_{v}"] = int(vc.get(k, 0))
            r[f"share_{v}"] = float(vc.get(k, 0) / max(len(ev_arr), 1))
        lk = is_lake[ev_arr[:, 0]]
        r["share_impounded_events"] = float(lk.mean())
        bb = pd.Series(basin[ev_arr[:, 0]]).value_counts(normalize=True)
        for b_ in ["\u957f\u6c5f\u6d41\u57df", "\u73e0\u6c5f\u6d41\u57df", "\u6dee\u6cb3\u6d41\u57df", "\u6d77\u6cb3\u6d41\u57df", "\u9ec4\u6cb3\u6d41\u57df",
                   "\u4e1c\u5357\u8bf8\u6cb3", "\u8fbd\u6cb3\u6d41\u57df", "\u677e\u82b1\u6c5f\u6d41\u57df", "\u897f\u5357\u8bf8\u6cb3", "\u897f\u5317\u8bf8\u6cb3"]:
            r[f"share_{L.het.BASIN_EN.get(b_, b_)}"] = float(bb.get(b_, 0.0))
        return r

    comp_rows.append(composition("observed_matched", "-", -1, ev_obs, int(pop.sum())))

    def append(path, row):
        df = pd.DataFrame([row])
        df.to_csv(path, mode="a", header=not path.exists(), index=False, encoding="utf-8-sig")

    rep_rows = [st_obs]
    if ("-", -1) not in done:
        append(PART_R, st_obs)
        append(PART_C, comp_rows[0])
    for gen in GENERATORS:
        for rep in range(N_REP):
            if (gen, rep) in done:
                continue
            t1 = time.time()
            f = fac5.draw(gen, np.random.default_rng(SEED + 1000 * rep + GEN_SEED[gen]))
            raw5 = f * sd[None, None, :] + mu[None, None, :]
            ev_arr = events_from_field(raw5, present, is_lake, RULE_VARS, n_samples, pipe.HP)
            if len(ev_arr) == 0:
                L.log(f"[{gen}] rep {rep}: NO EVENTS")
                continue
            f5 = torch.from_numpy(np.ascontiguousarray(f)).to(pipe.device)
            u, l, y = decompose_events(pipe, ev_arr, f5, blob, offsets, geo_at_read,
                                       E_of_geo, K, psi5)
            us, ls, rs, dom = L.shares(u, l, y)
            sidc = np.array(pipe.station_ids)[ev_arr[:, 0]]
            popc = u != 0
            bt = L.ClusterBoot(np.sort(np.unique(sidc)))
            st = section_stats(sidc[popc], us[popc], ls[popc], dom[popc], bt)
            st.update(arm="A_full_replacement", generator=gen, replicate=rep,
                      n_events_all=len(ev_arr), n_sections_all=len(np.unique(sidc)))
            cp = composition("A_full_replacement", gen, rep, ev_arr, int(popc.sum()))
            append(PART_R, st)
            append(PART_C, cp)
            L.log(f"[{gen}] rep {rep:2d}: events {len(ev_arr):,} "
                  f"({int(popc.sum()):,} with upstream) at {st['n_sections']} sections, "
                  f"L-U = {st['L_minus_U']:+.4f} [{st['LU_lo']:+.4f},{st['LU_hi']:+.4f}] "
                  f"({time.time()-t1:.0f}s)")
            del f, f5, raw5
            torch.cuda.empty_cache()

    reps = pd.read_csv(PART_R, encoding="utf-8-sig")
    comp = pd.read_csv(PART_C, encoding="utf-8-sig")
    reps = reps.drop_duplicates(subset=["generator", "replicate"], keep="last")
    comp = comp.drop_duplicates(subset=["generator", "replicate"], keep="last")
    reps.to_csv(L.OUT / "table_armA_replicates.csv", index=False, encoding="utf-8-sig")
    comp.to_csv(L.OUT / "table_event_composition.csv", index=False, encoding="utf-8-sig")
    st_obs = reps[reps.arm == "observed_matched"].iloc[0].to_dict()
    ev_obs_n = int(st_obs["n_events_all"])

    OBS_PUB = 0.1891
    out = []
    for gen, g in reps[reps.arm == "A_full_replacement"].groupby("generator"):
        v = g.L_minus_U.values
        out.append(dict(arm="A_full_replacement", generator=gen, n_replicates=len(v),
                        synth_mean=v.mean(), synth_sd=v.std(ddof=1), synth_min=v.min(),
                        synth_max=v.max(), synth_q2p5=np.percentile(v, 2.5),
                        synth_q97p5=np.percentile(v, 97.5),
                        observed_published=OBS_PUB,
                        observed_matched=st_obs["L_minus_U"],
                        obs_pub_minus_synth=OBS_PUB - v.mean(),
                        obs_matched_minus_synth=st_obs["L_minus_U"] - v.mean(),
                        z_of_obs_pub=(OBS_PUB - v.mean()) / v.std(ddof=1),
                        z_of_obs_matched=(st_obs["L_minus_U"] - v.mean()) / v.std(ddof=1),
                        n_reps_above_obs_pub=int((v > OBS_PUB).sum()),
                        synth_U_mean=g.U_mean.mean(), synth_L_mean=g.L_mean.mean(),
                        mean_events=g.n_events_all.mean(),
                        mean_events_upstream=g.n_events.mean(),
                        mean_sections=g.n_sections.mean(),
                        event_count_ratio_vs_observed_matched=g.n_events_all.mean() / ev_obs_n))
    pd.DataFrame(out).to_csv(L.OUT / "table_armA_summary.csv", index=False)
    print(pd.DataFrame(out).to_string(index=False), flush=True)
    L.log(f"total {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
