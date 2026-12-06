r"""ARM B (PRIMARY). Replace only the upstream sections' series with
autocorrelation-matched surrogates and hold the event set fixed.

Why this arm.  Events are selected on the event section's own value crossing class
IV.  The local-persistence support is that same section's value one step earlier, so
it is extreme by autocorrelation AS A CONSEQUENCE OF THE SELECTION; the upstream
support is a different section's level, selected on nothing.  Replacing the whole
field, as the pre-registration's arm does, changes the event set as a side effect
and so mixes the question with a change of population.  Here the event set, the
sections, the observation mask, the admissibility geometry, the learned edge
weights and the local and residual arithmetic are ALL held at their observed
values, and only the values that equation (9) averages are replaced.  The
population is therefore identical event for event, and the contrast is paired
within section.

What is held fixed, exactly.
  * the 178,696 published events and the 37,041 of them that carry an admissible
    upstream observation, at the same 661 sections;
  * `masks_h`, so the effective upstream weight W_j(t) is unchanged and no event
    moves between the "upstream present" and "upstream absent" blocks;
  * `B_causal` at the read position, cached from the frozen model's own forward
    pass over the observed field in step 1 and validated there to machine precision
    against `06.0_main_regime_events_class4_ulr.csv`;
  * L and Y, taken from the observed record.
Only `x_source` in equation (9) changes.

Writes: table_armB_replicates.csv, table_armB_summary.csv,
        table_armB_paired.csv, work/armB_events_<gen>.npz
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
R_BATCH = 5
SEED = 20260811
GENERATORS = ["AAFT", "ARp", "AR1"]
GEN_SEED = {"AAFT": 101, "ARp": 202, "AR1": 303}
RULE_VARS = ["DO", "IMN", "NH_N", "TP", "TN"]


# --------------------------------------------------------------------------
def boot_reps(boot, stations, num, den):
    """The replicate vector behind ClusterBoot.ratio, same C, same arithmetic."""
    stations = np.asarray(stations)
    num = np.asarray(num, float)
    den = np.asarray(den, float)
    ok = np.isfinite(num) & np.isfinite(den)
    stations, num, den = stations[ok], num[ok], den[ok]
    cols = np.array([boot.pos[s] for s in stations])
    Cs = boot.C[:, cols]
    d = Cs @ den
    return (Cs @ num) / np.where(d == 0, np.nan, d), num.sum() / den.sum()


def section_stats(sid, us, ls, dom, boot):
    """Section-level mean shares and the L-U margin, section as the random unit."""
    df = pd.DataFrame(dict(target_station_id=sid, u_share_pos=us, l_share_pos=ls,
                           dom_local=(dom == 1).astype(float), dom_up=(dom == 0).astype(float)))
    g = df.groupby("target_station_id")
    a = pd.DataFrame({"u": g.u_share_pos.mean(), "l": g.l_share_pos.mean(),
                      "dl": g.dom_local.mean(), "du": g.dom_up.mean()}).reset_index()
    s = a.target_station_id.values
    one = np.ones(len(a))
    rep_lu, est_lu = boot_reps(boot, s, a.l.values - a.u.values, one)
    rep_d, est_d = boot_reps(boot, s, a.dl.values - a.du.values, one)
    rep_u, est_u = boot_reps(boot, s, a.u.values, one)
    rep_l, est_l = boot_reps(boot, s, a.l.values, one)
    q = lambda r: (float(np.nanpercentile(r, 2.5)), float(np.nanpercentile(r, 97.5)))
    return dict(n_sections=len(a), n_events=len(df),
                U_mean=est_u, U_lo=q(rep_u)[0], U_hi=q(rep_u)[1],
                L_mean=est_l, L_lo=q(rep_l)[0], L_hi=q(rep_l)[1],
                L_minus_U=est_lu, LU_lo=q(rep_lu)[0], LU_hi=q(rep_lu)[1],
                LU_verdict=L.verdict(est_lu, *q(rep_lu)),
                domL_minus_domU=est_d, dom_lo=q(rep_d)[0], dom_hi=q(rep_d)[1]), a


def main() -> None:
    t_start = time.time()
    pipe = L.Pipeline()
    cache = np.load(L.WORK / "B_edge_cache.npz")
    blob, offsets, geo_at_read, K = (cache["blob"], cache["offsets"],
                                     cache["geo_at_read"], int(cache["K"]))
    E_of_geo = np.array([int(ei.shape[1]) for ei in pipe.EI])
    L.log("B_edge cache loaded")

    z = pipe.proc.wq_tensor.numpy()
    present = pipe.mask.numpy()
    par = dict(np.load(L.WORK / "ar_params.npz"))
    var2j = {v: j for j, v in enumerate(pipe.var_names)}
    rule_cols = [var2j[v] for v in RULE_VARS]
    sid2i = {s: i for i, s in enumerate(pipe.station_ids)}

    ev = pd.read_csv(L.PUB_ULR, encoding="utf-8-sig",
                     usecols=["event_id", "target_station_id", "variable", "sample_idx",
                              "u_norm", "l_norm", "y_norm", "u_share_pos", "l_share_pos",
                              "r_share_pos", "dominant_source"])
    ev["target_station_id"] = ev.target_station_id.astype(int)
    assert set(ev.variable) <= set(RULE_VARS), sorted(set(ev.variable) - set(RULE_VARS))
    ev["i"] = ev.target_station_id.map(sid2i).astype(int)
    ev["j5"] = ev.variable.map({v: k for k, v in enumerate(RULE_VARS)}).astype(int)
    ev["s"] = ev.sample_idx.astype(int)
    L.log(f"published events {len(ev):,}; sections {ev.target_station_id.nunique()}; "
          f"unique sample_idx {ev.s.nunique():,}")

    pop = (ev.u_norm != 0).values
    L.log(f"population u_norm != 0 : {int(pop.sum()):,} events, "
          f"{ev.loc[pop, 'target_station_id'].nunique()} sections")

    boot = L.ClusterBoot(np.sort(ev.target_station_id.unique()))
    L.log(f"ClusterBoot: B={boot.b} over {len(boot.ids)} sections, seed={L.SEED_BOOT}")

    # ---- observed reference, read off the published table ------------------
    obs_stats, obs_sec = section_stats(ev.target_station_id.values[pop],
                                       ev.u_share_pos.values[pop],
                                       ev.l_share_pos.values[pop],
                                       np.where(ev.dominant_source.values[pop] == "local_persistence", 1,
                                                np.where(ev.dominant_source.values[pop] == "upstream", 0, 2)),
                                       boot)
    L.log(f"OBSERVED  L-U = {obs_stats['L_minus_U']:+.4f} "
          f"[{obs_stats['LU_lo']:+.4f}, {obs_stats['LU_hi']:+.4f}]  "
          f"U={obs_stats['U_mean']:.4f} L={obs_stats['L_mean']:.4f} "
          f"n_sections={obs_stats['n_sections']} n_events={obs_stats['n_events']}")

    # ---- per-sample event index -------------------------------------------
    order = np.argsort(ev.s.values, kind="stable")
    ev_s = ev.s.values[order]; ev_i = ev.i.values[order]; ev_j = ev.j5.values[order]
    bounds = np.flatnonzero(np.r_[True, ev_s[1:] != ev_s[:-1], True])
    uniq_s = ev_s[bounds[:-1]]
    L.log(f"iterating {len(uniq_s):,} sample_idx per replicate batch")

    obs_win5 = torch.from_numpy(np.ascontiguousarray(z[:, :, rule_cols]))
    psi5 = pipe.psi_full[rule_cols]
    fac = S.SurrogateFactory(z, present, par, rule_cols)

    rep_rows, sec_frames = [], {}
    for gen in GENERATORS:
        u_store = np.zeros((N_REP, len(ev)), dtype=np.float32)
        for b0 in range(0, N_REP, R_BATCH):
            R = min(R_BATCH, N_REP - b0)
            t0 = time.time()
            fields = [fac.draw(gen, np.random.default_rng(SEED + 1000 * (b0 + r) + GEN_SEED[gen]))
                      for r in range(R)]
            L.log(f"[{gen}] replicates {b0}-{b0+R-1}: fields in {time.time()-t0:.0f}s")
            F = torch.from_numpy(np.stack(fields, axis=0))          # (R, T, N, 5)
            del fields
            t0 = time.time()
            for bi in range(len(uniq_s)):
                s = int(uniq_s[bi])
                a, bnd = bounds[bi], bounds[bi + 1]
                win = F[:, s:s + pipe.TIN].to(pipe.device)
                loc = obs_win5[s:s + pipe.TIN].unsqueeze(0).to(pipe.device)
                g = geo_at_read[s]
                E = E_of_geo[g]
                Bp = np.unpackbits(blob[offsets[s]:offsets[s + 1]])[:E * K]
                Bt = torch.from_numpy(Bp.reshape(E, K).astype(np.float32)).to(pipe.device)
                Bt = Bt.unsqueeze(0).expand(R, -1, -1)
                u, _, _ = pipe.decompose(s, win, Bt, wq_window_local=loc, psi=psi5)
                uu = u.cpu().numpy()
                ii, jj = ev_i[a:bnd], ev_j[a:bnd]
                u_store[b0:b0 + R, order[a:bnd]] = uu[:, ii, jj]
                if (bi + 1) % 2000 == 0:
                    L.log(f"    {bi+1}/{len(uniq_s)}  {(time.time()-t0)/60:.1f} min")
            del F
            L.log(f"[{gen}] replicates {b0}-{b0+R-1}: decomposed in {(time.time()-t0)/60:.1f} min")

        np.savez_compressed(L.WORK / f"armB_u_{gen}.npz", u=u_store,
                            event_id=ev.event_id.values, pop=pop)
        for r in range(N_REP):
            us, ls, rs, dom = L.shares(u_store[r][pop], ev.l_norm.values[pop], ev.y_norm.values[pop])
            st, sec = section_stats(ev.target_station_id.values[pop], us, ls, dom, boot)
            st.update(generator=gen, replicate=r, arm="B_upstream_only")
            rep_rows.append(st)
            sec_frames[(gen, r)] = sec
            L.log(f"[{gen}] rep {r:2d}: L-U = {st['L_minus_U']:+.4f} "
                  f"[{st['LU_lo']:+.4f},{st['LU_hi']:+.4f}]  U={st['U_mean']:.4f}")

    reps = pd.DataFrame(rep_rows)
    reps.to_csv(L.OUT / "table_armB_replicates.csv", index=False)

    # ---- summary and the paired, section-clustered comparison --------------
    out, paired = [], []
    for gen, g in reps.groupby("generator"):
        v = g.L_minus_U.values
        obs = obs_stats["L_minus_U"]
        out.append(dict(arm="B_upstream_only", generator=gen, n_replicates=len(v),
                        synth_mean=v.mean(), synth_sd=v.std(ddof=1),
                        synth_min=v.min(), synth_max=v.max(),
                        synth_q2p5=np.percentile(v, 2.5), synth_q97p5=np.percentile(v, 97.5),
                        observed=obs,
                        obs_minus_synth_mean=obs - v.mean(),
                        z_of_observed=(obs - v.mean()) / v.std(ddof=1),
                        n_synth_replicates_above_observed=int((v > obs).sum()),
                        synth_U_mean=g.U_mean.mean(), observed_U=obs_stats["U_mean"],
                        synth_L_mean=g.L_mean.mean(), observed_L=obs_stats["L_mean"],
                        synth_dom_mean=g.domL_minus_domU.mean(),
                        observed_dom=obs_stats["domL_minus_domU"]))
        # paired within section: d_s = (L-U)_obs,s - mean_r (L-U)_synth,s
        base = obs_sec.set_index("target_station_id")
        acc = None
        for r in range(N_REP):
            x = sec_frames[(gen, r)].set_index("target_station_id")
            v2 = (x.l - x.u).reindex(base.index)
            acc = v2 if acc is None else acc + v2
        synth_sec = acc / N_REP
        d = (base.l - base.u) - synth_sec
        rep_d, est_d = boot_reps(boot, base.index.values, d.values, np.ones(len(d)))
        lo, hi = np.nanpercentile(rep_d, [2.5, 97.5])
        # same, for the mean upstream share itself
        accu = None
        for r in range(N_REP):
            x = sec_frames[(gen, r)].set_index("target_station_id")
            accu = x.u.reindex(base.index) if accu is None else accu + x.u.reindex(base.index)
        du = base.u - accu / N_REP
        rep_u, est_u = boot_reps(boot, base.index.values, du.values, np.ones(len(du)))
        ulo, uhi = np.nanpercentile(rep_u, [2.5, 97.5])
        paired.append(dict(arm="B_upstream_only", generator=gen,
                           quantity="observed minus surrogate, L-U",
                           estimate=est_d, lo=float(lo), hi=float(hi),
                           verdict=L.verdict(est_d, float(lo), float(hi))))
        paired.append(dict(arm="B_upstream_only", generator=gen,
                           quantity="observed minus surrogate, mean upstream share U",
                           estimate=est_u, lo=float(ulo), hi=float(uhi),
                           verdict=L.verdict(est_u, float(ulo), float(uhi))))

    pd.DataFrame(out).to_csv(L.OUT / "table_armB_summary.csv", index=False)
    pd.DataFrame(paired).to_csv(L.OUT / "table_armB_paired.csv", index=False)
    pd.DataFrame([obs_stats]).assign(arm="observed").to_csv(L.OUT / "table_observed_reference.csv", index=False)
    print(pd.DataFrame(out).to_string(index=False), flush=True)
    print(pd.DataFrame(paired).to_string(index=False), flush=True)
    L.log(f"total {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
