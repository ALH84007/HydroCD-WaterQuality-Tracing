r"""Step 1. Run the frozen model once over the observed field, cache the learned
edge weights B_causal at the read position, and validate the whole path against the
published decomposition table.

Writes (all under ar_null/work, none of it a manuscript input):
    B_edge_cache.npz    packed B_causal(t=69) for every sample_idx
    geometry.npz        edge lists, lag masks, mask, geometry index per timestep
    validation.csv      agreement with 06.0_main_regime_events_class4_ulr.csv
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

OUT, WORK = L.OUT, L.WORK
WORK.mkdir(parents=True, exist_ok=True)


def main() -> None:
    pipe = L.Pipeline()
    T, N, O = pipe.T, pipe.N, pipe.O
    n_samples = len(pipe.dataset)
    L.log(f"samples={n_samples} stations={N} vars={O} T={T}")

    # self-loop audit: does the upstream term ever read the section's own series?
    n_self = sum(int((ei[0] == ei[1]).sum()) for ei in pipe.EI)
    L.log(f"self-loop edges across all {len(pipe.EI)} geometries: {n_self}")

    wq_dev = pipe.proc.wq_tensor.to(pipe.device)

    E_of_geo = np.array([int(ei.shape[1]) for ei in pipe.EI], dtype=np.int64)
    geo_at_read = pipe.geo_id[np.arange(n_samples) + pipe.HP]
    L.log(f"edges per geometry: min={E_of_geo.min()} max={E_of_geo.max()} mean={E_of_geo.mean():.0f}")

    chunks, offsets = [], np.zeros(n_samples + 1, dtype=np.int64)
    t0 = time.time()
    for s in range(n_samples):
        win = wq_dev[s:s + pipe.TIN].unsqueeze(0)
        B = pipe.fast_forward(s, win)[0]                      # (E, K) float 0/1
        packed = np.packbits(B.to(torch.bool).cpu().numpy().reshape(-1))
        chunks.append(packed)
        offsets[s + 1] = offsets[s] + packed.size
        if (s + 1) % 500 == 0:
            el = time.time() - t0
            L.log(f"  cached {s+1}/{n_samples}  {el/60:.1f} min  eta {(el/(s+1)*(n_samples-s-1))/60:.1f} min")
    blob = np.concatenate(chunks)
    np.savez_compressed(WORK / "B_edge_cache.npz", blob=blob, offsets=offsets,
                        geo_at_read=geo_at_read, K=pipe.K)
    L.log(f"B_edge cache written: {blob.nbytes/1e6:.0f} MB packed")

    np.savez_compressed(
        WORK / "geometry.npz",
        geo_id=pipe.geo_id,
        mask=pipe.mask.numpy(),
        edge_src=np.concatenate([ei[0].cpu().numpy() for ei in pipe.EI]),
        edge_dst=np.concatenate([ei[1].cpu().numpy() for ei in pipe.EI]),
        edge_off=np.r_[0, np.cumsum(E_of_geo)],
        station_ids=np.array(pipe.station_ids),
        var_names=np.array(pipe.var_names),
        target_mean=pipe.tmean, target_std=pipe.tstd,
        timestamps=np.array([str(t) for t in pipe.timestamps]),
    )

    # ---------------- validation against the published table ----------------
    pub = pd.read_csv(L.PUB_ULR, encoding="utf-8-sig",
                      usecols=["target_station_id", "variable", "sample_idx", "u_norm",
                               "l_norm", "y_norm", "u_share_pos", "l_share_pos",
                               "r_share_pos", "dominant_source"])
    sid2i = {s: i for i, s in enumerate(pipe.station_ids)}
    var2j = {v: j for j, v in enumerate(pipe.var_names)}
    rows = []
    dom_names = {0: "upstream", 1: "local_persistence", 2: "external_shock", 3: "uncertain"}
    sub = pub.sample(n=2000, random_state=20260811)
    for sx, grp in sub.groupby("sample_idx"):
        s = int(sx)
        win = wq_dev[s:s + pipe.TIN].unsqueeze(0)
        Bp = np.unpackbits(blob[offsets[s]:offsets[s + 1]])
        E = E_of_geo[geo_at_read[s]]
        Bt = torch.from_numpy(Bp[:E * pipe.K].reshape(E, pipe.K).astype(np.float32)).to(pipe.device).unsqueeze(0)
        u, l, y = pipe.decompose(s, win, Bt)
        u = u[0].cpu().numpy(); l = l[0].cpu().numpy(); y = y[0].cpu().numpy()
        us, ls, rs, dom = L.shares(u, l, y)
        for _, r in grp.iterrows():
            i, j = sid2i[int(r.target_station_id)], var2j[r.variable]
            rows.append(dict(
                d_u=abs(u[i, j] - r.u_norm), d_l=abs(l[i, j] - r.l_norm),
                d_y=abs(y[i, j] - r.y_norm), d_us=abs(us[i, j] - r.u_share_pos),
                d_ls=abs(ls[i, j] - r.l_share_pos), d_rs=abs(rs[i, j] - r.r_share_pos),
                dom_match=int(dom_names[int(dom[i, j])] == r.dominant_source)))
    v = pd.DataFrame(rows)
    v.to_csv(WORK / "validation.csv", index=False)
    L.log("VALIDATION vs 06.0_main_regime_events_class4_ulr.csv (2026-08-01), n=%d" % len(v))
    for c in ["d_u", "d_l", "d_y", "d_us", "d_ls", "d_rs"]:
        L.log(f"   max |{c}| = {v[c].max():.3e}")
    L.log(f"   dominant_source agreement = {v.dom_match.mean():.6f}")
    L.log(f"total {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
