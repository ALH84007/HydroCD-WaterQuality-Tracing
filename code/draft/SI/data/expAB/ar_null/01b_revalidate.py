r"""Step 1b. Validate the cached-weight decomposition path against the published
table, after the absent-node placeholder fix.

Every quantity that enters the headline - u_norm, l_norm, y_norm, the three
rectified shares of equation (11) and `dominant_source` - is recomputed for a random
sample of published events from the cached `B_causal` and the observed values, and
compared with `06.0_main_regime_events_class4_ulr.csv` (2026-08-01).

Writes: table_pipeline_reproduction.csv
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

N_CHECK = 8000
SEED = 20260811


def main() -> None:
    pipe = L.Pipeline()
    cache = np.load(L.WORK / "B_edge_cache.npz")
    blob, offsets, geo_at_read, K = (cache["blob"], cache["offsets"], cache["geo_at_read"],
                                     int(cache["K"]))
    E_of_geo = np.array([int(ei.shape[1]) for ei in pipe.EI])
    wq = pipe.proc.wq_tensor

    pub = pd.read_csv(L.PUB_ULR, encoding="utf-8-sig",
                      usecols=["target_station_id", "variable", "sample_idx", "u_norm",
                               "l_norm", "y_norm", "u_share_pos", "l_share_pos",
                               "r_share_pos", "dominant_source"])
    sid2i = {s: i for i, s in enumerate(pipe.station_ids)}
    var2j = {v: j for j, v in enumerate(pipe.var_names)}
    sub = pub.sample(n=N_CHECK, random_state=SEED)
    dom_names = {0: "upstream", 1: "local_persistence", 2: "external_shock", 3: "uncertain"}

    rows = []
    t0 = time.time()
    for sx, grp in sub.groupby("sample_idx"):
        s = int(sx)
        win = wq[s:s + pipe.TIN].unsqueeze(0).to(pipe.device)
        g = geo_at_read[s]; E = E_of_geo[g]
        Bp = np.unpackbits(blob[offsets[s]:offsets[s + 1]])[:E * K]
        Bt = torch.from_numpy(Bp.reshape(E, K).astype(np.float32)).to(pipe.device).unsqueeze(0)
        u, l, y = pipe.decompose(s, win, Bt)
        u = u[0].cpu().numpy(); l = l[0].cpu().numpy(); y = y[0].cpu().numpy()
        us, ls, rs, dom = L.shares(u, l, y)
        for _, r in grp.iterrows():
            i, j = sid2i[int(r.target_station_id)], var2j[r.variable]
            rows.append(dict(d_u=abs(u[i, j] - r.u_norm), d_l=abs(l[i, j] - r.l_norm),
                             d_y=abs(y[i, j] - r.y_norm), d_us=abs(us[i, j] - r.u_share_pos),
                             d_ls=abs(ls[i, j] - r.l_share_pos), d_rs=abs(rs[i, j] - r.r_share_pos),
                             dom_match=int(dom_names[int(dom[i, j])] == r.dominant_source)))
    v = pd.DataFrame(rows)
    summ = pd.DataFrame([dict(quantity=c, n=len(v), max_abs_diff=float(v[c].max()),
                              n_above_1e_9=int((v[c] > 1e-9).sum()))
                         for c in ["d_u", "d_l", "d_y", "d_us", "d_ls", "d_rs"]]
                        + [dict(quantity="dominant_source", n=len(v),
                                max_abs_diff=float(1 - v.dom_match.mean()),
                                n_above_1e_9=int((1 - v.dom_match).sum()))])
    summ.to_csv(L.OUT / "table_pipeline_reproduction.csv", index=False)
    print(summ.to_string(index=False), flush=True)
    L.log(f"{len(v)} published events checked in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
