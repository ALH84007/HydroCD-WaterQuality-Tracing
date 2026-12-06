r"""Step 3. Does each generator reproduce what it claims to reproduce?

Builds one whole surrogate field of each kind with the batched factory and compares,
on a fixed sample of section-variable series, the surrogate's gap-aware
autocorrelation function and marginal variance against the observed series.

Writes: table_surrogate_fidelity.csv, work/surrogate_fidelity_raw.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ar_null_lib as L  # noqa: E402
import surrogates as S  # noqa: E402

LAGS = [1, 2, 3, 6, 12, 24, 42, 60]
N_SERIES = 500
SEED = 20260811


def main() -> None:
    cfg, split, exp_dir = L.ulr66.load_experiment_state(exp_dir=str(L.EXP_DIR))
    ds = L.ulr66.build_full_dataset(cfg, split)
    proc = ds.processor
    z = proc.wq_tensor.numpy()
    present = (proc.wq_mask & proc.avail_tensor).numpy()
    T, N, O = z.shape
    par = dict(np.load(L.WORK / "ar_params.npz"))
    var_names = list(cfg.target_variables)
    rng = np.random.default_rng(SEED)

    fac = S.SurrogateFactory(z, present, par, list(range(O)))
    idx = np.argwhere(par["good"])
    pick = idx[rng.choice(len(idx), N_SERIES, replace=False)]

    rows = []
    for kind in ["AR1", "ARp", "AAFT"]:
        t0 = time.time()
        field = fac.draw(kind, np.random.default_rng(SEED + 7))
        L.log(f"{kind}: full field ({T}x{N}x{O}) in {time.time()-t0:.1f}s")
        for (i, j) in pick:
            pres = present[:, i]
            a_obs = L.gap_aware_acf(z[:, i, j].astype(np.float64), pres, max(LAGS))
            a_sur = L.gap_aware_acf(field[:, i, j].astype(np.float64), pres, max(LAGS))
            r = dict(generator=kind, station_col=int(i), variable=var_names[j],
                     var_obs=float(np.var(z[pres, i, j])),
                     var_sur=float(np.var(field[pres, i, j])))
            for k in LAGS:
                r[f"acf{k}_obs"] = a_obs[k]
                r[f"acf{k}_sur"] = a_sur[k]
            rows.append(r)
        del field

    df = pd.DataFrame(rows)
    df.to_csv(L.WORK / "surrogate_fidelity_raw.csv", index=False)
    summ = []
    for kind, g in df.groupby("generator"):
        r = dict(generator=kind, n_series=len(g),
                 median_var_ratio=float(np.median(g.var_sur / g.var_obs)))
        for k in LAGS:
            r[f"median_acf{k}_obs"] = float(np.nanmedian(g[f"acf{k}_obs"]))
            r[f"median_acf{k}_sur"] = float(np.nanmedian(g[f"acf{k}_sur"]))
            r[f"median_abs_err_acf{k}"] = float(np.nanmedian((g[f"acf{k}_sur"] - g[f"acf{k}_obs"]).abs()))
        summ.append(r)
    st = pd.DataFrame(summ)
    st.to_csv(L.OUT / "table_surrogate_fidelity.csv", index=False)
    cols = ["generator", "median_var_ratio"] + [c for k in LAGS for c in
                                                (f"median_acf{k}_obs", f"median_acf{k}_sur")]
    print(st[cols].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
