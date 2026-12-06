r"""Step 2 (pre-registration trap 1). Is AR(1) an adequate description of these
series?  Fits the gap-aware autocorrelation function of every section-variable
series to lag 12, compares it with the AR(1) prediction rho_k = rho_1^k, selects an
AR(p) order by AIC, and stores the coefficients for both generators.

The order is fixed here, BEFORE any comparison with the observed margin is seen, and
the AR(p) arm is carried whether or not AR(1) turns out to be adequate.

Writes: work/ar_params.npz, table_ar1_adequacy.csv, table_rho1_distribution.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ar_null_lib as L  # noqa: E402

MAX_LAG = 60
P_MAX = 48          # the model's own admissible lag span is k_max = 42 four-hour steps


def main() -> None:
    cfg, split, exp_dir = L.ulr66.load_experiment_state(exp_dir=str(L.EXP_DIR))
    ds = L.ulr66.build_full_dataset(cfg, split)
    proc = ds.processor
    z = proc.wq_tensor.numpy()                       # (T, N, O) normalised, 0 where absent
    present = (proc.wq_mask & proc.avail_tensor).numpy()
    T, N, O = z.shape
    var_names = list(cfg.target_variables)
    station_ids = [int(s) for s in ds.station_ids]
    L.log(f"series grid T={T} N={N} O={O}; observed fraction {present.mean():.4f}")

    n_obs = present.sum(axis=0).astype(np.float64)              # (N,)
    # ---- gap-aware moments and ACF, vectorised per variable ----------------
    mean = np.zeros((N, O)); var = np.zeros((N, O))
    acf = np.full((MAX_LAG + 1, N, O), np.nan)
    npair = np.zeros((MAX_LAG + 1, N), dtype=np.int64)
    acf[0] = 1.0
    for j in range(O):
        zz = z[:, :, j].astype(np.float64)
        p = present
        s1 = (zz * p).sum(axis=0)
        m = np.where(n_obs > 0, s1 / np.maximum(n_obs, 1), 0.0)
        d = (zz - m[None, :]) * p
        v = (d * d).sum(axis=0) / np.maximum(n_obs, 1)
        mean[:, j] = m; var[:, j] = v
        for k in range(1, MAX_LAG + 1):
            ok = (p[:-k] & p[k:])
            npair[k] = ok.sum(axis=0)
            c = ((d[:-k] * d[k:]) * ok).sum(axis=0) / np.maximum(ok.sum(axis=0), 1)
            with np.errstate(all="ignore"):
                acf[k, :, j] = np.where((npair[k] >= 30) & (v > 0), c / np.where(v > 0, v, 1.0), np.nan)
    good = (n_obs[:, None] >= 200) & (var > 1e-10) & np.isfinite(acf[1])
    L.log(f"series usable: {int(good.sum())} of {N*O}")

    rho1 = acf[1]
    # ---- AR(1) adequacy: empirical rho_k against rho_1^k -------------------
    rows = []
    for k in list(range(2, 13)) + [18, 24, 36, 42, 48, 60]:
        pred = np.clip(rho1, -0.999, 0.999) ** k
        d = acf[k] - pred
        g = good & np.isfinite(d)
        rows.append(dict(lag=k, n_series=int(g.sum()),
                         median_empirical=float(np.nanmedian(acf[k][g])),
                         median_ar1_predicted=float(np.nanmedian(pred[g])),
                         median_excess=float(np.nanmedian(d[g])),
                         q25_excess=float(np.nanpercentile(d[g], 25)),
                         q75_excess=float(np.nanpercentile(d[g], 75)),
                         frac_excess_gt_0p05=float((np.abs(d[g]) > 0.05).mean()),
                         frac_excess_gt_0p10=float((np.abs(d[g]) > 0.10).mean())))
    adeq = pd.DataFrame(rows)

    # ---- Levinson-Durbin: every AR order at once, with its residual variance ----
    def levinson(r):
        """Return (pacf[0..P], phi_p for every p, sigma2[0..P])."""
        phi = np.zeros((P_MAX + 1, P_MAX + 1))
        pac = np.zeros(P_MAX + 1)
        s2 = np.ones(P_MAX + 1)
        phi[1, 1] = r[1]; pac[1] = r[1]; s2[1] = 1.0 - r[1] ** 2
        pmax = P_MAX
        for m in range(2, P_MAX + 1):
            if s2[m - 1] <= 1e-12:
                pmax = m - 1
                break
            num = r[m] - float(np.dot(phi[m - 1, 1:m], r[m - 1:0:-1]))
            k = num / s2[m - 1]
            if not np.isfinite(k) or abs(k) >= 1.0:
                pmax = m - 1
                break
            phi[m, m] = k
            phi[m, 1:m] = phi[m - 1, 1:m] - k * phi[m - 1, m - 1:0:-1]
            pac[m] = k
            s2[m] = s2[m - 1] * (1.0 - k * k)
        return pac, phi, s2, pmax

    idx = np.argwhere(good)
    pacs = np.full((len(idx), P_MAX + 1), np.nan)
    orders = np.ones(len(idx), dtype=np.int64)
    phis = np.zeros((len(idx), P_MAX))
    for a, (i, j) in enumerate(idx):
        r = acf[:P_MAX + 1, i, j].copy()
        if not np.all(np.isfinite(r)):
            r = np.where(np.isfinite(r), r, 0.0); r[0] = 1.0
        pac, phi, s2, pmax = levinson(r)
        pacs[a] = pac
        n = float(n_obs[i])
        with np.errstate(all="ignore"):
            aic = n * np.log(np.where(s2[1:pmax + 1] > 0, s2[1:pmax + 1], np.nan)) \
                + 2 * np.arange(1, pmax + 1)
        bp = int(np.nanargmin(aic)) + 1 if np.any(np.isfinite(aic)) else 1
        orders[a] = bp
        phis[a, :bp] = phi[bp, 1:bp + 1]
    lags_show = list(range(2, 13)) + [18, 24, 36, 42, 48]
    pac_tab = pd.DataFrame({
        "lag": lags_show,
        "median_abs_pacf": [float(np.nanmedian(np.abs(pacs[:, k]))) for k in lags_show],
        "q90_abs_pacf": [float(np.nanpercentile(np.abs(pacs[:, k]), 90)) for k in lags_show],
        "frac_abs_pacf_gt_0p05": [float((np.abs(pacs[:, k]) > 0.05).mean()) for k in lags_show],
    })
    ord_tab = (pd.Series(orders).value_counts().sort_index()
               .rename_axis("aic_selected_order").reset_index(name="n_series"))
    ord_tab["share"] = ord_tab.n_series / ord_tab.n_series.sum()
    ord_tab["cum_share"] = ord_tab["share"].cumsum()

    adeq.to_csv(L.OUT / "table_ar1_adequacy.csv", index=False)
    pac_tab.to_csv(L.OUT / "table_pacf.csv", index=False)
    ord_tab.to_csv(L.OUT / "table_ar_order_selection.csv", index=False)

    # ---- rho1 distribution, overall and by variable ------------------------
    rr = []
    for j, v in enumerate(var_names):
        g = good[:, j]
        rr.append(dict(variable=v, n_series=int(g.sum()),
                       rho1_median=float(np.median(rho1[g, j])),
                       rho1_q05=float(np.percentile(rho1[g, j], 5)),
                       rho1_q95=float(np.percentile(rho1[g, j], 95)),
                       var_median=float(np.median(var[g, j]))))
    g = good
    rr.append(dict(variable="ALL", n_series=int(g.sum()),
                   rho1_median=float(np.median(rho1[g])),
                   rho1_q05=float(np.percentile(rho1[g], 5)),
                   rho1_q95=float(np.percentile(rho1[g], 95)),
                   var_median=float(np.median(var[g]))))
    pd.DataFrame(rr).to_csv(L.OUT / "table_rho1_distribution.csv", index=False)

    phi1 = np.zeros((N, O)); phi1[good] = np.clip(rho1[good], -0.995, 0.995)
    phip = np.zeros((N, O, P_MAX)); pord = np.ones((N, O), dtype=np.int64)
    for a, (i, j) in enumerate(idx):
        phip[i, j] = phis[a]; pord[i, j] = orders[a]
    np.savez_compressed(L.WORK / "ar_params.npz", mean=mean, var=var, rho1=rho1,
                        acf=acf, good=good, phi1=phi1, phip=phip, pord=pord,
                        n_obs=n_obs, station_ids=np.array(station_ids),
                        var_names=np.array(var_names))

    L.log("AR(1) adequacy (empirical rho_k minus rho_1^k):")
    print(adeq.to_string(index=False), flush=True)
    L.log("partial autocorrelation beyond lag 1:")
    print(pac_tab.to_string(index=False), flush=True)
    L.log("AIC-selected AR order:")
    print(ord_tab.to_string(index=False), flush=True)
    L.log("rho1 by variable:")
    print(pd.DataFrame(rr).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
