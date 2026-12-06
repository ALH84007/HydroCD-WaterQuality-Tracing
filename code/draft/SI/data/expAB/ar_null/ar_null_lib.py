r"""Shared machinery for the pre-registered autocorrelation null
(`writing/53_PREREG_ar_null.md`).

Nothing in this file re-implements the decomposition. The pipeline objects are
imported from their published locations and used unchanged:

  * `0511_ana/06_causal_attribution/06.6_extract_ulr_decomposition.py`
        `build_full_dataset`, `load_model`, `load_experiment_state`,
        `compute_ul_components`, `classify_dominance`
  * `wq_causal.utils.constraints.get_dynamic_sparse_edges`   (admissibility geometry)
  * `wq_causal.models.hydrocd.HydroCDModel`                  (frozen trained weights)
  * `0511_ana/06_causal_attribution/06.0_generate_onset_events.py`
        `bridge_short_clean_gaps`, `find_true_segments`      (event segmentation)
  * `draft/SI/data/expAB/het_analysis.py`                    `ClusterBoot`, `verdict`

THE ONE PERFORMANCE DEVIATION, STATED.  The published extractor calls
`model(batch, stage="stage2")` once per sample and then reads a single history
position, `history_pos = t_in - 1`.  Three quantities inside that call are
recomputed 8,716 times although they do not depend on the water-quality values at
all:

  (a) `get_dynamic_sparse_edges` is a function of the observation mask, the
      topology, the along-channel distance and the velocity bound.  The mask is
      reproduced exactly by the null, so the geometry is identical in every arm and
      every replicate.  There are 464 distinct mask rows in 9,121 timesteps, so the
      geometry is computed 464 times and cached.
  (b) `B_causal` and `compute_ul_components` are evaluated at all 70 history
      positions although only position 69 is ever read.
  (c) the transformer predictor is run although `Y_pred` is not used.

`fast_forward` below therefore calls the *same* submodules of the *same* frozen
model in the *same* order and stops before the predictor.  It is validated against
the published table `06.0_main_regime_events_class4_ulr.csv` (2026-08-01) in
`01_cache_and_validate.py`; agreement is to machine precision (max |Δu_norm| =
4.4e-16 over 600 published events).  No arithmetic differs.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[5]
EXPAB = ROOT / "draft" / "SI" / "data" / "expAB"
OUT = EXPAB / "ar_null"
WORK = OUT / "work"
EXP_DIR = ROOT / "experiments" / "20260330_052703"
PUB_ULR = ROOT / "0511_ana" / "06_causal_attribution" / "06.0_main_regime_events_class4_ulr.csv"
PUB_EVENTS = ROOT / "0511_ana" / "06_causal_attribution" / "06.0_main_regime_events_class4.csv"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ulr66 = _load(ROOT / "0511_ana" / "06_causal_attribution" / "06.6_extract_ulr_decomposition.py", "pipeline_ulr66")
onset60 = _load(ROOT / "0511_ana" / "06_causal_attribution" / "06.0_generate_onset_events.py", "pipeline_onset60")
het = _load(EXPAB / "het_analysis.py", "pipeline_het")

from wq_causal.utils.constraints import get_dynamic_sparse_edges  # noqa: E402

ClusterBoot = het.ClusterBoot
verdict = het.verdict
B_BOOT = het.B
SEED_BOOT = het.SEED

# ---- event definition, exactly the published one (06.0, threshold 4) -------
THRESHOLD = 4
G_CLEAN = 1
L_BAD_MIN = 2
RULE_VARS = ["DO", "IMN", "NH_N", "TP", "TN"]


def log(msg: str) -> None:
    print(f"[ar_null] {msg}", flush=True)


# ---------------------------------------------------------------------------
# class rules, verbatim from 06.0_generate_onset_events.py
# ---------------------------------------------------------------------------
def cls_leq(values: np.ndarray, thresholds) -> np.ndarray:
    out = np.full(values.shape, np.nan)
    valid = np.isfinite(values)
    if valid.any():
        out[valid] = np.searchsorted(np.asarray(thresholds, float), values[valid], side="left") + 1
    return out


def cls_geq(values: np.ndarray, thresholds_desc) -> np.ndarray:
    out = np.full(values.shape, np.nan)
    valid = np.isfinite(values)
    if valid.any():
        vv = values[valid]
        out[valid] = np.select([vv >= t for t in thresholds_desc], [1, 2, 3, 4, 5], default=6)
    return out


def variable_classes(vals: Dict[str, np.ndarray], is_lake: np.ndarray) -> Dict[str, np.ndarray]:
    """`vals[v]` is a (T, N) array of raw concentrations; `is_lake` is (N,)."""
    c = {}
    c["DO"] = cls_geq(vals["DO"], [7.5, 6.0, 5.0, 3.0, 2.0])
    c["IMN"] = cls_leq(vals["IMN"], [2.0, 4.0, 6.0, 10.0, 15.0])
    c["NH_N"] = cls_leq(vals["NH_N"], [0.15, 0.5, 1.0, 1.5, 2.0])
    tp_river = cls_leq(vals["TP"], [0.02, 0.1, 0.2, 0.3, 0.4])
    tp_lake = cls_leq(vals["TP"], [0.01, 0.025, 0.05, 0.1, 0.2])
    c["TP"] = np.where(is_lake[None, :], tp_lake, tp_river)
    tn_lake = cls_leq(vals["TN"], [0.2, 0.5, 1.0, 1.5, 2.0])
    c["TN"] = np.where(is_lake[None, :], tn_lake, np.nan)
    return c


bridge_short_clean_gaps = onset60.bridge_short_clean_gaps
find_true_segments = onset60.find_true_segments


def identify_events(cls_stack: np.ndarray, present: np.ndarray) -> List[Tuple[int, int, np.ndarray]]:
    """Re-run the published regime segmentation on a (5, T, N) stack of variable
    classes.  `present` is (T, N) True where the section reports at that step.

    Returns a list of (station_col, onset_row_index, triggered_variable_indices),
    one entry per MAIN bad regime, exactly as `build_regime_outputs` would.
    The composite class is the worst of the applicable rule variables, which is the
    published derivation used by `run_blank_class_consequence.py` for rows whose
    stored class is absent; a synthetic series carries no disclosed class, so it is
    the only definition available and it is applied to both sides of the comparison
    wherever a like-for-like count is quoted.
    """
    import warnings
    T, N = present.shape
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        comp = np.nanmax(cls_stack, axis=0)                     # (T, N)
    trig = np.nan_to_num(cls_stack, nan=0.0) >= THRESHOLD        # (5, T, N)
    out = []
    for n in range(N):
        keep = present[:, n] & np.isfinite(comp[:, n])
        if not keep.any():
            continue
        rows = np.flatnonzero(keep)
        bad = comp[rows, n] >= THRESHOLD
        merged = bridge_short_clean_gaps(bad, G_CLEAN)
        for a, b in find_true_segments(merged):
            idx = np.flatnonzero(bad[a:b])
            if idx.size == 0 or idx.size < L_BAD_MIN:
                continue
            onset = rows[a + int(idx[0])]
            hits = np.flatnonzero(trig[:, onset, n])
            out.append((n, int(onset), hits))
    return out


# ---------------------------------------------------------------------------
# pipeline objects
# ---------------------------------------------------------------------------
class Pipeline:
    """Frozen dataset + model + cached admissibility geometry."""

    def __init__(self, device: str = "cuda"):
        self.config, self.split_manifest, exp_dir = ulr66.load_experiment_state(exp_dir=str(EXP_DIR))
        self.exp_dir = Path(exp_dir or EXP_DIR)
        self.dataset = ulr66.build_full_dataset(self.config, self.split_manifest)
        self.proc = self.dataset.processor
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.model = ulr66.load_model(self.exp_dir, self.dataset, self.config, self.device)
        self.model.eval()

        self.O = int(self.config.o)
        self.TIN = int(self.config.t_in)
        self.HP = self.TIN - 1
        self.mask = (self.proc.wq_mask & self.proc.avail_tensor)          # (T, N) bool
        self.T, self.N = self.mask.shape
        self.station_ids = [int(s) for s in self.dataset.station_ids]
        self.var_names = list(self.config.target_variables)
        self.timestamps = list(self.proc.timestamps)
        self.tmean = self.proc.norm_params["target_mean"].numpy().astype(np.float64)
        self.tstd = self.proc.norm_params["target_std"].numpy().astype(np.float64)

        packed = np.packbits(self.mask.numpy(), axis=1)
        uniq, inv = np.unique(packed, axis=0, return_inverse=True)
        self.geo_id = np.asarray(inv).reshape(-1)                          # (T,) geometry index per timestep
        self.EI: List[torch.Tensor] = []
        self.LM: List[torch.Tensor] = []
        for g in range(len(uniq)):
            t0 = int(np.flatnonzero(self.geo_id == g)[0])
            ei, lm = get_dynamic_sparse_edges(
                self.model.topology_matrix, self.mask[t0].to(self.device),
                self.model.distance_matrix, self.model.velocity_matrix,
                self.config.delta_t, self.config.k_max)
            self.EI.append(ei)
            self.LM.append(lm.float())
        log(f"geometry cache: {len(uniq)} distinct masks over {self.T} steps")

        self.mask_dev = self.mask.to(self.device)
        self.tf_dev = self.proc.time_feat_tensor.float().to(self.device)
        with torch.no_grad():
            self.geo_emb = self.model.geo_embedding_mlp(self.proc.geo_embeddings.float().to(self.device))
            self.id_emb = self.model.id_embedding(torch.arange(self.N, device=self.device))
        self.K = int(self.config.k_max) + 1
        with torch.no_grad():
            self.psi_full = self.model.Z_psi_h.detach().reshape(-1)[:self.O].clone()

    # -- the frozen forward, stopped before the predictor -------------------
    def fast_forward(self, sample_idx: int, wq_window: torch.Tensor) -> torch.Tensor:
        """`wq_window` (R, TIN, N, O) normalised values on device.  Returns
        B_edge (R, E, K) at history position TIN-1."""
        s, e = sample_idx, sample_idx + self.TIN
        R = wq_window.shape[0]
        m = self.model
        csl = m.csl
        with torch.no_grad():
            masks_h = self.mask_dev[s:e].unsqueeze(0).expand(R, -1, -1)
            hcov = self.proc.weather_tensor[s:e].float().to(self.device).unsqueeze(0).expand(R, -1, -1, -1)
            te = m.time_embedding_mlp(self.tf_dev[s:e]).unsqueeze(1).expand(-1, self.N, -1)
            te = te.unsqueeze(0).expand(R, -1, -1, -1)
            geo_h = self.geo_emb.unsqueeze(0).unsqueeze(0).expand(R, self.TIN, -1, -1)
            id_h = self.id_emb.unsqueeze(0).unsqueeze(0).expand(R, self.TIN, -1, -1)
            Z_h = torch.cat([wq_window, hcov, geo_h, id_h, te], dim=-1)
            mexp = masks_h.unsqueeze(-1).type_as(Z_h)
            Z_h = Z_h * mexp + m.Z_psi_h.expand(R, self.TIN, self.N, -1) * (1 - mexp)
            gids = self.geo_id[s:e]
            eis = [self.EI[g] for g in gids]
            x = csl.input_proj(Z_h)
            x_attn, attn_w = csl.attention(x, eis)
            x = csl.layer_norm(x + x_attn)
            x_gru = csl.temporal_gru(x)
            tt = self.HP
            ei, lm = self.EI[gids[tt]], self.LM[gids[tt]]
            src, dst = ei[0], ei[1]
            xg = x_gru[:, tt, :, :]
            xf = csl.fusion(torch.cat([csl.graph_conv_j(xg, ei), csl.graph_conv_c(xg, ei)], dim=-1))
            xi, xjf = xf[:, dst, :], xf[:, src, :]
            ap = attn_w[tt] * lm.unsqueeze(0)
            logits = csl.causal_head(torch.cat([xi, xjf, xi - xjf, xi * xjf, ap], dim=-1))
            B_edge = (logits > 0).float() * lm.unsqueeze(0)
            sl = (src == dst)
            if sl.any():
                B_edge[:, sl, 0] = 0.0
        return B_edge

    # -- Methods eq. (8)-(9) at history position TIN-1, given B_edge --------
    def decompose(self, sample_idx: int, wq_window: torch.Tensor, B_edge: torch.Tensor,
                  wq_window_local: torch.Tensor = None, psi: torch.Tensor = None):
        """Returns (u, l, y), each (R, N, O).

        `wq_window` supplies the values the UPSTREAM average reads.
        `wq_window_local` supplies the section's own series for L and Y; when it is
        None the same window supplies both (the ordinary case).  Splitting them is
        what the upstream-only arm needs, and it changes no arithmetic: equation (9)
        reads only source sections and equation (8) reads only the section itself.

        `psi` is the model's learned absent-node placeholder `Z_psi_h`, restricted to
        the target-variable channels.  The published extractor reads L off `Z_h`,
        which substitutes that placeholder wherever a node is absent, so a section
        that is absent at t-1 and present at t carries the placeholder rather than
        zero.  It affects 1 of 2,000 sampled published events and is reproduced here
        rather than approximated.  Y is read off `targets_h`, which is not blended.
        """
        s, e = sample_idx, sample_idx + self.TIN
        R = wq_window.shape[0]
        O = int(wq_window.shape[-1])
        tt = self.HP
        g = self.geo_id[s + tt]
        ei = self.EI[g]
        src, dst = ei[0], ei[1]
        loc = wq_window if wq_window_local is None else wq_window_local
        with torch.no_grad():
            masks_h = self.mask_dev[s:e].unsqueeze(0).expand(R, -1, -1)
            if psi is None:
                psi = self.psi_full[:O]
            mm = self.mask_dev[s:e].unsqueeze(0).unsqueeze(-1).float()      # (1,TIN,N,1)
            xh_up = wq_window * mm + psi.view(1, 1, 1, -1) * (1 - mm)
            xh_loc = loc * mm + psi.view(1, 1, 1, -1) * (1 - mm)
            k_valid = min(self.K, tt + 1)
            ks = torch.arange(0, k_valid, device=self.device, dtype=torch.long)
            t_src = (tt - ks).to(torch.long)
            x_source = xh_up.index_select(1, t_src)[:, :, src, :]
            b_sub = B_edge.index_select(2, ks).permute(0, 2, 1).unsqueeze(-1)
            src_valid = masks_h.index_select(1, t_src)[:, :, src].float().unsqueeze(-1)
            message = (b_sub * x_source * src_valid).sum(dim=1)
            w_message = (b_sub * src_valid).sum(dim=1)
            x_causal = torch.zeros(R, self.N, O, device=self.device).scatter_add(
                1, dst.view(1, -1, 1).expand(R, -1, O), message)
            w_sum = torch.zeros(R, self.N, 1, device=self.device).scatter_add(
                1, dst.view(1, -1, 1).expand(R, -1, 1), w_message)
            mask_t = masks_h[:, tt, :].unsqueeze(-1).float()
            u = (x_causal / (w_sum + 1e-8)) * mask_t
            l = xh_loc[:, tt - 1, :, :] * mask_t
            y = loc[:, tt, :, :]
        return u, l, y


# ---------------------------------------------------------------------------
# shares, verbatim from 06.6 extract_event_ulr_from_precomputed / eq. (11)
# ---------------------------------------------------------------------------
def shares(u: np.ndarray, l: np.ndarray, y: np.ndarray):
    """Vectorised form of the published per-event block.  Returns
    (u_share_pos, l_share_pos, r_share_pos, dominant_code) with
    dominant_code 0=upstream 1=local 2=residual 3=uncertain."""
    r = y - u - l
    d = np.where(np.abs(y) > 1e-8, np.where(y >= 0, 1.0, -1.0), 1.0)
    ud, ld, rd = d * u, d * l, d * r
    up, lp, rp = np.maximum(ud, 0.0), np.maximum(ld, 0.0), np.maximum(rd, 0.0)
    tot = up + lp + rp
    ok = tot > 0
    us = np.where(ok, up / np.where(ok, tot, 1.0), 0.0)
    ls = np.where(ok, lp / np.where(ok, tot, 1.0), 0.0)
    rs = np.where(ok, rp / np.where(ok, tot, 1.0), 0.0)
    stack = np.stack([up, lp, rp], axis=0)
    dom = np.argmax(stack, axis=0).astype(np.int8)
    dom = np.where(stack.max(axis=0) <= 0, 3, dom).astype(np.int8)
    return us, ls, rs, dom


# ---------------------------------------------------------------------------
# AR surrogates
# ---------------------------------------------------------------------------
def gap_aware_acf(z: np.ndarray, present: np.ndarray, max_lag: int) -> np.ndarray:
    """Lag-k autocorrelation using only pairs whose two members are both observed
    and exactly k steps apart.  Returns (max_lag+1,) with rho[0] = 1."""
    zz = np.where(present, z, np.nan)
    out = np.ones(max_lag + 1, dtype=np.float64)
    m = np.nanmean(zz)
    v = np.nanvar(zz)
    if not np.isfinite(v) or v <= 0:
        return np.full(max_lag + 1, np.nan)
    for k in range(1, max_lag + 1):
        a, b = zz[:-k], zz[k:]
        ok = np.isfinite(a) & np.isfinite(b)
        n = int(ok.sum())
        if n < 30:
            out[k] = np.nan
        else:
            out[k] = float(np.mean((a[ok] - m) * (b[ok] - m)) / v)
    return out


def yule_walker(rho: np.ndarray, p: int) -> np.ndarray:
    """Solve the Yule-Walker system for AR(p) coefficients from rho[0..p]."""
    R = np.array([[rho[abs(i - j)] for j in range(p)] for i in range(p)], dtype=np.float64)
    b = np.array([rho[k] for k in range(1, p + 1)], dtype=np.float64)
    try:
        phi = np.linalg.solve(R + 1e-10 * np.eye(p), b)
    except np.linalg.LinAlgError:
        phi = np.zeros(p)
        phi[0] = rho[1]
    return phi


def simulate_ar(phi: np.ndarray, mean: float, var: float, T: int, rng: np.random.Generator,
                burn: int = 500) -> np.ndarray:
    """Stationary AR(p) with the requested marginal mean and variance."""
    p = len(phi)
    if not np.all(np.abs(np.roots(np.r_[1.0, -phi])) < 1.0):
        phi = np.zeros(p)
        phi[0] = 0.0
    # theoretical unit-innovation variance of the AR(p)
    x = np.zeros(T + burn)
    e = rng.standard_normal(T + burn)
    for t in range(p, T + burn):
        x[t] = float(np.dot(phi, x[t - p:t][::-1])) + e[t]
    x = x[burn:]
    sd = x.std()
    if sd <= 0 or not np.isfinite(sd):
        x = rng.standard_normal(T)
        sd = x.std()
    return (x - x.mean()) / sd * np.sqrt(max(var, 0.0)) + mean
