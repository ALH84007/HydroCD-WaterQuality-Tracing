r"""Surrogate generators for the autocorrelation null.

Three generators.  All three share the three properties the pre-registration
demands: the same length, the same missingness pattern, and no coupling between
sections of any kind - every section-variable series is drawn from its own
independent noise, so any local dominance that survives can only come from
autocorrelation.  They differ only in how much of the observed autocorrelation they
carry.

  AR1   Gaussian AR(1) matched on the section-variable's mean, variance and lag-1
        autocorrelation.  This is the letter of the pre-registration.  Step 2 shows
        it is NOT an adequate description of these series: at lag 42, the model's
        own maximum admissible lag, the median empirical autocorrelation is 0.595
        against 0.051 under AR(1), and 92.9% of the 17,229 series depart from the
        AR(1) prediction by more than 0.05.  It is carried and reported; it is not
        relied on, exactly as trap 1 of the pre-registration requires.

  ARp   Gaussian AR(p), p selected per series by AIC over orders 1..48 four-hour
        steps, matched on the first p autocorrelations and on the marginal variance.

  AAFT  Amplitude-adjusted Fourier-transform surrogate: the Fourier phases are
        randomised and the result is remapped to the observed marginal by rank, so
        the whole autocorrelation function and the whole marginal distribution are
        preserved and only the phase - which is what carries coupling to other
        sections and any deterministic timing - is destroyed.

Gaps.  The AAFT needs a complete series, so gaps are filled by linear interpolation
before the transform and the observed mask is re-applied afterwards.  The record is
94.11% complete, so this touches a small minority of steps.  The AR arms are
simulated on the complete grid and then masked, which is the same convention.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter
from scipy.special import ndtri


# --------------------------------------------------------------------------
# reference (single-series) implementations - used to validate the batched ones
# --------------------------------------------------------------------------
def ar_surrogate(phi: np.ndarray, mean: float, var: float, T: int,
                 rng: np.random.Generator, burn: int = 600) -> np.ndarray:
    p = int(len(phi))
    if p == 0 or var <= 0:
        return np.full(T, mean, dtype=np.float64)
    a = np.r_[1.0, -np.asarray(phi, dtype=np.float64)]
    e = rng.standard_normal(T + burn)
    x = lfilter([1.0], a, e)[burn:]
    sd = x.std()
    if not np.isfinite(sd) or sd <= 0:
        x = rng.standard_normal(T)
        sd = x.std()
    return (x - x.mean()) / sd * np.sqrt(var) + mean


def aaft_surrogate(z: np.ndarray, present: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    T = z.shape[0]
    obs = np.flatnonzero(present)
    if obs.size < 32:
        return np.zeros(T)
    filled = np.interp(np.arange(T), obs, z[obs])
    n = filled.size
    g = np.sort(rng.standard_normal(n))
    y = g[np.argsort(np.argsort(filled))]
    F = np.fft.rfft(y)
    ph = rng.uniform(0, 2 * np.pi, F.size)
    ph[0] = 0.0
    if n % 2 == 0:
        ph[-1] = 0.0
    ys = np.fft.irfft(np.abs(F) * np.exp(1j * ph), n=n)
    return np.sort(filled)[np.argsort(np.argsort(ys))]


# --------------------------------------------------------------------------
# batched factory
# --------------------------------------------------------------------------
class SurrogateFactory:
    """Builds whole (T, N, V) surrogate fields.

    Series are flattened to K = N*V columns; every column is drawn from its own
    independent innovation stream, so no coupling of any kind is introduced.
    """

    BLOCK = 3000

    def __init__(self, z: np.ndarray, present: np.ndarray, params: dict,
                 var_cols: list[int]):
        self.T, self.N, _ = z.shape
        self.var_cols = list(var_cols)
        self.V = len(self.var_cols)
        self.present = present                              # (T, N) bool
        self.zsub = np.ascontiguousarray(z[:, :, self.var_cols])
        self.good = params["good"][:, self.var_cols].reshape(-1)          # (K,)
        self.mean = params["mean"][:, self.var_cols].reshape(-1)
        self.var = params["var"][:, self.var_cols].reshape(-1)
        self.phi1 = params["phi1"][:, self.var_cols].reshape(-1)
        self.pord = params["pord"][:, self.var_cols].reshape(-1).astype(int)
        self.phip = params["phip"][:, self.var_cols, :].reshape(-1, params["phip"].shape[-1])
        self.K = self.N * self.V
        self._aaft_ready = False

    # ---- AR(p) by direct recursion, all series at once --------------------
    def _ar_field(self, orders: np.ndarray, phis: np.ndarray, rng: np.random.Generator,
                  burn: int = 600) -> np.ndarray:
        T, K = self.T, self.K
        out = np.zeros((T, K), dtype=np.float32)
        P = int(orders.max()) if orders.size else 1
        P = max(P, 1)
        for a in range(0, K, self.BLOCK):
            b = min(a + self.BLOCK, K)
            kk = b - a
            ph = np.zeros((kk, P))
            for c in range(kk):
                p = int(orders[a + c])
                ph[c, :p] = phis[a + c, :p]
            X = np.zeros((T + burn, kk))
            X[:P] = rng.standard_normal((P, kk))
            E = rng.standard_normal((T + burn, kk))
            phT = ph.T.copy()                                  # (P, kk)
            for t in range(P, T + burn):
                X[t] = np.einsum('pk,pk->k', phT, X[t - P:t][::-1]) + E[t]
            X = X[burn:]
            sd = X.std(axis=0)
            sd = np.where((sd > 0) & np.isfinite(sd), sd, 1.0)
            X = (X - X.mean(axis=0)) / sd
            X = X * np.sqrt(np.maximum(self.var[a:b], 0.0)) + self.mean[a:b]
            X[:, ~self.good[a:b]] = 0.0
            out[:, a:b] = X.astype(np.float32)
        return out

    # ---- AAFT ------------------------------------------------------------
    def _prepare_aaft(self) -> None:
        T, K = self.T, self.K
        filled = np.zeros((T, K), dtype=np.float64)
        tt = np.arange(T)
        for i in range(self.N):
            obs = np.flatnonzero(self.present[:, i])
            if obs.size < 32:
                continue
            for v in range(self.V):
                col = i * self.V + v
                if not self.good[col]:
                    continue
                filled[:, col] = np.interp(tt, obs, self.zsub[obs, i, v])
        self.src_sorted = np.sort(filled, axis=0).astype(np.float32)
        # a fixed Gaussian order-statistic template, so the Gaussian copy of the
        # observed series is deterministic and only the phases are random
        g = ndtri((np.arange(T) + 0.5) / T)
        rank = np.argsort(np.argsort(filled, axis=0), axis=0)
        y = g[rank]
        self.absF = np.abs(np.fft.rfft(y, axis=0)).astype(np.float32)
        self._aaft_ready = True

    def _aaft_field(self, rng: np.random.Generator) -> np.ndarray:
        if not self._aaft_ready:
            self._prepare_aaft()
        T, K = self.T, self.K
        F = self.absF.shape[0]
        out = np.zeros((T, K), dtype=np.float32)
        for a in range(0, K, self.BLOCK):
            b = min(a + self.BLOCK, K)
            ph = rng.uniform(0, 2 * np.pi, (F, b - a))
            ph[0] = 0.0
            if T % 2 == 0:
                ph[-1] = 0.0
            ys = np.fft.irfft(self.absF[:, a:b] * np.exp(1j * ph), n=T, axis=0)
            rank = np.argsort(np.argsort(ys, axis=0), axis=0)
            out[:, a:b] = np.take_along_axis(self.src_sorted[:, a:b], rank, axis=0)
        out[:, ~self.good] = 0.0
        return out

    # ---- public ----------------------------------------------------------
    def draw(self, kind: str, rng: np.random.Generator) -> np.ndarray:
        if kind == "AR1":
            flat = self._ar_field(np.ones(self.K, dtype=int), self.phi1[:, None], rng)
        elif kind == "ARp":
            flat = self._ar_field(self.pord, self.phip, rng)
        elif kind == "AAFT":
            flat = self._aaft_field(rng)
        else:
            raise ValueError(kind)
        field = flat.reshape(self.T, self.N, self.V)
        field *= self.present[:, :, None].astype(np.float32)
        return field
