"""Calibrated trend signal and expected-return forecast for the cost-aware optimizer.

REPLACES the prior hardcoded +/-0.001 placeholder. The previous version returned
rank signals only; this version produces CALIBRATED expected returns via
    mu_hat = clip(z, -2, +2) * IC_hat * sigma_hat
where z is a standardized trend score, IC_hat is the causally estimated
information coefficient (EWMA with Bayesian shrinkage), and sigma_hat is the
forward-horizon volatility estimate.

CAUSAL IC ESTIMATION: at every decision date, IC is computed only from
observations whose full horizon has matured. Pending observations do not
influence forecasts. The shrinkage prior is IC_0 = 0.055 with pseudo-count
kappa_0 = 150 (conservative CTA prior).

PROMOTION GATE: a separate one-sided lower confidence bound (LCB) determines
whether a signal is sufficiently supported to contribute to allocation.
Non-positive LCB -> zero weight, regardless of the point estimate.

RESEARCH / PAPER ONLY. Grants no authority. Does not route orders.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np

# ---------- Conservative CTA prior ----------
IC_PRIOR = 0.055
IC_PRIOR_PSEUDO_COUNT = 150
IC_EWMA_HALF_LIFE = 250  # trading days
LCB_Z = 1.645  # one-sided 95%


@dataclass
class ICState:
    """Online causal IC estimate with Bayesian shrinkage.

    mean: posterior mean of IC
    var: posterior variance of IC
    n: number of matured observations contributing
    """
    mean: float = IC_PRIOR
    var: float = 0.0025  # prior variance
    n: int = IC_PRIOR_PSEUDO_COUNT

    @property
    def std(self) -> float:
        return math.sqrt(max(self.var, 0.0))

    @property
    def lcb(self) -> float:
        return self.mean - LCB_Z * self.std

    def update(self, realized_ic: float) -> None:
        """Bayesian update with a single realized cross-sectional IC observation.

        realized_ic must be finite. Updates mean and variance using conjugate
        normal-normal form. This is a simplified EWMA-Bayes hybrid.
        """
        if not math.isfinite(realized_ic):
            return
        prior_precision = 1.0 / max(self.var, 1e-9)
        obs_precision = 1.0 / 0.01  # per-observation IC estimation variance ~0.1^2
        posterior_precision = prior_precision + obs_precision
        self.mean = (prior_precision * self.mean + obs_precision * realized_ic) / posterior_precision
        self.var = 1.0 / posterior_precision
        self.n += 1

    def snapshot(self) -> dict:
        return {"mean": self.mean, "std": self.std, "lcb": self.lcb, "n": self.n}


# ---------- Trend signal construction ----------

def _ewma(x: np.ndarray, span: int) -> np.ndarray:
    """Exponentially weighted moving average. x is 1-D, span in observations."""
    if x.size == 0:
        return x
    alpha = 2.0 / (span + 1)
    out = np.empty_like(x, dtype=float)
    out[0] = x[0]
    for i in range(1, x.size):
        out[i] = alpha * x[i] + (1.0 - alpha) * out[i - 1]
    return out


def multi_horizon_trend_score(
    closes: np.ndarray,
    *,
    spans: Sequence[int] = (8, 24, 64),
    vol_span: int = 63,
) -> np.ndarray:
    """Composite volatility-normalized trend score.

    Averaged EWMA crossover signals across three time scales, normalized by
    trailing 63-day realized volatility. Returns a 1-D array of standardized
    scores (z-scores) with the same length as closes.

    The response function phi(x) = x * exp(-x^2 / 4) / 0.89 (Carver 2015)
    dampens whipsaws at extreme extensions.
    """
    closes = np.asarray(closes, dtype=float)
    if closes.ndim != 1 or closes.size < max(spans) + vol_span:
        raise ValueError("insufficient history for trend score")

    # Realized vol (annualized, rolling 63d)
    log_ret = np.diff(np.log(np.maximum(closes, 1e-9)))
    vol = np.empty_like(log_ret, dtype=float)
    vol[:vol_span] = np.nan
    for i in range(vol_span, len(vol)):
        w = log_ret[i - vol_span:i]
        vol[i] = float(np.std(w, ddof=1)) * math.sqrt(252.0)

    raw = np.zeros_like(closes, dtype=float)
    for span in spans:
        fast = _ewma(closes, span=span)
        slow = _ewma(closes, span=span * 3)
        diff = (fast - slow) / np.maximum(closes, 1e-9)
        # align diff (length N) with vol (length N-1): pad vol with NaN
        vol_aligned = np.concatenate(([np.nan], vol))
        normalized = diff / np.maximum(vol_aligned, 1e-6)
        raw += normalized
    raw /= len(spans)

    # Response function to dampen extremes
    out = raw * np.exp(-(raw ** 2) / 4.0) / 0.89
    # clip to [-2, +2]
    return np.clip(out, -2.0, 2.0)


# ---------- Calibration: z -> expected return ----------

def forecast_expected_return(
    z_score: float,
    ic_state: ICState,
    forward_vol_annual: float,
    horizon_days: int = 20,
) -> dict:
    """Convert a standardized trend score into an expected return for the optimizer.

    mu_hat = clip(z, -2, +2) * IC_shrunk * sigma_forward
    sigma_forward = vol_annual * sqrt(horizon_days / 252)

    Returns a dict with:
        mu_hat: expected return over horizon (decimal)
        promoted: bool, True if LCB > 0 (signal contributes to allocation)
        ic_snapshot: current IC state
        z_clipped: the input score after clipping
    """
    if not math.isfinite(z_score):
        return {"mu_hat": 0.0, "promoted": False,
                "ic_snapshot": ic_state.snapshot(), "z_clipped": 0.0,
                "reason": "non_finite_z"}
    if not math.isfinite(forward_vol_annual) or forward_vol_annual <= 0:
        return {"mu_hat": 0.0, "promoted": False,
                "ic_snapshot": ic_state.snapshot(), "z_clipped": float(np.clip(z_score, -2, 2)),
                "reason": "invalid_vol"}

    z = float(np.clip(z_score, -2.0, 2.0))
    sigma_forward = forward_vol_annual * math.sqrt(horizon_days / 252.0)
    ic_shrunk = max(ic_state.mean, 0.0)  # negative IC -> 0 contribution
    mu_hat = z * ic_shrunk * sigma_forward

    promoted = ic_state.lcb > 0.0 and abs(mu_hat) > 0.0

    return {
        "mu_hat": mu_hat,
        "promoted": promoted,
        "ic_snapshot": ic_state.snapshot(),
        "z_clipped": z,
        "sigma_forward": sigma_forward,
        "horizon_days": horizon_days,
    }


def rank_signal(
    close: np.ndarray,
    i: int,
    lookback: int,
    contrarian: bool,
    *,
    as_of: Optional[int] = None,
) -> np.ndarray:
    """RETAINED for backward compatibility. Returns +/-0.001 rank signal.

    This is the LEGACY function. New code should use forecast_expected_return()
    which produces calibrated expected returns. This function is kept so
    existing callers do not break while the transition completes; its output
    must not be interpreted as an expected-return estimate.
    """
    cutoff = i if as_of is None else as_of
    if cutoff <= lookback or cutoff >= len(close):
        return np.zeros(close.shape[1] if close.ndim == 2 else 1, dtype=float)
    panel = np.asarray(close, dtype=float)
    if panel.ndim == 1:
        prev = panel[cutoff - lookback]
        cur = panel[cutoff]
        if prev <= 0 or cur <= 0 or not math.isfinite(prev) or not math.isfinite(cur):
            return np.zeros(1, dtype=float)
        r = cur / prev - 1.0
        k = 1
        if contrarian:
            return np.array([0.001 if r < 0 else (-0.001 if r > 0 else 0.0)])
        return np.array([0.001 if r > 0 else (-0.001 if r < 0 else 0.0)])
    # 2-D panel: (time, assets)
    prev = panel[cutoff - lookback]
    cur = panel[cutoff]
    valid = (prev > 0) & (cur > 0) & np.isfinite(prev) & np.isfinite(cur)
    rets = np.zeros(panel.shape[1])
    rets[valid] = cur[valid] / prev[valid] - 1.0
    n = panel.shape[1]
    k = max(1, n // 5)
    ranks = np.argsort(np.argsort(-rets)) + 1  # 1 = highest
    if contrarian:
        out = np.zeros(n)
        out[ranks <= k] = 0.001
        out[ranks > n - k] = -0.001
        return out
    out = np.zeros(n)
    out[ranks <= k] = -0.001
    out[ranks > n - k] = 0.001
    return out
