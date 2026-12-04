"""Calibrated trend signal and expected-return forecast. ADDITIVE.

Does NOT modify research/signals.py. The existing signals.py returns ±0.001
rank placeholders used by run_simulation and Phase 1 strategies. This module
provides calibrated expected returns for the cost-aware optimizer via:

    mu_hat = clip(z, -2, +2) * IC_shrunk * sigma_forward

where z is a standardized multi-horizon trend score, IC_shrunk is the
causally estimated information coefficient with Bayesian shrinkage, and
sigma_forward is the forward-horizon volatility estimate.

PROMOTION GATE: a one-sided lower confidence bound (LCB) determines whether
a signal contributes to allocation. Non-positive LCB -> zero weight.

RESEARCH / PAPER ONLY. Grants no authority. Does not route orders.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

# Conservative CTA prior (fixed, not tuned)
IC_PRIOR = 0.055
IC_PRIOR_PSEUDO_COUNT = 150
LCB_Z = 1.645  # one-sided 95%


@dataclass
class ICState:
    """Online causal IC estimate with Bayesian shrinkage."""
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
        """Bayesian update with a single realized cross-sectional IC observation."""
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


def _ewma(x: np.ndarray, span: int) -> np.ndarray:
    """Exponentially weighted moving average."""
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
    trailing realized volatility. Response function dampens extremes.
    Returns standardized scores clipped to [-2, +2].
    """
    closes = np.asarray(closes, dtype=float)
    if closes.ndim != 1 or closes.size < max(spans) + vol_span:
        raise ValueError("insufficient history for trend score")

    log_ret = np.diff(np.log(np.maximum(closes, 1e-9)))
    vol = np.full(len(closes), np.nan)
    for i in range(vol_span, len(log_ret)):
        w = log_ret[i - vol_span:i]
        vol[i + 1] = float(np.std(w, ddof=1)) * math.sqrt(252.0)

    raw = np.zeros_like(closes, dtype=float)
    for span in spans:
        fast = _ewma(closes, span=span)
        slow = _ewma(closes, span=span * 3)
        diff = (fast - slow) / np.maximum(closes, 1e-9)
        normalized = diff / np.maximum(vol, 1e-6)
        raw += normalized
    raw /= len(spans)

    # Carver (2015) response function
    out = raw * np.exp(-(raw ** 2) / 4.0) / 0.89
    return np.clip(out, -2.0, 2.0)


def forecast_expected_return(
    z_score: float,
    ic_state: ICState,
    forward_vol_annual: float,
    horizon_days: int = 20,
) -> dict:
    """Convert a standardized trend score into an expected return for the optimizer.

    mu_hat = clip(z, -2, +2) * max(IC_shrunk, 0) * sigma_forward
    promoted = IC LCB > 0 AND |mu_hat| > 0
    """
    if not math.isfinite(z_score):
        return {"mu_hat": 0.0, "promoted": False,
                "ic_snapshot": ic_state.snapshot(), "z_clipped": 0.0,
                "reason": "non_finite_z"}
    if not math.isfinite(forward_vol_annual) or forward_vol_annual <= 0:
        return {"mu_hat": 0.0, "promoted": False,
                "ic_snapshot": ic_state.snapshot(),
                "z_clipped": float(np.clip(z_score, -2, 2)),
                "reason": "invalid_vol"}

    z = float(np.clip(z_score, -2.0, 2.0))
    sigma_forward = forward_vol_annual * math.sqrt(horizon_days / 252.0)
    ic_shrunk = max(ic_state.mean, 0.0)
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
