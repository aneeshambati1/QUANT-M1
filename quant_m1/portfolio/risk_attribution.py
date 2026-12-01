"""Euler risk attribution: marginal and component contributions (DIAGNOSTIC).

Answers "where is portfolio risk coming from?", not "is this trade worth it?"
(the latter is portfolio.cost_model). Both are advisory; neither grants
authority and neither can override the Risk Kernel.

METHOD
  For a positively homogeneous degree-1 risk measure rho, Euler's theorem gives
  exact additivity: sum_i RC_i = rho(portfolio), with RC_i = w_i * d rho / d w_i.

  Volatility:  sigma(w) = sqrt(w' C w)
               MRC_i    = (C w)_i / sigma
               RC_i     = w_i * (C w)_i / sigma

  Historical VaR/ES at level alpha on scenario losses L = -R w:
               VaR_alpha = empirical alpha-quantile of L
               ES_alpha  = mean of L in the tail beyond VaR
               MRC_i     = -E[ R_i | tail ]   (ES component; coherent)
               RC_i      = w_i * MRC_i

  ES components are used for tail attribution because ES is coherent
  (Acerbi-Tasche) and its Euler decomposition is well defined; VaR alone is not
  subadditive and its naive decomposition can mislead.

HONEST LIMITS (stated, not hidden)
  - Scenario-based tail estimates need MANY independent stress observations.
    With few effective regimes the tail is poorly identified. This module
    reports n_scenarios and n_tail and marks tail_estimates_reliable=False when
    the tail sample is below a caller-declared floor. It never fabricates
    scenarios and never silently substitutes a Gaussian assumption.
  - Linear correlation/covariance does NOT capture tail dependence. A stressed
    covariance (portfolio.stress) can be supplied, but PSD-safety is a
    mathematical property, not evidence of true co-crash behaviour.
  - Weights must be long-only and gross<=1, matching the rest of the system.

REUSES existing verified helpers from portfolio.stress (no duplication).

RESEARCH / PAPER ONLY. Grants no authority. Routes no orders.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .stress import _validate_cov, nearest_psd


def _check_weights(weights, n: int, tol: float = 1e-9) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    if w.shape != (n,):
        raise ValueError(f"weights must be ({n},), got {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError("weights must be finite")
    if np.any(w < -tol):
        raise ValueError("weights must be long-only")
    if float(w.sum()) > 1.0 + tol:
        raise ValueError("gross exposure must be <= 1")
    return np.clip(w, 0.0, None)


@dataclass(frozen=True)
class VolAttribution:
    """Euler volatility attribution. Components sum to total volatility."""
    symbols: tuple
    weights: tuple
    total_vol: float
    marginal: tuple
    component: tuple
    component_pct: tuple
    additive_error: float
    grants_authority: bool = False

    def as_dict(self) -> dict:
        return {
            "symbols": list(self.symbols),
            "weights": [float(x) for x in self.weights],
            "total_vol": self.total_vol,
            "marginal": [float(x) for x in self.marginal],
            "component": [float(x) for x in self.component],
            "component_pct": [float(x) for x in self.component_pct],
            "additive_error": self.additive_error,
            "grants_authority": False,
        }


def volatility_attribution(
    symbols: Sequence[str],
    weights: Sequence[float],
    cov: np.ndarray,
    *,
    psd_floor: float = 1e-12,
) -> VolAttribution:
    """Marginal/component contribution to portfolio volatility.

    A zero-volatility portfolio (all cash) returns zeros with additive_error 0
    rather than dividing by zero. Covariance is symmetrized and PSD-floored via
    the existing verified helper.
    """
    syms = tuple(symbols)
    n = len(syms)
    if n < 1:
        raise ValueError("symbols must be non-empty")
    if len(set(syms)) != n:
        raise ValueError("duplicate symbols")
    C = _validate_cov(cov)
    if C.shape != (n, n):
        raise ValueError(f"cov must be ({n},{n}), got {C.shape}")
    w = _check_weights(weights, n)

    C = nearest_psd(0.5 * (C + C.T), floor=psd_floor)
    Cw = C @ w
    var = float(w @ Cw)
    if var <= 0.0:
        zeros = tuple(0.0 for _ in range(n))
        return VolAttribution(syms, tuple(float(x) for x in w), 0.0,
                              zeros, zeros, zeros, 0.0)

    total = math.sqrt(var)
    mrc = Cw / total
    rc = w * mrc
    err = abs(float(rc.sum()) - total)
    pct = tuple(float(x / total) for x in rc)
    return VolAttribution(
        symbols=syms, weights=tuple(float(x) for x in w),
        total_vol=float(total),
        marginal=tuple(float(x) for x in mrc),
        component=tuple(float(x) for x in rc),
        component_pct=pct, additive_error=float(err))


@dataclass(frozen=True)
class TailAttribution:
    """Scenario-based VaR/ES with Euler ES components. Diagnostic only."""
    symbols: tuple
    alpha: float
    n_scenarios: int
    n_tail: int
    var_loss: Optional[float]
    es_loss: Optional[float]
    es_component: tuple
    es_component_pct: tuple
    additive_error: Optional[float]
    tail_estimates_reliable: bool
    reasons: tuple
    grants_authority: bool = False

    def as_dict(self) -> dict:
        return {
            "symbols": list(self.symbols),
            "alpha": self.alpha,
            "n_scenarios": self.n_scenarios,
            "n_tail": self.n_tail,
            "var_loss": self.var_loss,
            "es_loss": self.es_loss,
            "es_component": [float(x) for x in self.es_component],
            "es_component_pct": [float(x) for x in self.es_component_pct],
            "additive_error": self.additive_error,
            "tail_estimates_reliable": self.tail_estimates_reliable,
            "reasons": list(self.reasons),
            "grants_authority": False,
        }


def tail_attribution(
    symbols: Sequence[str],
    weights: Sequence[float],
    scenario_returns: np.ndarray,
    *,
    alpha: float = 0.95,
    min_tail_obs: int = 20,
) -> TailAttribution:
    """Historical VaR/ES and Euler ES components from REAL scenarios.

    scenario_returns is (n_scenarios, n_assets) of realized/simulated returns.
    Losses are L = -R w. No scenarios are generated here; fabricating tail
    observations on close-only data is prohibited.

    Fails closed (var/es None, reliable=False) when the tail sample is smaller
    than min_tail_obs, which the caller must pre-register. Components are still
    reported when computable, but flagged unreliable.
    """
    syms = tuple(symbols)
    n = len(syms)
    if n < 1:
        raise ValueError("symbols must be non-empty")
    if len(set(syms)) != n:
        raise ValueError("duplicate symbols")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0,1)")
    if isinstance(min_tail_obs, bool) or not isinstance(min_tail_obs, int) or min_tail_obs < 1:
        raise ValueError("min_tail_obs must be an integer >= 1")

    R = np.asarray(scenario_returns, dtype=float)
    if R.ndim != 2 or R.shape[1] != n:
        raise ValueError(f"scenario_returns must be (T,{n})")
    if not np.all(np.isfinite(R)):
        raise ValueError("scenario_returns must be finite")
    w = _check_weights(weights, n)
    T = R.shape[0]
    zeros = tuple(0.0 for _ in range(n))

    if T < 2:
        return TailAttribution(syms, float(alpha), T, 0, None, None,
                               zeros, zeros, None, False,
                               ("insufficient_scenarios",))

    losses = -(R @ w)
    var_q = float(np.quantile(losses, alpha))
    tail_mask = losses >= var_q
    n_tail = int(tail_mask.sum())
    reasons: list[str] = []

    if n_tail < 1:
        return TailAttribution(syms, float(alpha), T, 0, var_q, None,
                               zeros, zeros, None, False,
                               ("empty_tail",))

    tail_losses = losses[tail_mask]
    es = float(tail_losses.mean())
    # Euler ES component: w_i * (-E[R_i | tail])
    cond_mean = R[tail_mask].mean(axis=0)
    rc = w * (-cond_mean)
    err = abs(float(rc.sum()) - es)

    reliable = n_tail >= min_tail_obs
    if not reliable:
        reasons.append(f"tail_sample_below_floor:{n_tail}<{min_tail_obs}")
    if float(np.std(losses)) <= 0.0:
        reasons.append("degenerate_scenarios")
        reliable = False

    pct = tuple(float(x / es) for x in rc) if es > 0 else zeros
    return TailAttribution(
        symbols=syms, alpha=float(alpha), n_scenarios=T, n_tail=n_tail,
        var_loss=var_q, es_loss=es,
        es_component=tuple(float(x) for x in rc),
        es_component_pct=pct, additive_error=float(err),
        tail_estimates_reliable=bool(reliable), reasons=tuple(reasons))


def concentration_report(
    vol: VolAttribution, *, max_component_pct: float,
) -> dict:
    """Flag hidden concentration by RISK share, not by notional weight.

    A small notional weight can dominate risk. Thresholds are caller-supplied
    and must be pre-registered; there is no default that silently passes.
    """
    if not isinstance(vol, VolAttribution):
        raise ValueError("vol must be a VolAttribution")
    if not math.isfinite(max_component_pct) or not (0.0 < max_component_pct <= 1.0):
        raise ValueError("max_component_pct must be in (0,1]")
    breaches = [
        {"symbol": s, "risk_share": p, "notional_weight": w}
        for s, p, w in zip(vol.symbols, vol.component_pct, vol.weights)
        if p > max_component_pct
    ]
    return {
        "max_component_pct": float(max_component_pct),
        "n_breaches": len(breaches),
        "breaches": breaches,
        "concentrated": bool(breaches),
        "grants_authority": False,
        "permits_new_risk": False,
    }
