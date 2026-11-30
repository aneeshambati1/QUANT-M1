"""Tier-0 coarse negative falsification for T1-proxy and T4 (protocol §4/§10).

PURPOSE: prune obviously-dead close-to-close ideas cheaply. NOT confirmation.
Every output is labelled PROVISIONAL_EXPLORATORY. Tier-0 can never graduate a
strategy. Uses purged walk-forward + stationary block bootstrap + 1x/2x cost
curve, and reports DSR/PBO as diagnostics (weak power on short samples).

Reuses existing helpers: cscv.purge_embargo, dsr.deflated_sharpe, pbo.pbo_cscv.
Costs are per ONE-WAY leg (base 10bp => 20bp round-trip), computed from ACTUAL
position changes (turnover), not a fixed assumed drag. Hurdle is net incremental
utility vs an equal-weight Core-only counterfactual after own costs.

Methodology repairs:
  - T1 activation is CONDITIONAL on a frozen low-volatility uptrend state.
  - T4 activation uses a volatility-state trigger (realized-vol percentile),
    not correlation alone.
  - Costs derive from actual daily turnover of the weight path.
  - PBO is computed across genuine strategy CANDIDATES (conditional vs
    unconditional variants), never across cost scenarios.

Diagnostic-integrity repairs:
  - DSR is NOT computed unless the caller DECLARES the cumulative trial count.
    An undeclared count yields dsr={"valid": False, ...} and
    diagnostics_complete=False, never an under-deflated number.
  - A PBO failure is surfaced (pbo_status/pbo_error), never silently dropped.
  Because this tool never grants authority, incomplete diagnostics cannot
  authorize anything; they are marked so a reader cannot mistake them for a pass.

RESEARCH / PAPER ONLY. Grants no authority. Routes no orders.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .cscv import purge_embargo
from .dsr import deflated_sharpe
from .pbo import pbo_cscv

TRADING_DAYS = 252
LABEL = "PROVISIONAL_EXPLORATORY"

def _sharpe_ann(r: np.ndarray) -> float:
    r = np.asarray(r, dtype=float)
    if len(r) < 2:
        return 0.0
    s = r.std(ddof=1)
    return float(r.mean() / s * math.sqrt(TRADING_DAYS)) if s > 1e-12 else 0.0

def stationary_bootstrap_ci(r: np.ndarray, *, n_boot: int = 2000,
                            mean_block: float = 10.0, alpha: float = 0.10,
                            seed: int = 0) -> tuple[float, float]:
    """Politis-Romano stationary bootstrap CI for the annualized Sharpe.

    Geometric block lengths (mean_block) preserve short-range dependence.
    Returns (lower, upper) at (alpha/2, 1-alpha/2).
    """
    r = np.asarray(r, dtype=float)
    n = len(r)
    if n < 3:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    p = 1.0 / max(mean_block, 1.0)
    stats = []
    for _ in range(n_boot):
        idx = np.empty(n, dtype=int)
        i = rng.integers(0, n)
        for t in range(n):
            idx[t] = i
            if rng.random() < p:
                i = rng.integers(0, n)
            else:
                i = (i + 1) % n
        stats.append(_sharpe_ann(r[idx]))
    lo = float(np.quantile(stats, alpha / 2))
    hi = float(np.quantile(stats, 1 - alpha / 2))
    return lo, hi

def purged_walk_forward(n_obs: int, n_folds: int, horizon: int,
                        embargo: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Anchored expanding train / contiguous test folds with purge + embargo."""
    if n_folds < 2:
        raise ValueError("n_folds >= 2")
    boundaries = np.linspace(0, n_obs, n_folds + 1, dtype=int)
    folds = []
    for k in range(1, n_folds):
        train = np.arange(0, boundaries[k])
        test = np.arange(boundaries[k], boundaries[k + 1])
        train, test = purge_embargo(train, test, horizon, embargo)
        if len(train) >= 2 and len(test) >= 2:
            folds.append((train, test))
    return folds

@dataclass
class FalsificationReport:
    hypothesis: str
    label: str
    n_obs: int
    fold_sharpes_net: list
    pooled_sharpe_net: float
    bootstrap_ci_net: tuple
    cost_curve: dict
    dsr: dict
    pbo: Optional[dict]
    verdict: str
    core_counterfactual_sharpe: float = 0.0
    incremental_sharpe_net: float = 0.0
    n_trials_declared: Optional[int] = None
    pbo_status: str = "not_computed"
    pbo_error: Optional[str] = None
    diagnostics_complete: bool = False
    grants_authority: bool = False

    def as_dict(self) -> dict:
        return {
            "hypothesis": self.hypothesis, "label": self.label,
            "n_obs": self.n_obs, "fold_sharpes_net": self.fold_sharpes_net,
            "pooled_sharpe_net": self.pooled_sharpe_net,
            "bootstrap_ci_net": list(self.bootstrap_ci_net),
            "cost_curve": self.cost_curve, "dsr": self.dsr,
            "pbo": self.pbo, "verdict": self.verdict,
            "core_counterfactual_sharpe": self.core_counterfactual_sharpe,
            "incremental_sharpe_net": self.incremental_sharpe_net,
            "n_trials_declared": self.n_trials_declared,
            "pbo_status": self.pbo_status,
            "pbo_error": self.pbo_error,
            "diagnostics_complete": self.diagnostics_complete,
            "grants_authority": False,
        }

def _weight_path_returns(c: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Daily return series and daily one-way turnover from a causal weight path.

    weights[t] is the portfolio weight vector applied over t->t+1 (decided at t).
    Turnover at t = 0.5 * sum|w[t] - w[t-1]| (one-way fraction of NAV).
    """
    n, k = c.shape
    rets = np.zeros(n - 1)
    turnover = np.zeros(n - 1)
    prev = np.zeros(k)
    for t in range(n - 1):
        w = weights[t]
        rets[t] = float(w @ (c[t + 1] / c[t] - 1.0))
        turnover[t] = 0.5 * float(np.abs(w - prev).sum())
        prev = w
    return rets, turnover

def _t1_weights(close: pd.DataFrame, lookback: int = 21, top_frac: float = 0.2,
                hold: int = 5, conditional: bool = True) -> np.ndarray:
    """Causal top-quintile risk-adjusted momentum weights.

    conditional=True gates activation on a frozen low-volatility uptrend state:
    broad proxy above its 50-session mean AND realized vol below its trailing
    60th percentile. When inactive, weights are zero (cash).
    """
    c = close.to_numpy(dtype=float)
    n, k = c.shape
    vol = close.pct_change().rolling(lookback).std().to_numpy(dtype=float)
    mom = close.pct_change(lookback).to_numpy(dtype=float)
    proxy = c.mean(axis=1)
    sma = pd.Series(proxy).rolling(50).mean().to_numpy(dtype=float)
    rv = pd.Series(proxy).pct_change().rolling(lookback).std().to_numpy(dtype=float)
    rv_pct = pd.Series(rv).rolling(252, min_periods=60).rank(pct=True).to_numpy(dtype=float)
    weights = np.zeros((n, k))
    sel = np.zeros(k)
    for t in range(lookback, n - 1):
        active = True
        if conditional:
            active = (np.isfinite(sma[t]) and proxy[t] > sma[t]
                      and np.isfinite(rv_pct[t]) and rv_pct[t] < 0.60)
        if not active:
            sel = np.zeros(k)
        elif (t - lookback) % hold == 0:
            score = np.where(np.isfinite(vol[t]) & (vol[t] > 1e-12),
                             mom[t] / vol[t], -np.inf)
            m = max(1, int(k * top_frac))
            order = np.argsort(-score)[:m]
            sel = np.zeros(k)
            sel[order] = 1.0 / m
        weights[t] = sel
    return weights

def _t4_weights(close: pd.DataFrame, corr_window: int = 63, threshold: float = 0.75,
                defensive=("TLT", "GLD", "IEF"), vol_state: bool = True) -> np.ndarray:
    """Causal defensive rotation weights.

    vol_state=True adds a realized-volatility-percentile trigger: rotate to
    defensives only when correlation >= threshold AND realized vol percentile
    is elevated (>= 0.70). Otherwise hold the equity book.
    """
    c = close.to_numpy(dtype=float)
    cols = list(close.columns)
    n, k = c.shape
    daily = close.pct_change().to_numpy(dtype=float)
    proxy = c.mean(axis=1)
    rv = pd.Series(proxy).pct_change().rolling(21).std().to_numpy(dtype=float)
    rv_pct = pd.Series(rv).rolling(252, min_periods=60).rank(pct=True).to_numpy(dtype=float)
    def_idx = [cols.index(s) for s in defensive if s in cols]
    eq_idx = [i for i in range(k) if i not in def_idx] or list(range(k))
    weights = np.zeros((n, k))
    for t in range(corr_window, n - 1):
        win = daily[t - corr_window + 1:t + 1]
        win = win[np.all(np.isfinite(win), axis=1)]
        if len(win) < 2 or k < 2:
            avg_corr = 0.0
        else:
            corr = np.corrcoef(win, rowvar=False)
            avg_corr = float(np.mean(corr[~np.eye(k, dtype=bool)]))
        risk_off = avg_corr >= threshold
        if vol_state:
            risk_off = risk_off and np.isfinite(rv_pct[t]) and rv_pct[t] >= 0.70
        idx = def_idx if (risk_off and def_idx) else eq_idx
        w = np.zeros(k)
        w[idx] = 1.0 / len(idx)
        weights[t] = w
    return weights

def _core_weights(close: pd.DataFrame) -> np.ndarray:
    """Equal-weight Core-only counterfactual (fully invested, buy-and-hold)."""
    c = close.to_numpy(dtype=float)
    n, k = c.shape
    w = np.full(k, 1.0 / k)
    return np.tile(w, (n, 1))

def _net_returns(gross: np.ndarray, turnover: np.ndarray,
                 cost_bps_per_leg: float, multiplier: float) -> np.ndarray:
    """Subtract actual per-day cost = turnover * 2 legs * cost_bps * multiplier."""
    drag = turnover * 2.0 * (cost_bps_per_leg * multiplier) / 10_000.0
    return gross - drag

def falsify(hypothesis: str, close: pd.DataFrame, *,
            cost_bps_per_leg: float = 10.0, n_folds: int = 3,
            n_trials: Optional[int] = None, seed: int = 0) -> FalsificationReport:
    """Run coarse falsification for 'T1' or 'T4'. Never graduates.

    Hurdle: net incremental Sharpe vs an equal-weight Core-only counterfactual.
    PBO is computed across genuine candidates (conditional vs unconditional).

    n_trials is the CUMULATIVE search count. If omitted, DSR is NOT computed and
    diagnostics_complete=False — an undeclared count must never produce an
    under-deflated Sharpe statistic.
    """
    if n_trials is not None and (
        isinstance(n_trials, bool) or not isinstance(n_trials, int) or n_trials < 1
    ):
        raise ValueError("n_trials must be an integer >= 1 or None")

    if hypothesis == "T1":
        w_cond = _t1_weights(close, conditional=True)
        w_uncond = _t1_weights(close, conditional=False)
        horizon = 5
        start = 21
    elif hypothesis == "T4":
        w_cond = _t4_weights(close, vol_state=True)
        w_uncond = _t4_weights(close, vol_state=False)
        horizon = 10
        start = 63
    else:
        raise ValueError("hypothesis must be 'T1' or 'T4' for Tier-0 falsification")

    c = close.to_numpy(dtype=float)
    gross_c, turn_c = _weight_path_returns(c, w_cond)
    gross_u, turn_u = _weight_path_returns(c, w_uncond)
    core_gross, _ = _weight_path_returns(c, _core_weights(close))

    gross_c, turn_c = gross_c[start:], turn_c[start:]
    gross_u, turn_u = gross_u[start:], turn_u[start:]
    core_gross = core_gross[start:]
    n = len(gross_c)
    if n < 60:
        raise ValueError("insufficient observations for falsification")

    cost_curve = {}
    for mult in (1.0, 2.0):
        net = _net_returns(gross_c, turn_c, cost_bps_per_leg, mult)
        cost_curve[f"{mult:g}x"] = {
            "sharpe_net": _sharpe_ann(net),
            "mean_daily_net": float(net.mean()),
        }
    net_1x = _net_returns(gross_c, turn_c, cost_bps_per_leg, 1.0)
    core_sharpe = _sharpe_ann(core_gross)
    incremental = net_1x - core_gross

    folds = purged_walk_forward(n, n_folds, horizon, embargo=horizon)
    fold_sharpes = [_sharpe_ann(incremental[te]) for _, te in folds]
    ci = stationary_bootstrap_ci(incremental, mean_block=max(horizon, 10), seed=seed)

    skew = float(pd.Series(incremental).skew())
    kurt = float(pd.Series(incremental).kurtosis() + 3.0)
    if n_trials is None:
        dsr = {"valid": False, "reason": "n_trials_not_declared",
               "note": "Cumulative search count undeclared; DSR withheld."}
    else:
        dsr = deflated_sharpe(_sharpe_ann(incremental), n_obs=n, n_trials=n_trials,
                              skew=skew, kurtosis_raw=kurt)
        dsr = {"valid": True, **dsr}

    # PBO across genuine strategy candidates. Failures are SURFACED, not dropped.
    pbo = None
    pbo_status = "not_computed"
    pbo_error: Optional[str] = None
    try:
        pbo = pbo_cscv(
            {"conditional": net_1x,
             "unconditional": _net_returns(gross_u, turn_u, cost_bps_per_leg, 1.0)},
            n_groups=6, label_horizon=horizon, embargo=horizon)
        pbo_status = "ok"
    except Exception as exc:
        pbo_status = "error"
        pbo_error = f"{type(exc).__name__}:{exc}"

    diagnostics_complete = bool(dsr.get("valid")) and pbo_status == "ok"

    killed = (_sharpe_ann(incremental) <= 0.0) or (ci[0] <= 0.0)
    verdict = "KILLED_COARSE" if killed else "INCONCLUSIVE_NOT_GRADUATED"

    return FalsificationReport(
        hypothesis=hypothesis, label=LABEL, n_obs=n,
        fold_sharpes_net=fold_sharpes,
        pooled_sharpe_net=_sharpe_ann(incremental),
        bootstrap_ci_net=ci, cost_curve=cost_curve, dsr=dsr, pbo=pbo,
        verdict=verdict,
        core_counterfactual_sharpe=core_sharpe,
        incremental_sharpe_net=_sharpe_ann(incremental),
        n_trials_declared=n_trials,
        pbo_status=pbo_status, pbo_error=pbo_error,
        diagnostics_complete=diagnostics_complete,
    )
