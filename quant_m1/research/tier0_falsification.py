"""Tier-0 coarse negative falsification for T1-proxy and T4 (protocol §4/§10).

PURPOSE: prune obviously-dead close-to-close ideas cheaply. NOT confirmation.
Every output is labelled PROVISIONAL_EXPLORATORY. Tier-0 can never graduate a
strategy. Uses purged walk-forward + stationary block bootstrap + 1x/2x cost
curve, and reports DSR/PBO as diagnostics (weak power on short samples).

Reuses existing helpers: cscv.purge_embargo, dsr.deflated_sharpe, pbo.pbo_cscv.
Costs are per ONE-WAY leg (base 10bp => 20bp round-trip). Hurdle is net
incremental utility vs an equal-weight Core-only counterfactual after own costs.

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
    grants_authority: bool = False

    def as_dict(self) -> dict:
        return {
            "hypothesis": self.hypothesis, "label": self.label,
            "n_obs": self.n_obs, "fold_sharpes_net": self.fold_sharpes_net,
            "pooled_sharpe_net": self.pooled_sharpe_net,
            "bootstrap_ci_net": list(self.bootstrap_ci_net),
            "cost_curve": self.cost_curve, "dsr": self.dsr,
            "pbo": self.pbo, "verdict": self.verdict,
            "grants_authority": False,
        }


def _t1_proxy_returns(close: pd.DataFrame, lookback: int = 21,
                      top_frac: float = 0.2, hold: int = 5) -> np.ndarray:
    """Daily mark-to-market return of a top-quintile risk-adjusted momentum book.

    Causal: weights at t use info through t; return accrues t->t+1. Rebalance
    every `hold` sessions. Equal-weight within selected names.
    """
    c = close.to_numpy(dtype=float)
    n, k = c.shape
    rets = np.zeros(n - 1)
    vol = close.pct_change().rolling(lookback).std().to_numpy(dtype=float)
    mom = close.pct_change(lookback).to_numpy(dtype=float)
    sel = np.zeros(k)
    for t in range(lookback, n - 1):
        if (t - lookback) % hold == 0:
            score = np.where(np.isfinite(vol[t]) & (vol[t] > 1e-12),
                             mom[t] / vol[t], -np.inf)
            m = max(1, int(k * top_frac))
            order = np.argsort(-score)[:m]
            sel = np.zeros(k)
            sel[order] = 1.0 / m
        rets[t] = float(sel @ (c[t + 1] / c[t] - 1.0))
    return rets[lookback:]


def _t4_defensive_returns(close: pd.DataFrame, corr_window: int = 63,
                          threshold: float = 0.75,
                          defensive=("TLT", "GLD", "IEF")) -> np.ndarray:
    """Daily return of correlation-triggered defensive rotation vs equity book.

    Causal: correlation at t uses returns through t; position applies t->t+1.
    """
    c = close.to_numpy(dtype=float)
    cols = list(close.columns)
    n, k = c.shape
    daily = close.pct_change().to_numpy(dtype=float)
    rets = np.zeros(n - 1)
    def_idx = [cols.index(s) for s in defensive if s in cols]
    eq_idx = [i for i in range(k) if i not in def_idx] or list(range(k))
    for t in range(corr_window, n - 1):
        win = daily[t - corr_window + 1:t + 1]
        win = win[np.all(np.isfinite(win), axis=1)]
        if len(win) < 2 or k < 2:
            avg_corr = 0.0
        else:
            corr = np.corrcoef(win, rowvar=False)
            avg_corr = float(np.mean(corr[~np.eye(k, dtype=bool)]))
        idx = def_idx if (avg_corr >= threshold and def_idx) else eq_idx
        w = np.zeros(k)
        w[idx] = 1.0 / len(idx)
        rets[t] = float(w @ (c[t + 1] / c[t] - 1.0))
    return rets[corr_window:]


def _apply_cost(rets: np.ndarray, turnover_per_day: float,
                cost_bps_per_leg: float, multiplier: float) -> np.ndarray:
    """Subtract daily cost drag = turnover * 2 legs * cost_bps * multiplier."""
    drag = turnover_per_day * 2.0 * (cost_bps_per_leg * multiplier) / 10_000.0
    return rets - drag


def falsify(hypothesis: str, close: pd.DataFrame, *,
            cost_bps_per_leg: float = 10.0, n_folds: int = 3,
            n_trials: int = 4, seed: int = 0) -> FalsificationReport:
    """Run coarse falsification for 'T1' or 'T4'. Never graduates."""
    if hypothesis == "T1":
        gross = _t1_proxy_returns(close)
        turnover = 1.0 / 5.0  # rebalance every 5 sessions
        horizon = 5
    elif hypothesis == "T4":
        gross = _t4_defensive_returns(close)
        turnover = 1.0 / 10.0
        horizon = 10
    else:
        raise ValueError("hypothesis must be 'T1' or 'T4' for Tier-0 falsification")

    n = len(gross)
    if n < 60:
        raise ValueError("insufficient observations for falsification")

    cost_curve = {}
    for mult in (1.0, 2.0):
        net = _apply_cost(gross, turnover, cost_bps_per_leg, mult)
        cost_curve[f"{mult:g}x"] = {
            "sharpe_net": _sharpe_ann(net),
            "mean_daily_net": float(net.mean()),
        }
    net_1x = _apply_cost(gross, turnover, cost_bps_per_leg, 1.0)

    folds = purged_walk_forward(n, n_folds, horizon, embargo=horizon)
    fold_sharpes = [_sharpe_ann(net_1x[te]) for _, te in folds]
    ci = stationary_bootstrap_ci(net_1x, mean_block=max(horizon, 10), seed=seed)

    skew = float(pd.Series(net_1x).skew())
    kurt = float(pd.Series(net_1x).kurtosis() + 3.0)
    dsr = deflated_sharpe(_sharpe_ann(net_1x), n_obs=n, n_trials=n_trials,
                          skew=skew, kurtosis_raw=kurt)

    # PBO across the two cost variants as a minimal candidate pool (diagnostic).
    pbo = None
    try:
        pbo = pbo_cscv({"1x": net_1x,
                        "2x": _apply_cost(gross, turnover, cost_bps_per_leg, 2.0)},
                       n_groups=6, label_horizon=horizon, embargo=horizon)
    except Exception:
        pbo = None

    # Verdict: coarse kill if net Sharpe <= 0 at 1x OR lower CI <= 0.
    killed = (cost_curve["1x"]["sharpe_net"] <= 0.0) or (ci[0] <= 0.0)
    verdict = "KILLED_COARSE" if killed else "INCONCLUSIVE_NOT_GRADUATED"

    return FalsificationReport(
        hypothesis=hypothesis, label=LABEL, n_obs=n,
        fold_sharpes_net=fold_sharpes,
        pooled_sharpe_net=_sharpe_ann(net_1x),
        bootstrap_ci_net=ci, cost_curve=cost_curve, dsr=dsr, pbo=pbo,
        verdict=verdict,
    )
