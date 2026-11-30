"""T4 — Volatility Regime and Defensive Timing (E6).

Realized-volatility regime, transition speed, cross-asset correlation,
defensive-asset opportunity, re-entry conditions. Phase 1 ETFs. Horizon 3-20.

Implemented FIRST in the Phase 1 roadmap per directive, but initial results
remain EXPERIMENTAL. Realized vol and correlation are computable from closes;
implied-vol term structure is NOT available on Tier-0 and stays UNKNOWN.
Defensive activation requires a verified risk-off regime; unknown -> no act.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ...data.capabilities import DataTier
from ...meta.state import classify_regime
from .base import Phase1Strategy, StrategySignal


class DefensiveTimingStrategy(Phase1Strategy):
    strategy_id = "T4"
    family_id = "carry"
    min_data_tier = DataTier.TIER_0
    required_fields = ("close_prices",)
    horizon_min = 3
    horizon_max = 20

    def __init__(self, vol_window: int = 21, corr_window: int = 63,
                 defensive_symbols: tuple[str, ...] = ("TLT", "GLD", "IEF")):
        if isinstance(vol_window, bool) or not isinstance(vol_window, int) or vol_window < 2:
            raise ValueError("vol_window must be integer >= 2")
        if isinstance(corr_window, bool) or not isinstance(corr_window, int) or corr_window < 2:
            raise ValueError("corr_window must be integer >= 2")
        self.vol_window = vol_window
        self.corr_window = corr_window
        self.defensive_symbols = defensive_symbols

    def _compute(self, close: pd.DataFrame, cutoff: int, extra: dict) -> StrategySignal:
        n = len(close.columns)
        cols = list(close.columns)
        if cutoff <= max(self.vol_window, self.corr_window):
            return StrategySignal(self.strategy_id, True, np.zeros(n), False, False,
                                  self.horizon_min, {"reason": "warmup"})

        window = close.iloc[cutoff - self.corr_window:cutoff + 1].to_numpy(dtype=float)
        if not np.all(np.isfinite(window)) or np.any(window <= 0):
            return StrategySignal(self.strategy_id, True, np.zeros(n), False, False,
                                  self.horizon_min, {"reason": "invalid_prices"})

        daily = window[1:] / window[:-1] - 1.0
        # Average pairwise correlation (causal, trailing window).
        if n >= 2:
            corr = np.corrcoef(daily, rowvar=False)
            off = corr[~np.eye(n, dtype=bool)]
            avg_corr = float(np.mean(off)) if off.size else None
        else:
            avg_corr = None

        regime = classify_regime(avg_corr)
        risk_off = regime.value in ("risk_off", "crisis")

        # Realized vol of the equal-weight market proxy (causal).
        mkt = daily.mean(axis=1)
        realized_vol = float(np.std(mkt[-self.vol_window:], ddof=1)) if len(mkt) >= 2 else None

        signal = np.zeros(n)
        if risk_off:
            for j, sym in enumerate(cols):
                if sym in self.defensive_symbols:
                    signal[j] = 0.001  # uncalibrated placeholder

        # Activation requires verified risk-off regime; unknown corr -> no act.
        activation = risk_off and avg_corr is not None
        veto = avg_corr is None  # unknown correlation blocks (fail-closed)

        return StrategySignal(
            self.strategy_id, True, signal, activation, veto, self.horizon_min,
            {"regime": regime.value, "avg_corr": avg_corr,
             "realized_vol": realized_vol,
             "iv_term_structure": None,  # UNKNOWN on Tier-0
             "note": "experimental; not market validation"},
        )
