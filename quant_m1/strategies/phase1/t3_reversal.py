"""T3 — Short-Term Liquidity-Shock Reversal (E6).

Volatility-adjusted short-term dislocation, abnormal selling pressure proxies,
liquidity stress, adverse-event veto, tail-risk controls. Phase 1 broad/sector
ETFs; Phase 2 equities. Horizon 1-5 sessions.

Not every falling asset is a reversal opportunity. Requires verified liquidity/
spread data and an adverse-event veto input. On Tier-0 close-only data this
strategy is UNAVAILABLE. Missing event-veto information blocks (fail-closed).

Spread is used NUMERICALLY: eligibility requires spread <= max_spread_bps, so a
wide spread (an untradable dislocation) blocks entry rather than being ignored.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ...data.capabilities import DataTier
from .base import Phase1Strategy, StrategySignal

class LiquidityShockReversalStrategy(Phase1Strategy):
    strategy_id = "T3"
    family_id = "reversal"
    min_data_tier = DataTier.TIER_1
    required_fields = ("close_prices", "ohlcv", "liquidity_stress", "spread")
    horizon_min = 1
    horizon_max = 5

    def __init__(self, dislocation_window: int = 5, z_threshold: float = 2.0,
                 max_spread_bps: float = 50.0):
        if isinstance(dislocation_window, bool) or not isinstance(dislocation_window, int) or dislocation_window < 2:
            raise ValueError("dislocation_window must be integer >= 2")
        if z_threshold <= 0:
            raise ValueError("z_threshold must be > 0")
        if not np.isfinite(max_spread_bps) or max_spread_bps <= 0:
            raise ValueError("max_spread_bps must be finite > 0")
        self.dislocation_window = dislocation_window
        self.z_threshold = z_threshold
        self.max_spread_bps = max_spread_bps

    def _compute(self, close: pd.DataFrame, cutoff: int, extra: dict) -> StrategySignal:
        n = len(close.columns)
        liquidity_stress = extra.get("liquidity_stress")
        spread = extra.get("spread")
        adverse_event_veto = extra.get("adverse_event_veto")
        # Fail-closed: require verified liquidity/spread AND event-veto info.
        if liquidity_stress is None or spread is None or adverse_event_veto is None:
            return StrategySignal(
                self.strategy_id, False, None, False, True, self.horizon_min,
                {"reason": "missing_liquidity_spread_or_event_veto"},
            )
        if cutoff <= self.dislocation_window:
            return StrategySignal(self.strategy_id, True, np.zeros(n), False, False,
                                  self.horizon_min, {"reason": "warmup"})

        c = close.to_numpy(dtype=float)
        window = c[cutoff - self.dislocation_window:cutoff + 1]
        daily = window[1:] / window[:-1] - 1.0
        mean = daily[:-1].mean(axis=0)
        std = daily[:-1].std(axis=0, ddof=1)
        std = np.where(std > 1e-12, std, np.nan)
        last_ret = daily[-1]
        z = np.where(np.isfinite(std), (last_ret - mean) / std, 0.0)

        # Dislocation: large negative z-score (sharp drop).
        dislocated = z <= -self.z_threshold
        liq = np.asarray(liquidity_stress, dtype=float)
        stressed = liq > 0.5  # verified stress flag
        spread_arr = np.asarray(spread, dtype=float)
        spread_ok = np.isfinite(spread_arr) & (spread_arr <= self.max_spread_bps)
        veto_arr = np.asarray(adverse_event_veto, dtype=bool)

        eligible = dislocated & stressed & spread_ok & (~veto_arr)
        signal = np.where(eligible, 0.001, 0.0)  # uncalibrated placeholder
        activation = bool(np.any(eligible))
        veto = not activation

        return StrategySignal(
            self.strategy_id, True, signal, activation, veto, self.horizon_min,
            {"n_eligible": int(np.sum(eligible)),
             "max_spread_bps": self.max_spread_bps,
             "note": "requires verified liquidity/spread/event-veto; unavailable on Tier-0"},
        )
