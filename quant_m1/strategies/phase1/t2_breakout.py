"""T2 — Volatility-Normalized Breakout (E6).

ATR compression, prior-range breakout, volatility expansion, volume
confirmation, close-location confirmation. Phase 1 ETFs; Phase 2 equities.
Horizon 2-15 sessions.

Requires OHLCV (high/low/close for ATR and range; volume for confirmation).
On the current close-only Tier-0 panel this strategy is UNAVAILABLE. The
breakout level is derived using data available BEFORE the executable entry.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ...data.capabilities import DataTier
from .base import Phase1Strategy, StrategySignal


class VolatilityBreakoutStrategy(Phase1Strategy):
    strategy_id = "T2"
    family_id = "momentum"
    min_data_tier = DataTier.TIER_1  # requires OHLCV
    required_fields = ("close_prices", "ohlcv", "volume")
    horizon_min = 2
    horizon_max = 15

    def __init__(self, atr_window: int = 14, range_window: int = 20,
                 compression_ratio: float = 0.7, volume_multiple: float = 1.5):
        if isinstance(atr_window, bool) or not isinstance(atr_window, int) or atr_window < 2:
            raise ValueError("atr_window must be integer >= 2")
        if isinstance(range_window, bool) or not isinstance(range_window, int) or range_window < 2:
            raise ValueError("range_window must be integer >= 2")
        if not 0.0 < compression_ratio < 1.0:
            raise ValueError("compression_ratio must be in (0,1)")
        if volume_multiple <= 0:
            raise ValueError("volume_multiple must be > 0")
        self.atr_window = atr_window
        self.range_window = range_window
        self.compression_ratio = compression_ratio
        self.volume_multiple = volume_multiple

    def _compute(self, close: pd.DataFrame, cutoff: int, extra: dict) -> StrategySignal:
        n = len(close.columns)
        high = extra.get("high")
        low = extra.get("low")
        volume = extra.get("volume")
        # Fail-closed: without verified OHLCV, unavailable.
        if high is None or low is None or volume is None:
            return StrategySignal(
                self.strategy_id, False, None, False, True, self.horizon_min,
                {"reason": "missing_ohlcv_volume"},
            )
        high = np.asarray(high, dtype=float)
        low = np.asarray(low, dtype=float)
        volume = np.asarray(volume, dtype=float)
        if high.shape != close.shape or low.shape != close.shape or volume.shape != close.shape:
            return StrategySignal(self.strategy_id, False, None, False, True,
                                  self.horizon_min, {"reason": "ohlcv_shape_mismatch"})
        if cutoff <= max(self.atr_window, self.range_window):
            return StrategySignal(self.strategy_id, True, np.zeros(n), False, False,
                                  self.horizon_min, {"reason": "warmup"})

        c = close.to_numpy(dtype=float)
        # True range using prior close (causal).
        tr = np.maximum(
            high[1:] - low[1:],
            np.maximum(np.abs(high[1:] - c[:-1]), np.abs(low[1:] - c[:-1])),
        )
        atr_short = tr[cutoff - self.atr_window:cutoff].mean(axis=0)
        atr_long = tr[cutoff - self.range_window:cutoff].mean(axis=0)
        compression = np.where(atr_long > 1e-12, atr_short / atr_long, np.nan)

        # Prior-range high (excluding current session) -> breakout level.
        prior_high = high[cutoff - self.range_window:cutoff].max(axis=0)
        cur_close = c[cutoff]
        breakout = cur_close > prior_high

        # Volume confirmation vs trailing average (causal).
        avg_vol = volume[cutoff - self.range_window:cutoff].mean(axis=0)
        vol_ok = np.where(avg_vol > 0, volume[cutoff] / avg_vol >= self.volume_multiple, False)

        # Close-location confirmation: close in upper part of当日 range.
        day_range = high[cutoff] - low[cutoff]
        close_loc = np.where(day_range > 0, (cur_close - low[cutoff]) / day_range, 0.0)
        loc_ok = close_loc >= 0.6

        compressed = np.where(np.isfinite(compression), compression < self.compression_ratio, False)
        confirmed = breakout & vol_ok & loc_ok & compressed

        signal = np.where(confirmed, 0.001, 0.0)  # uncalibrated placeholder
        activation = bool(np.any(confirmed))
        veto = not activation

        return StrategySignal(
            self.strategy_id, True, signal, activation, veto, self.horizon_min,
            {"n_confirmed": int(np.sum(confirmed)),
             "note": "requires verified OHLCV; unavailable on Tier-0"},
        )
