"""T1 — Sector and Thematic Rotation (E6).

Identifies persistent relative leadership via cross-sectional medium-horizon
returns, dispersion, and volatility-adjusted ranking. Phase 1 liquid sector/
industry/thematic ETFs. Horizon 5-25 sessions.

Computable from close-only data for a STRUCTURAL test, but genuine leadership
persistence evidence requires PIT data; on Tier-0 the signal is exploratory and
must not be classified as market validation. Liquidity filter requires verified
ADV; absent ADV -> the liquidity veto is UNKNOWN and blocks activation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ...data.capabilities import DataTier
from .base import Phase1Strategy, StrategySignal


class SectorRotationStrategy(Phase1Strategy):
    strategy_id = "T1"
    family_id = "momentum"
    min_data_tier = DataTier.TIER_0  # structural computation possible on closes
    required_fields = ("close_prices",)
    horizon_min = 5
    horizon_max = 25

    def __init__(self, lookback: int = 21, top_frac: float = 0.2):
        if isinstance(lookback, bool) or not isinstance(lookback, int) or lookback < 2:
            raise ValueError("lookback must be integer >= 2")
        if not 0.0 < top_frac <= 1.0:
            raise ValueError("top_frac must be in (0, 1]")
        self.lookback = lookback
        self.top_frac = top_frac

    def _compute(self, close: pd.DataFrame, cutoff: int, extra: dict) -> StrategySignal:
        n = len(close.columns)
        if cutoff <= self.lookback:
            return StrategySignal(self.strategy_id, True, np.zeros(n), False, False,
                                  self.horizon_min, {"reason": "warmup"})

        cur = close.iloc[cutoff].to_numpy(dtype=float)
        prev = close.iloc[cutoff - self.lookback].to_numpy(dtype=float)
        if not np.all(np.isfinite(cur)) or not np.all(np.isfinite(prev)) \
                or np.any(cur <= 0) or np.any(prev <= 0):
            return StrategySignal(self.strategy_id, True, np.zeros(n), False, False,
                                  self.horizon_min, {"reason": "invalid_prices"})

        returns = cur / prev - 1.0
        dispersion = float(np.std(returns, ddof=1)) if n >= 2 else 0.0

        # Volatility-adjusted ranking using trailing daily returns (causal).
        window = close.iloc[cutoff - self.lookback:cutoff + 1].to_numpy(dtype=float)
        daily = window[1:] / window[:-1] - 1.0
        vol = np.std(daily, axis=0, ddof=1)
        vol = np.where(vol > 1e-12, vol, np.nan)
        adj = np.where(np.isfinite(vol), returns / vol, 0.0)

        k = max(1, int(n * self.top_frac))
        order = np.argsort(-adj)  # descending adjusted score
        leaders = order[:k]
        signal = np.zeros(n)
        signal[leaders] = 0.001  # uncalibrated placeholder magnitude

        # Activation requires meaningful dispersion AND verified liquidity.
        adv_verified = extra.get("adv_verified", False) is True
        activation = dispersion > 0.0 and adv_verified
        veto = not adv_verified  # unknown liquidity blocks (fail-closed)

        return StrategySignal(
            self.strategy_id, True, signal, activation, veto, self.horizon_min,
            {"dispersion": dispersion, "leaders": [close.columns[j] for j in leaders],
             "adv_verified": adv_verified,
             "note": "structural only on Tier-0; not market validation"},
        )
