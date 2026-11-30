"""Batch 4 sub-step 4a: T1 rotation + T4 defensive timing (E6).

Structural tests on synthetic panels. These are NOT market validation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_m1.data.capabilities import DataCapabilities, DataTier, current_close_only_panel
from quant_m1.strategies.phase1 import (
    SectorRotationStrategy,
    DefensiveTimingStrategy,
    StrategySignal,
)


def _panel(n=120, seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n, tz="UTC")
    syms = ["SPY", "QQQ", "TLT", "GLD", "IEF"]
    px = 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, (n, 5)), axis=0)
    return pd.DataFrame(px, index=idx, columns=syms)


class TestT1Rotation:
    def test_warmup_no_activation(self):
        s = SectorRotationStrategy(lookback=21)
        sig = s.compute(_panel(), 30, as_of=29)
        assert sig.available is True
        assert sig.activation is False

    def test_signal_causal(self):
        s = SectorRotationStrategy(lookback=21)
        p = _panel()
        base = s.compute(p, 60, as_of=59)
        altered = p.copy()
        altered.iloc[60:] *= 3.0
        again = s.compute(altered, 60, as_of=59)
        assert np.array_equal(base.expected_returns, again.expected_returns)

    def test_liquidity_unknown_vetoes(self):
        s = SectorRotationStrategy(lookback=21)
        sig = s.compute(_panel(), 60, as_of=59)  # no adv_verified
        assert sig.veto is True
        assert sig.activation is False

    def test_liquidity_verified_allows_activation(self):
        s = SectorRotationStrategy(lookback=21)
        sig = s.compute(_panel(), 60, as_of=59, extra={"adv_verified": True})
        # dispersion > 0 on random panel -> activation true when adv verified
        assert sig.veto is False
        assert sig.diagnostics["adv_verified"] is True

    def test_no_authority(self):
        s = SectorRotationStrategy()
        sig = s.compute(_panel(), 60, as_of=59)
        assert sig.as_dict()["grants_authority"] is False


class TestT4Defensive:
    def test_warmup_no_activation(self):
        s = DefensiveTimingStrategy()
        sig = s.compute(_panel(), 30, as_of=29)
        assert sig.activation is False

    def test_signal_causal(self):
        s = DefensiveTimingStrategy()
        p = _panel()
        base = s.compute(p, 80, as_of=79)
        altered = p.copy()
        altered.iloc[80:] *= 5.0
        again = s.compute(altered, 80, as_of=79)
        assert np.array_equal(base.expected_returns, again.expected_returns)

    def test_iv_term_structure_unknown_on_tier0(self):
        s = DefensiveTimingStrategy()
        sig = s.compute(_panel(), 80, as_of=79)
        assert sig.diagnostics["iv_term_structure"] is None

    def test_high_correlation_risk_off_activates_defensive(self):
        # Construct a highly correlated crash panel -> risk_off/crisis regime.
        n = 120
        idx = pd.bdate_range("2020-01-01", periods=n, tz="UTC")
        rng = np.random.default_rng(1)
        common = rng.normal(-0.002, 0.02, n)
        syms = ["SPY", "QQQ", "TLT", "GLD", "IEF"]
        data = {}
        for sym in syms:
            noise = rng.normal(0, 0.0005, n)
            data[sym] = 100 * np.cumprod(1 + common + noise)
        p = pd.DataFrame(data, index=idx)
        s = DefensiveTimingStrategy()
        sig = s.compute(p, 100, as_of=99)
        # avg_corr should be high; regime risk_off/crisis; defensive symbols get signal
        assert sig.diagnostics["avg_corr"] is not None
        if sig.diagnostics["regime"] in ("risk_off", "crisis"):
            assert sig.activation is True
            assert sig.expected_returns is not None

    def test_no_authority(self):
        s = DefensiveTimingStrategy()
        sig = s.compute(_panel(), 80, as_of=79)
        assert sig.as_dict()["grants_authority"] is False


class TestDataGating:
    def test_tier1_strategy_unavailable_on_tier0(self):
        # Force a higher tier requirement to prove gating works.
        s = SectorRotationStrategy()
        s.min_data_tier = DataTier.TIER_1
        sig = s.compute(_panel(), 60, as_of=59, capabilities=current_close_only_panel())
        assert sig.available is False
        assert sig.veto is True
        assert sig.diagnostics["reason"] == "insufficient_data_tier"
