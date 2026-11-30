"""Batch 4 sub-step 4b: T2 breakout + T3 reversal + registration (E6/E7)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_m1.data.capabilities import DataCapabilities, DataTier, current_close_only_panel
from quant_m1.strategies.phase1.t2_breakout import VolatilityBreakoutStrategy
from quant_m1.strategies.phase1.t3_reversal import LiquidityShockReversalStrategy
from quant_m1.strategies.phase1.registration import (
    build_phase1_contracts,
    register_phase1,
)
from quant_m1.strategies.registry import StrategyRegistry
from quant_m1.strategies.contracts import EvidenceCategory


def _panel(n=120, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n, tz="UTC")
    syms = ["SPY", "QQQ", "TLT", "GLD"]
    px = 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, (n, 4)), axis=0)
    return pd.DataFrame(px, index=idx, columns=syms)


def _tier1_caps():
    return DataCapabilities(flags={
        "close_prices": True, "pit_timestamps": True, "ohlcv": True,
        "corporate_actions": True, "delisted_coverage": True, "volatility_data": True,
    })


class TestT2Gating:
    def test_unavailable_on_tier0(self):
        s = VolatilityBreakoutStrategy()
        sig = s.compute(_panel(), 60, as_of=59, capabilities=current_close_only_panel())
        assert sig.available is False
        assert sig.veto is True

    def test_unavailable_without_ohlcv_extras(self):
        s = VolatilityBreakoutStrategy()
        sig = s.compute(_panel(), 60, as_of=59, capabilities=_tier1_caps())
        assert sig.available is False
        assert sig.diagnostics["reason"] == "missing_ohlcv_volume"

    def test_available_with_verified_ohlcv(self):
        p = _panel()
        c = p.to_numpy(dtype=float)
        high = c * 1.01
        low = c * 0.99
        volume = np.full(c.shape, 1_000_000.0)
        s = VolatilityBreakoutStrategy()
        sig = s.compute(p, 60, as_of=59, capabilities=_tier1_caps(),
                        extra={"high": high, "low": low, "volume": volume})
        assert sig.available is True
        assert sig.expected_returns is not None

    def test_no_authority(self):
        s = VolatilityBreakoutStrategy()
        sig = s.compute(_panel(), 60, as_of=59)
        assert sig.as_dict()["grants_authority"] is False


class TestT3Gating:
    def test_unavailable_on_tier0(self):
        s = LiquidityShockReversalStrategy()
        sig = s.compute(_panel(), 60, as_of=59, capabilities=current_close_only_panel())
        assert sig.available is False

    def test_unavailable_without_event_veto(self):
        s = LiquidityShockReversalStrategy()
        sig = s.compute(_panel(), 60, as_of=59, capabilities=_tier1_caps(),
                        extra={"liquidity_stress": np.ones(4), "spread": np.ones(4)})
        assert sig.available is False
        assert "event_veto" in sig.diagnostics["reason"]

    def test_available_with_all_verified_inputs(self):
        p = _panel()
        n_cols = len(p.columns)
        s = LiquidityShockReversalStrategy()
        sig = s.compute(p, 60, as_of=59, capabilities=_tier1_caps(),
                        extra={"liquidity_stress": np.ones(n_cols),
                               "spread": np.ones(n_cols),
                               "adverse_event_veto": np.zeros(n_cols, dtype=bool)})
        assert sig.available is True

    def test_adverse_event_vetoes(self):
        p = _panel()
        n_cols = len(p.columns)
        s = LiquidityShockReversalStrategy()
        sig = s.compute(p, 60, as_of=59, capabilities=_tier1_caps(),
                        extra={"liquidity_stress": np.ones(n_cols),
                               "spread": np.ones(n_cols),
                               "adverse_event_veto": np.ones(n_cols, dtype=bool)})
        # All assets vetoed by adverse event -> no activation.
        assert sig.activation is False


class TestRegistration:
    def test_all_four_registered(self):
        reg = register_phase1(StrategyRegistry())
        snap = reg.snapshot()
        assert snap["n_contracts"] == 4
        ids = {c["strategy_id"] for c in snap["contracts"]}
        assert ids == {"T1", "T2", "T3", "T4"}

    def test_all_inconclusive_initially(self):
        for c in build_phase1_contracts():
            assert c.evidence_category is EvidenceCategory.INCONCLUSIVE
            assert c.allows_ordinary_tactical() is False

    def test_t2_t3_unavailable_on_tier0(self):
        reg = register_phase1(StrategyRegistry())
        caps = current_close_only_panel()
        for sid in ("T2", "T3"):
            res = reg.availability(sid, "1.0.0", caps, context={})
            assert res["available"] is False
            assert res["reason"] == "insufficient_data_tier"

    def test_t1_t4_tier0_but_need_context(self):
        reg = register_phase1(StrategyRegistry())
        caps = current_close_only_panel()
        # T1 needs adv_verified + dispersion; absent -> missing fields.
        res = reg.availability("T1", "1.0.0", caps, context={})
        assert res["available"] is False

    def test_no_authority(self):
        reg = register_phase1(StrategyRegistry())
        assert reg.snapshot()["grants_authority"] is False

    def test_idempotent_registration(self):
        reg = StrategyRegistry()
        register_phase1(reg)
        register_phase1(reg)
        assert reg.snapshot()["n_contracts"] == 4
