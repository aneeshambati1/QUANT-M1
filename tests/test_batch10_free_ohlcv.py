"""Batch 10: free-feed OHLCV adapter (exploratory, conservative flags)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_m1.data.adapters.free_ohlcv import (
    ingest_ohlcv, build_free_panel, FreeFeedResult,
)
from quant_m1.data.multi_source import MultiSourceArchive
from quant_m1.data.capabilities import DataTier


def _fetcher_factory(n=120, seed=7):
    def make(sym):
        rng = np.random.default_rng(seed + abs(hash(sym)) % 1000)
        dates = pd.bdate_range("2020-01-01", periods=n).strftime("%Y-%m-%d")
        px = 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, n))
        rows = []
        for d, c in zip(dates, px):
            o = c * (1 + rng.normal(0, 0.002))
            h = max(o, c) * 1.005
            l = min(o, c) * 0.995
            rows.append({"date": d, "open": o, "high": h, "low": l,
                         "close": c, "volume": 1e6})
        return rows
    return make


class TestIngest:
    def test_ingest_builds_frame(self, tmp_path):
        arch = MultiSourceArchive(str(tmp_path / "arch.json"))
        counts, df = ingest_ohlcv(arch, ["SPY", "QQQ"], "test", _fetcher_factory())
        assert counts["NEW"] > 0
        assert df.shape[1] == 2
        assert df.index.tz is not None

    def test_drift_detected_not_overwritten(self, tmp_path):
        arch = MultiSourceArchive(str(tmp_path / "arch.json"))
        f = _fetcher_factory()
        ingest_ohlcv(arch, ["SPY"], "test", f)
        # Scale the WHOLE bar so OHLC integrity holds; close changes -> drift.
        def mutated(sym):
            rows = f(sym)
            r = rows[10]
            for k in ("open", "high", "low", "close"):
                r[k] *= 1.5
            return rows
        counts, _ = ingest_ohlcv(arch, ["SPY"], "test", mutated)
        assert counts["DRIFT"] >= 1

    def test_invalid_ohlc_rejected(self, tmp_path):
        arch = MultiSourceArchive(str(tmp_path / "arch.json"))
        def bad(sym):
            return [{"date": "2020-01-01", "open": 100, "high": 90,
                     "low": 80, "close": 95, "volume": 1}]  # high < open
        with pytest.raises(ValueError):
            ingest_ohlcv(arch, ["SPY"], "test", bad)


class TestConservativeFlags:
    def test_default_not_tier1(self, tmp_path):
        res = build_free_panel(str(tmp_path / "a.json"), ["SPY", "QQQ"], "test",
                               _fetcher_factory(), vintage="v1")
        assert res.capabilities.meets_minimum(DataTier.TIER_1) is False
        assert res.capabilities.has("delisted_coverage") is False
        assert res.capabilities.has("pit_timestamps") is False
        assert res.panel.pit is False
        assert "PROVISIONAL" in res.label
        assert res.grants_authority is False

    def test_verified_flags_can_raise_tier(self, tmp_path):
        res = build_free_panel(str(tmp_path / "a.json"), ["SPY", "QQQ"], "test",
                               _fetcher_factory(), vintage="v1",
                               corporate_actions_verified=True,
                               delisted_verified=True, pit_verified=True)
        # Only when explicitly verified does it satisfy Tier-1.
        assert res.capabilities.meets_minimum(DataTier.TIER_1) is True
        assert res.panel.pit is True

    def test_insufficient_panel_rejected(self, tmp_path):
        with pytest.raises(ValueError):
            build_free_panel(str(tmp_path / "a.json"), ["SPY"], "test",
                             _fetcher_factory(n=120), vintage="v1")
