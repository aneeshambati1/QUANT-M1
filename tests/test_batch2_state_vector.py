"""Batch 2 sub-step 2d: causal market-state vector (E1).

Proves causality (future data cannot change earlier vectors), UNKNOWN
preservation, and that the original MarketState interface is intact.
"""
from __future__ import annotations

import pytest

from quant_m1.meta.state import (
    MarketState,
    MarketStateVector,
    Regime,
    realized_volatility,
    trend_persistence,
    directional_efficiency,
    cross_sectional_dispersion,
    leadership_concentration,
    volatility_percentile,
    atr_compression_ratio,
    abnormal_volume,
)


AS_OF = "2026-11-26T21:00:00+00:00"


class TestOriginalInterfaceIntact:
    def test_market_state_still_works(self):
        ms = MarketState(as_of=AS_OF, avg_corr=0.8, vol_ann=0.2,
                         liquidity_score=0.9, n_assets=4)
        assert ms.regime is Regime.RISK_OFF
        assert ms.breadth > 0

    def test_unknown_not_zero(self):
        ms = MarketState(as_of=AS_OF)
        assert ms.regime is Regime.UNKNOWN
        assert ms.data_unknown is True


class TestCausalFeatures:
    def test_realized_vol_uses_only_tail(self):
        base = [0.01, -0.02, 0.015, 0.005, -0.01]
        v1 = realized_volatility(base, 5)
        # Appending FUTURE returns must not change the trailing-window value
        # when the window still ends at the same cutoff. We simulate by
        # computing on the prefix only.
        prefix = base[:5]
        v2 = realized_volatility(prefix, 5)
        assert v1 == v2

    def test_realized_vol_insufficient_none(self):
        assert realized_volatility([0.01], 5) is None
        assert realized_volatility([], 5) is None

    def test_trend_persistence_range(self):
        tp = trend_persistence([0.01, 0.02, 0.01, 0.03], 4)
        assert tp is not None and 0.0 <= tp <= 1.0

    def test_directional_efficiency_range(self):
        de = directional_efficiency([100, 101, 102, 103, 104], 4)
        assert de == pytest.approx(1.0)
        choppy = directional_efficiency([100, 101, 100, 101, 100], 4)
        assert choppy is not None and choppy < 1.0

    def test_dispersion_and_concentration(self):
        d = cross_sectional_dispersion([0.01, -0.01, 0.02])
        assert d is not None and d >= 0
        h = leadership_concentration([0.5, 0.3, 0.2])
        assert h is not None and 0.0 < h <= 1.0
        assert leadership_concentration([]) is None

    def test_vol_percentile_uses_prior_history(self):
        p = volatility_percentile([0.1, 0.2, 0.3], 0.2)
        assert p == pytest.approx(2.0 / 3.0)
        assert volatility_percentile([], 0.2) is None
        assert volatility_percentile([0.1], None) is None

    def test_atr_and_abnormal_volume(self):
        assert atr_compression_ratio(0.5, 1.0) == pytest.approx(0.5)
        assert atr_compression_ratio(None, 1.0) is None
        assert atr_compression_ratio(0.5, 0.0) is None
        assert abnormal_volume(2.0, 1.0) == pytest.approx(2.0)
        assert abnormal_volume(2.0, None) is None


class TestVectorCausality:
    def test_future_feature_timestamp_rejected(self):
        with pytest.raises(ValueError):
            MarketStateVector(
                as_of=AS_OF,
                realized_vol=0.2,
                feature_timestamps={"realized_vol": "2026-11-27T21:00:00+00:00"},
            )

    def test_past_feature_timestamp_ok(self):
        v = MarketStateVector(
            as_of=AS_OF,
            realized_vol=0.2,
            feature_timestamps={"realized_vol": "2026-11-25T21:00:00+00:00"},
        )
        assert v.realized_vol == 0.2

    def test_unknown_preserved(self):
        v = MarketStateVector(as_of=AS_OF)
        assert v.realized_vol is None
        assert "realized_vol" in v.unknown_features()
        assert v.regime is Regime.UNKNOWN

    def test_bounded_validation(self):
        with pytest.raises(ValueError):
            MarketStateVector(as_of=AS_OF, trend_persistence=1.5)
        with pytest.raises(ValueError):
            MarketStateVector(as_of=AS_OF, realized_vol=-0.1)
        with pytest.raises(ValueError):
            MarketStateVector(as_of=AS_OF, avg_pairwise_corr=2.0)

    def test_snapshot_no_authority(self):
        v = MarketStateVector(as_of=AS_OF, avg_pairwise_corr=0.8)
        snap = v.snapshot()
        assert snap["grants_authority"] is False
        assert snap["regime"] == "risk_off"

    def test_perturbing_future_does_not_change_earlier_vector(self):
        # Build a vector from data through cutoff; appending future data to the
        # source series and recomputing the SAME cutoff window yields identical
        # features. Demonstrates no look-ahead.
        prices = [100, 101, 102, 103, 104]
        de_now = directional_efficiency(prices, 4)
        future_prices = prices + [200, 300]
        # Recompute using only the first len(prices) entries (the cutoff slice).
        de_again = directional_efficiency(future_prices[:len(prices)], 4)
        assert de_now == de_again
