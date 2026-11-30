"""Batch 12: measurement-only risk inputs. No policy/authority change."""
from __future__ import annotations

import math

import pytest

from quant_m1.data.pit import Bar
from quant_m1.data.risk_inputs import (
    bars_from_rows, measure_risk_inputs, assess_liquidity_adequacy,
    RiskInputMeasurement, SPREAD_PROXY_METHOD,
)
from quant_m1.meta.state import MarketState
from quant_m1.meta.policy import decide


def _rows(n=30, volume=1_000_000.0, seed_px=100.0):
    """Valid daily OHLCV rows with full ISO instants and known_at."""
    import pandas as pd
    days = pd.bdate_range("2026-09-01", periods=n)
    out = []
    c = seed_px
    for d in days:
        o = c * 1.001
        h = max(o, c) * 1.01
        l = min(o, c) * 0.99
        ts = d.replace(hour=21, minute=0).tz_localize("UTC")
        known = ts + pd.Timedelta(minutes=5)
        out.append({"ts": ts.isoformat(), "open": o, "high": h, "low": l,
                    "close": c, "volume": volume, "known_at": known.isoformat()})
        c *= 1.0005
    return out


def _bars(n=30, **kw):
    return bars_from_rows("SPY", _rows(n=n, **kw), source="alpaca", vintage_id="v1")


def _decision(n=30):
    import pandas as pd
    last = pd.Timestamp(_rows(n=n)[-1]["ts"])
    return (last + pd.Timedelta(hours=1)).isoformat()


class TestBoundaryFailClosed:
    def test_missing_volume_raises(self):
        rows = _rows()
        del rows[5]["volume"]
        with pytest.raises(ValueError, match="missing required fields"):
            bars_from_rows("SPY", rows, source="a", vintage_id="v1")

    def test_missing_high_raises(self):
        rows = _rows()
        del rows[5]["high"]
        with pytest.raises(ValueError):
            bars_from_rows("SPY", rows, source="a", vintage_id="v1")

    def test_bare_date_refused(self):
        rows = _rows()
        rows[5]["ts"] = "2026-09-08"  # no time-of-day
        with pytest.raises(ValueError, match="full ISO instant"):
            bars_from_rows("SPY", rows, source="a", vintage_id="v1")

    def test_non_finite_price_rejected(self):
        rows = _rows()
        rows[5]["close"] = float("nan")
        with pytest.raises(ValueError):
            bars_from_rows("SPY", rows, source="a", vintage_id="v1")

    def test_inconsistent_ohlc_rejected(self):
        rows = _rows()
        rows[5]["high"] = rows[5]["low"] * 0.5  # high < low
        with pytest.raises(ValueError):
            bars_from_rows("SPY", rows, source="a", vintage_id="v1")


class TestMeasurement:
    def test_valid_ohlcv_measures(self):
        m = measure_risk_inputs(_bars(), "SPY", _decision())
        assert m.measurement_valid is True
        assert m.adv_cents is not None and m.adv_cents > 0
        assert m.spread_proxy_bps is not None and m.spread_proxy_bps >= 0
        assert m.data_age_secs == 3600
        assert m.availability_lag_secs == 300
        assert m.provenance["source"] == "alpaca"

    def test_spread_labelled_proxy(self):
        m = measure_risk_inputs(_bars(), "SPY", _decision())
        assert m.provenance["field_labels"]["spread_proxy_bps"] == "PROXY"
        assert m.provenance["field_labels"]["adv_cents"] == "MEASURED"
        assert m.spread_proxy_method == SPREAD_PROXY_METHOD

    def test_no_universal_score_emitted(self):
        m = measure_risk_inputs(_bars(), "SPY", _decision())
        assert not hasattr(m, "liquidity_score")
        assert "liquidity_score" not in m.as_dict()

    def test_never_permits_risk(self):
        m = measure_risk_inputs(_bars(), "SPY", _decision())
        assert m.permits_new_risk is False
        assert m.grants_authority is False
        assert m.as_dict()["permits_new_risk"] is False

    def test_insufficient_sessions_invalid(self):
        m = measure_risk_inputs(_bars(n=5), "SPY", _decision(n=5))
        assert m.measurement_valid is False
        assert m.adv_cents is None
        assert any("insufficient_sessions" in r for r in m.reasons)

    def test_no_bars_at_cutoff_invalid(self):
        m = measure_risk_inputs(_bars(), "SPY", "2020-01-01T00:00:00+00:00")
        assert m.measurement_valid is False
        assert "no_bars_available_at_cutoff" in m.reasons

    def test_stale_bars_fail_closed_when_threshold_supplied(self):
        m = measure_risk_inputs(_bars(), "SPY", _decision(), max_data_age_secs=60)
        assert m.measurement_valid is False
        assert any("stale_bars" in r for r in m.reasons)
        assert m.data_age_secs is None

    def test_age_measured_not_judged_when_no_threshold(self):
        m = measure_risk_inputs(_bars(), "SPY", _decision())
        assert m.measurement_valid is True
        assert m.data_age_secs == 3600

    def test_zero_volume_flagged_not_defaulted(self):
        m = measure_risk_inputs(_bars(volume=0.0), "SPY", _decision())
        assert m.zero_volume_window is True
        assert m.adv_cents == 0

    def test_future_bar_excluded_causally(self):
        bars = _bars()
        future = Bar(symbol="SPY", ts="2030-01-01T21:00:00+00:00",
                     open=1, high=2, low=0.5, close=1.5, volume=1,
                     adj_factor=1.0, known_at="2030-01-01T21:05:00+00:00",
                     source="alpaca", vintage_id="v1")
        m = measure_risk_inputs(bars + [future], "SPY", _decision())
        assert m.measurement_valid is True
        assert m.n_bars == len(bars)  # future bar excluded


class TestOrderSizeAdequacy:
    def _m(self):
        return measure_risk_inputs(_bars(), "SPY", _decision())

    def test_small_order_adequate(self):
        m = self._m()
        res = assess_liquidity_adequacy(
            m, order_notional_cents=max(1, m.adv_cents // 1000),
            max_participation_frac=0.01, max_spread_bps=100_000.0,
            max_data_age_secs=7200)
        assert res["adequate"] is True
        assert res["grants_authority"] is False
        assert res["spread_is_proxy"] is True

    def test_large_order_inadequate(self):
        m = self._m()
        res = assess_liquidity_adequacy(
            m, order_notional_cents=m.adv_cents,
            max_participation_frac=0.01, max_spread_bps=100_000.0,
            max_data_age_secs=7200)
        assert res["adequate"] is False
        assert "participation_exceeds_cap" in res["reasons"]

    def test_zero_adv_inadequate(self):
        m = measure_risk_inputs(_bars(volume=0.0), "SPY", _decision())
        res = assess_liquidity_adequacy(
            m, order_notional_cents=10_000,
            max_participation_frac=0.01, max_spread_bps=100_000.0,
            max_data_age_secs=7200)
        assert res["adequate"] is False
        assert "adv_unavailable_or_zero" in res["reasons"]

    def test_thresholds_required(self):
        with pytest.raises(TypeError):
            assess_liquidity_adequacy(self._m(), order_notional_cents=1000)


class TestPolicyUnchanged:
    def test_r2_still_blocks_on_unknown(self):
        ms = MarketState(as_of="2026-11-26T21:00:00+00:00", avg_corr=0.4,
                         vol_ann=0.15, liquidity_score=None, data_age_secs=None,
                         model_disagreement=None, n_assets=10)
        d = decide(ms)
        assert d.permits_new_risk is False
        assert d.rule_id == "R2_DATA_UNKNOWN"

    def test_measurement_does_not_touch_market_state(self):
        m = measure_risk_inputs(_bars(), "SPY", _decision())
        ms = MarketState(as_of="2026-11-26T21:00:00+00:00", avg_corr=0.4,
                         vol_ann=0.15, liquidity_score=None, data_age_secs=None,
                         n_assets=10)
        assert ms.liquidity_score is None
        assert decide(ms).permits_new_risk is False
        assert m.measurement_valid is True
