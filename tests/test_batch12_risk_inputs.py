"""Batch 12 (corrected): session-close timing, lag basis, feed-scope consistency."""
from __future__ import annotations

import pandas as pd
import pytest
import exchange_calendars as xcals

from quant_m1.data.pit import Bar
from quant_m1.data.risk_inputs import (
    bars_from_rows, measure_risk_inputs, assess_liquidity_adequacy,
    infer_feed_scope, SPREAD_PROXY_METHOD,
)
from quant_m1.meta.state import MarketState
from quant_m1.meta.policy import decide

CAL = xcals.get_calendar("XNYS")
SESSIONS = [d.date().isoformat() for d in
            CAL.sessions_in_range("2026-09-01", "2026-11-27")]


def _session_close_utc(date_str):
    return CAL.session_close(pd.Timestamp(date_str)).tz_convert("UTC")


def _row(date_str, close=100.0, volume=1_000_000.0, known_at=None):
    ts = pd.Timestamp(date_str).tz_localize("America/New_York")
    o = close * 1.001
    h, l = max(o, close) * 1.01, min(o, close) * 0.99
    if known_at is None:
        known_at = (_session_close_utc(date_str)
                    + pd.Timedelta(minutes=5)).isoformat()
    return {"ts": ts.isoformat(), "open": o, "high": h, "low": l,
            "close": close, "volume": volume, "known_at": known_at}


def _bars(dates=None, source="alpaca", **kw):
    dates = dates or SESSIONS
    return bars_from_rows("SPY", [_row(d, **kw) for d in dates],
                          source=source, vintage_id="v1")


def _after_close(date_str, minutes=60):
    close = CAL.session_close(pd.Timestamp(date_str))
    return (close + pd.Timedelta(minutes=minutes)).tz_convert("UTC").isoformat()


class TestBoundaryFailClosed:
    def test_missing_volume_raises(self):
        rows = [_row(d) for d in SESSIONS]
        del rows[5]["volume"]
        with pytest.raises(ValueError, match="missing required fields"):
            bars_from_rows("SPY", rows, source="a", vintage_id="v1")

    def test_missing_high_raises(self):
        rows = [_row(d) for d in SESSIONS]
        del rows[5]["high"]
        with pytest.raises(ValueError):
            bars_from_rows("SPY", rows, source="a", vintage_id="v1")

    def test_bare_date_refused(self):
        rows = [_row(d) for d in SESSIONS]
        rows[5]["ts"] = "2026-09-08"
        with pytest.raises(ValueError, match="full ISO instant"):
            bars_from_rows("SPY", rows, source="a", vintage_id="v1")

    def test_non_finite_price_rejected(self):
        rows = [_row(d) for d in SESSIONS]
        rows[5]["close"] = float("nan")
        with pytest.raises(ValueError):
            bars_from_rows("SPY", rows, source="a", vintage_id="v1")

    def test_inconsistent_ohlc_rejected(self):
        rows = [_row(d) for d in SESSIONS]
        rows[5]["high"] = rows[5]["low"] * 0.5
        with pytest.raises(ValueError):
            bars_from_rows("SPY", rows, source="a", vintage_id="v1")


class TestSessionCloseTiming:
    def test_early_close_session_used(self):
        m = measure_risk_inputs(_bars(), "SPY", _after_close("2026-11-27"))
        assert m.measurement_valid is True
        assert m.window_end_session == "2026-11-27"
        assert m.window_end_close_ts == "2026-11-27T18:00:00Z"

    def test_dst_transition_handled(self):
        m = measure_risk_inputs(_bars(), "SPY", _after_close("2026-10-30"))
        assert m.window_end_session == "2026-10-30"
        assert m.window_end_close_ts == "2026-10-30T20:00:00Z"

    def test_regular_est_close_is_21z(self):
        m = measure_risk_inputs(_bars(), "SPY", _after_close("2026-11-25"))
        assert m.window_end_close_ts == "2026-11-25T21:00:00Z"

    def test_data_age_measured_from_close_not_vendor_stamp(self):
        m = measure_risk_inputs(_bars(), "SPY", _after_close("2026-11-27", 60))
        assert m.data_age_secs == 3600

    def test_vendor_timestamp_preserved(self):
        m = measure_risk_inputs(_bars(), "SPY", _after_close("2026-11-27"))
        assert m.provenance["vendor_ts"] == pd.Timestamp(
            "2026-11-27").tz_localize("America/New_York").isoformat()
        assert m.provenance["latest_session_close_ts"] == "2026-11-27T18:00:00Z"

    def test_unclosed_session_excluded(self):
        rows = [_row(d) for d in SESSIONS if d != "2026-11-27"]
        rows.append(_row("2026-11-27", known_at="2026-11-27T16:00:00+00:00"))
        bars = bars_from_rows("SPY", rows, source="alpaca", vintage_id="v1")
        m = measure_risk_inputs(bars, "SPY", "2026-11-27T17:00:00+00:00")
        assert m.window_end_session == "2026-11-25"
        assert m.provenance["n_excluded_unclosed_sessions"] >= 1

    def test_n_sessions_renamed(self):
        m = measure_risk_inputs(_bars(), "SPY", _after_close("2026-11-27"))
        assert "n_sessions" in m.provenance
        assert "n_revisions_resolved" not in m.provenance


class TestLagBasis:
    def test_backfill_lag_not_observed(self):
        m = measure_risk_inputs(_bars(), "SPY", _after_close("2026-11-27"))
        assert m.ingestion_lag_secs is None
        assert m.lag_basis == "NOT_OBSERVED"
        assert m.provenance["field_labels"]["ingestion_lag_secs"] == "NOT_OBSERVED"

    def test_observed_receipt_lag_measured(self):
        rows = []
        for d in SESSIONS:
            receipt = (_session_close_utc(d) + pd.Timedelta(minutes=10)).isoformat()
            rows.append(_row(d, known_at=receipt))
        bars = bars_from_rows("SPY", rows, source="alpaca", vintage_id="v1")
        m = measure_risk_inputs(bars, "SPY", _after_close("2026-11-27"),
                                lag_basis="SELF_STAMPED_RECEIPT")
        assert m.measurement_valid is True
        assert m.ingestion_lag_secs == 600
        assert m.provenance["field_labels"]["ingestion_lag_secs"] == "MEASURED"

    def test_invalid_lag_basis_rejected(self):
        with pytest.raises(ValueError):
            measure_risk_inputs(_bars(), "SPY", _after_close("2026-11-27"),
                                lag_basis="GUESSED")


class TestFeedScopeConsistency:
    def test_inference(self):
        assert infer_feed_scope("alpaca:iex:raw") == "IEX_ONLY"
        assert infer_feed_scope("alpaca:sip:raw") == "CONSOLIDATED"
        assert infer_feed_scope("alpaca") == "UNKNOWN"

    def test_omitted_scope_is_inferred(self):
        m = measure_risk_inputs(_bars(source="alpaca:iex:raw"), "SPY",
                                _after_close("2026-11-27"))
        assert m.feed_scope == "IEX_ONLY"
        assert m.provenance["adv_is_consolidated"] is False

    def test_mislabelled_consolidated_rejected(self):
        m = measure_risk_inputs(_bars(source="alpaca:iex:raw"), "SPY",
                                _after_close("2026-11-27"), feed_scope="CONSOLIDATED")
        assert m.measurement_valid is False
        assert any("feed_scope_source_mismatch" in r for r in m.reasons)
        assert m.adv_cents is None
        assert m.provenance["adv_is_consolidated"] is False

    def test_mislabelled_iex_on_sip_rejected(self):
        m = measure_risk_inputs(_bars(source="alpaca:sip:raw"), "SPY",
                                _after_close("2026-11-27"), feed_scope="IEX_ONLY")
        assert m.measurement_valid is False

    def test_unknown_source_cannot_claim_consolidated(self):
        m = measure_risk_inputs(_bars(source="alpaca"), "SPY",
                                _after_close("2026-11-27"), feed_scope="CONSOLIDATED")
        assert m.measurement_valid is False

    def test_matching_claim_accepted(self):
        m = measure_risk_inputs(_bars(source="alpaca:sip:raw"), "SPY",
                                _after_close("2026-11-27"), feed_scope="CONSOLIDATED")
        assert m.measurement_valid is True
        assert m.provenance["adv_is_consolidated"] is True


class TestMeasurementIntegrity:
    def test_no_universal_score(self):
        m = measure_risk_inputs(_bars(), "SPY", _after_close("2026-11-27"))
        assert not hasattr(m, "liquidity_score")
        assert "liquidity_score" not in m.as_dict()

    def test_spread_is_proxy(self):
        m = measure_risk_inputs(_bars(), "SPY", _after_close("2026-11-27"))
        assert m.provenance["field_labels"]["spread_proxy_bps"] == "PROXY"
        assert m.spread_proxy_method == SPREAD_PROXY_METHOD

    def test_insufficient_sessions_invalid(self):
        m = measure_risk_inputs(_bars(dates=SESSIONS[:5]), "SPY",
                                _after_close(SESSIONS[4]))
        assert m.measurement_valid is False
        assert m.adv_cents is None

    def test_stale_threshold_fails_closed(self):
        m = measure_risk_inputs(_bars(), "SPY", _after_close("2026-11-27"),
                                max_data_age_secs=60)
        assert m.measurement_valid is False
        assert any("stale_bars" in r for r in m.reasons)

    def test_zero_volume_flagged(self):
        m = measure_risk_inputs(_bars(volume=0.0), "SPY", _after_close("2026-11-27"))
        assert m.zero_volume_window is True
        assert m.adv_cents == 0

    def test_never_permits_risk(self):
        m = measure_risk_inputs(_bars(), "SPY", _after_close("2026-11-27"))
        assert m.permits_new_risk is False and m.grants_authority is False


class TestFeedScopeAdequacy:
    def _m(self, scope):
        src = {"IEX_ONLY": "alpaca:iex:raw",
               "CONSOLIDATED": "alpaca:sip:raw",
               "UNKNOWN": "alpaca"}[scope]
        return measure_risk_inputs(_bars(source=src), "SPY",
                                   _after_close("2026-11-27"), feed_scope=scope)

    def test_iex_rejected(self):
        m = self._m("IEX_ONLY")
        res = assess_liquidity_adequacy(
            m, order_notional_cents=max(1, m.adv_cents // 1000),
            max_participation_frac=0.01, max_spread_bps=100.0,
            max_data_age_secs=7200, quoted_spread_bps=1.0)
        assert res["adequate"] is False
        assert any("feed_scope_not_consolidated" in r for r in res["reasons"])

    def test_unknown_rejected(self):
        m = self._m("UNKNOWN")
        res = assess_liquidity_adequacy(
            m, order_notional_cents=1000, max_participation_frac=0.01,
            max_spread_bps=100.0, max_data_age_secs=7200, quoted_spread_bps=1.0)
        assert res["adequate"] is False

    def test_consolidated_requires_quoted_spread(self):
        m = self._m("CONSOLIDATED")
        res = assess_liquidity_adequacy(
            m, order_notional_cents=max(1, m.adv_cents // 1000),
            max_participation_frac=0.01, max_spread_bps=100.0,
            max_data_age_secs=7200)
        assert res["adequate"] is False
        assert "quoted_spread_unvalidated" in res["reasons"]

    def test_consolidated_plus_quote_adequate(self):
        m = self._m("CONSOLIDATED")
        res = assess_liquidity_adequacy(
            m, order_notional_cents=max(1, m.adv_cents // 1000),
            max_participation_frac=0.01, max_spread_bps=100.0,
            max_data_age_secs=7200, quoted_spread_bps=1.0)
        assert res["adequate"] is True
        assert res["grants_authority"] is False

    def test_large_order_inadequate(self):
        m = self._m("CONSOLIDATED")
        res = assess_liquidity_adequacy(
            m, order_notional_cents=m.adv_cents,
            max_participation_frac=0.01, max_spread_bps=100.0,
            max_data_age_secs=7200, quoted_spread_bps=1.0)
        assert "participation_exceeds_cap" in res["reasons"]

    def test_adv_not_labelled_consolidated_for_iex(self):
        m = self._m("IEX_ONLY")
        assert m.provenance["adv_is_consolidated"] is False


class TestPolicyUnchanged:
    def test_r2_still_blocks(self):
        ms = MarketState(as_of="2026-11-26T21:00:00+00:00", avg_corr=0.4,
                         vol_ann=0.15, liquidity_score=None, data_age_secs=None,
                         n_assets=10)
        d = decide(ms)
        assert d.permits_new_risk is False
        assert d.rule_id == "R2_DATA_UNKNOWN"

    def test_measurement_does_not_touch_market_state(self):
        m = measure_risk_inputs(_bars(source="alpaca:sip:raw"), "SPY",
                                _after_close("2026-11-27"), feed_scope="CONSOLIDATED")
        ms = MarketState(as_of="2026-11-26T21:00:00+00:00", avg_corr=0.4,
                         vol_ann=0.15, liquidity_score=None, data_age_secs=None,
                         n_assets=10)
        assert m.measurement_valid is True
        assert ms.liquidity_score is None
        assert decide(ms).permits_new_risk is False
