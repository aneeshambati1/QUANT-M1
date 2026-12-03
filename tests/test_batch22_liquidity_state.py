"""Batch 22: measured liquidity/age -> MarketState. No fabrication, no authority."""
from __future__ import annotations

import pandas as pd
import pytest
import exchange_calendars as xcals

from quant_m1.data.risk_inputs import bars_from_rows, measure_risk_inputs
from quant_m1.data.liquidity_state import derive_liquidity_state, DAILY_TAU_SECS
from quant_m1.meta.state import MarketState
from quant_m1.meta.policy import decide

CAL = xcals.get_calendar("XNYS")
SESSIONS = [d.date().isoformat() for d in
            CAL.sessions_in_range("2026-09-01", "2026-11-27")]


def _close_utc(d):
    return CAL.session_close(pd.Timestamp(d)).tz_convert("UTC")


def _measure(sym="SPY", volume=60_000_000.0, source="dolt:post-no-preference",
             age_hours=12):
    rows, c = [], 700.0
    for d in SESSIONS:
        o = c * 1.001
        h, l = max(o, c) * 1.01, min(o, c) * 0.99
        rows.append({"ts": pd.Timestamp(d).tz_localize("America/New_York").isoformat(),
                     "open": o, "high": h, "low": l, "close": c,
                     "volume": volume,
                     "known_at": (_close_utc(d) + pd.Timedelta(minutes=5)).isoformat()})
        c *= 1.0005
    bars = bars_from_rows(sym, rows, source=source, vintage_id="v1")
    cut = (_close_utc(SESSIONS[-1]) + pd.Timedelta(hours=age_hours)).isoformat()
    return measure_risk_inputs(bars, sym, cut)


def _derive(ms, **kw):
    return derive_liquidity_state(
        ms, order_notional_cents=kw.get("notional", 1_000_000),
        max_participation_frac=kw.get("cap", 0.01),
        tau_data_secs=kw.get("tau", DAILY_TAU_SECS))


class TestDerivation:
    def test_liquid_panel_scores_one(self):
        r = _derive({"SPY": _measure(), "QQQ": _measure("QQQ")})
        assert r.liquidity_score == 1.0
        assert r.n_usable == 2
        assert r.data_age_secs is not None

    def test_no_measurements_is_unknown_not_zero(self):
        r = _derive({})
        assert r.liquidity_score is None
        assert r.data_age_secs is None
        assert "no_measurements" in r.reasons

    def test_all_unusable_is_measured_zero(self):
        r = _derive({"SPY": _measure()}, notional=10**14)
        assert r.liquidity_score == 0.0
        assert "no_symbol_supports_declared_order" in r.reasons

    def test_thin_symbol_reduces_score(self):
        r = _derive({"SPY": _measure(), "UUP": _measure("UUP", volume=1_000)})
        assert r.liquidity_score == 0.5
        assert r.per_symbol["UUP"]["usable"] is False

    def test_worst_age_used_not_average(self):
        fresh = _measure("SPY", age_hours=1)
        stale = _measure("QQQ", age_hours=30)
        r = _derive({"SPY": fresh, "QQQ": stale})
        assert r.data_age_secs == max(fresh.data_age_secs, stale.data_age_secs)

    def test_invalid_measurement_excluded(self):
        bad = _measure("SPY", volume=0.0)
        r = _derive({"SPY": bad})
        assert r.per_symbol["SPY"]["usable"] is False

    def test_feed_scope_filter(self):
        m = _measure()
        r = derive_liquidity_state({"SPY": m}, order_notional_cents=1_000_000,
                                   max_participation_frac=0.01,
                                   tau_data_secs=DAILY_TAU_SECS,
                                   acceptable_feed_scopes=("CONSOLIDATED",))
        assert r.liquidity_score == 0.0
        assert "feed_scope_not_accepted" in " ".join(r.reasons)

    def test_tau_must_be_declared(self):
        with pytest.raises(TypeError):
            derive_liquidity_state({"SPY": _measure()},
                                   order_notional_cents=1000,
                                   max_participation_frac=0.01)

    def test_no_authority(self):
        d = _derive({"SPY": _measure()}).as_dict()
        assert d["grants_authority"] is False
        assert d["permits_new_risk"] is False


class TestPolicyIntegration:
    def test_intraday_tau_marks_daily_bar_stale(self):
        m = _measure()
        ms = MarketState(as_of="2026-11-28T06:00:00+00:00", avg_corr=0.4,
                         vol_ann=0.15, liquidity_score=1.0,
                         data_age_secs=m.data_age_secs, n_assets=10)
        assert ms.data_stale is True   # tau=120 default

    def test_daily_tau_clears_staleness(self):
        m = _measure()
        ms = MarketState(as_of="2026-11-28T06:00:00+00:00", avg_corr=0.4,
                         vol_ann=0.15, liquidity_score=1.0,
                         data_age_secs=m.data_age_secs,
                         tau_data_secs=DAILY_TAU_SECS, n_assets=10)
        assert ms.data_stale is False
        assert ms.data_unknown is False

    def test_measured_inputs_can_permit_risk(self):
        r = _derive({"SPY": _measure()})
        ms = MarketState(as_of="2026-11-28T06:00:00+00:00", avg_corr=0.4,
                         vol_ann=0.15, liquidity_score=r.liquidity_score,
                         data_age_secs=r.data_age_secs,
                         tau_data_secs=r.tau_data_secs, n_assets=10)
        d = decide(ms)
        assert d.rule_id != "R2_DATA_UNKNOWN"

    def test_unknown_still_blocks(self):
        ms = MarketState(as_of="2026-11-28T06:00:00+00:00", avg_corr=0.4,
                         vol_ann=0.15, liquidity_score=None,
                         data_age_secs=None, n_assets=10)
        assert decide(ms).rule_id == "R2_DATA_UNKNOWN"

    def test_zero_liquidity_triggers_shock_not_unknown(self):
        ms = MarketState(as_of="2026-11-28T06:00:00+00:00", avg_corr=0.4,
                         vol_ann=0.15, liquidity_score=0.0,
                         data_age_secs=3600, tau_data_secs=DAILY_TAU_SECS,
                         n_assets=10)
        assert ms.data_unknown is False
        assert ms.liquidity_shock is True
