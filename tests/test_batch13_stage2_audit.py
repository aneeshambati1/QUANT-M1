"""Batch 13: Stage-2 audit report builder (offline, no network, no policy change)."""
from __future__ import annotations

import pandas as pd
import pytest
import exchange_calendars as xcals

from quant_m1.data.risk_inputs import bars_from_rows
from quant_m1.meta.state import MarketState
from quant_m1.meta.policy import decide
from scripts.audit_risk_inputs import build_audit_report, CAVEATS

CAL = xcals.get_calendar("XNYS")


def _rows(n=30, volume=1_000_000.0):
    sessions = [d.date().isoformat() for d in
                CAL.sessions_in_range("2026-09-01", "2026-11-27")][:n]
    out, c = [], 100.0
    for d in sessions:
        ts = pd.Timestamp(d).tz_localize("America/New_York")
        close_utc = CAL.session_close(pd.Timestamp(d)).tz_convert("UTC")
        o = c * 1.001
        h, l = max(o, c) * 1.01, min(o, c) * 0.99
        out.append({"ts": ts.isoformat(), "open": o, "high": h, "low": l,
                    "close": c, "volume": volume,
                    "known_at": (close_utc + pd.Timedelta(minutes=5)).isoformat()})
        c *= 1.0005
    return out


def _bars_by_sym(n=30):
    return {s: bars_from_rows(s, _rows(n=n), source="alpaca:iex:raw",
                              vintage_id="v1") for s in ("SPY", "QQQ")}


def _decision(n=30):
    last = _rows(n=n)[-1]["ts"]
    d = pd.Timestamp(last).tz_convert("UTC").date().isoformat()
    close = CAL.session_close(pd.Timestamp(d)).tz_convert("UTC")
    return (close + pd.Timedelta(hours=1)).isoformat()


class TestAuditReport:
    def test_valid_symbols_measured(self):
        rep = build_audit_report(_bars_by_sym(), _decision(),
                                 feed="iex", adjustment="raw")
        assert rep["n_symbols"] == 2
        assert rep["n_valid"] == 2
        assert rep["symbols"]["SPY"]["measurement_valid"] is True

    def test_no_permission_fields_true(self):
        rep = build_audit_report(_bars_by_sym(), _decision(),
                                 feed="iex", adjustment="raw")
        assert rep["policy_changed"] is False
        assert rep["permits_new_risk"] is False
        assert rep["grants_authority"] is False

    def test_caveats_disclosed(self):
        rep = build_audit_report(_bars_by_sym(), _decision(),
                                 feed="iex", adjustment="raw")
        assert rep["caveats"] == list(CAVEATS)
        assert rep["availability_lag_is_vendor_latency"] is False
        assert rep["known_at_basis"] == "self_stamped_receipt"
        assert any("IEX vs SIP" in c for c in rep["caveats"])

    def test_short_history_reported_invalid_not_fabricated(self):
        bars = {"SPY": bars_from_rows("SPY", _rows(n=5), source="a", vintage_id="v1")}
        rep = build_audit_report(bars, _decision(n=5), feed="iex", adjustment="raw")
        assert rep["n_invalid"] == 1
        s = rep["symbols"]["SPY"]
        assert s["measurement_valid"] is False
        assert s["adv_cents"] is None
        assert s["spread_proxy_bps"] is None

    def test_stale_threshold_fails_closed(self):
        rep = build_audit_report(_bars_by_sym(), _decision(), feed="iex",
                                 adjustment="raw", max_data_age_secs=60)
        assert rep["n_valid"] == 0
        assert any("stale_bars" in r
                   for r in rep["symbols"]["SPY"]["reasons"])

    def test_empty_input_reported(self):
        rep = build_audit_report({}, _decision(), feed="iex", adjustment="raw")
        assert rep["n_symbols"] == 0
        assert rep["n_valid"] == 0


class TestPolicyStillUnchanged:
    def test_r2_blocks_after_audit(self):
        build_audit_report(_bars_by_sym(), _decision(), feed="iex", adjustment="raw")
        ms = MarketState(as_of="2026-11-26T21:00:00+00:00", avg_corr=0.4,
                         vol_ann=0.15, liquidity_score=None, data_age_secs=None,
                         n_assets=10)
        d = decide(ms)
        assert d.permits_new_risk is False
        assert d.rule_id == "R2_DATA_UNKNOWN"
