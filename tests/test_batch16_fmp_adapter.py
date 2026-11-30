"""Batch 16: FMP EOD adapter (offline) + A/B comparison. No scope promotion."""
from __future__ import annotations

import pandas as pd
import pytest
import exchange_calendars as xcals

from quant_m1.data.adapters.fmp_eod import (
    parse_fmp_payload, fmp_bars, measure_fmp, DEFAULT_SOURCE_LABEL,
)
from quant_m1.data.risk_inputs import infer_feed_scope, assess_liquidity_adequacy
from scripts.audit_fmp_vs_iex import classify_scale, compare_symbol, build_report

CAL = xcals.get_calendar("XNYS")
SESSIONS = [d.date().isoformat() for d in
            CAL.sessions_in_range("2026-09-01", "2026-11-27")]


def _session_close_utc(date_str):
    return CAL.session_close(pd.Timestamp(date_str)).tz_convert("UTC")


def _payload(n=30, volume=30_000_000.0):
    out, c = [], 100.0
    for d in SESSIONS[:n]:
        o = c * 1.001
        h, l = max(o, c) * 1.01, min(o, c) * 0.99
        out.append({"date": d, "open": o, "high": h, "low": l,
                    "close": c, "adjClose": c, "volume": volume})
        c *= 1.0005
    return out


def _received(n=30):
    """Receipt stamp just after the LAST session's close in the payload.

    Backfill receipt must still be <= the decision cutoff, otherwise the bars
    are legitimately unknown at that cutoff (which is what the module enforces).
    """
    last = SESSIONS[:n][-1]
    return (_session_close_utc(last) + pd.Timedelta(minutes=5)).isoformat()


def _decision(n=30):
    last = SESSIONS[:n][-1]
    return (_session_close_utc(last) + pd.Timedelta(hours=1)).isoformat()


class TestParsing:
    def test_list_payload(self):
        rows = parse_fmp_payload("SPY", _payload())
        assert len(rows) == 30
        assert "T" in rows[0]["ts"]

    def test_v3_mapping_payload(self):
        rows = parse_fmp_payload("SPY", {"symbol": "SPY", "historical": _payload()})
        assert len(rows) == 30

    def test_missing_volume_raises(self):
        p = _payload()
        del p[3]["volume"]
        with pytest.raises(ValueError, match="missing required fields"):
            parse_fmp_payload("SPY", p)

    def test_non_finite_raises(self):
        p = _payload()
        p[3]["close"] = float("nan")
        with pytest.raises(ValueError, match="non-finite"):
            parse_fmp_payload("SPY", p)

    def test_empty_payload_raises(self):
        with pytest.raises(ValueError):
            parse_fmp_payload("SPY", [])

    def test_bad_date_raises(self):
        p = _payload()
        p[3]["date"] = "not-a-date"
        with pytest.raises(ValueError):
            parse_fmp_payload("SPY", p)

    def test_rows_sorted_ascending(self):
        p = list(reversed(_payload()))
        rows = parse_fmp_payload("SPY", p)
        assert [r["ts"] for r in rows] == sorted(r["ts"] for r in rows)


class TestMeasurement:
    def test_measures_valid(self):
        m = measure_fmp("SPY", _payload(), _decision(), received_at=_received())
        assert m.measurement_valid is True
        assert m.adv_cents is not None and m.adv_cents > 0
        assert m.ingestion_lag_secs is None
        assert m.lag_basis == "NOT_OBSERVED"

    def test_default_label_infers_unknown(self):
        assert infer_feed_scope(DEFAULT_SOURCE_LABEL) == "UNKNOWN"
        m = measure_fmp("SPY", _payload(), _decision(), received_at=_received())
        assert m.feed_scope == "UNKNOWN"
        assert m.provenance["adv_is_consolidated"] is False

    def test_adequacy_still_blocked(self):
        m = measure_fmp("SPY", _payload(), _decision(), received_at=_received())
        res = assess_liquidity_adequacy(
            m, order_notional_cents=10_000, max_participation_frac=0.01,
            max_spread_bps=100.0, max_data_age_secs=86_400, quoted_spread_bps=1.0)
        assert res["adequate"] is False
        assert any("feed_scope_not_consolidated" in r for r in res["reasons"])

    def test_cannot_claim_consolidated_with_default_label(self):
        from quant_m1.data.risk_inputs import measure_risk_inputs
        bars = fmp_bars("SPY", _payload(), received_at=_received())
        m = measure_risk_inputs(bars, "SPY", _decision(), feed_scope="CONSOLIDATED")
        assert m.measurement_valid is False
        assert any("feed_scope_source_mismatch" in r for r in m.reasons)

    def test_short_history_invalid(self):
        m = measure_fmp("SPY", _payload(n=5), _decision(n=5),
                        received_at=_received(n=5))
        assert m.measurement_valid is False

    def test_future_receipt_is_unknown_at_cutoff(self):
        # Deliberately stamp receipt AFTER the cutoff: bars must be excluded.
        m = measure_fmp("SPY", _payload(), _decision(),
                        received_at="2027-01-01T00:00:00+00:00")
        assert m.measurement_valid is False
        assert "no_bars_available_at_cutoff" in m.reasons


class TestComparison:
    def test_scale_classification(self):
        assert classify_scale(None) == "NO_BASELINE"
        assert classify_scale(30.0) == "VOLUME_SCALE_MUCH_LARGER_THAN_BASELINE"
        assert classify_scale(1.0) == "VOLUME_SCALE_SIMILAR_TO_BASELINE"
        assert classify_scale(0.2) == "VOLUME_SCALE_SMALLER_THAN_BASELINE"

    def test_compare_never_promotes(self):
        m = measure_fmp("SPY", _payload(), _decision(),
                        received_at=_received()).as_dict()
        cmp = compare_symbol(m, {"adv_cents": m["adv_cents"] // 30,
                                 "spread_proxy_bps": 20.0})
        assert cmp["adv_ratio_fmp_over_baseline"] > 5
        assert cmp["feed_scope_promoted"] is False

    def test_report_no_authority(self):
        m = measure_fmp("SPY", _payload(), _decision(),
                        received_at=_received()).as_dict()
        rep = build_report({"SPY": m}, {}, start="2026-09-01", end="2026-11-27",
                           decision_ts=_decision(), endpoint="stable")
        assert rep["feed_scope_promoted"] is False
        assert rep["policy_changed"] is False
        assert rep["grants_authority"] is False
        assert any("evidence" in c for c in rep["caveats"])
