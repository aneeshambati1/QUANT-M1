"""Batch 21: Dolt equity adapter (offline). Raw prices, fail-closed, no promotion."""
from __future__ import annotations

import pandas as pd
import pytest
import exchange_calendars as xcals

from quant_m1.data.adapters.dolt_equities import (
    parse_dolt_rows, dolt_bars, measure_dolt, DEFAULT_SOURCE_LABEL, PRICE_BASIS,
)
from quant_m1.data.risk_inputs import (
    infer_feed_scope, measure_risk_inputs, assess_liquidity_adequacy,
)
from scripts.audit_dolt_equities import compare_adv, PANEL_FINDINGS, CAVEATS

CAL = xcals.get_calendar("XNYS")
SESSIONS = [d.date().isoformat() for d in
            CAL.sessions_in_range("2026-09-01", "2026-11-27")]


def _rows(n=30, volume=60_000_000):
    out, c = [], 700.0
    for d in SESSIONS[:n]:
        o = c * 1.001
        h, l = max(o, c) * 1.01, min(o, c) * 0.99
        out.append({"date": d, "open": o, "high": h, "low": l,
                    "close": c, "volume": volume})
        c *= 1.0005
    return out


def _received(n=30):
    last = SESSIONS[:n][-1]
    return (CAL.session_close(pd.Timestamp(last)).tz_convert("UTC")
            + pd.Timedelta(minutes=5)).isoformat()


def _decision(n=30):
    last = SESSIONS[:n][-1]
    return (CAL.session_close(pd.Timestamp(last)).tz_convert("UTC")
            + pd.Timedelta(hours=1)).isoformat()


class TestParsing:
    def test_valid_rows(self):
        r = parse_dolt_rows("SPY", _rows())
        assert len(r) == 30 and "T" in r[0]["ts"]

    def test_null_volume_raises(self):
        rows = _rows()
        rows[3]["volume"] = None
        with pytest.raises(ValueError, match="missing/NULL"):
            parse_dolt_rows("SPY", rows)

    def test_null_close_raises(self):
        rows = _rows()
        rows[3]["close"] = None
        with pytest.raises(ValueError):
            parse_dolt_rows("SPY", rows)

    def test_negative_volume_raises(self):
        rows = _rows()
        rows[3]["volume"] = -1
        with pytest.raises(ValueError, match="negative"):
            parse_dolt_rows("SPY", rows)

    def test_non_finite_raises(self):
        rows = _rows()
        rows[3]["high"] = float("nan")
        with pytest.raises(ValueError, match="non-finite"):
            parse_dolt_rows("SPY", rows)

    def test_sorted_ascending(self):
        r = parse_dolt_rows("SPY", list(reversed(_rows())))
        assert [x["ts"] for x in r] == sorted(x["ts"] for x in r)


class TestRawPriceBasis:
    def test_adj_factor_is_one(self):
        bars = dolt_bars("SPY", _rows(), received_at=_received())
        assert all(b.adj_factor == 1.0 for b in bars)

    def test_price_basis_label(self):
        assert PRICE_BASIS == "RAW_UNADJUSTED_VERIFIED"

    def test_split_evidence_recorded(self):
        assert "499.23" in PANEL_FINDINGS["raw_price_evidence"]
        assert "129.04" in PANEL_FINDINGS["raw_price_evidence"]


class TestMeasurement:
    def test_measures_valid(self):
        m = measure_dolt("SPY", _rows(), _decision(), received_at=_received())
        assert m.measurement_valid is True
        assert m.adv_cents is not None and m.adv_cents > 0
        assert m.lag_basis == "NOT_OBSERVED"

    def test_scope_unknown_no_promotion(self):
        assert infer_feed_scope(DEFAULT_SOURCE_LABEL) == "UNKNOWN"
        m = measure_dolt("SPY", _rows(), _decision(), received_at=_received())
        assert m.feed_scope == "UNKNOWN"
        assert m.provenance["adv_is_consolidated"] is False

    def test_adequacy_still_blocked(self):
        m = measure_dolt("SPY", _rows(), _decision(), received_at=_received())
        res = assess_liquidity_adequacy(
            m, order_notional_cents=10_000, max_participation_frac=0.01,
            max_spread_bps=100.0, max_data_age_secs=86_400, quoted_spread_bps=1.0)
        assert res["adequate"] is False

    def test_cannot_claim_consolidated(self):
        bars = dolt_bars("SPY", _rows(), received_at=_received())
        m = measure_risk_inputs(bars, "SPY", _decision(), feed_scope="CONSOLIDATED")
        assert m.measurement_valid is False
        assert any("feed_scope_source_mismatch" in r for r in m.reasons)

    def test_short_history_invalid(self):
        m = measure_dolt("SPY", _rows(n=5), _decision(n=5),
                         received_at=_received(n=5))
        assert m.measurement_valid is False


class TestAuditRecord:
    def test_breadth_and_delistings_recorded(self):
        assert PANEL_FINDINGS["distinct_symbols"] == 22029
        assert PANEL_FINDINGS["symbols_last_before_2026_01_01"] == 7416
        assert PANEL_FINDINGS["symbols_last_before_2026_01_01"] > 0

    def test_adv_ratios(self):
        assert compare_adv(int(46.61e9 * 100), 1.33e9) == pytest.approx(35.0, rel=0.01)
        assert compare_adv(int(46.61e9 * 100), 47.67e9) == pytest.approx(0.978, rel=0.01)

    def test_no_baseline_returns_none(self):
        assert compare_adv(None, 1.0) is None
        assert compare_adv(100, 0) is None

    def test_caveats_preserve_limits(self):
        joined = " ".join(CAVEATS)
        assert "UNDOCUMENTED" in joined
        assert "PROXY" in joined
        assert "does not imply an edge" in joined
