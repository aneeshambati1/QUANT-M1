"""Batch 24: total-return + PIT universe. Causality, fail-closed, no authority."""
from __future__ import annotations

import numpy as np
import pytest

from quant_m1.data.total_return import (
    build_total_returns, cumulate_total_return,
    DividendEvent, SplitEvent,
    parse_dividend_rows, parse_split_rows,
    corporate_action_coverage,
)
from quant_m1.data.pit_universe import (
    investable_on, parse_symbol_rows, build_bar_dates,
    universe_snapshot, SymbolMeta,
)


class TestTotalReturn:
    def test_pure_price_return(self):
        c = [100.0, 105.0, 110.0]
        d = ["2026-01-02", "2026-01-03", "2026-01-04"]
        r = build_total_returns("X", c, d)
        assert r[0] == pytest.approx(0.05)
        assert r[1] == pytest.approx(110/105 - 1)

    def test_dividend_added(self):
        c = [100.0, 102.0]
        d = ["2026-01-02", "2026-01-03"]
        divs = [DividendEvent("X", "2026-01-03", 2.0)]
        r = build_total_returns("X", c, d, dividends=divs)
        assert r[0] == pytest.approx((102 + 2) / 100 - 1)

    def test_split_on_day(self):
        c = [500.0, 125.0]
        d = ["2026-01-02", "2026-01-03"]
        splits = [SplitEvent("X", "2026-01-03", 4.0)]
        r = build_total_returns("X", c, d, splits=splits)
        assert r[0] == pytest.approx((125 * 4) / 500 - 1)

    def test_split_plus_dividend(self):
        c = [500.0, 126.0]
        d = ["2026-01-02", "2026-01-03"]
        splits = [SplitEvent("X", "2026-01-03", 4.0)]
        divs = [DividendEvent("X", "2026-01-03", 1.0)]
        r = build_total_returns("X", c, d, dividends=divs, splits=splits)
        assert r[0] == pytest.approx((126 * 4 + 1) / 500 - 1)

    def test_other_symbol_ignored(self):
        c = [100.0, 101.0]
        d = ["2026-01-02", "2026-01-03"]
        divs = [DividendEvent("Y", "2026-01-03", 50.0)]
        r = build_total_returns("X", c, d, dividends=divs)
        assert r[0] == pytest.approx(0.01)

    def test_non_trading_ex_date_rolls_forward(self):
        c = [100.0, 102.0]
        d = ["2026-01-02", "2026-01-05"]  # Jan 3-4 weekend
        divs = [DividendEvent("X", "2026-01-03", 1.0)]  # Saturday
        r = build_total_returns("X", c, d, dividends=divs)
        assert r[0] == pytest.approx((102 + 1) / 100 - 1)

    def test_first_day_excluded(self):
        c = [100.0]
        d = ["2026-01-02"]
        r = build_total_returns("X", c, d)
        assert len(r) == 0

    def test_non_positive_close_raises(self):
        with pytest.raises(ValueError):
            build_total_returns("X", [100.0, -1.0], ["a", "b"])

    def test_unsorted_dates_raises(self):
        with pytest.raises(ValueError):
            build_total_returns("X", [100.0, 101.0], ["2026-01-03", "2026-01-02"])

    def test_cumulate(self):
        r = np.array([0.05, 0.03, -0.01])
        out = cumulate_total_return(r, anchor_date="2026-01-02")
        assert out["levels"][0] == pytest.approx(1.05)
        assert out["final_return"] == pytest.approx(1.05 * 1.03 * 0.99 - 1)
        assert out["grants_authority"] is False


class TestParsers:
    """Corporate-action parsers pinned to the ATTESTED local Dolt schema.

    Attested 2026-12-03 against /content/stocks:
      split(act_symbol, ex_date, to_factor, for_factor) PK(act_symbol, ex_date)
      dividend(act_symbol, ex_date, amount)             PK(act_symbol, ex_date)
    Parsers must RAISE on anything else. Silent skips are the poison case.
    """

    def test_dividend_parse(self):
        rows = [{"act_symbol": "SPY", "ex_date": "2026-01-15", "amount": 1.75}]
        evts = parse_dividend_rows(rows)
        assert len(evts) == 1
        assert evts[0].amount == 1.75
        assert evts[0].ex_date == "2026-01-15"

    def test_dividend_decimal_string_accepted(self):
        rows = [{"act_symbol": "SPY", "ex_date": "2026-01-15", "amount": "1.75000"}]
        assert parse_dividend_rows(rows)[0].amount == 1.75

    def test_dividend_empty_symbol_raises(self):
        rows = [{"act_symbol": "", "ex_date": "2026-01-15", "amount": 1.0}]
        with pytest.raises(ValueError):
            parse_dividend_rows(rows)

    def test_dividend_missing_ex_date_raises(self):
        rows = [{"act_symbol": "X", "ex_date": "", "amount": 1.0}]
        with pytest.raises(ValueError):
            parse_dividend_rows(rows)

    def test_dividend_null_amount_raises_never_zero(self):
        rows = [{"act_symbol": "X", "ex_date": "2026-01-15", "amount": None}]
        with pytest.raises(ValueError):
            parse_dividend_rows(rows)

    def test_dividend_negative_amount_raises(self):
        rows = [{"act_symbol": "X", "ex_date": "2026-01-15", "amount": -1.0}]
        with pytest.raises(ValueError):
            parse_dividend_rows(rows)

    def test_dividend_extra_column_raises(self):
        rows = [{"act_symbol": "X", "ex_date": "2026-01-15", "amount": 1.0,
                 "pay_date": "2026-02-01"}]
        with pytest.raises(ValueError):
            parse_dividend_rows(rows)

    def test_dividend_duplicate_pk_raises(self):
        rows = [{"act_symbol": "X", "ex_date": "2026-01-15", "amount": 1.0},
                {"act_symbol": "X", "ex_date": "2026-01-15", "amount": 2.0}]
        with pytest.raises(ValueError):
            parse_dividend_rows(rows)

    def test_split_parse_attested_to_for(self):
        rows = [{"act_symbol": "AAPL", "ex_date": "2020-08-31",
                 "to_factor": "4.00000", "for_factor": "1.00000"}]
        evts = parse_split_rows(rows)
        assert len(evts) == 1
        assert evts[0].symbol == "AAPL"
        assert evts[0].date == "2020-08-31"
        assert evts[0].ratio == 4.0

    def test_split_reverse_ratio(self):
        rows = [{"act_symbol": "X", "ex_date": "2026-01-05",
                 "to_factor": 1.0, "for_factor": 5.0}]
        assert parse_split_rows(rows)[0].ratio == pytest.approx(0.2)

    def test_split_aapl_both_attested_rows(self):
        rows = [{"act_symbol": "AAPL", "ex_date": "2014-06-09",
                 "to_factor": "7.00000", "for_factor": "1.00000"},
                {"act_symbol": "AAPL", "ex_date": "2020-08-31",
                 "to_factor": "4.00000", "for_factor": "1.00000"}]
        evts = parse_split_rows(rows)
        assert [e.ratio for e in evts] == [7.0, 4.0]

    def test_split_legacy_from_to_layout_now_raises(self):
        rows = [{"act_symbol": "AAPL", "date": "2020-08-31",
                 "split_from": 1, "split_to": 4}]
        with pytest.raises(ValueError):
            parse_split_rows(rows)

    def test_split_legacy_ratio_layout_now_raises(self):
        rows = [{"act_symbol": "X", "ex_date": "2026-01-01", "ratio": 2.0}]
        with pytest.raises(ValueError):
            parse_split_rows(rows)

    def test_split_null_factor_raises(self):
        rows = [{"act_symbol": "X", "ex_date": "2026-01-05",
                 "to_factor": None, "for_factor": 1.0}]
        with pytest.raises(ValueError):
            parse_split_rows(rows)

    def test_split_zero_for_factor_raises(self):
        rows = [{"act_symbol": "X", "ex_date": "2026-01-05",
                 "to_factor": 4.0, "for_factor": 0.0}]
        with pytest.raises(ValueError):
            parse_split_rows(rows)

    def test_split_negative_factor_raises(self):
        rows = [{"act_symbol": "X", "ex_date": "2026-01-05",
                 "to_factor": -4.0, "for_factor": 1.0}]
        with pytest.raises(ValueError):
            parse_split_rows(rows)

    def test_split_bad_date_raises(self):
        rows = [{"act_symbol": "X", "ex_date": "not-a-date",
                 "to_factor": 4.0, "for_factor": 1.0}]
        with pytest.raises(ValueError):
            parse_split_rows(rows)

    def test_split_duplicate_pk_raises(self):
        rows = [{"act_symbol": "X", "ex_date": "2026-01-05",
                 "to_factor": 4.0, "for_factor": 1.0},
                {"act_symbol": "X", "ex_date": "2026-01-05",
                 "to_factor": 2.0, "for_factor": 1.0}]
        with pytest.raises(ValueError):
            parse_split_rows(rows)

    def test_split_row_count_preserved_no_silent_skips(self):
        rows = [{"act_symbol": f"S{i}", "ex_date": "2026-01-05",
                 "to_factor": 2.0, "for_factor": 1.0} for i in range(5)]
        assert len(parse_split_rows(rows)) == 5

    def test_split_canary_survives_end_to_end(self):
        """The attested AAPL 4:1 row must remove the -75% artefact."""
        rows = [{"act_symbol": "AAPL", "ex_date": "2020-08-31",
                 "to_factor": "4.00000", "for_factor": "1.00000"}]
        splits = parse_split_rows(rows)
        c = [499.23, 129.04]
        d = ["2020-08-28", "2020-08-31"]
        r = build_total_returns("AAPL", c, d, splits=splits)
        assert r[0] == pytest.approx((129.04 * 4.0) / 499.23 - 1.0)
        assert abs(r[0]) < 0.05  # NOT -0.75


class TestCorporateActionCoverage:
    """The trailing-window drop is now REPORTED, never silent (owner option b).

    Returns are byte-identical to before; only the disclosure is additive.
    """

    def test_in_window_events_complete(self):
        d = ["2026-01-02", "2026-01-05"]
        dv = [DividendEvent("X", "2026-01-03", 1.0)]
        cov = corporate_action_coverage("X", d, dividends=dv)
        assert cov["complete"] is True
        assert cov["n_dividends_unapplied"] == 0
        assert cov["grants_authority"] is False

    def test_event_after_last_bar_is_reported_not_silent(self):
        d = ["2026-01-02", "2026-01-05"]
        dv = [DividendEvent("X", "2026-02-01", 2.0)]
        cov = corporate_action_coverage("X", d, dividends=dv)
        assert cov["complete"] is False
        assert cov["n_dividends_unapplied"] == 1
        assert cov["dividends_unapplied"] == [("2026-02-01", 2.0)]

    def test_split_after_last_bar_is_reported(self):
        d = ["2026-01-02", "2026-01-05"]
        sp = [SplitEvent("X", "2026-03-01", 4.0)]
        cov = corporate_action_coverage("X", d, splits=sp)
        assert cov["n_splits_unapplied"] == 1
        assert cov["splits_unapplied"] == [("2026-03-01", 4.0)]

    def test_returns_unchanged_by_disclosure(self):
        c = [100.0, 102.0]
        d = ["2026-01-02", "2026-01-05"]
        future = [DividendEvent("X", "2026-02-01", 2.0)]
        with_future = build_total_returns("X", c, d, dividends=future)
        without = build_total_returns("X", c, d)
        assert np.allclose(with_future, without)

    def test_other_symbol_events_not_reported(self):
        d = ["2026-01-02", "2026-01-05"]
        dv = [DividendEvent("Y", "2026-02-01", 2.0)]
        cov = corporate_action_coverage("X", d, dividends=dv)
        assert cov["complete"] is True

    def test_empty_window_not_complete(self):
        cov = corporate_action_coverage("X", [])
        assert cov["complete"] is False
        assert cov["n_dates"] == 0


class TestPITUniverse:
    def _bars(self):
        return {
            "ALIVE": ["2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05"],
            "DEAD": ["2025-06-01", "2025-06-02", "2025-06-03"],
            "NEW": ["2026-01-04", "2026-01-05"],
        }

    def _meta(self):
        return {
            "ALIVE": SymbolMeta("ALIVE", is_etf=0, last_seen=None),
            "DEAD": SymbolMeta("DEAD", is_etf=0, last_seen="2025-06-03"),
            "NEW": SymbolMeta("NEW", is_etf=1, last_seen=None),
        }

    def test_alive_included(self):
        r = investable_on("2026-01-05", bar_dates=self._bars(),
                          symbol_meta=self._meta())
        assert "ALIVE" in r

    def test_dead_excluded(self):
        r = investable_on("2026-01-05", bar_dates=self._bars(),
                          symbol_meta=self._meta())
        assert "DEAD" not in r

    def test_new_not_yet_existed(self):
        r = investable_on("2026-01-02", bar_dates=self._bars(),
                          symbol_meta=self._meta())
        assert "NEW" not in r

    def test_new_exists_later(self):
        r = investable_on("2026-01-05", bar_dates=self._bars(),
                          symbol_meta=self._meta())
        assert "NEW" in r

    def test_etf_filter(self):
        r = investable_on("2026-01-05", bar_dates=self._bars(),
                          symbol_meta=self._meta(), require_etf=True)
        assert r == ["NEW"]

    def test_missing_metadata_excluded(self):
        bars = {"GHOST": ["2026-01-02", "2026-01-03"]}
        r = investable_on("2026-01-03", bar_dates=bars, symbol_meta={})
        assert "GHOST" not in r

    def test_staleness_limit(self):
        bars = {"STALE": ["2026-01-02", "2026-01-03"]}
        meta = {"STALE": SymbolMeta("STALE", last_seen=None)}
        r = investable_on("2026-01-15", bar_dates=bars, symbol_meta=meta,
                          staleness_limit_sessions=5)
        assert "STALE" not in r

    def test_no_authority(self):
        snap = universe_snapshot(["2026-01-05"], bar_dates=self._bars(),
                                 symbol_meta=self._meta())
        assert snap["grants_authority"] is False

    def test_build_bar_dates(self):
        rows = {"SPY": [{"date": "2026-01-03"}, {"date": "2026-01-02"}]}
        bd = build_bar_dates(rows)
        assert bd["SPY"] == ["2026-01-02", "2026-01-03"]
