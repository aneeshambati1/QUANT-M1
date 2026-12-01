"""Batch 18: cost-model interface. No calibration, no authority, fail-closed."""
from __future__ import annotations

import pytest

from quant_m1.portfolio.cost_model import (
    CostComponent, unknown_component, measured_spread_component,
    proxy_spread_component, fees_component, impact_component,
    estimate_trade_cost, cost_gate, worth_trading,
)

AS_OF = "2026-11-30T21:00:00+00:00"


def _measured_spread(bps=2.0):
    return measured_spread_component(bps, source="nbbo_quote", as_of=AS_OF)


def _fees(bps=0.5):
    return fees_component(bps, schedule_id="alpaca_paper_v1", as_of=AS_OF)


def _impact(bps=1.0):
    return impact_component(bps, calibration_version="cal_v1",
                            source="paper_fills", as_of=AS_OF,
                            participation_frac=0.01)


def _est(intent="ENTER", **kw):
    return estimate_trade_cost(
        "SPY", side="BUY", intent=intent, notional_cents=1_000_000,
        spread=kw.get("spread", _measured_spread()),
        impact=kw.get("impact", _impact()),
        fees=kw.get("fees", _fees()))


class TestComponentLabels:
    def test_unknown_cannot_carry_number(self):
        with pytest.raises(ValueError):
            CostComponent("spread", "UNKNOWN", 5.0, "x")

    def test_measured_requires_number_and_source(self):
        with pytest.raises(ValueError):
            CostComponent("spread", "MEASURED", None, "x")
        with pytest.raises(ValueError):
            CostComponent("spread", "MEASURED", 1.0, "x", source=None)

    def test_proxy_not_usable_for_risk_adding(self):
        p = proxy_spread_component(24.0, method="corwin_schultz_2012",
                                   source="fmp:eod", as_of=AS_OF)
        assert p.label == "PROXY"
        assert p.usable_for_risk_adding is False

    def test_measured_spread_is_half(self):
        c = _measured_spread(4.0)
        assert c.bps == 2.0
        assert c.round_trip is False

    def test_impact_requires_calibration_version(self):
        with pytest.raises(ValueError):
            impact_component(1.0, calibration_version="", source="s",
                             as_of=AS_OF, participation_frac=0.01)

    def test_negative_bps_rejected(self):
        with pytest.raises(ValueError):
            fees_component(-1.0, schedule_id="s", as_of=AS_OF)


class TestEstimateCompleteness:
    def test_all_measured_is_complete(self):
        e = _est()
        assert e.complete is True
        assert e.total_measured_bps == pytest.approx(1.0 + 1.0 + 0.5)
        assert e.total_measured_cents is not None

    def test_unknown_impact_leaves_total_none(self):
        e = _est(impact=unknown_component("impact", "uncalibrated"))
        assert e.complete is False
        assert e.total_measured_bps is None
        assert e.total_measured_cents is None
        assert "impact_unknown" in e.reasons

    def test_proxy_spread_leaves_total_none(self):
        e = _est(spread=proxy_spread_component(24.0, method="cs",
                                               source="fmp:eod", as_of=AS_OF))
        assert e.complete is False
        assert e.total_measured_bps is None
        assert "spread_proxy_only" in e.reasons

    def test_no_silent_zero_default(self):
        e = _est(impact=unknown_component("impact", "n/a"))
        assert e.total_measured_cents is None

    def test_duplicate_component_rejected(self):
        with pytest.raises(ValueError):
            estimate_trade_cost("SPY", side="BUY", intent="ENTER",
                                notional_cents=1000, spread=_measured_spread(),
                                impact=_impact(), fees=_fees(),
                                other=_fees())

    def test_never_grants_authority(self):
        d = _est().as_dict()
        assert d["grants_authority"] is False
        assert d["permits_new_risk"] is False


class TestSafetySemantics:
    def test_unknown_blocks_enter(self):
        g = cost_gate(_est("ENTER", impact=unknown_component("impact", "n/a")))
        assert g.blocks_risk_adding is True

    def test_unknown_blocks_increase(self):
        g = cost_gate(_est("INCREASE", impact=unknown_component("impact", "n/a")))
        assert g.blocks_risk_adding is True

    def test_unknown_does_not_block_exit(self):
        g = cost_gate(_est("EXIT", impact=unknown_component("impact", "n/a")))
        assert g.blocks_risk_adding is False
        assert g.allows_risk_reducing is True
        assert g.unquantified_cost is True

    def test_unknown_does_not_block_reduce(self):
        g = cost_gate(_est("REDUCE", spread=unknown_component("spread", "n/a")))
        assert g.allows_risk_reducing is True
        assert g.blocks_risk_adding is False

    def test_measured_does_not_block_enter(self):
        g = cost_gate(_est("ENTER"))
        assert g.blocks_risk_adding is False


class TestNoTradeDecision:
    def test_positive_net_edge_passes(self):
        r = worth_trading(_est(), expected_gross_bps=50.0, min_net_edge_bps=5.0)
        assert r["worth_trading"] is True
        assert r["expected_net_bps"] == pytest.approx(50.0 - 5.0)

    def test_cost_exceeds_edge_fails(self):
        r = worth_trading(_est(), expected_gross_bps=3.0, min_net_edge_bps=5.0)
        assert r["worth_trading"] is False
        assert "net_edge_below_floor" in r["reasons"]

    def test_incomplete_cost_never_worth_entering(self):
        e = _est("ENTER", impact=unknown_component("impact", "n/a"))
        r = worth_trading(e, expected_gross_bps=1000.0, min_net_edge_bps=5.0)
        assert r["worth_trading"] is False
        assert "cost_unavailable" in r["reasons"]

    def test_explicit_round_trip_basis(self):
        r = worth_trading(_est(), expected_gross_bps=50.0, min_net_edge_bps=5.0,
                          round_trip_cost_bps=6.0)
        assert r["cost_basis"] == "explicit_round_trip"
        assert r["expected_net_bps"] == pytest.approx(44.0)

    def test_doubled_basis_is_flagged(self):
        r = worth_trading(_est(), expected_gross_bps=50.0, min_net_edge_bps=5.0)
        assert r["cost_basis"] == "one_way_doubled_approximation"

    def test_no_authority(self):
        r = worth_trading(_est(), expected_gross_bps=50.0, min_net_edge_bps=5.0)
        assert r["grants_authority"] is False
        assert r["permits_new_risk"] is False
