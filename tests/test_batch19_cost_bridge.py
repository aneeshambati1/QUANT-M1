"""Batch 19: cost bridge. Advisory only; existing allocator untouched."""
from __future__ import annotations

import numpy as np
import pytest

from quant_m1.allocate.cost_bridge import build_cost_vector, allocate_with_costs
from quant_m1.allocate.cost_aware import cost_aware_allocator
from quant_m1.portfolio.cost_model import (
    measured_spread_component, proxy_spread_component, fees_component,
    impact_component, unknown_component, estimate_trade_cost,
)

AS_OF = "2026-11-30T21:00:00+00:00"
SYMS = ["A", "B"]


def _est(sym, complete=True, intent="ENTER"):
    return estimate_trade_cost(
        sym, side="BUY", intent=intent, notional_cents=1_000_000,
        spread=measured_spread_component(2.0, source="quote", as_of=AS_OF),
        impact=(impact_component(1.0, calibration_version="cal_v1",
                                 source="fills", as_of=AS_OF,
                                 participation_frac=0.01)
                if complete else unknown_component("impact", "uncalibrated")),
        fees=fees_component(0.5, schedule_id="v1", as_of=AS_OF))


class TestVectorBuild:
    def test_complete_costs_produce_vector(self):
        est = {s: _est(s) for s in SYMS}
        r = build_cost_vector(SYMS, est, current_weights=[0.0, 0.0],
                              target_weights=[0.4, 0.4])
        assert r.ok is True
        assert r.cost_bps is not None
        assert np.allclose(r.cost_bps, [2.5, 2.5])

    def test_unknown_cost_blocks_risk_adding(self):
        est = {"A": _est("A", complete=False), "B": _est("B")}
        r = build_cost_vector(SYMS, est, current_weights=[0.0, 0.0],
                              target_weights=[0.4, 0.4])
        assert r.ok is False
        assert r.cost_bps is None
        assert "A" in r.blocked_symbols

    def test_unknown_cost_does_not_block_reducing(self):
        est = {"A": _est("A", complete=False, intent="EXIT"), "B": _est("B")}
        r = build_cost_vector(SYMS, est, current_weights=[0.5, 0.3],
                              target_weights=[0.0, 0.3])
        assert r.ok is True
        assert "A" in r.unquantified_symbols
        assert r.cost_bps[0] == 0.0

    def test_proxy_blocks_risk_adding(self):
        e = estimate_trade_cost(
            "A", side="BUY", intent="ENTER", notional_cents=1_000_000,
            spread=proxy_spread_component(24.0, method="cs", source="fmp:eod",
                                          as_of=AS_OF),
            impact=unknown_component("impact", "n/a"),
            fees=fees_component(0.5, schedule_id="v1", as_of=AS_OF))
        r = build_cost_vector(["A"], {"A": e}, current_weights=[0.0],
                              target_weights=[0.5])
        assert r.ok is False

    def test_missing_estimate_blocks_adding(self):
        r = build_cost_vector(SYMS, {}, current_weights=[0.0, 0.0],
                              target_weights=[0.4, 0.4])
        assert r.ok is False
        assert set(r.blocked_symbols) == {"A", "B"}

    def test_infeasible_weights_fail_closed(self):
        est = {s: _est(s) for s in SYMS}
        r = build_cost_vector(SYMS, est, current_weights=[0.0, 0.0],
                              target_weights=[0.8, 0.8])
        assert r.ok is False
        assert any("infeasible" in x for x in r.reasons)

    def test_duplicate_symbols_rejected(self):
        r = build_cost_vector(["A", "A"], {}, current_weights=[0.0, 0.0],
                              target_weights=[0.0, 0.0])
        assert r.ok is False

    def test_no_authority(self):
        est = {s: _est(s) for s in SYMS}
        d = build_cost_vector(SYMS, est, current_weights=[0.0, 0.0],
                              target_weights=[0.4, 0.4]).as_dict()
        assert d["grants_authority"] is False
        assert d["permits_new_risk"] is False


class TestAllocatorIntegration:
    def test_allocator_called_with_vector(self):
        est = {s: _est(s) for s in SYMS}
        seen = {}
        def fake(mu, cov, **kw):
            seen.update(kw)
            return "ALLOC"
        a, cv = allocate_with_costs(
            np.array([0.05, 0.03]), np.eye(2) * 0.04,
            symbols=SYMS, estimates=est, current_weights=[0.0, 0.0],
            target_hint=[0.4, 0.4], allocator=fake)
        assert a == "ALLOC"
        assert np.allclose(seen["cost_bps"], [2.5, 2.5])

    def test_fail_closed_never_calls_allocator(self):
        called = []
        def fake(*a, **k):
            called.append(1)
            return "ALLOC"
        a, cv = allocate_with_costs(
            np.array([0.05, 0.03]), np.eye(2) * 0.04,
            symbols=SYMS, estimates={"A": _est("A", complete=False)},
            current_weights=[0.0, 0.0], target_hint=[0.4, 0.4], allocator=fake)
        assert a is None
        assert cv.ok is False
        assert called == []

    def test_real_allocator_accepts_vector(self):
        est = {s: _est(s) for s in SYMS}
        a, cv = allocate_with_costs(
            np.array([0.06, 0.04]), np.eye(2) * 0.04,
            symbols=SYMS, estimates=est, current_weights=[0.0, 0.0],
            target_hint=[0.5, 0.5], allocator=cost_aware_allocator,
            risk_aversion=4.0)
        assert cv.ok is True
        assert a is not None
        assert hasattr(a, "weights")

    def test_default_allocator_behavior_unchanged(self):
        # Without the bridge, the existing scalar-cost path still works.
        base = cost_aware_allocator(np.array([0.06, 0.04]), np.eye(2) * 0.04,
                                    risk_aversion=4.0)
        assert hasattr(base, "weights")
        assert float(np.sum(base.weights)) <= 1.0 + 1e-9
