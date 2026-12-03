"""Unit tests for the NEW opt-in hierarchical session allocator (F2 Option 1).

Proves: genuine expected returns are used (not discarded); hard bounds bind the
SOLVED weights; misconfiguration fails CLOSED to cash with an explicit rule id;
no fallback to the plain allocator; no post-hoc mutation of a validated result;
F6 proposal-size refusal; frozen per-model cap enforcement; cost_bridge refuses
risk-adding assets on proxy-only estimates; grants_authority=False everywhere.
All data injected; no authority is fabricated for production decisions.
"""
from __future__ import annotations

import numpy as np
import pytest

from quant_m1.allocate.optimize import CostAwareResult
from quant_m1.orchestrator.hierarchical_session import (
    HierarchicalSessionAllocator,
    RULE_CORE_MISSING,
    RULE_COST_VECTOR,
    RULE_PROPOSAL_CAP,
    RULE_PROPOSAL_SIZE,
)
from quant_m1.portfolio.cost_model import CostComponent, estimate_trade_cost
from quant_m1.portfolio.hierarchical import HierarchicalConfig, StrategyProposal

SYMS = ["A", "B", "C"]


def _cov(n=3):
    return np.eye(n) * 0.04


def _core():
    return np.array([0.4, 0.3, 0.1])


def _mu():
    return np.array([0.08, 0.02, 0.01])


def _proposal(target=None, cap=0.05, activated=True):
    return StrategyProposal(
        strategy_id="s1",
        target_weights=np.array(target if target is not None else [0.0, 0.0, 1.0]),
        phi=0.5, expected_gross_return=0.05, uncertainty=0.01,
        round_trip_cost=0.001, conditional_tail_loss=0.02,
        horizon_sessions=5, category="C", activated=activated,
        vetoed=False, max_allocation_frac=cap,
    )


def _session(**kw):
    defaults = dict(symbols=SYMS, core_weights=_core(), cost_bps=5.0)
    defaults.update(kw)
    return HierarchicalSessionAllocator(**defaults)


def test_success_uses_genuine_expected_returns_and_hard_bounds():
    s = _session()
    res = s(_mu(), _cov(), risk_aversion=2.0, current_weights=np.zeros(3), band_frac=0.0)
    assert res.solver_ok is True
    w = np.asarray(res.weights)
    assert (w >= -1e-9).all()
    assert w.sum() <= 1.0 + 1e-6
    # Hard bound: solved weights cannot exceed the capped netted target.
    assert (w <= np.asarray(res.netted_target) + 1e-6).all()
    assert s.grants_authority is False
    assert res.grants_authority is False
    assert s.last_decision is not None


def test_expected_returns_actually_drive_weights_not_target_only():
    # With forecasts strongly favoring A, the solved weight on A should exceed
    # the weight obtained when forecasts favor C instead (genuine mu is used).
    s1 = _session()
    r1 = s1(np.array([0.10, 0.0, 0.0]), _cov(), risk_aversion=2.0,
            current_weights=np.zeros(3), band_frac=0.0)
    s2 = _session()
    r2 = s2(np.array([0.0, 0.0, 0.10]), _cov(), risk_aversion=2.0,
            current_weights=np.zeros(3), band_frac=0.0)
    assert r1.weights[0] > r2.weights[0]
    assert r2.weights[2] > r1.weights[2]


def test_missing_core_fails_closed_with_rule_id_no_fallback():
    s = _session(core_weights=None)
    res = s(_mu(), _cov(), risk_aversion=2.0, current_weights=np.zeros(3), band_frac=0.0)
    assert isinstance(res, CostAwareResult)
    assert res.solver_ok is False
    assert (res.weights == 0.0).all()
    assert res.cash_frac == 1.0
    assert any(r.rule_id == RULE_CORE_MISSING for r in s.refusals)


def test_proposal_size_mismatch_refused_F6():
    bad = _proposal(target=[1.0])  # size 1 != n=3 would broadcast silently
    s = _session(proposals=[bad])
    res = s(_mu(), _cov(), risk_aversion=2.0, current_weights=np.zeros(3), band_frac=0.0)
    assert res.solver_ok is False
    assert any(r.rule_id == RULE_PROPOSAL_SIZE for r in s.refusals)


def test_proposal_cap_exceeds_frozen_refused():
    bad = _proposal(cap=0.20)  # > MAX_MODEL_WEIGHT (0.05)
    s = _session(proposals=[bad])
    res = s(_mu(), _cov(), risk_aversion=2.0, current_weights=np.zeros(3), band_frac=0.0)
    assert res.solver_ok is False
    assert any(r.rule_id == RULE_PROPOSAL_CAP for r in s.refusals)


def test_bad_forecast_shape_fails_closed():
    s = _session()
    res = s(np.array([0.1, 0.2]), _cov(), risk_aversion=2.0,
            current_weights=np.zeros(3), band_frac=0.0)
    assert res.solver_ok is False
    assert s.refusals


def test_no_post_hoc_mutation_result_is_validated_object():
    s = _session()
    res = s(_mu(), _cov(), risk_aversion=2.0, current_weights=np.zeros(3), band_frac=0.0)
    # The session returns the allocator's own validated result; weights identity
    # is preserved (no clipping/replacement outside the solver's validation).
    assert np.array_equal(res.weights, res.base.weights)


def _proxy_estimate(symbol, side="BUY", intent="add_risk"):
    spread = CostComponent(name="spread", label="PROXY", bps=20.0, method="corwin_schultz")
    impact = CostComponent(name="impact", label="UNCALIBRATED", bps=None, method="none")
    fees = CostComponent(name="fees", label="DECLARED", bps=0.5, method="declared")
    return estimate_trade_cost(symbol, side=side, intent=intent, notional_cents=100_000,
                               spread=spread, impact=impact, fees=fees)


def test_cost_bridge_refuses_risk_adding_on_proxy_estimates():
    estimates = {s: _proxy_estimate(s) for s in SYMS}
    s = _session(estimates=estimates)
    res = s(_mu(), _cov(), risk_aversion=2.0, current_weights=np.zeros(3), band_frac=0.0)
    # Proxy/unknown cost cannot satisfy a risk-adding requirement -> fail closed.
    assert res.solver_ok is False
    assert any(r.rule_id == RULE_COST_VECTOR for r in s.refusals)


def test_tactical_dormant_without_activated_proposals():
    s = _session(proposals=[_proposal(activated=False)])
    res = s(_mu(), _cov(), risk_aversion=2.0, current_weights=np.zeros(3), band_frac=0.0)
    assert res.solver_ok is True
    assert res.tactical_frac == 0.0
    assert res.selected_strategies == ()


def test_reserve_floor_reduces_spendable_core():
    s = _session(total_cash_cents=1_000_000, unsettled_cents=0,
                 reserve_policy=__import__("quant_m1.portfolio.reserve", fromlist=["ReservePolicy"]).ReservePolicy(floor_frac=0.5))
    res = s(_mu(), _cov(), risk_aversion=2.0, current_weights=np.zeros(3), band_frac=0.0)
    assert res.solver_ok is True
    # With a 50% floor, invested cannot exceed settled spendable fraction.
    assert float(np.asarray(res.weights).sum()) <= 0.5 + 1e-6
