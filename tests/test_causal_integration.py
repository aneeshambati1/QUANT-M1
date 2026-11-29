"""Causal integration tests: selector weights must change downstream allocation.

These tests assert real downstream effects (positions / allocation), not the
mere presence of selector weights in a dictionary. Each independent run uses
its own workdir so the signed composite cannot leak state between runs.
"""
from __future__ import annotations

import numpy as np
import pytest

from quant_m1.allocate import solve_allocation
from quant_m1.meta.contribution import ContributionTracker
from quant_m1.meta.state import MarketState
from quant_m1.orchestrator.cycle import run_cycle
from quant_m1.orchestrator.paper_loop import run_paper_step
from quant_m1.system import build

MARKS = {"A": 10_000, "B": 10_000, "C": 10_000}
SIG_A = np.array([0.10, 0.01, 0.01])
SIG_B = np.array([0.01, 0.10, 0.01])
COV = np.eye(3) * 0.04

def _state(**kw):
    base = dict(as_of="2026-11-26T15:00:00+00:00", avg_corr=0.4, vol_ann=0.15,
                liquidity_score=1.0, data_age_secs=10, model_disagreement=0.1, n_assets=3)
    base.update(kw)
    return MarketState(**base)

def _active():
    t = ContributionTracker(half_life_obs=5.0, probation_obs=20, prior_std=0.001)
    for _ in range(200):
        t.update(0.01)
    return t

def _fc(sel):
    return {"model_signals": {"model_a": SIG_A, "model_b": SIG_B},
            "selector_weights": sel, "cov": COV, "horizon_days": 1, "risk_aversion": 4.0}

def _run(dirpath, sel, cash=2_000_000):
    sx = build(str(dirpath), cash=cash, positions={}, marks=MARKS)
    trackers = {"model_a": _active(), "model_b": _active()}
    rep = run_paper_step(sx, _state(), trackers, _fc(sel),
                         new_trade_date=101, new_mark_wall=1_000_100,
                         new_marks=MARKS, allocator=solve_allocation)
    return sx, rep

def test_selector_weights_causally_change_positions(tmp_path):
    _, rep_a = _run(tmp_path / "a", {"model_a": 0.9, "model_b": 0.1})
    sx_b, rep_b = _run(tmp_path / "b", {"model_a": 0.1, "model_b": 0.9})
    sx_a, _ = _run(tmp_path / "a2", {"model_a": 0.9, "model_b": 0.1})
    assert rep_a.intents_submitted > 0 and rep_b.intents_submitted > 0
    pos_a = sx_a["ledger"].state.positions
    pos_b = sx_b["ledger"].state.positions
    # Favoring A buys more A; favoring B buys more B. Real downstream effect.
    assert pos_a.get("A", 0) > pos_b.get("A", 0)
    assert pos_b.get("B", 0) > pos_a.get("B", 0)

def test_selector_tilt_changes_cycle_allocation():
    trackers = {"model_a": _active(), "model_b": _active()}
    rec_a = run_cycle(_state(), trackers, forecasts=_fc({"model_a": 0.9, "model_b": 0.1}),
                      allocator=solve_allocation)
    rec_b = run_cycle(_state(), trackers, forecasts=_fc({"model_a": 0.1, "model_b": 0.9}),
                      allocator=solve_allocation)
    assert rec_a.allocation is not None and rec_b.allocation is not None
    wa = np.asarray(rec_a.allocation.weights)
    wb = np.asarray(rec_b.allocation.weights)
    assert wa[0] > wb[0] and wb[1] > wa[1]
    # Contribution authority weights remain distinct from selector tilt.
    assert rec_a.model_weights["model_a"] == pytest.approx(0.5)
    # Long-only / no-leverage preserved under both tilts.
    assert np.all(wa >= -1e-9) and wa.sum() <= 1.0 + 1e-6
    assert np.all(wb >= -1e-9) and wb.sum() <= 1.0 + 1e-6

def test_invalid_selector_fails_closed_to_cash(tmp_path):
    sx, rep = _run(tmp_path / "bad", {"model_a": -0.5, "model_b": 1.5})
    assert rep.intents_submitted == 0
    assert not any(q > 0 for q in sx["ledger"].state.positions.values())
    assert rep.blocked is False  # fail-closed, not a divergence latch

def test_zero_total_selector_fails_closed(tmp_path):
    trackers = {"model_a": _active(), "model_b": _active()}
    rec = run_cycle(_state(), trackers, forecasts=_fc({"model_a": 0.0, "model_b": 0.0}),
                    allocator=solve_allocation)
    assert rec.allocation is None

def test_selector_cannot_grant_authority_to_probation_model():
    trackers = {"model_a": _active(), "model_b": ContributionTracker()}  # b in probation
    rec = run_cycle(_state(), trackers,
                    forecasts=_fc({"model_a": 0.0, "model_b": 1.0}),
                    allocator=solve_allocation)
    # b has no authority; selecting it alone must not produce an allocation.
    assert rec.allocation is None

def test_missing_model_signal_renormalizes_over_available():
    trackers = {"model_a": _active(), "model_b": _active()}
    sel = {"model_a": 1.0, "model_ghost": 0.5}  # ghost has no signal
    rec_ghost = run_cycle(_state(), trackers, forecasts=_fc(sel), allocator=solve_allocation)
    rec_ref = run_cycle(_state(), trackers,
                        forecasts=_fc({"model_a": 1.0, "model_b": 0.0}),
                        allocator=solve_allocation)
    assert rec_ghost.allocation is not None and rec_ref.allocation is not None
    assert np.allclose(rec_ghost.allocation.weights, rec_ref.allocation.weights, atol=1e-9)

def test_risk_kernel_still_rejects_oversized_orders_under_selector(tmp_path):
    # Huge cash -> notional exceeds per-order cap regardless of selector tilt.
    sx, rep = _run(tmp_path / "big", {"model_a": 0.9, "model_b": 0.1}, cash=100_000_000)
    assert rep.intents_rejected > 0
    assert rep.filled_orders == 0
    assert not any(q > 0 for q in sx["ledger"].state.positions.values())

def test_absent_selector_key_preserves_legacy_blend():
    trackers = {"model_a": _active(), "model_b": _active()}
    fc = {"model_signals": {"model_a": SIG_A, "model_b": SIG_B},
          "cov": COV, "horizon_days": 1, "risk_aversion": 4.0}
    rec = run_cycle(_state(), trackers, forecasts=fc, allocator=solve_allocation)
    assert rec.allocation is not None
    assert "contribution weights" in rec.note
