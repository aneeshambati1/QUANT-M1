"""Causal integration tests for selector weights and allocation."""
from __future__ import annotations

import numpy as np
import pytest

from quant_m1.allocate import solve_allocation
from quant_m1.meta.contribution import ContributionTracker
from quant_m1.meta.state import MarketState
from quant_m1.orchestrator.paper_loop import run_paper_step
from quant_m1.system import build
from quant_m1.integration.selector_executor import apply_selector_weights, validate_selector_integration

MARKS = {"A": 10_000, "B": 10_000, "C": 10_000}

def _state(**kw):
    base = dict(
        as_of="2026-11-26T15:00:00+00:00", avg_corr=0.4, vol_ann=0.15,
        liquidity_score=1.0, data_age_secs=10, model_disagreement=0.1, n_assets=3
    )
    base.update(kw)
    return MarketState(**base)

def _active():
    t = ContributionTracker(half_life_obs=5.0, probation_obs=20, prior_std=0.001)
    for _ in range(200):
        t.update(0.01)
    return t

def test_selector_weights_causally_change_allocation(tmp_path):
    """Prove that changing selector weights changes the downstream allocation."""
    sx = build(str(tmp_path), cash=2_000_000, positions={}, marks=MARKS)
    
    # Two models with opposite signals
    signal_a = np.array([0.10, 0.01, 0.01])
    signal_b = np.array([0.01, 0.10, 0.01])
    
    trackers = {"model_a": _active(), "model_b": _active()}
    
    def run_with_weights(sx_build, weights_a, weights_b):
        forecast = {
            "model_signals": {
                "model_a": signal_a * weights_a,
                "model_b": signal_b * weights_b,
            },
            "cov": np.eye(3) * 0.04,
            "horizon_days": 1,
            "risk_aversion": 4.0,
        }
        rep = run_paper_step(
            sx_build, _state(), trackers, forecast,
            new_trade_date=101, new_mark_wall=1_000_100,
            new_marks=MARKS, allocator=solve_allocation,
            attribution=lambda c: {"model_a": c * weights_a, "model_b": c * weights_b}
        )
        return sx_build["ledger"].state.positions.get("A", 0), sx_build["ledger"].state.positions.get("B", 0)

    pos_a_favored = run_with_weights(sx, 0.9, 0.1)
    
    sx2 = build(str(tmp_path), cash=2_000_000, positions={}, marks=MARKS)
    pos_b_favored = run_with_weights(sx2, 0.1, 0.9)
    
    assert pos_a_favored[0] > pos_b_favored[0], "Model A favored should buy more A"
    assert pos_b_favored[1] > pos_a_favored[1], "Model B favored should buy more B"

def test_invalid_selector_weights_fail_safely():
    """Verify that invalid selector weights fail closed or use explicit fallback."""
    weights = apply_selector_weights(
        {"momentum": 0.0, "reversal": 0.0},
        {"momentum": ["mom_1"], "reversal": ["rev_1"]}
    )
    assert weights == {"mom_1": 0.0, "rev_1": 0.0}
    
    result = validate_selector_integration(
        {"momentum": -0.5, "reversal": 1.5},
        {"momentum": ["mom_1"], "reversal": ["rev_1"]},
        {"allocations": {}}
    )
    assert result["status"] == "FAILED"
    assert any("negative" in issue.lower() for issue in result["issues"])
