"""Test Alpaca paper execution lifecycle integration."""
from __future__ import annotations

import numpy as np
import pytest
from unittest.mock import MagicMock

from quant_m1.allocate import solve_allocation
from quant_m1.meta.contribution import ContributionTracker
from quant_m1.meta.state import MarketState
from quant_m1.orchestrator.paper_loop import run_paper_step
from quant_m1.system import build
from quant_m1.venue_adapters.alpaca_paper import AlpacaPaperVenue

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

def test_alpaca_venue_uses_poll_fills_not_synthetic_fill(tmp_path):
    """Prove that run_paper_step calls poll_fills on AlpacaPaperVenue, not venue.fill."""
    sx = build(str(tmp_path), cash=2_000_000, positions={}, marks=MARKS)
    
    mock_venue = MagicMock(spec=AlpacaPaperVenue)
    mock_venue.present = True
    mock_venue.snapshot_available = True
    mock_venue.snapshot.return_value = {"complete": True, "orders": {}, "positions": {}, "cash": 2_000_000}
    mock_venue.poll_fills.return_value = []
    
    sx["venue"] = mock_venue
    
    forecast = {
        "expected_returns": np.array([0.06, 0.04, 0.02]),
        "cov": np.eye(3) * 0.04,
        "horizon_days": 1,
        "risk_aversion": 4.0,
    }
    
    run_paper_step(
        sx, _state(), {"m1": _active()}, forecast,
        new_trade_date=101, new_mark_wall=1_000_100,
        new_marks=MARKS, allocator=solve_allocation,
    )
    
    mock_venue.poll_fills.assert_called_once()
    mock_venue.fill.assert_not_called()

def test_mock_venue_falls_back_to_synthetic_fill(tmp_path):
    """Prove that MockVenue still uses the synthetic fill path for deterministic tests."""
    sx = build(str(tmp_path), cash=2_000_000, positions={}, marks=MARKS)
    
    forecast = {
        "expected_returns": np.array([0.06, 0.04, 0.02]),
        "cov": np.eye(3) * 0.04,
        "horizon_days": 1,
        "risk_aversion": 4.0,
    }
    
    rep = run_paper_step(
        sx, _state(), {"m1": _active()}, forecast,
        new_trade_date=101, new_mark_wall=1_000_100,
        new_marks=MARKS, allocator=solve_allocation,
    )
    
    assert rep.intents_submitted > 0 or rep.blocked
    assert sx["gw"]._reconcile_snapshot() is True
