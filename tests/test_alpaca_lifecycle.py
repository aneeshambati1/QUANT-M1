"""Broker-paper lifecycle integration through run_paper_step (Finding E).

Uses a real AlpacaPaperVenue with a fake broker API (no network). Proves:
  - submitted orders do NOT create ledger positions until the broker fills;
  - ledger positions update only from polled, verified broker events;
  - an incomplete broker snapshot blocks fill application (fail-closed);
  - MockVenue still uses the deterministic synthetic path.
"""
from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import numpy as np
import pytest

# Fake alpaca SDK hierarchy before importing the adapter.
for name in ("alpaca", "alpaca.trading", "alpaca.trading.client",
             "alpaca.trading.requests", "alpaca.trading.enums",
             "alpaca.common", "alpaca.common.exceptions"):
    sys.modules.setdefault(name, types.ModuleType(name))

class _LOR:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)

class _OS:
    BUY = "buy"; SELL = "sell"

class _TIF:
    DAY = "day"

sys.modules["alpaca.trading.client"].TradingClient = type("TC", (), {"__init__": lambda self, *a, **k: None})
sys.modules["alpaca.trading.requests"].LimitOrderRequest = _LOR
sys.modules["alpaca.trading.enums"].OrderSide = _OS
sys.modules["alpaca.trading.enums"].TimeInForce = _TIF

from quant_m1.allocate import solve_allocation
from quant_m1.meta.contribution import ContributionTracker
from quant_m1.meta.state import MarketState
from quant_m1.orchestrator.paper_loop import run_paper_step
from quant_m1.system import build
from quant_m1.venue_adapters.alpaca_paper import AlpacaPaperVenue

MARKS = {"A": 10_000, "B": 10_000, "C": 10_000}

def _state():
    return MarketState(as_of="2026-11-26T15:00:00+00:00", avg_corr=0.4, vol_ann=0.15,
                       liquidity_score=1.0, data_age_secs=10, model_disagreement=0.1, n_assets=3)

def _active():
    t = ContributionTracker(half_life_obs=5.0, probation_obs=20, prior_std=0.001)
    for _ in range(200):
        t.update(0.01)
    return t

def _fc():
    return {"expected_returns": np.array([0.06, 0.04, 0.02]),
            "cov": np.eye(3) * 0.04, "horizon_days": 1, "risk_aversion": 4.0}

class FakeBroker:
    def __init__(self):
        self.orders = {}
        self.account = types.SimpleNamespace(cash="20000.00")
        self.fail_account = False

    def submit_order(self, req):
        self.orders[req.client_order_id] = types.SimpleNamespace(
            filled_qty="0", filled_avg_price=None, status="new")
        return self.orders[req.client_order_id]

    def get_order_by_client_order_id(self, oid):
        return self.orders[oid]

    def get_all_positions(self):
        return []

    def get_account(self):
        if self.fail_account:
            raise RuntimeError("account api down")
        return self.account

    def cancel_order_by_client_order_id(self, oid):
        self.orders[oid].status = "cancelled"

    def fill_all(self, price="100.00"):
        for o in self.orders.values():
            o.status = "filled"
            o.filled_avg_price = price
            # filled_qty set by caller per order qty; default handled below.

def _install_venue(sx, broker):
    v = AlpacaPaperVenue()
    v._initialized = True
    v._api = broker
    sx["venue"] = v
    sx["gw"].venue = v
    return v

def test_no_ledger_fill_until_broker_reports(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY", "PK"); monkeypatch.setenv("ALPACA_SECRET_KEY", "SK")
    sx = build(str(tmp_path), cash=2_000_000, positions={}, marks=MARKS)
    broker = FakeBroker()
    _install_venue(sx, broker)

    rep = run_paper_step(sx, _state(), {"m1": _active()}, _fc(),
                         new_trade_date=101, new_mark_wall=1_000_100,
                         new_marks=MARKS, allocator=solve_allocation)
    assert rep.intents_submitted > 0
    # Broker still "new" -> no verified fills -> ledger stays flat.
    assert rep.filled_orders == 0
    assert not any(q > 0 for q in sx["ledger"].state.positions.values())

    # Now the broker reports fills for every submitted order.
    for oid, o in broker.orders.items():
        vo = sx["venue"].orders[oid]
        o.filled_qty = str(vo.qty)
        o.filled_avg_price = "100.00"
        o.status = "filled"

    rep2 = run_paper_step(sx, _state(), {"m1": _active()}, _fc(),
                          new_trade_date=102, new_mark_wall=1_000_200,
                          new_marks=MARKS, allocator=solve_allocation)
    assert rep2.filled_orders > 0
    assert any(q > 0 for q in sx["ledger"].state.positions.values())
    assert sx["gw"]._reconcile_snapshot() is True

def test_incomplete_snapshot_blocks_fill_application(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY", "PK"); monkeypatch.setenv("ALPACA_SECRET_KEY", "SK")
    sx = build(str(tmp_path), cash=2_000_000, positions={}, marks=MARKS)
    broker = FakeBroker()
    _install_venue(sx, broker)

    run_paper_step(sx, _state(), {"m1": _active()}, _fc(),
                   new_trade_date=101, new_mark_wall=1_000_100,
                   new_marks=MARKS, allocator=solve_allocation)
    for oid, o in broker.orders.items():
        vo = sx["venue"].orders[oid]
        o.filled_qty = str(vo.qty); o.filled_avg_price = "100.00"; o.status = "filled"

    # Account sync fails -> snapshot incomplete -> Gateway must not apply fills.
    broker.fail_account = True
    rep2 = run_paper_step(sx, _state(), {"m1": _active()}, _fc(),
                          new_trade_date=102, new_mark_wall=1_000_200,
                          new_marks=MARKS, allocator=solve_allocation)
    assert rep2.filled_orders == 0
    assert not any(q > 0 for q in sx["ledger"].state.positions.values())
    assert sx["flags"].exec == "DISCONNECTED"

def test_mock_venue_synthetic_path_still_available(tmp_path):
    sx = build(str(tmp_path), cash=2_000_000, positions={}, marks=MARKS)
    rep = run_paper_step(sx, _state(), {"m1": _active()}, _fc(),
                         new_trade_date=101, new_mark_wall=1_000_100,
                         new_marks=MARKS, allocator=solve_allocation)
    assert rep.intents_submitted > 0
    assert rep.filled_orders == rep.intents_submitted
    assert sx["gw"]._reconcile_snapshot() is True
