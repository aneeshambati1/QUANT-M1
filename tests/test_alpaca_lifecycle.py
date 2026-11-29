"""Broker-paper lifecycle integration through run_paper_step (Finding A/E).

Uses a real AlpacaPaperVenue with a STATEFUL fake broker (no network).
The fake broker's positions and account cash are derived from confirmed
fills so snapshot() reconciliation is consistent. cost_bps=0 is used so the
broker double and the adapter's internal cost model agree exactly.

Proves:
  - submitted orders do NOT create ledger positions until the broker fills;
  - ledger positions update only from polled, verified broker events;
  - partial fills apply incrementally and duplicate polls are idempotent;
  - an incomplete broker snapshot blocks fill application (fail-closed);
  - MockVenue still uses the deterministic synthetic path.
"""
from __future__ import annotations

import sys
import types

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

sys.modules["alpaca.trading.client"].TradingClient = type(
    "TC", (), {"__init__": lambda self, *a, **k: None})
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
    """Stateful paper broker double. Positions/cash derive from confirmed fills.

    cost_bps=0 is used by the tests, so account cash = initial - filled notional.
    """
    def __init__(self, initial_cash_usd="20000.00"):
        self.orders = {}
        self.initial_cash = float(initial_cash_usd)
        self.fail_account = False
        self.fail_positions = False

    def submit_order(self, req):
        self.orders[req.client_order_id] = types.SimpleNamespace(
            symbol=req.symbol, side=str(req.side), qty=int(req.qty),
            filled_qty="0", filled_avg_price=None, status="new")
        return self.orders[req.client_order_id]

    def get_order_by_client_order_id(self, oid):
        return self.orders[oid]

    def get_all_positions(self):
        if self.fail_positions:
            raise RuntimeError("positions api down")
        net = {}
        for o in self.orders.values():
            fq = int(float(o.filled_qty or 0))
            if fq == 0:
                continue
            side = o.side.lower()
            signed = fq if side == "buy" else -fq
            net[o.symbol] = net.get(o.symbol, 0) + signed
        return [types.SimpleNamespace(symbol=s, qty=str(q)) for s, q in net.items() if q]

    def get_account(self):
        if self.fail_account:
            raise RuntimeError("account api down")
        cash = self.initial_cash
        for o in self.orders.values():
            fq = int(float(o.filled_qty or 0))
            if fq == 0:
                continue
            px = float(o.filled_avg_price or 0.0)
            side = o.side.lower()
            signed = fq if side == "buy" else -fq
            cash -= signed * px
        return types.SimpleNamespace(cash=f"{cash:.2f}")

    def cancel_order_by_client_order_id(self, oid):
        self.orders[oid].status = "cancelled"

    def set_fill(self, oid, qty, price="100.00"):
        o = self.orders[oid]
        o.filled_qty = str(qty)
        o.filled_avg_price = price
        o.status = "filled" if qty >= o.qty else "partially_filled"

def _install_venue(sx, broker):
    v = AlpacaPaperVenue()
    v._initialized = True
    v._api = broker
    sx["venue"] = v
    sx["gw"].venue = v
    return v

def _step(sx, date, wall):
    return run_paper_step(sx, _state(), {"m1": _active()}, _fc(),
                          new_trade_date=date, new_mark_wall=wall,
                          new_marks=MARKS, allocator=solve_allocation,
                          cost_bps=0, min_trade_bps=10)

def test_no_ledger_fill_until_broker_reports(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY", "PK"); monkeypatch.setenv("ALPACA_SECRET_KEY", "SK")
    sx = build(str(tmp_path), cash=2_000_000, positions={}, marks=MARKS)
    broker = FakeBroker()
    venue = _install_venue(sx, broker)

    rep = _step(sx, 101, 1_000_100)
    assert rep.intents_submitted > 0
    # Broker still "new" -> no verified fills -> ledger stays flat.
    assert rep.filled_orders == 0
    assert not any(q > 0 for q in sx["ledger"].state.positions.values())

    # Broker confirms fills for the submitted (working) orders.
    for oid in list(broker.orders):
        vo = venue.orders[oid]
        broker.set_fill(oid, vo.qty)

    rep2 = _step(sx, 102, 1_000_200)
    assert rep2.filled_orders > 0
    assert any(q > 0 for q in sx["ledger"].state.positions.values())
    assert sx["gw"]._reconcile_snapshot() is True
    assert sx["flags"].exec == "OK"

def test_partial_fill_then_completion_is_incremental(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY", "PK"); monkeypatch.setenv("ALPACA_SECRET_KEY", "SK")
    sx = build(str(tmp_path), cash=2_000_000, positions={}, marks=MARKS)
    broker = FakeBroker()
    venue = _install_venue(sx, broker)
    _step(sx, 101, 1_000_100)
    oid = next(iter(broker.orders))
    vo = venue.orders[oid]
    full = vo.qty
    broker.set_fill(oid, full // 2)
    rep2 = _step(sx, 102, 1_000_200)
    assert rep2.filled_orders > 0
    pos_after_partial = dict(sx["ledger"].state.positions)
    broker.set_fill(oid, full)
    rep3 = _step(sx, 103, 1_000_300)
    assert rep3.filled_orders > 0
    assert sx["ledger"].state.positions[vo.symbol] > pos_after_partial.get(vo.symbol, 0)
    assert sx["gw"]._reconcile_snapshot() is True

def test_duplicate_poll_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY", "PK"); monkeypatch.setenv("ALPACA_SECRET_KEY", "SK")
    sx = build(str(tmp_path), cash=2_000_000, positions={}, marks=MARKS)
    broker = FakeBroker()
    venue = _install_venue(sx, broker)
    _step(sx, 101, 1_000_100)
    oid = next(iter(broker.orders))
    broker.set_fill(oid, venue.orders[oid].qty)
    first = venue.poll_fills()
    assert len(first) == 1
    # No broker change -> a second poll emits nothing (cumulative idempotency).
    second = venue.poll_fills()
    assert second == []

def test_incomplete_snapshot_blocks_fill_application(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY", "PK"); monkeypatch.setenv("ALPACA_SECRET_KEY", "SK")
    sx = build(str(tmp_path), cash=2_000_000, positions={}, marks=MARKS)
    broker = FakeBroker()
    venue = _install_venue(sx, broker)
    _step(sx, 101, 1_000_100)
    for oid in list(broker.orders):
        broker.set_fill(oid, venue.orders[oid].qty)
    broker.fail_account = True
    rep2 = _step(sx, 102, 1_000_200)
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
