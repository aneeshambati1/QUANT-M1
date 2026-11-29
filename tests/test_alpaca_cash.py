"""Alpaca cash accounting: exact incremental notional under changing average."""
from __future__ import annotations
import os, sys, types
import pytest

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

from quant_m1.venue_adapters.alpaca_paper import AlpacaPaperVenue

@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY", "PK")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "SK")

class FakeBroker:
    def __init__(self):
        self.orders = {}
    def submit_order(self, req):
        self.orders[req.client_order_id] = types.SimpleNamespace(
            symbol=req.symbol, side=str(req.side), qty=int(req.qty),
            filled_qty="0", filled_avg_price=None, status="new")
    def get_order_by_client_order_id(self, oid):
        return self.orders[oid]
    def get_all_positions(self):
        net = {}
        for o in self.orders.values():
            fq = int(float(o.filled_qty or 0))
            if fq:
                net[o.symbol] = net.get(o.symbol, 0) + (fq if o.side.lower() == "buy" else -fq)
        return [types.SimpleNamespace(symbol=s, qty=str(q)) for s, q in net.items() if q]
    def get_account(self):
        cash = 20000.0
        for o in self.orders.values():
            fq = int(float(o.filled_qty or 0))
            if fq:
                cash -= (fq if o.side.lower() == "buy" else -fq) * float(o.filled_avg_price or 0)
        return types.SimpleNamespace(cash=f"{cash:.2f}")
    def cancel_order_by_client_order_id(self, oid):
        self.orders[oid].status = "cancelled"
    def set_fill(self, oid, qty, avg):
        o = self.orders[oid]
        o.filled_qty = str(qty)
        o.filled_avg_price = str(avg)
        o.status = "filled" if qty >= o.qty else "partially_filled"

def _venue():
    v = AlpacaPaperVenue()
    v._initialized = True
    v._api = FakeBroker()
    return v

def test_buy_cash_exact():
    v = _venue()
    v.send("O1", "SPY", "BUY", 10, 100_00, cost_bps=10)
    cash0 = v.cash
    v._api.set_fill("O1", 10, 100.0)
    v.poll_fills()
    # BUY 10 @ $100 = 100_000c notional; cost = 10bps * 100_000 = 100c
    assert v.cash == cash0 - 100_000 - 100
    assert v.positions["SPY"] == 10

def test_sell_cash_exact():
    v = _venue()
    v.positions["SPY"] = 10
    v.send("O1", "SPY", "SELL", 10, 100_00, cost_bps=10)
    cash0 = v.cash
    v._api.set_fill("O1", 10, 100.0)
    v.poll_fills()
    # SELL 10 @ $100: +100_000c notional, -100c cost
    assert v.cash == cash0 + 100_000 - 100
    assert v.positions["SPY"] == 0

def test_partial_fill_cash_exact():
    v = _venue()
    v.send("O1", "SPY", "BUY", 10, 100_00, cost_bps=10)
    cash0 = v.cash
    v._api.set_fill("O1", 5, 100.0)
    v.poll_fills()
    # 5 shares @ $100 = 50_000c notional; cost = 50c
    assert v.cash == cash0 - 50_000 - 50
    assert v.orders["O1"].cum_qty == 5

def test_changing_average_cumulative_notional_exact():
    """The key correctness test: cumulative avg changes between partial fills.
    After first fill: 5 @ $100 -> cumulative notional 50_000.
    After second fill: 10 @ $102 avg -> cumulative notional 102_000.
    Incremental notional must be 52_000, NOT 5*102=51_000."""
    v = _venue()
    v.send("O1", "SPY", "BUY", 10, 100_00, cost_bps=0)
    cash0 = v.cash
    v._api.set_fill("O1", 5, 100.0)
    v.poll_fills()
    cash_after_partial = v.cash
    assert cash_after_partial == cash0 - 50_000
    # Cumulative avg now 102 for all 10 -> cumulative notional 102_000
    # Incremental = 102_000 - 50_000 = 52_000
    v._api.set_fill("O1", 10, 102.0)
    v.poll_fills()
    assert v.cash == cash_after_partial - 52_000
    assert v.orders["O1"].filled_notional == 102_000

def test_duplicate_poll_idempotent():
    v = _venue()
    v.send("O1", "SPY", "BUY", 10, 100_00)
    v._api.set_fill("O1", 10, 100.0)
    first = v.poll_fills()
    second = v.poll_fills()
    assert len(first) == 1 and second == []

def test_no_fractional_fill_under_zero_delta():
    """Broker reports same cumulative qty -> no event, no cash change."""
    v = _venue()
    v.send("O1", "SPY", "BUY", 10, 100_00)
    v._api.set_fill("O1", 5, 100.0)
    v.poll_fills()
    cash_after = v.cash
    # Same cumulative qty reported again -> no change.
    v.poll_fills()
    assert v.cash == cash_after
