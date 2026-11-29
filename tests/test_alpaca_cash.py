"""Alpaca cash arithmetic: dimensionally correct, no snapshot masking."""
import os, sys, types, pytest

for n in ("alpaca","alpaca.trading","alpaca.trading.client","alpaca.trading.requests",
        "alpaca.trading.enums","alpaca.common","alpaca.common.exceptions"):
    sys.modules.setdefault(n, types.ModuleType(n))
class _LOR:
    def __init__(self,**kw):
        for k,v in kw.items(): setattr(self,k,v)
class _OS: BUY="buy"; SELL="sell"
class _TIF: DAY="day"
sys.modules["alpaca.trading.client"].TradingClient=type("TC",(),{"__init__":lambda self,*a,**k:None})
sys.modules["alpaca.trading.requests"].LimitOrderRequest=_LOR
sys.modules["alpaca.trading.enums"].OrderSide=_OS
sys.modules["alpaca.trading.enums"].TimeInForce=_TIF

from quant_m1.venue_adapters.alpaca_paper import AlpacaPaperVenue

@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY","PK"); monkeypatch.setenv("ALPACA_SECRET_KEY","SK")

class FakeBroker:
    def __init__(self, cash_usd="20000.00"):
        self.orders={}; self.fail_account=False; self.cash_usd=cash_usd
    def submit_order(self, req):
        self.orders[req.client_order_id]=types.SimpleNamespace(
            symbol=req.symbol, side=str(req.side), qty=int(req.qty),
            filled_qty="0", filled_avg_price=None, status="new")
    def get_order_by_client_order_id(self, oid): return self.orders[oid]
    def get_all_positions(self):
        net={}
        for o in self.orders.values():
            fq=int(float(o.filled_qty or 0))
            if fq: net[o.symbol]=net.get(o.symbol,0)+(fq if o.side.lower()=="buy" else -fq)
        return [types.SimpleNamespace(symbol=s,qty=str(q)) for s,q in net.items() if q]
    def get_account(self):
        if self.fail_account: raise RuntimeError("down")
        return types.SimpleNamespace(cash=self.cash_usd)
    def cancel_order_by_client_order_id(self, oid): self.orders[oid].status="cancelled"
    def set_fill(self, oid, qty, avg):
        o=self.orders[oid]; o.filled_qty=str(qty); o.filled_avg_price=str(avg)
        o.status="filled" if qty>=o.qty else "partially_filled"

def _venue(broker=None):
    v=AlpacaPaperVenue(cash=2_000_000); v._initialized=True
    v._api=broker if broker is not None else FakeBroker()
    return v

def test_buy_cash_before_snapshot():
    b=FakeBroker(); v=_venue(b); cash_before=v.cash
    v.send("O1","SPY","BUY",10,100_00,cost_bps=0)
    b.set_fill("O1",10,100.0)
    v.poll_fills()
    # BUY 10 @ $100: cash decreases by exactly $1000 = 100000 cents.
    assert v.cash == cash_before - 1000_00
    # NOT the old bug's (signed_shares * delta_notional) which would be -10*100000.
    assert v.cash > cash_before - 2_000_000

def test_sell_cash_before_snapshot():
    b=FakeBroker(); v=_venue(b); v.positions["SPY"]=10; cash_before=v.cash
    v.send("O1","SPY","SELL",10,100_00,cost_bps=5)
    b.set_fill("O1",10,100.0)
    v.poll_fills()
    # SELL 10 @ $100: cash increases by notional - cost = +100000 - 5 = +99995.
    assert v.cash == cash_before + 1000_00 - 5

def test_changing_average_partial_fill_cash_exact():
    """Critical: when avg price changes between partial fills, cumulative
    notional must track correctly and cash must reflect exactly the incremental
    notional deltas, not the share counts."""
    b=FakeBroker(); v=_venue(b); cash0=v.cash
    v.send("O1","SPY","BUY",10,100_00,cost_bps=0)
    b.set_fill("O1",5,100.0); v.poll_fills()
    # 5 shares @ $100: cash -= 50000 cents
    assert v.cash == cash0 - 500_00
    assert v.orders["O1"].filled_notional == 500_00
    # Now broker reports cumulative avg = $102 for all 10 shares.
    # Cumulative notional = 10*102*100 = 102000. Incremental = 102000 - 50000 = 52000.
    b.set_fill("O1",10,102.0); v.poll_fills()
    assert v.orders["O1"].filled_notional == 1020_00  # NOT 5*100*100 + 5*102*100
    assert v.cash == cash0 - 1020_00  # exact
    assert v.positions["SPY"] == 10

def test_failing_account_snapshot_none():
    b=FakeBroker(); v=_venue(b)
    v.send("O1","SPY","BUY",10,100_00); b.set_fill("O1",10,100.0); v.poll_fills()
    b.fail_account=True
    assert v.snapshot() is None

def test_request_cancel_not_terminal():
    b=FakeBroker(); v=_venue(b)
    v.send("O1","SPY","BUY",10,100_00)
    assert v.request_cancel("O1") is True
    assert v.orders["O1"].status != "CANCELLED"
    # Now broker confirms cancellation via poll.
    b.cancel_order_by_client_order_id("O1")
    evs=v.poll_fills()
    assert any(e.kind=="CANCEL_ACK" for e in evs)
    assert v.orders["O1"].status=="CANCELLED"
