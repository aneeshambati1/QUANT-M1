"""AlpacaPaperVenue tests. All use mocked SDK — no real API calls.

Mission 0 repair: cancellation is broker-confirmed. The three pre-repair
tests that assumed an immediate CANCEL_ACK on a successful cancel REQUEST
now configure the broker double to confirm cancellation, matching the
corrected lifecycle. New tests cover pending cancel, rejected request,
confirmed cancellation, partial-fill-then-cancel, unknown status fail-closed,
and transient recovery.
"""
from __future__ import annotations
import os, sys, types
from unittest.mock import MagicMock, patch
import pytest

# Fake alpaca module hierarchy BEFORE importing the venue
_a = types.ModuleType("alpaca")
_at = types.ModuleType("alpaca.trading")
_atc = types.ModuleType("alpaca.trading.client")
_atr = types.ModuleType("alpaca.trading.requests")
_ate = types.ModuleType("alpaca.trading.enums")
_ac = types.ModuleType("alpaca.common")
_ace = types.ModuleType("alpaca.common.exceptions")

class _TC:
    def __init__(self, *a, **kw): pass
class _LOR:
    def __init__(self, **kw):
        for k, v in kw.items(): setattr(self, k, v)
class _OS:
    BUY = "buy"; SELL = "sell"
class _TIF:
    DAY = "day"
class _AE(Exception): pass

_atc.TradingClient = _TC
_atr.LimitOrderRequest = _LOR
_atr.GetAssetsRequest = MagicMock
_ate.OrderSide = _OS
_ate.TimeInForce = _TIF
_ace.APIError = _AE

for name, mod in [("alpaca",_a),("alpaca.trading",_at),("alpaca.trading.client",_atc),
                  ("alpaca.trading.requests",_atr),("alpaca.trading.enums",_ate),
                  ("alpaca.common",_ac),("alpaca.common.exceptions",_ace)]:
    sys.modules[name] = mod

from quant_m1.venue_adapters.alpaca_paper import AlpacaPaperVenue, _require_paper_env

@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY", "PK_TEST")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "SK_TEST")

@pytest.fixture
def venue():
    v = AlpacaPaperVenue()
    v._initialized = True
    v._api = MagicMock()
    # Healthy broker defaults so a clean snapshot is genuinely complete.
    v._api.get_all_positions.return_value = []
    v._api.get_account.return_value = types.SimpleNamespace(cash="0")
    return v

def _broker_order(status="new", filled_qty="0", filled_avg_price=None):
    return types.SimpleNamespace(
        status=status, filled_qty=filled_qty, filled_avg_price=filled_avg_price)

def test_missing_env_raises():
    with patch.dict(os.environ, {}, clear=True):
        os.environ.pop("ALPACA_API_KEY", None)
        os.environ.pop("ALPACA_SECRET_KEY", None)
        with pytest.raises(RuntimeError, match="ALPACA_API_KEY"):
            _require_paper_env()

def test_diverge_raises(venue):
    with pytest.raises(NotImplementedError):
        venue.diverge("SPY", 100)

def test_hardcoded_paper_endpoint():
    import inspect
    assert "paper=True" in inspect.getsource(AlpacaPaperVenue._ensure_api)

def test_send_ack(venue):
    venue.send("O1", "SPY", "BUY", 10, 500_00, cost_bps=5)
    assert venue.orders["O1"].status == "ACKNOWLEDGED"
    assert venue.outbox[0].kind == "ACK"

def test_send_dup_idempotent(venue):
    venue.send("O1", "SPY", "BUY", 10, 500_00)
    venue.send("O1", "SPY", "BUY", 10, 500_00)
    assert len(venue.outbox) == 1

def test_send_dup_diff_raises(venue):
    venue.send("O1", "SPY", "BUY", 10, 500_00)
    with pytest.raises(ValueError):
        venue.send("O1", "SPY", "SELL", 10, 500_00)

def test_fill_updates(venue):
    venue.send("O1", "SPY", "BUY", 10, 500_00, cost_bps=5)
    ev = venue.fill("O1", 10, price=500_00)
    assert ev.kind == "FILL"
    assert venue.positions.get("SPY") == 10
    assert venue.cash < 0

def test_partial_fill(venue):
    venue.send("O1", "SPY", "BUY", 10, 500_00)
    venue.fill("O1", 5, price=500_00)
    assert venue.orders["O1"].status == "PARTIALLY_FILLED"
    venue.fill("O1", 5, price=500_00)
    assert venue.orders["O1"].status == "FILLED"

def test_sell_reduces(venue):
    venue.positions["SPY"] = 10
    venue.send("O1", "SPY", "SELL", 5, 500_00)
    venue.fill("O1", 5, price=500_00)
    assert venue.positions["SPY"] == 5

def test_snapshot_structure(venue):
    s = venue.snapshot()
    assert s["complete"] is True and "orders" in s and "cash" in s

def test_snapshot_none_when_absent(venue):
    venue.present = False
    assert venue.snapshot() is None

def test_cancel(venue):
    venue.send("O1", "SPY", "BUY", 10, 500_00)
    # Broker confirms cancellation after the request.
    venue._api.get_order_by_client_order_id.return_value = _broker_order("cancelled")
    venue.cancel_ack("O1")
    assert venue.orders["O1"].status == "CANCELLED"

def test_reject(venue):
    venue.send("O1", "SPY", "BUY", 10, 500_00)
    venue.reject("O1")
    assert venue.orders["O1"].status == "REJECTED"

def test_timeout(venue):
    venue.send("O1", "SPY", "BUY", 10, 500_00)
    venue.timeout("O1")
    assert venue.orders["O1"].status == "UNKNOWN"

def test_invalid_fill(venue):
    venue.send("O1", "SPY", "BUY", 10, 500_00)
    with pytest.raises(ValueError):
        venue.fill("O1", 0, price=500_00)

def test_fill_after_cancel(venue):
    venue.send("O1", "SPY", "BUY", 10, 500_00)
    venue._api.get_order_by_client_order_id.return_value = _broker_order("cancelled")
    venue.cancel_ack("O1")
    with pytest.raises(ValueError):
        venue.fill("O1", 10, price=500_00)

def test_poll_discovers_fill(venue):
    venue.send("O1", "SPY", "BUY", 10, 500_00, cost_bps=5)
    venue._api.get_order_by_client_order_id.return_value = _broker_order(
        "filled", "10", "500.00")
    evs = venue.poll_fills()
    assert len(evs) == 1 and evs[0].kind == "FILL"
    assert venue.orders["O1"].status == "FILLED"

def test_poll_no_change(venue):
    venue.send("O1", "SPY", "BUY", 10, 500_00)
    venue._api.get_order_by_client_order_id.return_value = _broker_order("new", "0")
    assert venue.poll_fills() == []

def test_poll_cancel(venue):
    venue.send("O1", "SPY", "BUY", 10, 500_00)
    venue._api.get_order_by_client_order_id.return_value = _broker_order("cancelled", "0")
    assert any(e.kind == "CANCEL_ACK" for e in venue.poll_fills())

def test_insufficient_power_rejects(venue):
    venue._api.submit_order.side_effect = Exception("insufficient buying power")
    venue.send("O1", "SPY", "BUY", 10, 500_00)
    assert venue.orders["O1"].status == "REJECTED"

# ---- Fail-closed snapshot tests (genuine sync failures) ----

def test_snapshot_none_when_position_sync_fails(venue):
    venue._api.get_all_positions.side_effect = RuntimeError("api down")
    assert venue.snapshot() is None

def test_snapshot_none_when_cash_sync_fails(venue):
    venue._api.get_account.side_effect = RuntimeError("api down")
    assert venue.snapshot() is None

def test_snapshot_none_when_order_status_fetch_fails(venue):
    venue.send("O1", "SPY", "BUY", 10, 500_00)
    venue._api.get_order_by_client_order_id.side_effect = RuntimeError("api down")
    assert venue.snapshot() is None

def test_snapshot_recovers_after_transient_failure(venue):
    venue._api.get_account.side_effect = RuntimeError("api down")
    assert venue.snapshot() is None
    venue._api.get_account.side_effect = None
    venue._api.get_account.return_value = types.SimpleNamespace(cash="0")
    s = venue.snapshot()
    assert s is not None and s["complete"] is True

# ---- Corrected cancel semantics (broker-confirmed lifecycle) ----

def test_cancel_ack_failure_does_not_fabricate_cancelled(venue):
    """A failed cancel REQUEST must not fabricate CANCELLED. A later successful
    broker query confirms the order is still working, and the snapshot is
    truthful and complete (NOT forced to None)."""
    venue.send("O1", "SPY", "BUY", 10, 500_00)
    venue._api.cancel_order_by_client_order_id.side_effect = RuntimeError("api down")
    ev = venue.cancel_ack("O1")
    assert ev.kind == "CANCEL_REJECT"
    assert venue.orders["O1"].status != "CANCELLED"
    venue._api.get_order_by_client_order_id.return_value = _broker_order("new", "0")
    venue._api.get_order_by_client_order_id.side_effect = None
    s = venue.snapshot()
    assert s is not None and s["complete"] is True
    assert s["orders"]["O1"]["status"] == "ACKNOWLEDGED"
    assert s["orders"]["O1"]["cum_qty"] == 0

def test_cancel_ack_success_marks_cancelled(venue):
    """Successful request AND broker confirmation -> CANCELLED + CANCEL_ACK."""
    venue.send("O1", "SPY", "BUY", 10, 500_00)
    venue._api.cancel_order_by_client_order_id.return_value = None
    venue._api.get_order_by_client_order_id.return_value = _broker_order("cancelled")
    ev = venue.cancel_ack("O1")
    assert ev.kind == "CANCEL_ACK"
    assert venue.orders["O1"].status == "CANCELLED"

def test_cancel_request_accepted_but_pending_not_confirmed(venue):
    """Request accepted but broker still pending_cancel -> NO CANCEL_ACK."""
    venue.send("O1", "SPY", "BUY", 10, 500_00)
    venue._api.cancel_order_by_client_order_id.return_value = None
    venue._api.get_order_by_client_order_id.return_value = _broker_order("pending_cancel")
    ev = venue.cancel_ack("O1")
    assert ev.kind != "CANCEL_ACK"
    assert venue.orders["O1"].status != "CANCELLED"

def test_cancel_confirmed_on_later_poll(venue):
    """Pending cancel is confirmed by a later broker poll, not by the request."""
    venue.send("O1", "SPY", "BUY", 10, 500_00)
    venue._api.cancel_order_by_client_order_id.return_value = None
    venue._api.get_order_by_client_order_id.return_value = _broker_order("pending_cancel")
    venue.cancel_ack("O1")
    assert venue.orders["O1"].status != "CANCELLED"
    venue._api.get_order_by_client_order_id.return_value = _broker_order("canceled")
    evs = venue.poll_fills()
    assert any(e.kind == "CANCEL_ACK" for e in evs)
    assert venue.orders["O1"].status == "CANCELLED"

def test_partial_fill_then_cancel_reflects_fill_once(venue):
    venue.send("O1", "SPY", "BUY", 10, 500_00)
    venue._api.get_order_by_client_order_id.return_value = _broker_order(
        "partially_filled", "5", "500.00")
    evs = venue.poll_fills()
    assert any(e.kind == "FILL" for e in evs)
    assert venue.orders["O1"].cum_qty == 5
    venue._api.get_order_by_client_order_id.return_value = _broker_order(
        "cancelled", "5", "500.00")
    evs2 = venue.poll_fills()
    assert any(e.kind == "CANCEL_ACK" for e in evs2)
    assert not any(e.kind == "FILL" for e in evs2)
    assert venue.orders["O1"].cum_qty == 5
    assert venue.orders["O1"].status == "CANCELLED"
    assert venue.poll_fills() == []

def test_unknown_broker_status_fails_closed(venue):
    venue.send("O1", "SPY", "BUY", 10, 500_00)
    venue._api.get_order_by_client_order_id.return_value = _broker_order("mystery_status")
    assert venue.poll_fills() == []
    assert venue.snapshot() is None

def test_incomplete_read_does_not_mutate_state(venue):
    venue.send("O1", "SPY", "BUY", 10, 500_00)
    venue._api.get_order_by_client_order_id.return_value = _broker_order(
        "filled", "10", "500.00")
    venue._api.get_account.side_effect = RuntimeError("api down")
    cash_before = venue.cash
    pos_before = dict(venue.positions)
    assert venue.poll_fills() == []
    assert venue.cash == cash_before
    assert venue.positions == pos_before
    assert venue.orders["O1"].cum_qty == 0

def test_duplicate_broker_poll_idempotent(venue):
    venue.send("O1", "SPY", "BUY", 10, 500_00)
    venue._api.get_order_by_client_order_id.return_value = _broker_order(
        "filled", "10", "500.00")
    first = venue.poll_fills()
    second = venue.poll_fills()
    assert len(first) == 1 and second == []
