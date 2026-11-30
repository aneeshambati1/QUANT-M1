"""Alpaca Paper Trading venue adapter.

SAFETY CONTRACT:
- Connects ONLY to paper-api.alpaca.markets (hardcoded paper=True).
- Live endpoint is structurally unreachable.
- API keys read from env vars ALPACA_API_KEY and ALPACA_SECRET_KEY.
  NEVER stored in code, config, or logs.
- The Risk Kernel retains FINAL VETO. This adapter is a dumb executor.
- Prices converted to integer cents internally (matches ledger).
- Cancellation is broker-confirmed. A failed, rejected, or still-pending
  cancel request never produces a fabricated CANCEL_ACK and never relabels
  the local order as CANCELLED.
- Cumulative fill accounting uses broker cumulative quantity and cumulative
  average price. Incremental notional is the difference of cumulative
  notionals, never delta_qty * latest_average_price.
- A broker snapshot is either complete or unavailable (None). Mandatory read
  failures are never swallowed and never permanently disable the adapter.
- Snapshot is ATOMIC: all broker data is staged and validated before any local
  mutation; a later invalid order leaves local state untouched. Non-finite
  broker prices are rejected as an invalid snapshot.

REQUIREMENTS: pip install alpaca-py

ENVIRONMENT (Colab Secrets or shell):
    ALPACA_API_KEY=<paper key ID>
    ALPACA_SECRET_KEY=<paper secret>
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

from ..core import Money, Shares, ceil_bps
from ..venue import ExecEvent, VenueOrder

def _require_paper_env() -> tuple[str, str]:
    key = os.environ.get("ALPACA_API_KEY", "")
    secret = os.environ.get("ALPACA_SECRET_KEY", "")
    if not key or not secret:
        raise RuntimeError(
            "ALPACA_API_KEY and ALPACA_SECRET_KEY must be set in environment. "
            "Use Colab Secrets. NEVER commit keys to code."
        )
    return key, secret

# Broker status normalization. Unknown statuses fail closed (None).
_OPEN_STATUSES = frozenset({
    "new", "accepted", "pending_new", "held", "accepted_for_bidding",
    "done_for_day", "stopped", "pending_review", "calculated",
})
_TERMINAL_CANCEL = frozenset({"canceled", "cancelled"})

def _broker_status(raw: object) -> str | None:
    """Normalize a broker status string. Return None for unknown statuses."""
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if not text:
        return None
    if text in _TERMINAL_CANCEL:
        return "canceled"
    if text == "pending_cancel":
        return "pending_cancel"
    if text == "partially_filled":
        return "partially_filled"
    if text == "filled":
        return "filled"
    if text == "expired":
        return "expired"
    if text == "rejected":
        return "rejected"
    if text in _OPEN_STATUSES:
        return "open"
    return None

def _cumulative_totals(cum_qty: int, avg_usd: float, cost_bps: int) -> tuple[int, int]:
    """Exact cumulative notional and cost in integer cents."""
    notional = int(round(cum_qty * avg_usd * 100))
    cost = ceil_bps(notional, cost_bps)
    return notional, cost

@dataclass
class AlpacaPaperVenue:
    """Drop-in replacement for MockVenue. Same interface, real paper broker."""

    orders: dict[str, VenueOrder] = field(default_factory=dict)
    positions: dict[str, Shares] = field(default_factory=dict)
    cash: Money = 0
    outbox: list[ExecEvent] = field(default_factory=list)
    _eid: int = 0
    present: bool = True
    snapshot_available: bool = True
    _seq: int = 0
    _api: object = field(default=None, repr=False)
    _initialized: bool = False

    # ------------------------------------------------------------------ API

    def _ensure_api(self) -> None:
        if self._initialized:
            return
        try:
            from alpaca.trading.client import TradingClient
        except ImportError:
            raise RuntimeError("alpaca-py not installed. Run: pip install alpaca-py")
        key, secret = _require_paper_env()
        # HARDCODED paper=True. No config can change this.
        self._api = TradingClient(key, secret, paper=True)
        self._initialized = True
        # Initial sync is best-effort for construction only; every subsequent
        # snapshot/poll performs its own mandatory complete-or-None reads.
        try:
            self._sync_positions()
            self._sync_cash()
        except Exception:
            pass

    def _sync_positions(self) -> None:
        """Mandatory broker position read. Raises on failure (never swallows)."""
        self._ensure_api()
        positions = self._api.get_all_positions()
        net: dict[str, int] = {}
        for p in positions:
            qty = int(float(p.qty))
            if qty != 0:
                net[p.symbol] = qty
        self.positions = net

    def _sync_cash(self) -> None:
        """Mandatory broker cash read. Raises on failure (never swallows)."""
        self._ensure_api()
        account = self._api.get_account()
        self.cash = int(round(float(account.cash) * 100))

    def _read_positions_staged(self) -> dict[str, int]:
        """Stage broker positions WITHOUT mutating local state."""
        positions = self._api.get_all_positions()
        net: dict[str, int] = {}
        for p in positions:
            qty = int(float(p.qty))
            if qty != 0:
                net[p.symbol] = qty
        return net

    def _read_cash_staged(self) -> int:
        """Stage broker cash WITHOUT mutating local state."""
        account = self._api.get_account()
        return int(round(float(account.cash) * 100))

    def _next_eid(self) -> str:
        self._eid += 1
        return f"E{self._eid:06d}"

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _emit(self, order_id: str, kind: str, cum: Shares, px: Money) -> ExecEvent:
        ev = ExecEvent(self._next_eid(), order_id, kind, cum, px, self._next_seq())
        self.outbox.append(ev)
        return ev

    # ------------------------------------------------------------- submit

    def send(self, order_id: str, symbol: str, side: str, qty: Shares,
             price: Money, cost_bps: int = 0) -> None:
        if not self.present:
            raise ConnectionError("venue unavailable")
        self._ensure_api()
        old = self.orders.get(order_id)
        if old:
            same = (old.symbol, old.side, old.qty, old.price, old.cost_bps) == (
                symbol, side, qty, price, cost_bps)
            if not same:
                raise ValueError("client order ID reused with different terms")
            return
        if side not in {"BUY", "SELL"} or qty <= 0 or price <= 0:
            raise ValueError("invalid order")

        limit_price = round(price / 100.0, 2)
        try:
            from alpaca.trading.requests import LimitOrderRequest
            from alpaca.trading.enums import OrderSide, TimeInForce
            alpaca_side = OrderSide.BUY if side == "BUY" else OrderSide.SELL
            req = LimitOrderRequest(
                symbol=symbol, qty=qty, side=alpaca_side,
                type="limit", limit_price=limit_price,
                time_in_force=TimeInForce.DAY, client_order_id=order_id,
            )
            self._api.submit_order(req)
        except Exception as e:
            err = str(e).lower()
            if "insufficient" in err or "buying power" in err:
                vo = VenueOrder(order_id, symbol, side, qty, 0, price,
                                "REJECTED", 0, 0, cost_bps)
                self.orders[order_id] = vo
                self._emit(order_id, "REJECT", 0, price)
                return
            raise

        vo = VenueOrder(order_id, symbol, side, qty, 0, price,
                        "ACKNOWLEDGED", 0, 0, cost_bps)
        self.orders[order_id] = vo
        self._emit(order_id, "ACK", 0, price)

    # ------------------------------------------- broker fill reconciliation

    def _parse_broker_order(self, vo: VenueOrder, ao: object) -> tuple | None:
        """Validate one broker order against local state.

        Returns (status, cum_qty, avg_usd, new_notional, new_cost,
                 delta_qty, delta_notional, delta_cost) or None if the broker
        data is invalid/inconsistent. Never mutates state here.
        """
        status = _broker_status(getattr(ao, "status", None))
        if status is None:
            return None
        try:
            cum_qty = int(float(getattr(ao, "filled_qty", None) or 0))
        except (TypeError, ValueError):
            return None
        if cum_qty < vo.cum_qty or cum_qty > vo.qty:
            return None

        avg_raw = getattr(ao, "filled_avg_price", None)
        if cum_qty > 0:
            if avg_raw is None or avg_raw == "":
                return None
            try:
                avg_usd = float(avg_raw)
            except (TypeError, ValueError):
                return None
            # Reject non-finite broker prices (NaN/inf) as invalid snapshot.
            if not math.isfinite(avg_usd) or avg_usd <= 0:
                return None
        else:
            avg_usd = vo.price / 100.0

        new_notional, new_cost = _cumulative_totals(cum_qty, avg_usd, vo.cost_bps)
        delta_qty = cum_qty - vo.cum_qty
        delta_notional = new_notional - vo.filled_notional
        delta_cost = new_cost - vo.filled_cost

        if delta_notional < 0 or delta_cost < 0:
            return None
        if delta_qty > 0 and delta_notional <= 0:
            return None
        if delta_qty == 0 and (delta_notional != 0 or delta_cost != 0):
            return None

        return (status, cum_qty, avg_usd, new_notional, new_cost,
                delta_qty, delta_notional, delta_cost)

    def _apply_fill_delta(self, vo: VenueOrder, parsed: tuple) -> None:
        """Apply a validated cumulative fill delta to local state.

        delta_notional already includes quantity; the cash sign comes from
        side only. Multiplying notional by quantity again would double-count.
        """
        (_status, cum_qty, _avg, new_notional, new_cost,
         delta_qty, delta_notional, delta_cost) = parsed
        vo.cum_qty = cum_qty
        vo.filled_notional = new_notional
        vo.filled_cost = new_cost
        if delta_qty > 0:
            signed_qty = delta_qty if vo.side == "BUY" else -delta_qty
            self.positions[vo.symbol] = self.positions.get(vo.symbol, 0) + signed_qty
            if vo.side == "BUY":
                self.cash -= delta_notional + delta_cost
            else:
                self.cash += delta_notional - delta_cost

    def _read_all_broker_orders(self) -> dict[str, object]:
        """Mandatory status read for EVERY known order, including terminal.

        Raises on any failure so callers can fail closed.
        """
        result: dict[str, object] = {}
        for oid in self.orders:
            result[oid] = self._api.get_order_by_client_order_id(oid)
        return result

    def poll_fills(self) -> list[ExecEvent]:
        """Reconcile broker fills. Complete-or-nothing.

        Performs all mandatory broker reads first. If any read fails or any
        broker order is inconsistent, returns [] without mutating local state.
        A transient failure does not permanently disable the adapter.
        """
        self._ensure_api()
        try:
            self._api.get_account()
            self._api.get_all_positions()
            broker_orders = self._read_all_broker_orders()
        except Exception:
            return []

        parsed: dict[str, tuple] = {}
        for oid, vo in self.orders.items():
            p = self._parse_broker_order(vo, broker_orders[oid])
            if p is None:
                return []
            parsed[oid] = p

        events: list[ExecEvent] = []
        for oid, vo in self.orders.items():
            p = parsed[oid]
            status, cum_qty, avg_usd, _nn, _nc, delta_qty, _dn, _dc = p
            prior_status = vo.status

            if delta_qty > 0:
                self._apply_fill_delta(vo, p)
                px_cents = int(round(avg_usd * 100))
                events.append(self._emit(oid, "FILL", cum_qty, px_cents))

            if status == "filled":
                vo.status = "FILLED"
            elif status == "partially_filled":
                vo.status = "PARTIALLY_FILLED"
            elif status == "open" or status == "pending_cancel":
                if vo.cum_qty > 0 and vo.status not in {"FILLED", "CANCELLED"}:
                    vo.status = "PARTIALLY_FILLED"
                elif vo.status not in {"FILLED", "CANCELLED", "REJECTED", "EXPIRED"}:
                    vo.status = "ACKNOWLEDGED"
            elif status == "canceled":
                if prior_status != "CANCELLED":
                    vo.status = "CANCELLED"
                    events.append(self._emit(oid, "CANCEL_ACK", vo.cum_qty, vo.price))
            elif status == "rejected":
                if prior_status != "REJECTED" and vo.cum_qty == 0:
                    vo.status = "REJECTED"
                    events.append(self._emit(oid, "REJECT", 0, vo.price))
            elif status == "expired":
                if prior_status != "EXPIRED":
                    vo.status = "EXPIRED"
                    events.append(self._emit(oid, "TIMEOUT", vo.cum_qty, vo.price))

        return events

    # ------------------------------------------------- local test helper

    def fill(self, order_id: str, q: Shares, price: Money | None = None,
             dup: bool = False, stale_cum: int | None = None) -> ExecEvent:
        """LOCAL TEST HELPER ONLY. Real fills come from poll_fills().

        This synthetic path exists for offline unit tests and must never be
        treated as broker confirmation. The paper loop prefers poll_fills()
        whenever the venue exposes it.
        """
        o = self.orders[order_id]
        px = o.price if price is None else price
        if q <= 0 or px <= 0 or o.status in {"CANCELLED", "REJECTED"} or o.cum_qty + q > o.qty:
            raise ValueError("invalid fill")
        o.cum_qty += q
        o.filled_notional += q * px
        fc = ceil_bps(q * px, o.cost_bps)
        o.filled_cost += fc
        o.status = "FILLED" if o.cum_qty == o.qty else "PARTIALLY_FILLED"
        signed = q if o.side == "BUY" else -q
        self.positions[o.symbol] = self.positions.get(o.symbol, 0) + signed
        self.cash += (-signed * px) - fc
        cum = o.cum_qty if stale_cum is None else o.cum_qty
        ev = self._emit(order_id, "FILL", cum, px)
        if dup:
            self.outbox.append(ev)
        return ev

    # ---------------------------------------------------- cancel lifecycle

    def cancel_ack(self, order_id: str) -> ExecEvent:
        """Request cancellation; emit CANCEL_ACK only on broker confirmation.

        Lifecycle:
        1. Send cancel request to broker.
        2. Request failure -> CANCEL_REJECT, prior state preserved.
        3. Request accepted -> immediately query broker status.
        4. Broker confirms canceled/cancelled -> CANCELLED + CANCEL_ACK.
        5. Broker still pending_cancel/open/unknown -> NOT confirmed; emit
           CANCEL_REJECT (order remains working) and await a later poll.

        The ``_api is None`` branch is a LOCAL TEST HELPER for offline unit
        tests constructed without a broker client. It is never reachable for
        real orders because send() enforces _ensure_api().
        """
        o = self.orders[order_id]

        if o.status == "CANCELLED":
            return self._emit(order_id, "CANCEL_ACK", o.cum_qty, o.price)
        if o.status in {"FILLED", "REJECTED", "EXPIRED"}:
            return self._emit(order_id, "CANCEL_REJECT", o.cum_qty, o.price)

        if self._api is None:
            o.status = "CANCELLED"
            return self._emit(order_id, "CANCEL_ACK", o.cum_qty, o.price)

        try:
            self._api.cancel_order_by_client_order_id(order_id)
        except Exception:
            return self._emit(order_id, "CANCEL_REJECT", o.cum_qty, o.price)

        try:
            ao = self._api.get_order_by_client_order_id(order_id)
        except Exception:
            return self._emit(order_id, "CANCEL_REJECT", o.cum_qty, o.price)

        status = _broker_status(getattr(ao, "status", None))
        if status == "canceled":
            o.status = "CANCELLED"
            return self._emit(order_id, "CANCEL_ACK", o.cum_qty, o.price)

        # pending_cancel, open, or unknown: cancellation NOT confirmed.
        return self._emit(order_id, "CANCEL_REJECT", o.cum_qty, o.price)

    def cancel_reject(self, order_id: str) -> ExecEvent:
        o = self.orders[order_id]
        return self._emit(order_id, "CANCEL_REJECT", o.cum_qty, o.price)

    def reject(self, order_id: str) -> ExecEvent:
        o = self.orders[order_id]
        if o.cum_qty:
            raise ValueError("cannot reject an already-filled order")
        o.status = "REJECTED"
        return self._emit(order_id, "REJECT", 0, o.price)

    def timeout(self, order_id: str) -> ExecEvent:
        o = self.orders[order_id]
        if o.status not in {"FILLED", "CANCELLED", "REJECTED"}:
            o.status = "UNKNOWN"
        return self._emit(order_id, "TIMEOUT", o.cum_qty, o.price)

    # ---------------------------------------------------------- snapshot

    def snapshot(self) -> dict | None:
        """Complete-or-None broker snapshot, ATOMIC.

        Every mandatory read (account cash, broker positions, every known
        order's current broker status) must succeed AND validate before ANY
        local mutation. All broker data is staged first; if any order is
        invalid or any price non-finite, returns None with local state
        untouched. A transient failure does not latch the adapter off; a later
        successful read restores a valid snapshot.
        """
        if not self.present or not self.snapshot_available:
            return None
        self._ensure_api()
        # Stage all reads without mutating local state.
        try:
            staged_positions = self._read_positions_staged()
            staged_cash = self._read_cash_staged()
            broker_orders = self._read_all_broker_orders()
        except Exception:
            return None

        # Validate EVERY order before committing anything.
        staged_orders: dict[str, tuple] = {}
        for oid, vo in self.orders.items():
            p = self._parse_broker_order(vo, broker_orders[oid])
            if p is None:
                return None
            staged_orders[oid] = p

        # Commit phase: all reads validated, now mutate local state atomically.
        self.positions = staged_positions
        self.cash = staged_cash
        for oid, vo in self.orders.items():
            status, cum_qty, _avg, new_notional, new_cost, _dq, _dn, _dc = staged_orders[oid]
            vo.cum_qty = cum_qty
            vo.filled_notional = new_notional
            vo.filled_cost = new_cost
            if status == "filled":
                vo.status = "FILLED"
            elif status == "partially_filled":
                vo.status = "PARTIALLY_FILLED"
            elif status == "canceled":
                vo.status = "CANCELLED"
            elif status == "rejected":
                if vo.cum_qty == 0:
                    vo.status = "REJECTED"
            elif status == "expired":
                vo.status = "EXPIRED"
            elif status in {"open", "pending_cancel"}:
                if vo.cum_qty > 0 and vo.status not in {"FILLED", "CANCELLED"}:
                    vo.status = "PARTIALLY_FILLED"
                elif vo.status not in {"FILLED", "CANCELLED", "REJECTED", "EXPIRED"}:
                    vo.status = "ACKNOWLEDGED"

        return {
            "complete": True, "cash_is_t0": True,
            "orders": {k: {"cum_qty": v.cum_qty, "status": v.status, "qty": v.qty,
                           "symbol": v.symbol, "side": v.side, "price": v.price,
                           "filled_notional": v.filled_notional, "filled_cost": v.filled_cost}
                       for k, v in self.orders.items()},
            "positions": dict(self.positions), "cash": self.cash,
        }

    def diverge(self, symbol: str, delta: Shares) -> None:
        raise NotImplementedError("diverge() is a MockVenue test helper. Not available on real venues.")
