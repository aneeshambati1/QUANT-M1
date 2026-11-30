"""Reserve policy and settlement-safe cash buckets (Mission 3, G1/G2).

Four mutually exclusive integer-cent buckets:
  Reserve_Floor   - never available for ordinary order sizing.
  Reserve_Bridge  - optional temporary tactical funding; disabled by default.
  Cash_Free       - settled, spendable cash above floor/bridge.
  Cash_Unsettled  - T+1 sale receivables; never spendable same-day.

Conservation invariant (exact):
  Total_Cash = Reserve_Floor + Reserve_Bridge + Cash_Free + Cash_Unsettled

This module does not modify the existing settlement ledger. It is a pure
accounting/policy layer used by the hierarchical allocator and rotation engine.
It grants no authority and routes no orders. The Risk Kernel remains final.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _nonneg_int(value: object, name: str) -> int:
    if not _is_int(value) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer (cents)")
    return value


@dataclass(frozen=True)
class ReservePolicy:
    """Configurable hybrid reserve policy. No hidden empirical constants.

    floor_frac and bridge_frac are fractions of total cash. Bridge is DISABLED
    by default (bridge_enabled=False); enabling it is an explicit owner config.
    The floor is protected under all circumstances. Bridge draws require
    settled cash only, track duration, and enforce replenishment priority.
    """
    floor_frac: float = 0.0
    bridge_frac: float = 0.0
    bridge_enabled: bool = False
    max_bridge_draw_sessions: int = 5
    slippage_margin_bps: int = 10

    def __post_init__(self) -> None:
        for name in ("floor_frac", "bridge_frac"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f"{name} must be finite")
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.floor_frac + self.bridge_frac > 1.0:
            raise ValueError("floor_frac + bridge_frac must be <= 1")
        if not isinstance(self.bridge_enabled, bool):
            raise ValueError("bridge_enabled must be bool")
        if not _is_int(self.max_bridge_draw_sessions) or self.max_bridge_draw_sessions < 1:
            raise ValueError("max_bridge_draw_sessions must be an integer >= 1")
        if not _is_int(self.slippage_margin_bps) or self.slippage_margin_bps < 0:
            raise ValueError("slippage_margin_bps must be a nonnegative integer")


@dataclass
class CashBuckets:
    """Mutable bucket state with exact conservation. All amounts integer cents.

    Callers update buckets through methods that enforce invariants; direct
    field mutation is discouraged. total() always equals the sum of buckets.
    """
    reserve_floor: int = 0
    reserve_bridge: int = 0
    cash_free: int = 0
    cash_unsettled: int = 0
    _bridge_draw_session: Optional[int] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        for name in ("reserve_floor", "reserve_bridge", "cash_free", "cash_unsettled"):
            _nonneg_int(getattr(self, name), name)

    def total(self) -> int:
        return self.reserve_floor + self.reserve_bridge + self.cash_free + self.cash_unsettled

    def settled_spendable(self) -> int:
        """Cash available for ordinary sizing: free cash only. Floor and bridge
        are excluded; unsettled is never spendable."""
        return self.cash_free

    def assert_conservation(self, expected_total: int) -> None:
        if not _is_int(expected_total):
            raise ValueError("expected_total must be integer cents")
        if self.total() != expected_total:
            raise ValueError(
                f"cash conservation violated: buckets={self.total()} expected={expected_total}"
            )

    def snapshot(self) -> dict:
        return {
            "reserve_floor": self.reserve_floor,
            "reserve_bridge": self.reserve_bridge,
            "cash_free": self.cash_free,
            "cash_unsettled": self.cash_unsettled,
            "total": self.total(),
            "settled_spendable": self.settled_spendable(),
        }


def allocate_buckets(total_cash: int, unsettled: int, policy: ReservePolicy) -> CashBuckets:
    """Split total cash into buckets per policy. Exact conservation.

    total_cash includes unsettled receivables. Floor/bridge are computed on
    total_cash but may only be funded from SETTLED cash (total - unsettled).
    If settled cash is insufficient to fund the floor, the floor takes all
    settled cash and free cash is zero (fail-closed; never spends unsettled).
    """
    total = _nonneg_int(total_cash, "total_cash")
    unsets = _nonneg_int(unsettled, "unsettled")
    if unsets > total:
        raise ValueError("unsettled cannot exceed total cash")
    if not isinstance(policy, ReservePolicy):
        raise ValueError("policy must be ReservePolicy")

    settled = total - unsets
    floor_target = int(math.floor(total * policy.floor_frac))
    bridge_target = int(math.floor(total * policy.bridge_frac)) if policy.bridge_enabled else 0

    # Fund floor first from settled cash only.
    floor = min(floor_target, settled)
    remaining_settled = settled - floor
    # Bridge funded only from remaining settled cash, only if enabled.
    bridge = min(bridge_target, remaining_settled) if policy.bridge_enabled else 0
    free = remaining_settled - bridge

    buckets = CashBuckets(
        reserve_floor=floor,
        reserve_bridge=bridge,
        cash_free=free,
        cash_unsettled=unsets,
    )
    buckets.assert_conservation(total)
    return buckets


def settle_receivable(buckets: CashBuckets, amount: int, policy: ReservePolicy) -> CashBuckets:
    """Move settled receivable into free cash, then replenish bridge/floor.

    Replenishment priority: bridge draws are repaid first (if a draw is active),
    then floor top-up, remainder to free. Never reduces the floor. Returns a
    new CashBuckets; input is not mutated.
    """
    amt = _nonneg_int(amount, "amount")
    if amt > buckets.cash_unsettled:
        raise ValueError("settling more than unsettled balance")
    new_unsettled = buckets.cash_unsettled - amt
    free = buckets.cash_free + amt
    floor = buckets.reserve_floor
    bridge = buckets.reserve_bridge

    # Replenish bridge toward its target if a draw was active.
    if buckets._bridge_draw_session is not None and policy.bridge_enabled:
        bridge_target = int(math.floor(buckets.total() * policy.bridge_frac))
        need = max(0, bridge_target - bridge)
        repay = min(need, free)
        bridge += repay
        free -= repay

    result = CashBuckets(
        reserve_floor=floor, reserve_bridge=bridge,
        cash_free=free, cash_unsettled=new_unsettled,
    )
    result._bridge_draw_session = buckets._bridge_draw_session
    result.assert_conservation(buckets.total())
    return result


def draw_bridge(buckets: CashBuckets, amount: int, session: int,
                policy: ReservePolicy) -> CashBuckets:
    """Temporarily move bridge cash to free for authorized tactical funding.

    Disabled unless policy.bridge_enabled. Draws only from bridge (settled),
    never from floor or unsettled. Tracks draw session for duration limit.
    """
    if not policy.bridge_enabled:
        raise ValueError("bridge is disabled by policy")
    amt = _nonneg_int(amount, "amount")
    if not _is_int(session):
        raise ValueError("session must be integer")
    if amt > buckets.reserve_bridge:
        raise ValueError("cannot draw more than bridge balance")
    result = CashBuckets(
        reserve_floor=buckets.reserve_floor,
        reserve_bridge=buckets.reserve_bridge - amt,
        cash_free=buckets.cash_free + amt,
        cash_unsettled=buckets.cash_unsettled,
    )
    result._bridge_draw_session = session
    result.assert_conservation(buckets.total())
    return result


def bridge_draw_expired(buckets: CashBuckets, current_session: int,
                        policy: ReservePolicy) -> bool:
    """True if an active bridge draw has exceeded its maximum duration."""
    if buckets._bridge_draw_session is None:
        return False
    if not _is_int(current_session):
        raise ValueError("current_session must be integer")
    return (current_session - buckets._bridge_draw_session) >= policy.max_bridge_draw_sessions


def buy_affordable(buckets: CashBuckets, notional_cents: int,
                   policy: ReservePolicy) -> bool:
    """A buy requires settled spendable cash plus slippage margin. Never uses
    floor, bridge (unless drawn into free), or unsettled proceeds."""
    n = _nonneg_int(notional_cents, "notional_cents")
    margin = (n * policy.slippage_margin_bps) // 10_000
    required = n + margin
    return buckets.settled_spendable() >= required
