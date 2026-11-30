"""Core-to-Tactical rotation engine (Mission 3, G4).

Computes a settlement-aware transition plan when a tactical opportunity
requests capital. It does NOT execute or authorize orders. The plan is a
proposal consumed by the orchestrator, which must pass every resulting order
through the existing Risk Kernel and settlement book.

Steps (G4):
  1. Tactical opportunity request (target tactical notional).
  2. Available free settled cash (from CashBuckets).
  3. Available bridge (only if policy-enabled; settled only).
  4. Required Core liquidation = max(0, request - free - bridge).
  5. Core retention-utility ranking (trim lowest-retention first).
  6. Minimal-cost Core trimming (never pro-rata by default).
  7. Combined transition plan (sells then buys; netted per asset).
  8. Hysteresis: skip rotation for trivial utility differences.
  9. Settlement-aware: sale proceeds are unsettled; buys use settled cash only.
 10. Explicit 4-leg switching toll (sell Core, buy sleeve, sell sleeve, re-buy
     Core) as a conservative net-edge hurdle; overestimates when legs cancel.

Integer cents throughout. Long-only. No leverage. Grants no authority.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

from .reserve import CashBuckets, ReservePolicy, buy_affordable

def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)

def _nonneg_int(value: object, name: str) -> int:
    if not _is_int(value) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer (cents)")
    return value

@dataclass(frozen=True)
class CoreHolding:
    """A Core position with a retention utility score.

    retention_utility: higher = more valuable to keep. Trimming removes the
    LOWEST retention utility first (minimal-cost, not pro-rata).
    market_value_cents: current marked value.
    trim_cost_bps: estimated cost to trim this holding (used for tie-breaks).
    """
    symbol: str
    market_value_cents: int
    retention_utility: float
    trim_cost_bps: int = 5

    def __post_init__(self) -> None:
        if not isinstance(self.symbol, str) or not self.symbol:
            raise ValueError("symbol required")
        _nonneg_int(self.market_value_cents, "market_value_cents")
        if isinstance(self.retention_utility, bool) or not isinstance(
            self.retention_utility, (int, float)
        ) or not math.isfinite(self.retention_utility):
            raise ValueError("retention_utility must be finite")
        _nonneg_int(self.trim_cost_bps, "trim_cost_bps")

@dataclass(frozen=True)
class RotationConfig:
    hysteresis_cents: int = 0
    min_trim_cents: int = 1
    allow_bridge: bool = False

    def __post_init__(self) -> None:
        _nonneg_int(self.hysteresis_cents, "hysteresis_cents")
        _nonneg_int(self.min_trim_cents, "min_trim_cents")
        if not isinstance(self.allow_bridge, bool):
            raise ValueError("allow_bridge must be bool")

@dataclass(frozen=True)
class TrimOrder:
    symbol: str
    sell_cents: int

@dataclass(frozen=True)
class RotationPlan:
    requested_tactical_cents: int
    free_settled_cents: int
    bridge_used_cents: int
    core_liquidation_cents: int
    trims: tuple[TrimOrder, ...]
    tactical_buy_cents: int
    skipped_reason: Optional[str]
    four_leg_cost_cents: int = 0
    grants_authority: bool = False

    def as_dict(self) -> dict:
        return {
            "requested_tactical_cents": self.requested_tactical_cents,
            "free_settled_cents": self.free_settled_cents,
            "bridge_used_cents": self.bridge_used_cents,
            "core_liquidation_cents": self.core_liquidation_cents,
            "trims": [{"symbol": t.symbol, "sell_cents": t.sell_cents} for t in self.trims],
            "tactical_buy_cents": self.tactical_buy_cents,
            "skipped_reason": self.skipped_reason,
            "four_leg_cost_cents": self.four_leg_cost_cents,
            "grants_authority": False,
        }

def four_leg_cost_cents(request_cents: int, cost_bps_per_leg: int) -> int:
    """Conservative 4-leg switching toll: 4 * request * cost_bps / 10000.

    Overestimates cost when netting cancels legs; that is conservative. It does
    not model re-entry gap risk, which the caller must add separately.
    """
    req = _nonneg_int(request_cents, "request_cents")
    if not _is_int(cost_bps_per_leg) or cost_bps_per_leg < 0:
        raise ValueError("cost_bps_per_leg must be a nonnegative integer")
    return (4 * req * cost_bps_per_leg) // 10_000

def rank_for_trimming(holdings: Sequence[CoreHolding]) -> list[CoreHolding]:
    """Lowest retention utility first; tie-break by higher trim cost last.

    Deterministic: sort by (retention_utility asc, trim_cost_bps desc, symbol).
    """
    return sorted(
        holdings,
        key=lambda h: (h.retention_utility, -h.trim_cost_bps, h.symbol),
    )

def plan_rotation(
    requested_tactical_cents: int,
    buckets: CashBuckets,
    core_holdings: Sequence[CoreHolding],
    policy: ReservePolicy,
    *,
    config: Optional[RotationConfig] = None,
    expected_utility_gain_cents: int = 0,
    cost_bps_per_leg: int = 10,
) -> RotationPlan:
    """Compute a settlement-aware rotation plan. Fail-closed, no authority.

    - Hysteresis: if expected_utility_gain_cents <= hysteresis_cents, skip.
    - 4-leg net-edge hurdle: gain must exceed the switching toll + hysteresis.
    - Free settled cash used first; bridge only if enabled AND allowed.
    - Remaining need funded by trimming lowest-retention Core holdings.
    - Sale proceeds are UNSETTLED (T+1); the tactical buy can only use settled
      cash available now. If trimming is required, the buy is deferred: the
      plan reports trims and tactical_buy_cents=0 until proceeds settle.
    - Never spends the floor. Never uses unsettled proceeds for the buy.
    """
    cfg = config or RotationConfig()
    request = _nonneg_int(requested_tactical_cents, "requested_tactical_cents")
    gain = _nonneg_int(expected_utility_gain_cents, "expected_utility_gain_cents")
    if not isinstance(buckets, CashBuckets):
        raise ValueError("buckets must be CashBuckets")
    if not isinstance(policy, ReservePolicy):
        raise ValueError("policy must be ReservePolicy")

    toll = four_leg_cost_cents(request, cost_bps_per_leg)

    if request == 0:
        return RotationPlan(0, buckets.cash_free, 0, 0, (), 0, "zero_request", toll)

    if gain <= cfg.hysteresis_cents:
        return RotationPlan(request, buckets.cash_free, 0, 0, (), 0,
                            "hysteresis_skip", toll)

    if gain <= toll + cfg.hysteresis_cents:
        return RotationPlan(request, buckets.cash_free, 0, 0, (), 0,
                            "four_leg_hurdle", toll)

    free = buckets.cash_free
    bridge_available = buckets.reserve_bridge if (policy.bridge_enabled and cfg.allow_bridge) else 0

    # Cash usable NOW for the buy (settled only).
    settled_now = free + bridge_available
    bridge_used = 0
    free_used = 0
    trims: list[TrimOrder] = []
    core_liq = 0

    if settled_now >= request:
        # Fully fundable from settled cash now. Use free first, then bridge.
        free_used = min(free, request)
        remaining = request - free_used
        bridge_used = min(bridge_available, remaining)
        buy = free_used + bridge_used
        return RotationPlan(request, free, bridge_used, 0, (), buy, None, toll)

    # Not fully fundable now -> must trim Core. Proceeds settle T+1, so the
    # buy is deferred (tactical_buy_cents reflects only settled-now portion).
    need = request - settled_now
    ranked = rank_for_trimming(core_holdings)
    remaining_need = need
    for h in ranked:
        if remaining_need <= 0:
            break
        sell = min(h.market_value_cents, remaining_need)
        if sell < cfg.min_trim_cents:
            continue
        trims.append(TrimOrder(symbol=h.symbol, sell_cents=sell))
        core_liq += sell
        remaining_need -= sell

    # Settled-now buy uses only currently settled cash (free + bridge).
    free_used = min(free, request)
    bridge_used = min(bridge_available, request - free_used)
    buy_now = free_used + bridge_used

    # If Core trimming still cannot cover the remaining need, the request is
    # under-fundable even after settlement. Report it honestly.
    if remaining_need > 0:
        return RotationPlan(request, free, bridge_used, core_liq, tuple(trims),
                            buy_now, "insufficient_core_to_fund", toll)

    return RotationPlan(request, free, bridge_used, core_liq, tuple(trims),
                        buy_now, None, toll)

def apply_settled_proceeds(
    buckets: CashBuckets, settled_amount: int, policy: ReservePolicy
) -> CashBuckets:
    """After T+1 settlement, move proceeds into free cash (replenish bridge).

    Delegates to reserve.settle_receivable to preserve conservation and
    replenishment priority. The caller must have already recorded the sale
    receivable in buckets.cash_unsettled via the settlement book.
    """
    from .reserve import settle_receivable
    return settle_receivable(buckets, settled_amount, policy)
