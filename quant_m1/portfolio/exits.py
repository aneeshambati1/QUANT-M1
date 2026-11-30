"""Dynamic Holding Period Engine (Mission 5, H1).

Per-position exit decision comparing remaining hold utility vs exit/redeploy
utility. No fixed universal holding period, no arbitrary universal profit
target. Each Tactical position persists its thesis, invalidation conditions,
entry volatility, highest post-entry mark, risk budget, and costs.

Exit triggers:
  - thesis invalidated
  - remaining expected net utility <= 0 after friction
  - risk limit breached
  - volatility-scaled trailing protection triggered
  - hard maximum horizon reached
  - better opportunity justifies rotation after switching costs

Stops are evaluated at EXECUTABLE prices. A close-only dataset cannot model
intraday stops accurately; this module flags that limitation explicitly and
never claims intraday precision from close data.

Volatility unit is EXPLICIT via vol_unit ("per_session" default, or
"annualized", converted by /sqrt(252)). The trailing multiplier is a
volatility multiple (field name retained for backward compatibility).

This module grants no authority and routes no orders. The Risk Kernel remains
final. All money integer cents; weights/fractions float.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

TRADING_DAYS = 252

def _finite(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )

def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)

class ExitReason(Enum):
    HOLD = "hold"
    THESIS_INVALIDATED = "thesis_invalidated"
    UTILITY_NONPOSITIVE = "utility_nonpositive"
    RISK_BREACH = "risk_breach"
    TRAILING_STOP = "trailing_stop"
    HARD_HORIZON = "hard_horizon"
    ROTATION = "rotation"

@dataclass(frozen=True)
class PositionState:
    """Persisted per-position exit context.

    entry_price_cents / current_price_cents / highest_mark_cents: integer cents.
    entry_vol: volatility at entry (float >= 0); unit declared by vol_unit.
    expected_remaining_return: conditional expected gross return over the
        REMAINING horizon (float). None -> unknown (fail-closed to exit review).
    remaining_cost_frac: estimated cost to exit now (fraction).
    sessions_held / hard_max_sessions: integer session counts.
    thesis_valid: bool; invalidated_flag: bool.
    risk_breached: bool (set by upstream risk evaluation).
    trailing_atr_multiple: volatility-scaled trailing distance multiplier
        (applied to per-session volatility, not to an ATR estimate).
    redeploy_utility: net utility of best alternative after switching costs
        (float); None if no alternative.
    price_is_close_only: True when only close data is available (limits stop
        fidelity).
    vol_unit: "per_session" (default) or "annualized"; annualized is converted
        to per-session by /sqrt(TRADING_DAYS) before any stop-distance use.
    """
    strategy_id: str
    symbol: str
    entry_price_cents: int
    current_price_cents: int
    highest_mark_cents: int
    entry_vol: float
    expected_remaining_return: Optional[float]
    remaining_cost_frac: float
    sessions_held: int
    hard_max_sessions: int
    thesis_valid: bool
    invalidated_flag: bool
    risk_breached: bool
    trailing_atr_multiple: float = 3.0
    redeploy_utility: Optional[float] = None
    price_is_close_only: bool = True
    vol_unit: str = "per_session"

    def __post_init__(self) -> None:
        if not isinstance(self.strategy_id, str) or not self.strategy_id:
            raise ValueError("strategy_id required")
        if not isinstance(self.symbol, str) or not self.symbol:
            raise ValueError("symbol required")
        for name in ("entry_price_cents", "current_price_cents", "highest_mark_cents"):
            v = getattr(self, name)
            if not _is_int(v) or v <= 0:
                raise ValueError(f"{name} must be a positive integer (cents)")
        if self.highest_mark_cents < self.current_price_cents:
            raise ValueError("highest_mark_cents must be >= current_price_cents")
        if not _finite(self.entry_vol) or self.entry_vol < 0:
            raise ValueError("entry_vol must be finite >= 0")
        if self.vol_unit not in ("per_session", "annualized"):
            raise ValueError("vol_unit must be 'per_session' or 'annualized'")
        if self.expected_remaining_return is not None and not _finite(self.expected_remaining_return):
            raise ValueError("expected_remaining_return must be finite or None")
        if not _finite(self.remaining_cost_frac) or self.remaining_cost_frac < 0:
            raise ValueError("remaining_cost_frac must be finite >= 0")
        if not _is_int(self.sessions_held) or self.sessions_held < 0:
            raise ValueError("sessions_held must be nonnegative integer")
        if not _is_int(self.hard_max_sessions) or self.hard_max_sessions < 1:
            raise ValueError("hard_max_sessions must be integer >= 1")
        for name in ("thesis_valid", "invalidated_flag", "risk_breached", "price_is_close_only"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be bool")
        if not _finite(self.trailing_atr_multiple) or self.trailing_atr_multiple <= 0:
            raise ValueError("trailing_atr_multiple must be finite > 0")
        if self.redeploy_utility is not None and not _finite(self.redeploy_utility):
            raise ValueError("redeploy_utility must be finite or None")

    def per_session_vol(self) -> float:
        """Single consistent volatility unit: per-session realized volatility."""
        if self.vol_unit == "annualized":
            return self.entry_vol / math.sqrt(TRADING_DAYS)
        return self.entry_vol

@dataclass(frozen=True)
class ExitDecision:
    reason: ExitReason
    should_exit: bool
    trim_fraction: float
    v_hold: Optional[float]
    v_exit: Optional[float]
    stop_price_cents: Optional[int]
    close_only_limitation: bool
    grants_authority: bool = False

    def as_dict(self) -> dict:
        return {
            "reason": self.reason.value,
            "should_exit": self.should_exit,
            "trim_fraction": self.trim_fraction,
            "v_hold": self.v_hold,
            "v_exit": self.v_exit,
            "stop_price_cents": self.stop_price_cents,
            "close_only_limitation": self.close_only_limitation,
            "grants_authority": False,
        }

def trailing_stop_price(state: PositionState) -> int:
    """Volatility-scaled trailing stop below the highest post-entry mark.

    distance = highest_mark * per_session_vol * trailing_atr_multiple.
    Stop is floored at 1 cent. Evaluated at the mark (executable proxy).
    """
    distance = state.highest_mark_cents * state.per_session_vol() * state.trailing_atr_multiple
    stop = int(math.floor(state.highest_mark_cents - distance))
    return max(1, stop)

def hold_utility(state: PositionState) -> Optional[float]:
    """Remaining net utility of holding = expected_remaining_return - exit_cost.

    None if expected return unknown (cannot fabricate).
    """
    if state.expected_remaining_return is None:
        return None
    return state.expected_remaining_return - state.remaining_cost_frac

def exit_utility(state: PositionState) -> float:
    """Utility of exiting now and redeploying.

    If a redeploy alternative exists, its net utility is the exit value.
    Otherwise exiting to cash yields 0 minus the exit cost already accounted
    in hold comparison; we use 0 as the cash baseline (no fabricated edge).
    """
    if state.redeploy_utility is not None:
        return state.redeploy_utility
    return 0.0

def decide_exit(state: PositionState) -> ExitDecision:
    """Deterministic exit decision. Priority order matters.

    1. thesis invalidated / explicit invalidation flag -> full exit.
    2. risk breach -> full exit.
    3. hard horizon reached -> full exit.
    4. trailing stop breached (current <= stop) -> full exit.
    5. hold utility unknown -> exit review (fail-closed full exit).
    6. hold utility <= 0 -> full exit.
    7. redeploy utility > hold utility -> rotation exit.
    8. otherwise hold.
    """
    stop = trailing_stop_price(state)
    v_h = hold_utility(state)
    v_e = exit_utility(state)
    limitation = state.price_is_close_only

    def full(reason: ExitReason) -> ExitDecision:
        return ExitDecision(reason, True, 1.0, v_h, v_e, stop, limitation)

    if not state.thesis_valid or state.invalidated_flag:
        return full(ExitReason.THESIS_INVALIDATED)
    if state.risk_breached:
        return full(ExitReason.RISK_BREACH)
    if state.sessions_held >= state.hard_max_sessions:
        return full(ExitReason.HARD_HORIZON)
    if state.current_price_cents <= stop:
        return full(ExitReason.TRAILING_STOP)
    if v_h is None:
        return full(ExitReason.UTILITY_NONPOSITIVE)
    if v_h <= 0.0:
        return full(ExitReason.UTILITY_NONPOSITIVE)
    if state.redeploy_utility is not None and v_e > v_h:
        return full(ExitReason.ROTATION)

    return ExitDecision(ExitReason.HOLD, False, 0.0, v_h, v_e, stop, limitation)

def partial_trim_fraction(state: PositionState, risk_overage_frac: float) -> float:
    """Risk-based partial trimming fraction in [0,1].

    When risk is breached by a known overage fraction, trim that fraction
    (capped at 1). This is a proposal; the Risk Kernel authorizes the order.
    """
    if not _finite(risk_overage_frac) or risk_overage_frac <= 0:
        return 0.0
    return float(min(1.0, risk_overage_frac))
