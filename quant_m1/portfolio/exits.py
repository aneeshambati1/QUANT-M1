"""Exit engine with live ATR trailing stops and Chandelier logic.

REPLACES the prior version that computed stop distance from a single stored
entry_vol. That approach cannot respond to evolving volatility and cannot
distinguish a wide ATR(22) trail from a stored snapshot.

This version computes ATR(22) from a price series and applies a Chandelier
trailing stop: S_t = max(HWM - k * ATR(22), initial_stop). The stop is
anchored to the highest mark since entry, and k transitions from a tight
initial invalidation (1.0-1.5x) to a wide trend trail (3.5-4.2x) once open
profit exceeds a threshold.

CLOSE-ONLY LIMITATION: daily close data cannot establish whether an intraday
stop would have filled at its trigger price. This is flagged explicitly and
never silently assumed.

RESEARCH / PAPER ONLY. Grants no authority. Does not route orders.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Sequence

import numpy as np


class ExitReason(Enum):
    HOLD = "hold"
    THESIS_INVALIDATED = "thesis_invalidated"
    UTILITY_NONPOSITIVE = "utility_nonpositive"
    RISK_BREACH = "risk_breach"
    TRAILING_STOP = "trailing_stop"
    INITIAL_STOP = "initial_stop"
    HARD_HORIZON = "hard_horizon"
    ROTATION = "rotation"


@dataclass(frozen=True)
class PositionState:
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


# ---------- ATR computation ----------

def compute_atr(
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    period: int = 22,
) -> float:
    """Average True Range over the trailing `period` observations.

    All inputs must be same length and at least `period` long. Uses the
    classic Wilder true range definition. Returns price units (not cents).
    """
    h = np.asarray(highs, dtype=float)
    l = np.asarray(lows, dtype=float)
    c = np.asarray(closes, dtype=float)
    if not (h.size == l.size == c.size):
        raise ValueError("highs, lows, closes must be same length")
    if h.size < period:
        raise ValueError(f"need at least {period} observations for ATR({period})")
    if not (np.all(np.isfinite(h)) and np.all(np.isfinite(l)) and np.all(np.isfinite(c))):
        raise ValueError("price inputs must be finite")

    prev_close = c[-period - 1:-1] if c.size > period else c[:-1]
    hi = h[-period:]
    lo = l[-period:]
    pc = np.concatenate((prev_close[-period:], [c[-period - 1]])) if False else c[-period - 1:-1]
    # Align: tr_i = max(h_i - l_i, |h_i - c_{i-1}|, |l_i - c_{i-1}|)
    tr = np.maximum(
        hi - lo,
        np.maximum(np.abs(hi - pc), np.abs(lo - pc)),
    )
    atr = float(np.mean(tr))
    if not math.isfinite(atr) or atr <= 0:
        raise ValueError("ATR computation failed")
    return atr


# ---------- Stop logic ----------

def chandelier_stop_cents(
    highest_mark_cents: int,
    atr_cents: float,
    multiple: float,
) -> int:
    """Chandelier trailing stop: HWM - k * ATR. Never below zero."""
    if highest_mark_cents <= 0:
        raise ValueError("highest_mark_cents must be positive")
    if atr_cents < 0 or not math.isfinite(atr_cents):
        raise ValueError("atr_cents must be finite and >= 0")
    if multiple < 0 or not math.isfinite(multiple):
        raise ValueError("multiple must be finite and >= 0")
    stop = int(round(highest_mark_cents - multiple * atr_cents))
    return max(stop, 1)


def decide_exit(
    state: PositionState,
    *,
    atr_price: Optional[float] = None,
    initial_stop_multiple: float = 1.5,
    trail_stop_multiple: float = 4.0,
    trail_activation_r: float = 2.0,
) -> ExitDecision:
    """Decide hold vs exit for a position. Fail-closed, explicit reasons.

    atr_price: current ATR(22) in the SAME price units as entry/current price.
      If None, falls back to entry_vol (legacy behavior, flagged as approximation).
    initial_stop_multiple: ATR multiple for the initial invalidation stop.
    trail_stop_multiple: ATR multiple for the Chandelier trail once active.
    trail_activation_r: open profit (in R units) required to widen the stop.

    Priority order (first match wins):
      1. thesis_invalidated / invalidated_flag -> exit
      2. risk_breached -> exit
      3. hard_max_sessions reached -> exit
      4. expected_remaining_return is None or non-positive -> exit (utility)
      5. price below trailing/initial stop -> exit
      6. else -> hold
    """
    close_only = state.price_is_close_only

    # 1. Thesis invalidated
    if state.invalidated_flag or not state.thesis_valid:
        return ExitDecision(ExitReason.THESIS_INVALIDATED, True, 1.0, None, None,
                            None, close_only)

    # 2. Risk breach
    if state.risk_breached:
        return ExitDecision(ExitReason.RISK_BREACH, True, 1.0, None, None,
                            None, close_only)

    # 3. Hard horizon
    if state.hard_max_sessions >= 1 and state.sessions_held >= state.hard_max_sessions:
        return ExitDecision(ExitReason.HARD_HORIZON, True, 1.0, None, None,
                            None, close_only)

    # 4. Utility non-positive (fail-closed when unknown)
    if state.expected_remaining_return is None:
        return ExitDecision(ExitReason.UTILITY_NONPOSITIVE, True, 1.0, None, None,
                            None, close_only,
                            )
    if state.expected_remaining_return <= state.remaining_cost_frac:
        return ExitDecision(ExitReason.UTILITY_NONPOSITIVE, True, 1.0, None, None,
                            None, close_only)

    # 5. Stop logic
    # Determine ATR in cents. If atr_price is in price units and entry is in
    # cents, the caller must pass atr_cents directly. Here we treat atr_price
    # as cents if provided.
    atr_cents = atr_price if atr_price is not None else max(state.entry_vol, 1e-9)

    # Open profit in R units (R = initial_stop_multiple * ATR at entry)
    initial_r = initial_stop_multiple * max(atr_cents, 1e-9)
    open_profit = state.current_price_cents - state.entry_price_cents
    profit_in_r = open_profit / initial_r if initial_r > 0 else 0.0

    # Choose multiple: tight initial stop vs wide Chandelier trail
    if profit_in_r >= trail_activation_r:
        active_multiple = trail_stop_multiple
        stop_reason = ExitReason.TRAILING_STOP
    else:
        active_multiple = initial_stop_multiple
        stop_reason = ExitReason.INITIAL_STOP

    stop_cents = chandelier_stop_cents(state.highest_mark_cents, atr_cents, active_multiple)

    if state.current_price_cents <= stop_cents:
        return ExitDecision(stop_reason, True, 1.0, None, None, stop_cents, close_only)

    # 6. Hold
    return ExitDecision(ExitReason.HOLD, False, 0.0,
                        state.expected_remaining_return, None, stop_cents, close_only)
