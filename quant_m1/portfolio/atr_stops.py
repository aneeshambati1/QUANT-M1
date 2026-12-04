"""Live ATR trailing stops and Chandelier exit logic. ADDITIVE.

Does NOT modify portfolio/exits.py. Provides opt-in ATR-based stop computation
that callers can use alongside the existing entry_vol-based trailing_stop_price().

The existing decide_exit() in exits.py uses entry_vol stored at position open.
This module provides compute_atr() for live volatility and a separate
decide_exit_with_atr() that applies a Chandelier trail with adaptive multiple.

RESEARCH / PAPER ONLY. Grants no authority. Does not route orders.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from .exits import (
    ExitDecision,
    ExitReason,
    PositionState,
    hold_utility,
    exit_utility,
)


def compute_atr(
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    period: int = 22,
) -> float:
    """Average True Range over the trailing `period` observations.

    All inputs must be same length and at least `period + 1` long. Uses the
    classic Wilder true range definition. Returns price units (not cents).
    """
    h = np.asarray(highs, dtype=float)
    l = np.asarray(lows, dtype=float)
    c = np.asarray(closes, dtype=float)
    if not (h.size == l.size == c.size):
        raise ValueError("highs, lows, closes must be same length")
    if h.size < period + 1:
        raise ValueError(f"need at least {period + 1} observations for ATR({period})")
    if not (np.all(np.isfinite(h)) and np.all(np.isfinite(l)) and np.all(np.isfinite(c))):
        raise ValueError("price inputs must be finite")

    prev_close = c[-(period + 1):-1]
    hi = h[-period:]
    lo = l[-period:]
    tr = np.maximum(
        hi - lo,
        np.maximum(np.abs(hi - prev_close), np.abs(lo - prev_close)),
    )
    atr = float(np.mean(tr))
    if not math.isfinite(atr) or atr <= 0:
        raise ValueError("ATR computation failed")
    return atr


def chandelier_stop_cents(
    highest_mark_cents: int,
    atr_cents: float,
    multiple: float,
) -> int:
    """Chandelier trailing stop: HWM - k * ATR. Never below 1 cent."""
    if highest_mark_cents <= 0:
        raise ValueError("highest_mark_cents must be positive")
    if atr_cents < 0 or not math.isfinite(atr_cents):
        raise ValueError("atr_cents must be finite and >= 0")
    if multiple < 0 or not math.isfinite(multiple):
        raise ValueError("multiple must be finite and >= 0")
    stop = int(round(highest_mark_cents - multiple * atr_cents))
    return max(stop, 1)


def decide_exit_with_atr(
    state: PositionState,
    atr_cents: float,
    *,
    initial_stop_multiple: float = 1.5,
    trail_stop_multiple: float = 4.0,
    trail_activation_r: float = 2.0,
) -> ExitDecision:
    """Exit decision using live ATR instead of stored entry_vol.

    Same priority order as exits.decide_exit() but uses Chandelier stops
    anchored to HWM with adaptive multiple:
      - Below trail_activation_r profit: tight initial stop (initial_stop_multiple)
      - Above: wide trend trail (trail_stop_multiple)

    atr_cents: current ATR(22) in the SAME units as entry/current price cents.
    """
    if not math.isfinite(atr_cents) or atr_cents <= 0:
        raise ValueError("atr_cents must be finite and > 0")

    close_only = state.price_is_close_only
    v_h = hold_utility(state)
    v_e = exit_utility(state)

    def full(reason: ExitReason, stop: Optional[int] = None) -> ExitDecision:
        return ExitDecision(reason, True, 1.0, v_h, v_e, stop, close_only)

    # 1-3: hard exits (same as original)
    if not state.thesis_valid or state.invalidated_flag:
        return full(ExitReason.THESIS_INVALIDATED)
    if state.risk_breached:
        return full(ExitReason.RISK_BREACH)
    if state.sessions_held >= state.hard_max_sessions:
        return full(ExitReason.HARD_HORIZON)

    # 4: Chandelier stop with adaptive multiple
    initial_r = initial_stop_multiple * atr_cents
    open_profit = state.current_price_cents - state.entry_price_cents
    profit_in_r = open_profit / initial_r if initial_r > 0 else 0.0

    if profit_in_r >= trail_activation_r:
        active_multiple = trail_stop_multiple
        stop_reason = ExitReason.TRAILING_STOP
    else:
        active_multiple = initial_stop_multiple
        stop_reason = ExitReason.INITIAL_STOP

    stop = chandelier_stop_cents(state.highest_mark_cents, atr_cents, active_multiple)

    if state.current_price_cents <= stop:
        return full(stop_reason, stop)

    # 5-7: utility checks (same as original)
    if v_h is None:
        return full(ExitReason.UTILITY_NONPOSITIVE, stop)
    if v_h <= 0.0:
        return full(ExitReason.UTILITY_NONPOSITIVE, stop)
    if state.redeploy_utility is not None and v_e > v_h:
        return full(ExitReason.ROTATION, stop)

    return ExitDecision(ExitReason.HOLD, False, 0.0, v_h, v_e, stop, close_only)
