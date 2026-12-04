"""Continuous contract series construction and mandatory roll discipline.

MCX non-agricultural commodity futures enter a 5-trading-day staggered tender
period prior to expiry, with punitive tender margins (+5% to +25%) and delivery
default penalties (3%-5%). Bullion and base metals are physically settled.

This engine enforces:
  - MCX roll at T-6 trading days before expiry (ahead of the tender trap)
  - NSE equity futures roll at T-2 trading days
  - Back-adjusted continuous series for signal computation (never for fills)

The continuous series is for RESEARCH ONLY. Actual orders are placed on the
specific contract month, not the synthetic series.

RESEARCH / PAPER ONLY. Grants no authority. Does not route orders.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np


# Roll buffer in trading days before expiry
MCX_ROLL_BUFFER = 6   # T-6: ahead of 5-day tender margin window
NSE_ROLL_BUFFER = 2   # T-2: equity futures, no physical delivery


@dataclass(frozen=True)
class Contract:
    symbol: str
    expiry: date
    exchange: str          # "MCX" or "NSE"
    lot_size: int          # contract multiplier
    margin_rate: float     # SPAN + ELM as fraction (e.g. 0.12)
    is_physical_delivery: bool

    @property
    def notional_per_lot(self) -> float:
        raise NotImplementedError("notional requires current price")


def _is_weekday(d: date) -> bool:
    return d.weekday() < 5


def _count_back_trading_days(target: date, n: int, holidays: Optional[Iterable[date]] = None) -> date:
    """Move back n trading days from target. Holidays excluded if supplied."""
    holiday_set = set(holidays) if holidays else set()
    remaining = n
    cursor = target
    while remaining > 0:
        cursor -= timedelta(days=1)
        if _is_weekday(cursor) and cursor not in holiday_set:
            remaining -= 1
    return cursor


def roll_deadline(contract: Contract, holidays: Optional[Iterable[date]] = None) -> date:
    """Last safe date to roll, before the tender/margin trap."""
    buffer = MCX_ROLL_BUFFER if contract.exchange == "MCX" else NSE_ROLL_BUFFER
    return _count_back_trading_days(contract.expiry, buffer, holidays)


def should_roll(
    contract: Contract,
    today: date,
    holidays: Optional[Iterable[date]] = None,
) -> bool:
    """True if today >= roll_deadline. Caller must execute the roll."""
    return today >= roll_deadline(contract, holidays)


def days_to_expiry(contract: Contract, today: date) -> int:
    return (contract.expiry - today).days


# ---------- Continuous series construction ----------

def build_back_adjusted_series(
    front_prices: np.ndarray,
    roll_indices: Sequence[int],
    adjustment_factors: Sequence[float],
) -> np.ndarray:
    """Back-adjust a continuous price series across contract rolls.

    front_prices: concatenated front-contract prices.
    roll_indices: positions in front_prices where a roll occurs.
    adjustment_factors: ratio (next_contract_price / old_contract_price) at
      each roll. Multiplicative back-adjustment.

    The adjustment makes the series smooth across rolls but DISTORTS absolute
    price levels. Use only for return/signal computation, never for order
    pricing or fill simulation.
    """
    prices = np.asarray(front_prices, dtype=float).copy()
    if len(roll_indices) != len(adjustment_factors):
        raise ValueError("roll_indices and adjustment_factors must match")
    # Apply adjustments backward from the most recent roll
    for idx, factor in sorted(zip(roll_indices, adjustment_factors), reverse=True):
        if idx < 0 or idx >= len(prices):
            raise ValueError(f"roll index {idx} out of range")
        prices[:idx] *= factor
    return prices


def roll_adjustment_factor(
    old_contract_close: float,
    new_contract_close: float,
) -> float:
    """Ratio for back-adjustment. Typically close to 1.0 for liquid contracts."""
    if old_contract_close <= 0 or new_contract_close <= 0:
        raise ValueError("contract closes must be positive")
    if not math.isfinite(old_contract_close) or not math.isfinite(new_contract_close):
        raise ValueError("contract closes must be finite")
    return new_contract_close / old_contract_close


import math  # noqa: E402 (used above in roll_adjustment_factor)
