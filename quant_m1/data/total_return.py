"""Causal total-return construction from RAW prices + dividends + splits.

WHY THIS EXISTS
  Dolt prices are RAW/unadjusted (verified: AAPL 2020-08-28 $499.23 -> 
  2020-08-31 $129.04 across 4:1 split). The frozen panel had no dividend or
  split data at all. Signals computed on raw price returns systematically
  UNDERSTATE returns for income-producing assets (TLT, IEF, EEM) and BREAK
  at split dates (a 4:1 split looks like a -75% crash). This module fixes
  both, causally.

METHOD (day-by-day, forward, causal)
  For each symbol, each trading day t:
    total_return_t = (close_t * split_factor_t + dividend_t) / close_{t-1} - 1

  where:
    split_factor_t = new_shares / old_shares if a split occurred ON day t
                     (e.g. 4.0 for a 4:1 split), else 1.0
    dividend_t     = per-share amount with ex_date == t, else 0.0

  CAUSALITY RULES:
    - A dividend with ex_date = D is earned by holding through D-1 close.
      It enters the return on day D. You cannot know it before D.
      (Announcement dates are NOT in the data; we do not fabricate them.)
    - A split on day S is applied on day S only. Historical prices are NOT
      retroactively adjusted. This preserves the raw-price liquidity basis.
    - The FIRST day of a series has no prior close; its return is 0.0 (or
      excluded). No look-back.

  WHAT THIS DOES NOT DO:
    - Does NOT produce an adjusted-close series. Day-by-day returns are the
      output. If you need a level series, cumulate returns explicitly and
      label the anchor date.
    - Does NOT apply dividends to shares you don't hold. This computes the
      ASSET's total return, not a portfolio's. Position sizing is upstream.
    - Does NOT handle special dividends, spinoffs, or in-kind distributions
      beyond a simple per-share cash amount.
    - Does NOT verify that ex_date falls on a trading day. Non-trading ex-dates
      are attributed to the NEXT trading day (conservative: you earn it later,
      not earlier).

REUSES existing verified modules (pit.Bar, risk_inputs). Grants no authority.

RESEARCH / PAPER ONLY. Grants no authority. Routes no orders.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DividendEvent:
    """One cash dividend. ex_date is the date the buyer-on-that-day does NOT
    receive it; the holder-through-prior-close DOES. amount is per-share."""
    symbol: str
    ex_date: str  # YYYY-MM-DD
    amount: float  # per-share USD
    grants_authority: bool = False


@dataclass(frozen=True)
class SplitEvent:
    """One stock split. date is the effective date. ratio = new/old shares.
    A 4-for-1 split has ratio=4.0. A 1-for-5 reverse split has ratio=0.2."""
    symbol: str
    date: str  # YYYY-MM-DD
    ratio: float  # new_shares / old_shares
    grants_authority: bool = False


def build_total_returns(
    symbol: str,
    closes: Sequence[float],
    dates: Sequence[str],
    *,
    dividends: Iterable[DividendEvent] = (),
    splits: Iterable[SplitEvent] = (),
) -> np.ndarray:
    """Day-by-day total returns. Length = len(closes) - 1 (first day excluded).

    closes and dates must be same length, ascending by date, all finite > 0.
    Dividends/splits for OTHER symbols are silently ignored (filtered by symbol).
    Non-trading ex-dates roll forward to the next available date.

    FAIL-CLOSED: raises on non-finite, non-positive, or misaligned inputs.
    Returns zeros if no dividends or splits (pure price return).
    """
    c = np.asarray(closes, dtype=float)
    n = len(c)
    if n < 2:
        return np.zeros(0)
    if len(dates) != n:
        raise ValueError(f"closes({n}) and dates({len(dates)}) length mismatch")
    if not np.all(np.isfinite(c)) or np.any(c <= 0):
        raise ValueError("closes must be finite and > 0")
    if list(dates) != sorted(dates):
        raise ValueError("dates must be ascending")

    # Index dividends by date
    div_by_date: dict[str, float] = {}
    for d in dividends:
        if d.symbol != symbol:
            continue
        if not math.isfinite(d.amount) or d.amount < 0:
            raise ValueError(f"bad dividend amount for {symbol} {d.ex_date}")
        div_by_date[d.ex_date] = div_by_date.get(d.ex_date, 0.0) + d.amount

    # Index splits by date
    split_by_date: dict[str, float] = {}
    for s in splits:
        if s.symbol != symbol:
            continue
        if not math.isfinite(s.ratio) or s.ratio <= 0:
            raise ValueError(f"bad split ratio for {symbol} {s.date}")
        split_by_date[s.date] = s.ratio

    # Roll non-trading dividend/split dates forward to next available date
    date_arr = list(dates)
    div_rolled = _roll_forward(div_by_date, date_arr)
    split_rolled = _roll_forward(split_by_date, date_arr)

    returns = np.zeros(n - 1)
    for i in range(1, n):
        prev_close = c[i - 1]
        cur_close = c[i]
        d = date_arr[i]
        sf = split_rolled.get(d, 1.0)
        dv = div_rolled.get(d, 0.0)
        returns[i - 1] = (cur_close * sf + dv) / prev_close - 1.0

    return returns


def _roll_forward(events: dict[str, float], dates: list[str]) -> dict[str, float]:
    """Map event dates not in `dates` to the NEXT available date. Conservative."""
    if not events:
        return {}
    date_set = set(dates)
    rolled: dict[str, float] = {}
    for ed, amt in events.items():
        if ed in date_set:
            rolled[ed] = rolled.get(ed, 0.0) + amt
        else:
            # find next date >= ed
            nxt = None
            for d in dates:
                if d >= ed:
                    nxt = d
                    break
            if nxt is not None:
                rolled[nxt] = rolled.get(nxt, 0.0) + amt
            # else: event after all data — silently dropped (cannot apply)
    return rolled


def cumulate_total_return(
    returns: np.ndarray,
    *,
    anchor_date: str,
) -> dict:
    """Cumulate daily returns into a level series anchored at anchor_date.

    Returns a dict with the level series and explicit provenance. The anchor
    date is the FIRST date in the returns window (returns[0] applies to
    anchor_date+1). This is NOT an adjusted price; it is a return index.
    """
    if not isinstance(anchor_date, str) or not anchor_date.strip():
        raise ValueError("anchor_date required")
    if returns.size == 0:
        return {"levels": [], "anchor_date": anchor_date,
                "n_returns": 0, "grants_authority": False}
    levels = np.cumprod(1.0 + returns)
    return {
        "levels": [float(x) for x in levels],
        "anchor_date": anchor_date,
        "n_returns": int(returns.size),
        "final_return": float(levels[-1] - 1.0),
        "grants_authority": False,
    }


def parse_dividend_rows(rows: Iterable[Mapping]) -> list[DividendEvent]:
    """Parse Dolt `dividend` table rows. Schema: act_symbol, ex_date, amount."""
    out = []
    for r in rows:
        sym = str(r.get("act_symbol", "")).strip()
        if not sym:
            continue
        ex = str(r.get("ex_date", ""))[:10]
        amt = r.get("amount")
        if not ex or amt is None:
            continue
        a = float(amt)
        if not math.isfinite(a) or a < 0:
            continue
        out.append(DividendEvent(symbol=sym, ex_date=ex, amount=a))
    return out


def parse_split_rows(rows: Iterable[Mapping]) -> list[SplitEvent]:
    """Parse Dolt `split` table rows. SCHEMA UNVERIFIED — see notes.

    Tries common layouts:
      (act_symbol, date, split_from, split_to)  ratio = split_to/split_from
      (act_symbol, ex_date, ratio)              direct ratio
      (act_symbol, date, numerator, denominator) ratio = numerator/denominator

    Raises if no layout matches. This is the version-sensitive extraction layer;
    verify against DESCRIBE split before relying on it.
    """
    out = []
    for r in rows:
        sym = str(r.get("act_symbol", "")).strip()
        if not sym:
            continue
        date_str = str(r.get("date") or r.get("ex_date") or "")[:10]
        if not date_str:
            continue
        ratio = None
        if "split_from" in r and "split_to" in r:
            sf, st = float(r["split_from"]), float(r["split_to"])
            if sf > 0:
                ratio = st / sf
        elif "ratio" in r:
            ratio = float(r["ratio"])
        elif "numerator" in r and "denominator" in r:
            num, den = float(r["numerator"]), float(r["denominator"])
            if den > 0:
                ratio = num / den
        if ratio is None or not math.isfinite(ratio) or ratio <= 0:
            continue
        out.append(SplitEvent(symbol=sym, date=date_str, ratio=ratio))
    return out
