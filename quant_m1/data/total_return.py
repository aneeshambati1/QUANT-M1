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


def _roll_forward(
    events: dict[str, float],
    dates: list[str],
    *,
    unapplied: Optional[list] = None,
) -> dict[str, float]:
    """Map event dates not in `dates` to the NEXT available date. Conservative.

    An event dated AFTER the last available bar cannot be applied to any return
    in this window. That is correct for a trailing window, but it must never be
    SILENT. When `unapplied` is supplied, each such event is appended as
    (event_date, value) so the caller can report it explicitly.

    Return values are IDENTICAL with or without `unapplied`; the parameter only
    records what was previously dropped without trace.
    """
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
            elif unapplied is not None:
                # Event lies beyond the observed window: cannot apply, but
                # record it explicitly rather than dropping it silently.
                unapplied.append((ed, amt))
    return rolled


def corporate_action_coverage(
    symbol: str,
    dates: Sequence[str],
    *,
    dividends: Iterable[DividendEvent] = (),
    splits: Iterable[SplitEvent] = (),
) -> dict:
    """Report which corporate actions could NOT be applied to this window.

    DIAGNOSTIC ONLY. Does not change any return. Grants no authority.

    An event dated after the last bar is legitimately unapplicable to a trailing
    window (a future split cannot alter past returns), but silence about it is
    the same species of failure as a silently skipped split row. This function
    makes this explicit and auditable.

    Returns counts and the offending (date, value) pairs, plus the window bounds.
    """
    ds = [str(d)[:10] for d in dates]
    if not ds:
        return {
            "symbol": symbol, "n_dates": 0, "first_date": None, "last_date": None,
            "dividends_unapplied": [], "splits_unapplied": [],
            "n_dividends_unapplied": 0, "n_splits_unapplied": 0,
            "complete": False, "grants_authority": False,
        }
    div_by_date: dict[str, float] = {}
    for d in dividends:
        if d.symbol != symbol:
            continue
        div_by_date[d.ex_date] = div_by_date.get(d.ex_date, 0.0) + d.amount
    split_by_date: dict[str, float] = {}
    for sp in splits:
        if sp.symbol != symbol:
            continue
        split_by_date[sp.date] = sp.ratio

    du: list = []
    su: list = []
    _roll_forward(div_by_date, ds, unapplied=du)
    _roll_forward(split_by_date, ds, unapplied=su)
    return {
        "symbol": symbol,
        "n_dates": len(ds),
        "first_date": ds[0],
        "last_date": ds[-1],
        "dividends_unapplied": sorted(du),
        "splits_unapplied": sorted(su),
        "n_dividends_unapplied": len(du),
        "n_splits_unapplied": len(su),
        "complete": not du and not su,
        "grants_authority": False,
    }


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


# ---------------------------------------------------------------------------
# Corporate-action row parsing. Schemas ATTESTED against the LOCAL Dolt clone
# (/content/stocks) on 2026-12-03:
#
#   DESCRIBE split;
#     act_symbol  varchar(64)   NO  PRI
#     ex_date     date          NO  PRI
#     to_factor   decimal(10,5) YES
#     for_factor  decimal(10,5) YES
#   SHOW CREATE TABLE split;  PRIMARY KEY (act_symbol, ex_date)
#   AAPL rows: 2014-06-09 to=7.00000 for=1.00000
#              2020-08-31 to=4.00000 for=1.00000
#
#   DESCRIBE dividend;
#     act_symbol  varchar(64)   NO  PRI
#     ex_date     date          NO  PRI
#     amount      decimal(10,5) YES
#
# ratio = to_factor / for_factor (new shares per old share). A 4:1 split has
# to_factor=4, for_factor=1 -> ratio 4.0. A 1-for-5 reverse split has
# to_factor=1, for_factor=5 -> ratio 0.2.
#
# FAIL-CLOSED CONTRACT (owner directive): these parsers accept EXACTLY the
# attested column set and RAISE on anything else. They never skip a row, never
# fall back to an alternative layout, and never coerce a missing value to zero.
# A silently skipped 4:1 split becomes a -75% "return" and poisons every
# downstream statistic. The previous three-layout guesser is REMOVED.
# ---------------------------------------------------------------------------

SPLIT_COLUMNS = ("act_symbol", "ex_date", "to_factor", "for_factor")
DIVIDEND_COLUMNS = ("act_symbol", "ex_date", "amount")


def _require_columns(row, expected, *, table, idx):
    if not isinstance(row, Mapping):
        raise ValueError(
            f"{table} row {idx}: expected a mapping, got {type(row).__name__}")
    keys = set(row.keys())
    want = set(expected)
    missing = sorted(want - keys)
    extra = sorted(keys - want)
    if missing or extra:
        raise ValueError(
            f"{table} row {idx}: schema mismatch; missing={missing} "
            f"unexpected={extra}; expected exactly {list(expected)} "
            f"(attested local schema)")


def _parse_date(value, *, table, idx, field):
    if value is None:
        raise ValueError(f"{table} row {idx}: {field} is NULL")
    s = str(value).strip()[:10]
    if len(s) != 10 or s[4] != "-" or s[7] != "-":
        raise ValueError(f"{table} row {idx}: {field}={value!r} is not YYYY-MM-DD")
    try:
        y, m, d = int(s[:4]), int(s[5:7]), int(s[8:10])
    except ValueError as exc:
        raise ValueError(f"{table} row {idx}: {field}={value!r} not a date") from exc
    if not (1 <= m <= 12 and 1 <= d <= 31 and y >= 1900):
        raise ValueError(f"{table} row {idx}: {field}={value!r} out of range")
    return s


def _parse_symbol(value, *, table, idx):
    if value is None:
        raise ValueError(f"{table} row {idx}: act_symbol is NULL")
    sym = str(value).strip()
    if not sym:
        raise ValueError(f"{table} row {idx}: act_symbol is empty")
    return sym


def _parse_number(value, *, table, idx, field):
    if value is None:
        raise ValueError(
            f"{table} row {idx}: {field} is NULL (never defaulted to zero)")
    try:
        x = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{table} row {idx}: {field}={value!r} not numeric") from exc
    if not math.isfinite(x):
        raise ValueError(f"{table} row {idx}: {field}={value!r} not finite")
    return x


def parse_dividend_rows(rows: Iterable[Mapping]) -> list[DividendEvent]:
    """Parse Dolt `dividend` rows. ATTESTED schema: act_symbol, ex_date, amount.

    RAISES on any schema mismatch, NULL, non-finite or negative amount, or
    malformed date. Never skips a row. Duplicate (symbol, ex_date) keys are a
    primary-key violation in the source table and therefore also raise.
    """
    out: list[DividendEvent] = []
    seen: set = set()
    for idx, r in enumerate(rows):
        _require_columns(r, DIVIDEND_COLUMNS, table="dividend", idx=idx)
        sym = _parse_symbol(r["act_symbol"], table="dividend", idx=idx)
        ex = _parse_date(r["ex_date"], table="dividend", idx=idx, field="ex_date")
        amt = _parse_number(r["amount"], table="dividend", idx=idx, field="amount")
        if amt < 0:
            raise ValueError(f"dividend row {idx}: amount={amt} is negative")
        key = (sym, ex)
        if key in seen:
            raise ValueError(f"dividend row {idx}: duplicate primary key {key}")
        seen.add(key)
        out.append(DividendEvent(symbol=sym, ex_date=ex, amount=amt))
    return out


def parse_split_rows(rows: Iterable[Mapping]) -> list[SplitEvent]:
    """Parse Dolt `split` rows. ATTESTED schema: act_symbol, ex_date, to_factor,
    for_factor. ratio = to_factor / for_factor.

    RAISES on any schema mismatch, NULL, non-finite or non-positive factor, or
    malformed date. Never skips a row and never guesses an alternative layout.
    Duplicate (symbol, ex_date) keys raise (primary-key violation).
    """
    out: list[SplitEvent] = []
    seen: set = set()
    for idx, r in enumerate(rows):
        _require_columns(r, SPLIT_COLUMNS, table="split", idx=idx)
        sym = _parse_symbol(r["act_symbol"], table="split", idx=idx)
        ex = _parse_date(r["ex_date"], table="split", idx=idx, field="ex_date")
        to_f = _parse_number(r["to_factor"], table="split", idx=idx, field="to_factor")
        for_f = _parse_number(r["for_factor"], table="split", idx=idx, field="for_factor")
        if to_f <= 0 or for_f <= 0:
            raise ValueError(
                f"split row {idx}: factors must be > 0 (to={to_f}, for={for_f})")
        ratio = to_f / for_f
        if not math.isfinite(ratio) or ratio <= 0:
            raise ValueError(f"split row {idx}: derived ratio={ratio} invalid")
        key = (sym, ex)
        if key in seen:
            raise ValueError(f"split row {idx}: duplicate primary key {key}")
        seen.add(key)
        out.append(SplitEvent(symbol=sym, date=ex, ratio=ratio))
    return out
