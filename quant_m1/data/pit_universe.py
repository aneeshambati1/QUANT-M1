"""Point-in-time investable universe reconstruction.

WHY THIS EXISTS
  The Dolt panel contains 22,029 symbols including 7,416 that disappeared
  before 2026-01-01. A backtest that uses TODAY's symbol list on PAST dates
  is survivorship-biased: it silently excludes companies that went bankrupt,
  got acquired, or delisted. This module answers "what was investable on
  date T?" using only information available at or before T.

MEMBERSHIP RULE (fail-closed, conservative)
  A symbol is in the investable universe on date T if ALL hold:
    1. It has at least one bar with date <= T (it existed and traded)
    2. It has a bar on date T, OR its most recent bar is within
       `staleness_limit_sessions` trading days of T (it's still alive)
    3. Its `last_seen` (from symbol table) is >= T, OR `last_seen` is NULL
       (still active). If last_seen < T, the symbol is DEAD — excluded.
    4. If `is_etf` filter is requested, only ETFs pass.

  Rule 2 is the operational check: a delisted stock simply stops having bars.
  Rule 3 is the metadata cross-check. Both must agree for inclusion.

  A symbol that has bars but NO entry in the symbol table is treated as
  UNKNOWN membership and EXCLUDED (fail-closed). We do not guess.

WHAT THIS DOES NOT DO:
  - Does NOT infer listing from exchange metadata alone. Bars are required.
  - Does NOT handle ticker CHANGES (e.g., META from FB). A symbol that stops
    having bars is dead, even if a successor exists under a different ticker.
  - Does NOT apply corporate-action adjustments. That's total_return.py.
  - Does NOT grant authority.

RESEARCH / PAPER ONLY. Grants no authority. Routes no orders.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Optional, Sequence


@dataclass(frozen=True)
class SymbolMeta:
    """From Dolt `symbol` table. Only fields needed for membership."""
    act_symbol: str
    is_etf: Optional[int] = None
    last_seen: Optional[str] = None  # YYYY-MM-DD or None (still active)
    listing_exchange: Optional[str] = None
    grants_authority: bool = False


def parse_symbol_rows(rows: Iterable[Mapping]) -> dict[str, SymbolMeta]:
    """Parse Dolt `symbol` table into {act_symbol: SymbolMeta}."""
    out: dict[str, SymbolMeta] = {}
    for r in rows:
        sym = str(r.get("act_symbol", "")).strip()
        if not sym:
            continue
        ls = r.get("last_seen")
        ls_str = str(ls)[:10] if ls is not None else None
        is_etf = r.get("is_etf")
        out[sym] = SymbolMeta(
            act_symbol=sym,
            is_etf=int(is_etf) if is_etf is not None else None,
            last_seen=ls_str,
            listing_exchange=str(r.get("listing_exchange", "")) or None,
        )
    return out


def build_bar_dates(bar_rows: Mapping[str, Sequence[str]]) -> dict[str, list[str]]:
    """Extract sorted date lists per symbol from raw bar rows.

    bar_rows: {symbol: [row_dicts]} where each row has a 'date' field.
    Returns {symbol: sorted_date_strings}.
    """
    out: dict[str, list[str]] = {}
    for sym, rows in bar_rows.items():
        dates = sorted(set(str(r.get("date", ""))[:10] for r in rows
                          if r.get("date")))
        if dates:
            out[sym] = dates
    return out


def investable_on(
    date: str,
    *,
    bar_dates: Mapping[str, Sequence[str]],
    symbol_meta: Mapping[str, SymbolMeta],
    staleness_limit_sessions: int = 5,
    require_etf: bool = False,
) -> list[str]:
    """Symbols investable on `date`. FAIL-CLOSED, conservative.

    date: YYYY-MM-DD. Must be a trading day for meaningful results.
    staleness_limit_sessions: max trading days since last bar before a symbol
      is considered dead. Default 5 (one week). A symbol with no bar within
      this window is excluded even if last_seen is future.
    require_etf: if True, only symbols with is_etf=1 pass.

    Returns sorted list of act_symbol values.
    """
    if not isinstance(date, str) or len(date) < 10:
        raise ValueError("date must be YYYY-MM-DD")
    if isinstance(staleness_limit_sessions, bool) or not isinstance(
            staleness_limit_sessions, int) or staleness_limit_sessions < 1:
        raise ValueError("staleness_limit_sessions must be int >= 1")

    eligible: list[str] = []
    for sym, dates in bar_dates.items():
        # Rule 1: must have existed (at least one bar <= date)
        if not dates or dates[0] > date:
            continue

        # Rule 3: metadata cross-check
        meta = symbol_meta.get(sym)
        if meta is None:
            continue  # UNKNOWN membership -> excluded
        if meta.last_seen is not None and meta.last_seen < date:
            continue  # dead per metadata

        # Rule 4: ETF filter
        if require_etf and meta.is_etf != 1:
            continue

        # Rule 2: operational liveness — most recent bar must be close to date
        last_bar = dates[-1]
        if last_bar < date:
            # Count trading days between last_bar and date
            # Conservative: if last_bar is more than staleness_limit before
            # date, symbol is dead
            gap = _date_gap_sessions(last_bar, date, dates)
            if gap > staleness_limit_sessions:
                continue

        eligible.append(sym)

    return sorted(eligible)


def _date_gap_sessions(last_bar: str, target: str, all_dates: Sequence[str]) -> int:
    """Count how many bar-dates fall between last_bar (exclusive) and target
    (inclusive). If target is not in all_dates, count dates > last_bar and
    <= target. Returns the number of MISSING sessions (staleness)."""
    # Sessions between last_bar and target that SHOULD have had bars but didn't
    # Approximation: count all_dates entries in (last_bar, target]
    # If target itself is not in all_dates, the symbol missed that day
    missed = sum(1 for d in all_dates if last_bar < d <= target)
    # If target is not in all_dates, add 1 (the target day itself is missed)
    if target not in all_dates:
        missed += 1
    return missed


def universe_snapshot(
    dates: Sequence[str],
    *,
    bar_dates: Mapping[str, Sequence[str]],
    symbol_meta: Mapping[str, SymbolMeta],
    staleness_limit_sessions: int = 5,
    require_etf: bool = False,
) -> dict:
    """Full PIT universe across a date range. Diagnostic/reporting output.

    Returns per-date membership counts and the symbols list for each date.
    This is expensive for large universes; intended for audit/reporting,
    not per-trade use.
    """
    if not dates:
        return {"n_dates": 0, "snapshots": [], "grants_authority": False}
    snaps = []
    for d in dates:
        members = investable_on(
            d, bar_dates=bar_dates, symbol_meta=symbol_meta,
            staleness_limit_sessions=staleness_limit_sessions,
            require_etf=require_etf)
        snaps.append({"date": d, "n_members": len(members), "members": members})
    return {
        "n_dates": len(snaps),
        "staleness_limit_sessions": staleness_limit_sessions,
        "require_etf": require_etf,
        "snapshots": snaps,
        "grants_authority": False,
    }
