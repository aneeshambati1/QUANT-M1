"""NSE and MCX session calendars with US-DST awareness.

NSE cash + equity F&O: 09:15-15:30 IST, Monday-Friday (exchange holidays excluded).
MCX non-agri: 09:00-23:30 IST normally, extended to 23:55 IST during US daylight
  saving time (second Sunday of March through first Sunday of November).
MCX agri: 09:00-17:00 IST (not supported here; use explicit rules if needed).

This module wraps exchange_calendars where available (XSES covers NSE) and
provides a pure-Python fallback for MCX which exchange_calendars does not ship.

RESEARCH / PAPER ONLY. Grants no authority. Does not contain exchange holiday
lists — those must be supplied or fetched separately.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from typing import Iterable, Optional

IST = timezone(timedelta(hours=5, minutes=30))

# ---------- Standard session times (IST) ----------

NSE_OPEN = time(9, 15)
NSE_CLOSE = time(15, 30)
NSE_PRE_OPEN_START = time(9, 0)
NSE_PRE_OPEN_END = time(9, 8)
NSE_MOC_WINDOW_START = time(15, 5)
NSE_MOC_WINDOW_END = time(15, 30)

MCX_OPEN = time(9, 0)
MCX_CLOSE_WINTER = time(23, 30)
MCX_CLOSE_SUMMER = time(23, 55)


def _us_dst_active(d: date) -> bool:
    """True when US daylight saving time is active (MCX extends close to 23:55).

    US DST: second Sunday of March 02:00 local through first Sunday of November
    02:00 local. This function uses the calendar rule only; for historical
    accuracy before 2007, use a zoneinfo-aware implementation.
    """
    y = d.year
    # second Sunday of March
    mar1 = date(y, 3, 1)
    first_sun_mar = mar1 + timedelta(days=(6 - mar1.weekday()) % 7)
    dst_start = first_sun_mar + timedelta(days=7)
    # first Sunday of November
    nov1 = date(y, 11, 1)
    dst_end = nov1 + timedelta(days=(6 - nov1.weekday()) % 7)
    return dst_start <= d < dst_end


def mcx_close_time(d: date) -> time:
    """MCX closing time on a given date, accounting for US DST extension."""
    return MCX_CLOSE_SUMMER if _us_dst_active(d) else MCX_CLOSE_WINTER


def mcx_overnight_gap_hours(d: date) -> float:
    """Hours between MCX close and next-day open. Summer ~9.08h, winter ~9.5h."""
    close = mcx_close_time(d)
    close_dt = datetime.combine(d, close, tzinfo=IST)
    next_open_dt = datetime.combine(d + timedelta(days=1), MCX_OPEN, tzinfo=IST)
    return (next_open_dt - close_dt).total_seconds() / 3600.0


def is_weekday(d: date) -> bool:
    return d.weekday() < 5


def nse_sessions(
    start: date,
    end: date,
    holidays: Optional[Iterable[date]] = None,
) -> list[date]:
    """List NSE trading sessions in [start, end] inclusive.

    holidays: explicit set of exchange holidays. If None, only weekends are
    excluded — caller must supply the holiday list for production accuracy.
    NSE publishes annual holiday calendars; archive them point-in-time.
    """
    if start > end:
        raise ValueError("start must be <= end")
    holiday_set = set(holidays) if holidays else set()
    out: list[date] = []
    d = start
    while d <= end:
        if is_weekday(d) and d not in holiday_set:
            out.append(d)
        d += timedelta(days=1)
    return out


def mcx_sessions(
    start: date,
    end: date,
    holidays: Optional[Iterable[date]] = None,
) -> list[date]:
    """List MCX trading sessions in [start, end] inclusive. Same holiday caveat."""
    if start > end:
        raise ValueError("start must be <= end")
    holiday_set = set(holidays) if holidays else set()
    out: list[date] = []
    d = start
    while d <= end:
        if is_weekday(d) and d not in holiday_set:
            out.append(d)
        d += timedelta(days=1)
    return out


def execution_window_avoidance_ist(d: date) -> tuple[time, time]:
    """NSE: preferred execution window is 09:45-14:45 IST.

    Avoids: 09:15-09:30 opening auction (wide spreads, institutional flow),
    15:05-15:30 MOC/intraday square-off churn.
    """
    return time(9, 45), time(14, 45)


def mcx_liquid_window_ist(d: date) -> tuple[time, time]:
    """MCX: prefer 17:15-22:45 IST (US market overlap).

    During Indian morning (09:00-14:30 IST) NYMEX/COMEX/LME electronic books
    are thin; spreads widen 2-4x and top-of-book depth drops. During the
    17:00-23:30 IST window, US trading is live, spreads tighten to 1.5-3.0 bps,
    and depth expands 4-8x.
    """
    return time(17, 15), time(22, 45)


def mcx_roll_deadline(d: date, expiry: date, buffer_days: int = 6) -> date:
    """Last trading day to roll an MCX contract before the 5-day tender margin
    trap kicks in. Bullion and base metals enter staggered tender at T-5.

    Returns: the latest safe roll date (expiry - buffer_days trading days).
    """
    if expiry <= d:
        raise ValueError("expiry must follow current date")
    remaining = buffer_days
    cursor = expiry
    while remaining > 0:
        cursor -= timedelta(days=1)
        if is_weekday(cursor):
            remaining -= 1
    return cursor


def session_close_utc(d: date, exchange: str = "NSE") -> datetime:
    """Return the session close as a timezone-aware UTC datetime.

    Used by risk_inputs.data_age_secs and by the liquidity_state module so
    that data age is measured from the true exchange close, not a hard-coded
    hour. This is the same correction applied to XNYS in the US adapter.
    """
    if exchange == "NSE":
        close_local = datetime.combine(d, NSE_CLOSE, tzinfo=IST)
    elif exchange == "MCX":
        close_local = datetime.combine(d, mcx_close_time(d), tzinfo=IST)
    else:
        raise ValueError(f"unknown exchange: {exchange}")
    return close_local.astimezone(timezone.utc)


def session_open_utc(d: date, exchange: str = "NSE") -> datetime:
    if exchange == "NSE":
        open_local = datetime.combine(d, NSE_OPEN, tzinfo=IST)
    elif exchange == "MCX":
        open_local = datetime.combine(d, MCX_OPEN, tzinfo=IST)
    else:
        raise ValueError(f"unknown exchange: {exchange}")
    return open_local.astimezone(timezone.utc)
