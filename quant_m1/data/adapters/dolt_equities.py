"""Dolt US-equity adapter (post-no-preference/stocks) — measurement grade.

Reuses the EXISTING validated boundary (data.risk_inputs.bars_from_rows) and
measurement module. The SQL extraction layer is thin and version-sensitive and
is NOT exercised by unit tests; the parsing/measurement core is injected-data
and offline-testable.

EMPIRICALLY VERIFIED ON A LIVE CLONE (2026-12-03, see scripts/audit_dolt_equities.py)
  - Schema: date (DATE, PK), act_symbol (VARCHAR, PK), open/high/low/close
    DECIMAL(14,4) NULLABLE, volume BIGINT NULLABLE. No adjclose column.
  - PRICES ARE RAW / UNADJUSTED. AAPL 2020-08-28 close 499.23 -> 2020-08-31
    close 129.04 across the 4-for-1 split. Splits are NOT back-applied, so
    close * volume is genuine dollar volume. adj_factor is therefore 1.0.
  - Coverage: all ten mandate ETFs present, 2011-01-03 .. 2026-12-02,
    ~4,010 sessions each.
  - Breadth: 22,029 distinct act_symbol values.
  - Survivorship: 7,416 symbols have last date < 2026-01-01, i.e. delisted /
    acquired / dead names ARE present. The panel is NOT survivorship-biased.
  - Cleanliness: 5 NULL volume rows in ~26M.
  - SPY 20-session ADV ~ $46.61e9, corroborating FMP ($47.67e9) and ~35x the
    Alpaca IEX figure ($1.33e9).

HONEST LIMITS — NOT RESOLVED BY THIS ADAPTER
  - UPSTREAM PROVENANCE IS UNDOCUMENTED. Agreement with FMP on volume scale is
    EVIDENCE, not a vendor attestation. The default source label carries no
    consolidated marker, so feed_scope infers UNKNOWN and liquidity adequacy
    FAILS CLOSED. Never relabel to make a gate pass.
  - NO QUOTED SPREADS. Daily OHLCV cannot produce a bid-ask. Corwin-Schultz
    remains a PROXY.
  - NO INTRADAY DATA. Tier 1 strategies remain unavailable.
  - Dolt gives a session DATE, not an instant. Bar timestamps are DERIVED at
    exchange-local midnight and labelled as derived; data age is still measured
    from the true exchange close by measure_risk_inputs.
  - known_at is self-stamped receipt time -> lag_basis="NOT_OBSERVED".
  - Corporate actions live in separate tables (e.g. split). This adapter does
    NOT apply them. Signals requiring total-return adjustment must do so
    explicitly and point-in-time.

RESEARCH / PAPER ONLY. Grants no authority. Routes no orders.
"""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from typing import Iterable, Mapping, Optional, Sequence

import pandas as pd

from ..pit import Bar
from ..risk_inputs import bars_from_rows, measure_risk_inputs, RiskInputMeasurement

DEFAULT_SOURCE_LABEL = "dolt:post-no-preference"
TS_BASIS = "derived_session_midnight_exchange_local"
PRICE_BASIS = "RAW_UNADJUSTED_VERIFIED"

_REQUIRED = ("date", "open", "high", "low", "close", "volume")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_dolt_rows(
    symbol: str,
    rows: Iterable[Mapping],
    *,
    received_at: Optional[str] = None,
    exchange_tz: str = "America/New_York",
) -> list[dict]:
    """Validate raw ohlcv rows into the bars_from_rows contract. FAIL CLOSED.

    Every row must carry date/open/high/low/close/volume. NULL or missing
    values RAISE — they are never defaulted to zero. Prices are raw, so no
    adjustment is applied here.

    The returned rows carry a DERIVED full ISO timestamp (exchange-local
    midnight of the session date) because Dolt supplies only a date.
    """
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("symbol must be a non-empty string")
    stamp = received_at or _now()

    out: list[dict] = []
    for i, r in enumerate(rows):
        if not isinstance(r, Mapping):
            raise ValueError(f"row[{i}] must be a mapping")
        missing = [k for k in _REQUIRED if k not in r or r[k] is None]
        if missing:
            raise ValueError(f"row[{i}] missing/NULL required fields: {missing}")
        date_str = str(r["date"])[:10]
        try:
            session = pd.Timestamp(date_str)
        except Exception as exc:
            raise ValueError(f"row[{i}] unparseable date {date_str!r}") from exc
        if pd.isna(session):
            raise ValueError(f"row[{i}] unparseable date {date_str!r}")
        ts = session.tz_localize(exchange_tz)
        vals = {}
        for k in ("open", "high", "low", "close", "volume"):
            v = float(r[k])
            if v != v or v in (float("inf"), float("-inf")):
                raise ValueError(f"row[{i}] non-finite {k}")
            if v < 0:
                raise ValueError(f"row[{i}] negative {k}")
            vals[k] = v
        out.append({
            "ts": ts.isoformat(),
            "open": vals["open"], "high": vals["high"],
            "low": vals["low"], "close": vals["close"],
            "volume": vals["volume"], "known_at": stamp,
        })
    out.sort(key=lambda x: x["ts"])
    return out


def dolt_bars(
    symbol: str,
    rows: Iterable[Mapping],
    *,
    received_at: Optional[str] = None,
    source_label: str = DEFAULT_SOURCE_LABEL,
    vintage_id: Optional[str] = None,
) -> list[Bar]:
    """Parse + validate into pit.Bar. adj_factor=1.0 because prices are RAW."""
    stamp = received_at or _now()
    parsed = parse_dolt_rows(symbol, rows, received_at=stamp)
    return bars_from_rows(symbol, parsed, source=source_label,
                          vintage_id=vintage_id or f"dolt_received:{stamp}",
                          adj_factor=1.0)


def measure_dolt(
    symbol: str,
    rows: Iterable[Mapping],
    decision_ts: str,
    *,
    received_at: Optional[str] = None,
    source_label: str = DEFAULT_SOURCE_LABEL,
    min_sessions: int = 20,
    adv_window: int = 20,
    max_data_age_secs: Optional[int] = None,
) -> RiskInputMeasurement:
    """Measure Dolt bars. Measurement only; feed scope inferred from label."""
    bars = dolt_bars(symbol, rows, received_at=received_at,
                     source_label=source_label)
    m = measure_risk_inputs(
        bars, symbol, decision_ts,
        adv_window=adv_window, min_sessions=min_sessions,
        max_data_age_secs=max_data_age_secs,
        lag_basis="NOT_OBSERVED",
    )
    return m


# ---- SQL extraction (version-sensitive; NOT unit-tested) -------------------

def load_dolt_rows(
    symbol: str,
    start: str,
    end: str,
    *,
    db_path: str,
    table: str = "ohlcv",
    symbol_col: str = "act_symbol",
    timeout: int = 300,
) -> list[dict]:
    """Extract rows via the dolt CLI. Thin adapter; verify flags on your version.

    Requires `dolt` on PATH and a local clone at db_path. Uses JSON result
    format; if your dolt build differs, the error surfaces the actual stderr
    rather than guessing.
    """
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("symbol required")
    if not isinstance(db_path, str) or not db_path.strip():
        raise ValueError("db_path required")
    q = (f"SELECT date, open, high, low, close, volume FROM {table} "
         f"WHERE {symbol_col} = '{symbol}' "
         f"AND date >= '{start}' AND date <= '{end}' ORDER BY date;")
    proc = subprocess.run(
        ["dolt", "sql", "-r", "json", "-q", q],
        cwd=db_path, capture_output=True, text=True, timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"dolt sql failed (rc={proc.returncode}): {proc.stderr[:400]}. "
            "Check `dolt sql --help` for the result-format flag on your version."
        )
    body = json.loads(proc.stdout or "{}")
    rows = body.get("rows", body if isinstance(body, list) else [])
    if not rows:
        raise ValueError(f"no rows returned for {symbol} in [{start},{end}]")
    return rows


def load_many(
    symbols: Sequence[str], start: str, end: str, *, db_path: str,
) -> dict:
    """Extract several symbols. Local SQL, no API quota."""
    return {s: load_dolt_rows(s, start, end, db_path=db_path) for s in symbols}
