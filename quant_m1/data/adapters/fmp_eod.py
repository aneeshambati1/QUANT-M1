"""Financial Modeling Prep EOD adapter (measurement-only, exploratory grade).

Reuses the EXISTING validated boundary (data.risk_inputs.bars_from_rows) and
measurement module. The network fetch is a thin, version-sensitive adapter and
is NOT exercised by unit tests; the parsing/measurement core is injected-data
and offline-testable.

HONEST SCOPE
  - FMP EOD volume provenance is UNVERIFIED. The default source label "fmp:eod"
    therefore infers feed_scope=UNKNOWN, which FAILS liquidity adequacy closed.
    A larger ADV than a single-venue feed is EVIDENCE, not proof of consolidated
    tape. Changing the source label to a consolidated marker requires a recorded
    vendor attestation; it must never be done to make a gate pass.
  - FMP EOD provides a session DATE, not an intraday instant. The bar timestamp
    is therefore DERIVED at exchange-local midnight (the same convention Alpaca
    uses) and labelled as derived. Data age is still measured from the actual
    exchange CLOSE by measure_risk_inputs, so the derivation does not corrupt it.
  - known_at is self-stamped receipt time -> lag_basis="NOT_OBSERVED".
  - Raw (unadjusted) close is used deliberately: liquidity/spread measurement
    needs actual quoted price levels, not back-adjusted total-return levels.
  - Free-tier rate limits apply (Basic ~250 calls/day). Fetch incrementally.

RESEARCH / PAPER ONLY. Grants no authority. Routes no orders.
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Iterable, Mapping, Optional, Sequence

import pandas as pd

from ..pit import Bar
from ..risk_inputs import bars_from_rows, measure_risk_inputs, RiskInputMeasurement

DEFAULT_SOURCE_LABEL = "fmp:eod"
TS_BASIS = "derived_session_midnight_exchange_local"
_REQUIRED = ("date", "open", "high", "low", "close", "volume")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_fmp_payload(
    symbol: str,
    payload: object,
    *,
    received_at: Optional[str] = None,
    exchange_tz: str = "America/New_York",
) -> list[dict]:
    """Parse an FMP historical-price payload into validated row dicts.

    Accepts either a bare list of bar dicts (stable endpoint) or a mapping with
    a "historical" list (v3 endpoint). Fail-closed: missing fields, non-finite
    values, or an unparseable date raise. Nothing is defaulted.

    The returned rows carry a DERIVED full ISO timestamp (exchange-local
    midnight of the session date) because FMP supplies only a date.
    """
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("symbol must be a non-empty string")
    stamp = received_at or _now()

    if isinstance(payload, Mapping):
        raw = payload.get("historical")
        if raw is None:
            raise ValueError("FMP mapping payload has no 'historical' list")
    else:
        raw = payload
    if not isinstance(raw, (list, tuple)):
        raise ValueError("FMP payload must be a list of bars or a mapping")
    if not raw:
        raise ValueError(f"FMP returned no bars for {symbol}")

    rows: list[dict] = []
    for i, r in enumerate(raw):
        if not isinstance(r, Mapping):
            raise ValueError(f"bar[{i}] must be a mapping")
        missing = [k for k in _REQUIRED if k not in r or r[k] is None]
        if missing:
            raise ValueError(f"bar[{i}] missing required fields: {missing}")
        date_str = str(r["date"])[:10]
        try:
            session = pd.Timestamp(date_str)
        except Exception as exc:
            raise ValueError(f"bar[{i}] unparseable date {date_str!r}") from exc
        if pd.isna(session):
            raise ValueError(f"bar[{i}] unparseable date {date_str!r}")
        ts = session.tz_localize(exchange_tz)
        vals = {}
        for k in ("open", "high", "low", "close", "volume"):
            v = float(r[k])
            if v != v or v in (float("inf"), float("-inf")):
                raise ValueError(f"bar[{i}] non-finite {k}")
            vals[k] = v
        rows.append({
            "ts": ts.isoformat(),
            "open": vals["open"], "high": vals["high"],
            "low": vals["low"], "close": vals["close"],
            "volume": vals["volume"], "known_at": stamp,
        })
    rows.sort(key=lambda x: x["ts"])
    return rows


def fmp_bars(
    symbol: str,
    payload: object,
    *,
    received_at: Optional[str] = None,
    source_label: str = DEFAULT_SOURCE_LABEL,
    vintage_id: Optional[str] = None,
) -> list[Bar]:
    """Parse + validate into pit.Bar objects. Default label infers UNKNOWN scope."""
    stamp = received_at or _now()
    rows = parse_fmp_payload(symbol, payload, received_at=stamp)
    return bars_from_rows(symbol, rows, source=source_label,
                          vintage_id=vintage_id or f"received:{stamp}")


def measure_fmp(
    symbol: str,
    payload: object,
    decision_ts: str,
    *,
    received_at: Optional[str] = None,
    source_label: str = DEFAULT_SOURCE_LABEL,
    min_sessions: int = 20,
    adv_window: int = 20,
    max_data_age_secs: Optional[int] = None,
) -> RiskInputMeasurement:
    """Measure FMP EOD bars. Measurement only; feed scope inferred from label."""
    bars = fmp_bars(symbol, payload, received_at=received_at,
                    source_label=source_label)
    return measure_risk_inputs(
        bars, symbol, decision_ts,
        adv_window=adv_window, min_sessions=min_sessions,
        max_data_age_secs=max_data_age_secs,
        lag_basis="NOT_OBSERVED",
    )


# ---- Network adapter (version-sensitive; NOT unit-tested) ------------------

def fetch_fmp_payload(
    symbol: str,
    start: str,
    end: str,
    *,
    api_key_env: str = "FMP_API_KEY",
    endpoint: str = "stable",
    timeout: int = 30,
) -> object:
    """Fetch historical EOD bars from FMP. Raises on missing key or bad response.

    endpoint="stable" -> /stable/historical-price-eod/full
    endpoint="v3"     -> /api/v3/historical-price-full/{symbol}
    Verify against your plan; response shapes differ across versions.
    """
    import requests

    key = os.environ.get(api_key_env, "")
    if not key:
        raise RuntimeError(f"{api_key_env} must be set in environment")
    if endpoint == "stable":
        url = ("https://financialmodelingprep.com/stable/historical-price-eod/full"
               f"?symbol={symbol}&from={start}&to={end}&apikey={key}")
    elif endpoint == "v3":
        url = (f"https://financialmodelingprep.com/api/v3/historical-price-full/{symbol}"
               f"?from={start}&to={end}&apikey={key}")
    else:
        raise ValueError("endpoint must be 'stable' or 'v3'")
    resp = requests.get(url, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(f"FMP HTTP {resp.status_code}: {resp.text[:200]}")
    body = resp.json()
    if isinstance(body, Mapping) and ("Error Message" in body or "error" in body):
        raise RuntimeError(f"FMP error response: {str(body)[:200]}")
    return body


def fetch_many(
    symbols: Sequence[str],
    start: str,
    end: str,
    *,
    api_key_env: str = "FMP_API_KEY",
    endpoint: str = "stable",
    pause_secs: float = 0.3,
) -> dict:
    """Fetch several symbols with a polite pause. Returns {symbol: payload}."""
    out: dict = {}
    for i, s in enumerate(symbols):
        out[s] = fetch_fmp_payload(s, start, end, api_key_env=api_key_env,
                                   endpoint=endpoint)
        if i < len(symbols) - 1 and pause_secs > 0:
            time.sleep(pause_secs)
    return out
