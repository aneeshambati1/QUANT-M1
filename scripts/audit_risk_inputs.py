#!/usr/bin/env python3
"""Stage 2 audit: measure risk inputs on real OHLCV. NO POLICY/AUTHORITY CHANGE.

Fetches daily bars (Alpaca), builds validated pit.Bar objects, runs
measure_risk_inputs with EXPLICIT feed scope and lag basis, and prints a
provenance/validity report. Does NOT modify MarketState or R2_DATA_UNKNOWN,
does NOT assess adequacy, and grants no authority.

Disclosures: single-venue volume is not consolidated; backfill known_at is
self-stamped so ingestion lag is NOT_OBSERVED; high-low spread is a PROXY.

RESEARCH / PAPER ONLY. Requires ALPACA_API_KEY / ALPACA_SECRET_KEY.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from typing import Mapping, Optional, Sequence

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quant_m1.data.risk_inputs import bars_from_rows, measure_risk_inputs

CAVEATS = (
    "Single-venue feed volume is not consolidated-tape volume; ADV may be biased. "
    "Verify your Alpaca data entitlement (IEX vs SIP).",
    "Backfill known_at is self-stamped receipt time; ingestion lag is NOT_OBSERVED.",
    "High-low spread is a Corwin-Schultz PROXY, not a quoted spread.",
    "Measurement only: R2_DATA_UNKNOWN unchanged; no MarketState or policy change.",
)

_FEED_SCOPE = {"iex": "IEX_ONLY", "sip": "CONSOLIDATED"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def build_audit_report(
    bars_by_symbol: Mapping[str, Sequence],
    decision_ts: str,
    *,
    feed: str,
    adjustment: str,
    known_at_basis: str = "self_stamped_receipt",
    lag_basis: str = "NOT_OBSERVED",
    adv_window: int = 20,
    spread_window: int = 20,
    min_sessions: int = 20,
    max_data_age_secs: Optional[int] = None,
    calendar_name: str = "XNYS",
) -> dict:
    """Pure report builder (offline-testable). Measurement only, no permission."""
    feed_scope = _FEED_SCOPE.get(feed, "UNKNOWN")
    per: dict = {}
    n_valid = 0
    for sym in sorted(bars_by_symbol):
        m = measure_risk_inputs(
            bars_by_symbol[sym], sym, decision_ts,
            adv_window=adv_window, spread_window=spread_window,
            min_sessions=min_sessions, max_data_age_secs=max_data_age_secs,
            calendar_name=calendar_name, feed_scope=feed_scope,
            lag_basis=lag_basis,
        )
        per[sym] = m.as_dict()
        if m.measurement_valid:
            n_valid += 1
    return {
        "stage": "2_measurement_audit",
        "decision_ts": decision_ts,
        "feed": feed,
        "feed_scope": feed_scope,
        "adjustment": adjustment,
        "known_at_basis": known_at_basis,
        "lag_basis": lag_basis,
        "availability_lag_is_vendor_latency": False,
        "caveats": list(CAVEATS),
        "n_symbols": len(per),
        "n_valid": n_valid,
        "n_invalid": len(per) - n_valid,
        "symbols": per,
        "policy_changed": False,
        "permits_new_risk": False,
        "grants_authority": False,
    }


def fetch_alpaca_bars(symbols, start: str, end: str, *, feed: str = "iex",
                      adjustment: str = "raw"):
    """Network fetch. Version-sensitive adapter; NOT exercised by unit tests.

    RAW adjustment is deliberate: liquidity/spread measurement needs actual
    quoted price levels, not back-adjusted total-return levels.
    """
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    key = os.environ.get("ALPACA_API_KEY", "")
    secret = os.environ.get("ALPACA_SECRET_KEY", "")
    if not key or not secret:
        raise RuntimeError("ALPACA_API_KEY and ALPACA_SECRET_KEY must be set")

    client = StockHistoricalDataClient(key, secret)
    req = StockBarsRequest(symbol_or_symbols=list(symbols), timeframe=TimeFrame.Day,
                           start=start, end=end, adjustment=adjustment, feed=feed)
    df = client.get_stock_bars(req).df
    received = _now()
    rows: dict[str, list] = {s: [] for s in symbols}
    for idx, row in df.iterrows():
        if isinstance(idx, tuple):
            sym, ts = idx[0], idx[1]
        else:
            sym, ts = row.get("symbol", list(symbols)[0]), idx
        if sym not in rows:
            rows[sym] = []
        rows[sym].append({
            "ts": ts.isoformat(), "open": float(row["open"]),
            "high": float(row["high"]), "low": float(row["low"]),
            "close": float(row["close"]), "volume": float(row["volume"]),
            "known_at": received,
        })
    return rows, received


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default="SPY,QQQ,TLT,GLD")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--feed", default="iex", choices=["iex", "sip"])
    ap.add_argument("--adjustment", default="raw")
    ap.add_argument("--decision-ts", default=None)
    ap.add_argument("--adv-window", type=int, default=20)
    ap.add_argument("--min-sessions", type=int, default=20)
    ap.add_argument("--max-data-age-secs", type=int, default=None)
    ap.add_argument("--lag-basis", default="NOT_OBSERVED",
                    choices=["NOT_OBSERVED", "SELF_STAMPED_RECEIPT",
                             "VENDOR_PUBLICATION"])
    ap.add_argument("--archive", default=None)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    rows_by_sym, received = fetch_alpaca_bars(
        symbols, args.start, args.end, feed=args.feed, adjustment=args.adjustment)

    bars_by_sym = {}
    for sym, rows in rows_by_sym.items():
        if not rows:
            continue
        bars_by_sym[sym] = bars_from_rows(
            sym, rows, source=f"alpaca:{args.feed}:{args.adjustment}",
            vintage_id=f"received:{received}")

    decision_ts = args.decision_ts or received
    report = build_audit_report(
        bars_by_sym, decision_ts, feed=args.feed, adjustment=args.adjustment,
        lag_basis=args.lag_basis, adv_window=args.adv_window,
        min_sessions=args.min_sessions, max_data_age_secs=args.max_data_age_secs)

    if args.archive:
        from quant_m1.data.multi_source import MultiSourceArchive
        arch = MultiSourceArchive(args.archive)
        counts = {"NEW": 0, "UNCHANGED": 0, "DRIFT": 0}
        for sym, rows in rows_by_sym.items():
            for r in rows:
                counts[arch.ingest(sym, r["ts"][:10], f"alpaca:{args.feed}",
                                   r["close"], received)] += 1
        report["archive_counts"] = counts

    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
