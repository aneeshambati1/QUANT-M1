#!/usr/bin/env python3
"""Stage 2 audit: measure risk inputs on real OHLCV. NO POLICY/AUTHORITY CHANGE.

Fetches daily bars (Alpaca), builds validated pit.Bar objects, runs
measure_risk_inputs, and prints a provenance/validity report. It does NOT
modify MarketState, does NOT touch R2_DATA_UNKNOWN, does NOT assess adequacy
(that requires pre-registered thresholds in Stage 3), and grants no authority.

Honest disclosures emitted in the report:
  - Single-venue feed volume is NOT consolidated-tape volume; ADV may be biased.
    Verify your Alpaca entitlement (IEX vs SIP) before trusting liquidity numbers.
  - known_at is SELF-STAMPED receipt time, not vendor availability time;
    availability_lag_secs is therefore NOT a vendor-latency measurement.
  - High-low spread is a Corwin-Schultz PROXY, never a quoted spread.

RESEARCH / PAPER ONLY. Requires ALPACA_API_KEY / ALPACA_SECRET_KEY for --live.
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
    "known_at is self-stamped receipt time, not vendor availability time; "
    "availability_lag_secs is NOT vendor latency.",
    "High-low spread is a Corwin-Schultz PROXY, not a quoted spread.",
    "Measurement only: R2_DATA_UNKNOWN unchanged; no MarketState or policy change.",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def build_audit_report(
    bars_by_symbol: Mapping[str, Sequence],
    decision_ts: str,
    *,
    feed: str,
    adjustment: str,
    known_at_basis: str = "self_stamped_receipt",
    adv_window: int = 20,
    spread_window: int = 20,
    min_sessions: int = 20,
    max_data_age_secs: Optional[int] = None,
) -> dict:
    """Pure report builder (offline-testable). Measurement only, no permission."""
    per: dict = {}
    n_valid = 0
    for sym in sorted(bars_by_symbol):
        m = measure_risk_inputs(
            bars_by_symbol[sym], sym, decision_ts,
            adv_window=adv_window, spread_window=spread_window,
            min_sessions=min_sessions, max_data_age_secs=max_data_age_secs,
        )
        per[sym] = m.as_dict()
        if m.measurement_valid:
            n_valid += 1
    return {
        "stage": "2_measurement_audit",
        "decision_ts": decision_ts,
        "feed": feed,
        "adjustment": adjustment,
        "known_at_basis": known_at_basis,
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

    RAW adjustment is used deliberately: liquidity/spread measurement needs the
    actual quoted price levels, not back-adjusted total-return levels.
    Returns (rows_by_symbol, received_at).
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
    ap.add_argument("--archive", default=None,
                    help="optional drift-safe close archive path")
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
        adv_window=args.adv_window, min_sessions=args.min_sessions,
        max_data_age_secs=args.max_data_age_secs)

    if args.archive:
        from quant_m1.data.multi_source import MultiSourceArchive
        arch = MultiSourceArchive(args.archive)
        counts = {"NEW": 0, "UNCHANGED": 0, "DRIFT": 0}
        for sym, rows in rows_by_sym.items():
            for r in rows:
                d = r["ts"][:10]
                counts[arch.ingest(sym, d, f"alpaca:{args.feed}",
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
