#!/usr/bin/env python3
"""Audit the Dolt US-equity panel against recorded source baselines.

MEASUREMENT ONLY. Does NOT modify MarketState, policy, or R2_DATA_UNKNOWN.
Does NOT assess liquidity adequacy. Grants no authority. NEVER promotes
feed_scope: agreement on volume scale is EVIDENCE, not a vendor attestation.

RESEARCH / PAPER ONLY. Requires a local dolt clone.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quant_m1.data.adapters.dolt_equities import (
    load_dolt_rows, dolt_bars, DEFAULT_SOURCE_LABEL, TS_BASIS, PRICE_BASIS,
)
from quant_m1.data.risk_inputs import measure_risk_inputs

# Recorded measurements, with provenance. NOT invented constants.
BASELINES = {
    "SPY": {
        "alpaca_iex_adv_usd": 1.33e9,
        "fmp_adv_usd": 47.67e9,
        "measured_on": "2026-11-30",
        "note": "IEX from scripts/audit_risk_inputs.py; FMP from audit_fmp_vs_iex.py",
    }
}

PANEL_FINDINGS = {
    "distinct_symbols": 22029,
    "symbols_last_before_2026_01_01": 7416,
    "null_volume_rows": 5,
    "etf_coverage": "all 10 present, 2011-01-03..2026-12-02",
    "price_basis": PRICE_BASIS,
    "raw_price_evidence": "AAPL 2020-08-28 close 499.23 -> 2020-08-31 close 129.04 (4:1 split)",
    "measured_on": "2026-12-03",
    "source": "local clone of post-no-preference/stocks via dolt sql",
}

CAVEATS = (
    "Upstream provenance is UNDOCUMENTED. feed_scope stays UNKNOWN; liquidity "
    "adequacy remains blocked.",
    "Agreement with FMP on volume scale is EVIDENCE, not proof of consolidated "
    "tape. No feed-scope promotion occurs here.",
    "Prices are RAW; corporate actions are NOT applied by this adapter.",
    "No quoted spreads exist in daily OHLCV; Corwin-Schultz remains a PROXY.",
    "No intraday data; Tier 1 strategies remain unavailable.",
    "Bar timestamps are DERIVED at exchange-local midnight; data age is measured "
    "from the true exchange close.",
    "Breadth enables statistical POWER to test; it does not imply an edge exists.",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def compare_adv(adv_cents, baseline_usd):
    if adv_cents is None or not baseline_usd:
        return None
    return float(adv_cents) / 100.0 / float(baseline_usd)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-path", default="/content/stocks")
    ap.add_argument("--symbols", default="SPY,QQQ,IWM,EFA,EEM,TLT,IEF,GLD,USO,UUP")
    ap.add_argument("--start", default="2026-06-01")
    ap.add_argument("--end", default="2026-12-02")
    ap.add_argument("--decision-ts", default=None)
    ap.add_argument("--min-sessions", type=int, default=20)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    received = _now()
    decision_ts = args.decision_ts or received

    measurements, comparisons, errors = {}, {}, {}
    for sym in symbols:
        try:
            rows = load_dolt_rows(sym, args.start, args.end, db_path=args.db_path)
            bars = dolt_bars(sym, rows, received_at=received)
            m = measure_risk_inputs(bars, sym, decision_ts,
                                    min_sessions=args.min_sessions,
                                    lag_basis="NOT_OBSERVED")
            measurements[sym] = m.as_dict()
            base = BASELINES.get(sym)
            if base:
                adv_usd = None if m.adv_cents is None else m.adv_cents / 100.0
                comparisons[sym] = {
                    "dolt_adv_usd": adv_usd,
                    "ratio_vs_alpaca_iex": compare_adv(
                        m.adv_cents, base["alpaca_iex_adv_usd"]),
                    "ratio_vs_fmp": compare_adv(m.adv_cents, base["fmp_adv_usd"]),
                    "baselines": base,
                    "feed_scope_promoted": False,
                }
        except Exception as exc:
            errors[sym] = f"{type(exc).__name__}:{exc}"

    report = {
        "stage": "2c_dolt_panel_audit",
        "source_label": DEFAULT_SOURCE_LABEL,
        "ts_basis": TS_BASIS,
        "price_basis": PRICE_BASIS,
        "window": {"start": args.start, "end": args.end},
        "decision_ts": decision_ts,
        "panel_findings": PANEL_FINDINGS,
        "caveats": list(CAVEATS),
        "n_symbols": len(symbols),
        "n_valid": sum(1 for m in measurements.values() if m.get("measurement_valid")),
        "measurements": measurements,
        "comparisons": comparisons,
        "errors": errors,
        "feed_scope_promoted": False,
        "policy_changed": False,
        "permits_new_risk": False,
        "grants_authority": False,
    }
    text = json.dumps(report, indent=2, sort_keys=True, default=str)
    print(text)
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
