#!/usr/bin/env python3
"""A/B audit: FMP EOD vs a recorded single-venue (IEX) measurement baseline.

MEASUREMENT ONLY. Does NOT modify MarketState, policy, or R2_DATA_UNKNOWN.
Does NOT assess liquidity adequacy. Grants no authority.

CRITICAL HONESTY RULE: a larger ADV is EVIDENCE about volume scale, not PROOF of
consolidated-tape provenance. This script never promotes feed_scope. FMP bars are
labelled "fmp:eod" -> inferred scope UNKNOWN -> adequacy still fails closed.
Promoting a source to consolidated requires a recorded vendor attestation, which
is a governance act, not a numerical inference.

RESEARCH / PAPER ONLY. Requires FMP_API_KEY in the environment.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from typing import Mapping, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quant_m1.data.adapters.fmp_eod import (
    fetch_many, fmp_bars, DEFAULT_SOURCE_LABEL, TS_BASIS,
)
from quant_m1.data.risk_inputs import measure_risk_inputs

CAVEATS = (
    "FMP EOD volume provenance is UNVERIFIED. feed_scope stays UNKNOWN; liquidity "
    "adequacy remains blocked.",
    "A larger ADV than the baseline is evidence about volume SCALE, not proof of "
    "consolidated tape. No feed-scope promotion occurs here.",
    "FMP supplies a session date, not an intraday instant; bar timestamps are "
    "DERIVED at exchange-local midnight. Data age is measured from the true close.",
    "known_at is self-stamped receipt time; ingestion lag is NOT_OBSERVED.",
    "High-low spread remains a Corwin-Schultz PROXY, never a quoted spread.",
    "Free-tier history/rate limits apply; short windows may be invalid.",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def classify_scale(ratio: Optional[float]) -> str:
    """Diagnostic scale comparison only. Never a permission or a promotion."""
    if ratio is None:
        return "NO_BASELINE"
    if ratio >= 5.0:
        return "VOLUME_SCALE_MUCH_LARGER_THAN_BASELINE"
    if ratio <= 0.5:
        return "VOLUME_SCALE_SMALLER_THAN_BASELINE"
    return "VOLUME_SCALE_SIMILAR_TO_BASELINE"


def compare_symbol(measurement: dict, baseline: Optional[Mapping]) -> dict:
    """Pure comparison of one symbol's measurement against a recorded baseline."""
    adv = measurement.get("adv_cents")
    base_adv = None if baseline is None else baseline.get("adv_cents")
    ratio = None
    if adv is not None and base_adv not in (None, 0):
        ratio = float(adv) / float(base_adv)
    sp = measurement.get("spread_proxy_bps")
    base_sp = None if baseline is None else baseline.get("spread_proxy_bps")
    sp_ratio = None
    if sp is not None and base_sp not in (None, 0):
        sp_ratio = float(sp) / float(base_sp)
    return {
        "fmp_adv_cents": adv,
        "baseline_adv_cents": base_adv,
        "adv_ratio_fmp_over_baseline": ratio,
        "fmp_spread_proxy_bps": sp,
        "baseline_spread_proxy_bps": base_sp,
        "spread_ratio_fmp_over_baseline": sp_ratio,
        "scale_classification": classify_scale(ratio),
        "feed_scope_promoted": False,
    }


def build_report(measurements: Mapping[str, dict],
                 baselines: Mapping[str, Mapping],
                 *, start: str, end: str, decision_ts: str,
                 endpoint: str) -> dict:
    per = {s: compare_symbol(m, baselines.get(s)) for s, m in measurements.items()}
    return {
        "stage": "2b_source_comparison_audit",
        "source_label": DEFAULT_SOURCE_LABEL,
        "ts_basis": TS_BASIS,
        "endpoint": endpoint,
        "window": {"start": start, "end": end},
        "decision_ts": decision_ts,
        "caveats": list(CAVEATS),
        "n_symbols": len(measurements),
        "n_valid": sum(1 for m in measurements.values() if m.get("measurement_valid")),
        "measurements": dict(measurements),
        "comparison": per,
        "feed_scope_promoted": False,
        "policy_changed": False,
        "permits_new_risk": False,
        "grants_authority": False,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default="SPY,QQQ,TLT,GLD")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--endpoint", default="stable", choices=["stable", "v3"])
    ap.add_argument("--baseline", default="evidence/risk_input_audit2.json")
    ap.add_argument("--decision-ts", default=None)
    ap.add_argument("--min-sessions", type=int, default=20)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    received = _now()
    payloads = fetch_many(symbols, args.start, args.end, endpoint=args.endpoint)

    decision_ts = args.decision_ts or received
    measurements: dict = {}
    for sym in symbols:
        bars = fmp_bars(sym, payloads[sym], received_at=received)
        m = measure_risk_inputs(bars, sym, decision_ts,
                                min_sessions=args.min_sessions,
                                lag_basis="NOT_OBSERVED")
        measurements[sym] = m.as_dict()

    baselines: dict = {}
    if args.baseline and os.path.exists(args.baseline):
        with open(args.baseline, "r", encoding="utf-8") as fh:
            base = json.load(fh)
        baselines = base.get("symbols", {}) or {}

    report = build_report(measurements, baselines, start=args.start, end=args.end,
                          decision_ts=decision_ts, endpoint=args.endpoint)
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
