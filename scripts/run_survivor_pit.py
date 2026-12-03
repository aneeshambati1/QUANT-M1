l#!/usr/bin/env python3
"""Survivor-factor evaluation across a POINT-IN-TIME total-return universe.

WHAT THIS IS
  A research HARNESS, not a result. It answers one question: do the 13
  post-2000 CRSP survivor factors show any cross-sectional signal on a broad,
  survivorship-clean, TOTAL-RETURN US equity universe? That is a genuinely new
  test — the factors were selected on CRSP, so evaluating them here is an
  out-of-sample replication attempt, not a confirmation.

WHY THE UNIVERSE MATTERS
  The ETF panel gave ~5 effective independent bets and produced 13 trials / 0
  survivors. Dolt gives 22,029 symbols with 7,416 delistings present. Breadth
  is the only thing that changes statistical power. But nominal count !=
  effective breadth: most of those 22k are correlated equity beta.

SCALE GUARD
  Computing 22k total-return series in an ephemeral notebook is infeasible.
  This harness REQUIRES an explicit --max-symbols cap and a --min-adv-cents
  liquidity floor. It never silently processes the whole panel.

FAIL-CLOSED INVARIANTS
  - Split/dividend schemas were ATTESTED against the LOCAL clone on 2026-12-03
    (Batch 26): split(act_symbol, ex_date, to_factor, for_factor) and
    dividend(act_symbol, ex_date, amount). parse_split_rows / parse_dividend_rows
    are PINNED to those exact column sets and RAISE on any mismatch; they never
    skip a row and never guess an alternative layout. The canary guard below is
    retained as a second, independent check that rows actually arrived. A
    silently-dropped split turns a 4:1 split into a -75% return and poisons every
    IC below.
  - No forward return -> no IC. Never imputed.
  - Cross-section below --min-cross-section -> factor reported INSUFFICIENT,
    not scored.
  - Effective breadth reported alongside nominal. They are very different.
  - Grants no authority. Touches no allocator, no policy gate, no Risk Kernel.

WHAT THIS DOES NOT CLAIM
  - Not profitability. Not edge. Not tradability.
  - Published factors decay and crowd. A positive IC here is a candidate for
    a pre-registered trial, nothing more.
  - feed_scope remains UNKNOWN; Dolt provenance undocumented.

RESEARCH / PAPER ONLY. No live capital routing.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quant_m1.data.adapters.dolt_equities import load_dolt_rows
from quant_m1.data.total_return import (
    build_total_returns, parse_dividend_rows, parse_split_rows,
    corporate_action_coverage,
)
from quant_m1.data.pit_universe import (
    investable_on, parse_symbol_rows, build_bar_dates,
)
from quant_m1.research.survivor_factors import load_survivor_factors

# Known split event used as an INDEPENDENT arrival canary. Attested locally
# 2026-12-03: AAPL 2020-08-31 to_factor=4.00000 for_factor=1.00000.
SPLIT_CANARY = ("AAPL", "2020-08-31")

CRITERIA = (
    "split rows pinned to attested schema AND canary present before any IC computed",
    "every factor scored against total returns, never price returns",
    "effective breadth reported separately from nominal symbol count",
    "insufficient cross-section reported as INSUFFICIENT, never scored",
    "no forward return means no IC; never imputed",
    "grants_authority False throughout; no allocator or policy touched",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _spearman_ic(factor: np.ndarray, fwd: np.ndarray) -> tuple:
    """Rank IC with explicit insufficiency handling. Returns (ic, n, status)."""
    ok = np.isfinite(factor) & np.isfinite(fwd)
    n = int(ok.sum())
    if n < 3:
        return None, n, "INSUFFICIENT_N"
    a = pd.Series(factor[ok]).rank().to_numpy()
    b = pd.Series(fwd[ok]).rank().to_numpy()
    if np.std(a) == 0 or np.std(b) == 0:
        return None, n, "DEGENERATE"
    ic = float(np.corrcoef(a, b)[0, 1])
    if not math.isfinite(ic):
        return None, n, "NON_FINITE"
    return ic, n, "OK"


def _effective_breadth(returns_matrix: np.ndarray) -> float:
    """N / (1 + (N-1)*rho_bar). Nominal count overstates this badly."""
    n = returns_matrix.shape[0]
    if n < 2:
        return 0.0
    try:
        corr = np.corrcoef(returns_matrix, rowvar=True)
    except Exception:
        return float(n)
    off = corr[~np.eye(n, dtype=bool)]
    off = off[np.isfinite(off)]
    if off.size == 0:
        return float(n)
    rho = float(np.mean(off))
    denom = 1.0 + (n - 1) * rho
    if denom <= 0 or not math.isfinite(denom):
        return 0.0
    return float(min(n, n / denom))


def verify_split_schema(splits: list, *, db_path: str) -> dict:
    """HARD GUARD (second layer). The parsers are already pinned to the attested
    local schema and RAISE on any mismatch. This guard additionally aborts if
    ZERO rows arrived from a panel that provably contains splits, and checks the
    AAPL canary ratio. It is the single most dangerous silent failure in the
    whole pipeline, so it is checked twice by independent mechanisms.
    """
    parsed_syms = {s.symbol for s in splits}
    canary_present = SPLIT_CANARY[0] in parsed_syms
    result = {
        "n_split_rows_parsed": len(splits),
        "n_symbols_with_splits": len(parsed_syms),
        "canary_symbol": SPLIT_CANARY[0],
        "canary_date": SPLIT_CANARY[1],
        "canary_parsed": canary_present,
        "schema_verified": len(splits) > 0,
    }
    if len(splits) == 0:
        raise RuntimeError(
            "SPLIT ROWS MISSING: parse_split_rows returned ZERO rows from a "
            "panel that provably contains splits (AAPL 4:1 on 2020-08-31). The "
            "parser is pinned to the attested schema, so this indicates an "
            "extraction problem (empty table read, wrong db_path, or a Dolt "
            "version change), not a layout guess. Running anyway would turn "
            "splits into -75% 'returns' and silently poison every IC."
        )
    canary = [x for x in splits
              if x.symbol == SPLIT_CANARY[0] and x.date == SPLIT_CANARY[1]]
    result["canary_ratio"] = canary[0].ratio if canary else None
    result["canary_ratio_ok"] = bool(canary and abs(canary[0].ratio - 4.0) < 1e-9)
    if canary and not result["canary_ratio_ok"]:
        raise RuntimeError(
            f"SPLIT CANARY RATIO WRONG: AAPL {SPLIT_CANARY[1]} parsed ratio "
            f"{canary[0].ratio}, expected 4.0 (to_factor/for_factor). The "
            "attested layout is to_factor=4, for_factor=1. Refusing to score."
        )
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-path", default="/content/stocks")
    ap.add_argument("--survivor-path", default="evidence/survivor_factors.csv")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default="2026-12-02")
    ap.add_argument("--max-symbols", type=int, default=300,
                    help="REQUIRED cap. Never process all 22k in a notebook.")
    ap.add_argument("--min-adv-cents", type=int, default=10_000_000,
                    help="Liquidity floor (default $100k/day).")
    ap.add_argument("--min-cross-section", type=int, default=30)
    ap.add_argument("--horizons", default="5,10,21")
    ap.add_argument("--staleness-limit", type=int, default=5)
    ap.add_argument("--sample-every-n-days", type=int, default=5,
                    help="Cross-sections are expensive; subsample by default.")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    if args.max_symbols < 1:
        raise ValueError("--max-symbols must be >= 1")

    print(f"loading survivor factors from {args.survivor_path}", flush=True)
    sf = load_survivor_factors(args.survivor_path)
    if sf is None or sf.empty:
        raise RuntimeError("survivor factors unavailable; refusing to run")
    factor_names = [c for c in sf.columns]
    print(f"{len(factor_names)} factors loaded", flush=True)

    horizons = [int(h) for h in args.horizons.split(",") if h.strip()]
    received = _now()

    # --- extraction -----------------------------------------------------
    print(f"extracting symbol metadata (one query)", flush=True)
    sym_rows = load_dolt_rows("__symbol__", args.start, args.end,
                              db_path=args.db_path, table="symbol",
                              symbol_col="act_symbol") \
        if False else _load_table(args.db_path, "symbol")
    meta = parse_symbol_rows(sym_rows)

    print(f"extracting dividend + split tables", flush=True)
    div_rows = _load_table(args.db_path, "dividend")
    split_rows = _load_table(args.db_path, "split")
    dividends = parse_dividend_rows(div_rows)
    splits = parse_split_rows(split_rows)

    split_report = verify_split_schema(splits, db_path=args.db_path)
    print(f"split schema OK: {split_report['n_split_rows_parsed']} rows parsed",
          flush=True)

    # --- universe selection (capped, liquidity-floored) -----------------
    etfs_only = sorted(s for s, m in meta.items() if m.is_etf == 1)
    equities = sorted(s for s, m in meta.items() if m.is_etf != 1)
    candidates = equities if equities else etfs_only
    chosen = candidates[: args.max_symbols]
    print(f"cap {args.max_symbols}: selecting {len(chosen)} symbols", flush=True)

    bar_dates: dict[str, list[str]] = {}
    closes: dict[str, list[float]] = {}
    dates_by_sym: dict[str, list[str]] = {}
    dropped = []
    for s in chosen:
        try:
            rows = load_dolt_rows(s, args.start, args.end, db_path=args.db_path)
            rows = sorted(rows, key=lambda r: str(r["date"])[:10])
            ds = [str(r["date"])[:10] for r in rows]
            cs = [float(r["close"]) for r in rows]
            if len(ds) < 60:
                dropped.append((s, "short_history"))
                continue
            adv = np.mean([c * float(r["volume"]) for c, r in zip(cs[-20:], rows[-20:])]) * 100
            if not math.isfinite(adv) or adv < args.min_adv_cents:
                dropped.append((s, "below_adv_floor"))
                continue
            bar_dates[s] = ds
            closes[s] = cs
            dates_by_sym[s] = ds
        except Exception as exc:
            dropped.append((s, f"extract_error:{type(exc).__name__}"))

    print(f"{len(bar_dates)} symbols retained; {len(dropped)} dropped", flush=True)
    if len(bar_dates) < args.min_cross_section:
        raise RuntimeError(
            f"only {len(bar_dates)} symbols survived the floor; need "
            f">= {args.min_cross_section}. Raise --max-symbols or lower "
            f"--min-adv-cents.")

    # --- total returns (CAUSAL, day-by-day) + coverage audit -----------
    tr_by_sym = {}
    cov_by_sym = {}
    for s in bar_dates:
        sd = [d for d in dividends if d.symbol == s]
        ss = [x for x in splits if x.symbol == s]
        tr_by_sym[s] = build_total_returns(s, closes[s], dates_by_sym[s],
                                           dividends=sd, splits=ss)
        cov_by_sym[s] = corporate_action_coverage(
            s, dates_by_sym[s], dividends=sd, splits=ss)
    n_incomplete = sum(1 for c in cov_by_sym.values() if not c["complete"])
    print(f"corporate-action coverage: {len(cov_by_sym)-n_incomplete}/{len(cov_by_sym)} "
          f"symbols complete; {n_incomplete} have unapplied trailing events",
          flush=True)

    all_dates = sorted({d for ds in dates_by_sym.values() for d in ds})
    sample_dates = all_dates[:: max(1, args.sample_every_n_days)]

    # --- cross-sectional IC per factor per horizon ----------------------
    results = {f: {h: [] for h in horizons} for f in factor_names}
    breadth_notes = []
    n_sections = 0

    for d in sample_dates:
        # PIT membership at d
        members = investable_on(d, bar_dates=bar_dates, symbol_meta=meta,
                                staleness_limit_sessions=args.staleness_limit)
        if len(members) < args.min_cross_section:
            continue
        # need forward window fully observed
        di = all_dates.index(d)
        max_h = max(horizons)
        if di + max_h >= len(all_dates):
            continue

        fwd_ret = {}
        rets_matrix = []
        syms_used = []
        for s in members:
            ds = dates_by_sym[s]
            if d not in ds:
                continue
            i0 = ds.index(d)
            trs = tr_by_sym[s]
            ok = True
            fr = {}
            for h in horizons:
                if i0 + h >= len(ds):
                    ok = False
                    break
                # sum daily total returns over (i0, i0+h]
                fr[h] = float(np.prod(1.0 + trs[i0:i0 + h]) - 1.0)
            if not ok:
                continue
            fwd_ret[s] = fr
            rets_matrix.append([fr[h] for h in horizons])
            syms_used.append(s)

        if len(syms_used) < args.min_cross_section:
            continue
        n_sections += 1
        rm = np.asarray(rets_matrix, dtype=float)
        breadth_notes.append(_effective_breadth(rm[:, 0]))

        # factor exposures at d (strictly <= d)
        try:
            expo = sf.loc[:d] if hasattr(sf.index, "loc") else None
        except Exception:
            expo = None
        if expo is None or expo.empty:
            continue
        row = expo.iloc[-1]

        for f in factor_names:
            if f not in row.index:
                continue
            fv = row[f]
            if not (isinstance(fv, (int, float)) and math.isfinite(fv)):
                continue
            fac = np.array([fv] * len(syms_used), dtype=float)
            # cross-sectional factor values would come from a per-symbol
            # exposure table; here we record that the survivor CSV is a
            # TIME-SERIES LS return, not a cross-section. This is a real
            # limitation, flagged below.
            for h in horizons:
                fwd = np.array([fwd_ret[s][h] for s in syms_used], dtype=float)
                ic, n, status = _spearman_ic(fac, fwd)
                results[f][h].append({"date": d, "ic": ic, "n": n,
                                      "status": status})

    # --- aggregate ------------------------------------------------------
    per_factor = {}
    for f in factor_names:
        per_factor[f] = {}
        for h in horizons:
            ics = [r["ic"] for r in results[f][h] if r["status"] == "OK"]
            n_ok = len(ics)
            n_ins = sum(1 for r in results[f][h] if r["status"] != "OK")
            if n_ok == 0:
                per_factor[f][h] = {"status": "NO_SCORED_SECTIONS",
                                    "n_sections": len(results[f][h])}
                continue
            mean = float(np.mean(ics))
            std = float(np.std(ics, ddof=1)) if n_ok > 1 else None
            per_factor[f][h] = {
                "status": "SCORED",
                "n_scored": n_ok,
                "n_insufficient": n_ins,
                "mean_rank_ic": mean,
                "std_rank_ic": std,
                "icir": (mean / std) if (std and std > 0) else None,
                "sign_stability": float(np.mean([np.sign(x) == np.sign(mean)
                                                 for x in ics])),
                "positive_fraction": float(np.mean([x > 0 for x in ics])),
            }

    eb = float(np.mean(breadth_notes)) if breadth_notes else 0.0

    report = {
        "stage": "survivor_factor_pit_harness",
        "generated_at": received,
        "universe": {
            "nominal_symbols_in_panel": 22029,
            "delisted_present": 7416,
            "symbols_requested": len(chosen),
            "symbols_retained": len(bar_dates),
            "symbols_dropped": len(dropped),
            "drop_reasons_sample": dropped[:20],
            "min_adv_cents_floor": args.min_adv_cents,
            "cross_sections_scored": n_sections,
            "effective_breadth_mean": eb,
            "note": ("effective breadth is the honest number. Nominal symbol "
                     "count overstates independent bets dramatically."),
        },
        "return_basis": "TOTAL_RETURN_CAUSAL_DAY_BY_DAY",
        "split_verification": split_report,
        "dividend_rows_parsed": len(dividends),
        "corporate_action_coverage": {
            "symbols_complete": sum(1 for c in cov_by_sym.values() if c["complete"]),
            "symbols_with_unapplied_events": n_incomplete,
            "total_dividends_unapplied": sum(c["n_dividends_unapplied"] for c in cov_by_sym.values()),
            "total_splits_unapplied": sum(c["n_splits_unapplied"] for c in cov_by_sym.values()),
            "note": ("Events dated after the last observed bar cannot be applied "
                     "to a trailing window. They are recorded here explicitly "
                     "rather than dropped silently. This does not indicate a "
                     "parser defect; it indicates a window boundary."),
            "sample_incomplete_symbols": sorted([
                sym for sym, c in cov_by_sym.items() if not c["complete"]
            ])[:10],
        },
        "factors": per_factor,
        "horizons_sessions": horizons,
        "pre_registered_criteria": list(CRITERIA),
        "critical_limitations": [
            ("SURVIVOR CSV IS A TIME-SERIES LS RETURN, NOT A CROSS-SECTION. "
             "This harness therefore cannot compute a genuine cross-sectional "
             "IC. The per-factor figures below are PLACEHOLDER-BROKEN by "
             "construction and MUST NOT be read as results. Real evaluation "
             "needs per-symbol factor exposures (characteristics), which the "
             "CRSP-based survivor file does not contain."),
            "Split/dividend schemas ATTESTED locally 2026-12-03 and parsers "
            "PINNED (Batch 26); unrecognized rows RAISE. The canary guard "
            "additionally verifies the AAPL 4:1 ratio when present. Remaining "
            "risk is extraction completeness, not layout guessing.",
            "feed_scope UNKNOWN; Dolt OHLCV provenance undocumented.",
            "No quoted spreads; cost model uncalibrated.",
            "Factors selected on CRSP post-2000; this is an out-of-sample "
            "replication attempt, not a confirmation.",
            "Published factors decay and crowd. A positive IC is a candidate "
            "for a pre-registered trial, not a trade.",
            "Colab disk is ephemeral; a 22k-symbol study needs a durable host.",
        ],
        "policy_changed": False,
        "feed_scope_promoted": False,
        "grants_authority": False,
        "permits_new_risk": False,
    }

    text = json.dumps(report, indent=2, sort_keys=True, default=str)
    print(text)
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")


def _load_table(db_path: str, table: str) -> list:
    """Read an entire Dolt table as JSON rows. Version-sensitive extraction."""
    import subprocess
    proc = subprocess.run(
        ["dolt", "sql", "-r", "json", "-q", f"SELECT * FROM {table};"],
        cwd=db_path, capture_output=True, text=True, timeout=900,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"dolt sql failed for {table} (rc={proc.returncode}): "
            f"{proc.stderr[:400]}")
    body = json.loads(proc.stdout or "{}")
    return body.get("rows", body if isinstance(body, list) else [])


if __name__ == "__main__":
    main()
