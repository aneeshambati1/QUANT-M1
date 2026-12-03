#!/usr/bin/env python3
"""Paper soak runner on MEASURED Dolt data. Opt-in, paper-only, gates intact.

WHAT THIS DOES
  Builds MarketState from genuinely MEASURED liquidity and data age (via
  data.liquidity_state) instead of passing None, so R2_DATA_UNKNOWN can clear
  honestly. Runs the EXISTING paper session driver with the EXISTING cost-aware
  allocator and the EXISTING Risk Kernel. No policy edit, no research_mode
  override, no fabricated inputs.

EFFICIENCY
  Each symbol is extracted from Dolt ONCE. Per-day measurements slice the
  in-memory rows strictly at the information cutoff, so causality is preserved
  without spawning a subprocess per symbol per day.

TIMESTAMP ALIGNMENT
  The measurement cutoff is derived from the LAST AVAILABLE BAR's session close,
  not the panel date. Dolt may lag the panel by one or more sessions; using the
  panel date as cutoff would produce "no_bars_available_at_cutoff" when the
  latest bar predates the info date. MarketState.as_of matches the latest
  measurable bar so all inputs are consistent.

WHAT THIS DOES NOT DO
  - Does NOT grant authority. Trackers still start in probation; earning
    authority requires matured paired outcomes with confirmed fills.
  - Does NOT enable sleeve observations. That remains a signed governance step.
  - Does NOT promote feed_scope. Dolt provenance is undocumented -> UNKNOWN.
  - Does NOT claim profitability. A short soak has negligible statistical power.

DRIVER FIXES (owner-approved, additive; cycle.py / paper_loop.py byte-identical)
  F5  cost_bps is bound into the injected allocator via functools.partial so the
      optimizer assumption and the execution charge move together with --cost-bps.
  F7  model_signals are passed as 1D arrays in sorted-symbol order (not dicts),
      removing the latent dict->TypeError trap that would surface once authority
      is positive. Pre-signature the authority gate precedes blending, so OFF-path
      output is unchanged.
  F3  explicit symbol-identity verification against sorted(prices.keys()).
  Opt-in --hierarchical routes through orchestrator.hierarchical_session (F2
      Option 1). Default OFF reproduces evidence/paper_soak_v1.json exactly.

PRE-REGISTERED SUCCESS CRITERIA (operational, NOT P&L)
  1. zero accounting-conservation violations
  2. zero unresolved execution divergence
  3. complete decision -> order -> fill -> maturity audit trail
  4. restart/replay correctness
  5. every blocked day carries an explicit rule id

REQUIRES a local dolt clone. Colab disk is ephemeral; use a durable host for a
multi-month soak.

RESEARCH / PAPER ONLY. No live capital routing.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from datetime import datetime, timezone
from functools import partial

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quant_m1.system import build
from quant_m1.universe import etf_instruments
from quant_m1.meta.state import MarketState
from quant_m1.meta.contribution import ContributionTracker
from quant_m1.meta.maturity import MaturityQueue
from quant_m1.allocate.cost_aware import cost_aware_allocator
from quant_m1.orchestrator.paper_loop import run_paper_session
from quant_m1.orchestrator.hierarchical_session import HierarchicalSessionAllocator
from quant_m1.portfolio.covariance import ledoit_wolf_constant_correlation
from quant_m1.portfolio.reserve import ReservePolicy
from quant_m1.data.adapters.dolt_equities import load_dolt_rows, dolt_bars
from quant_m1.data.risk_inputs import measure_risk_inputs
from quant_m1.data.liquidity_state import derive_liquidity_state, DAILY_TAU_SECS

TRADING_DAYS = 252
CRITERIA = (
    "zero accounting-conservation violations",
    "zero unresolved execution divergence",
    "complete decision->order->fill->maturity audit trail",
    "restart/replay correctness",
    "every blocked day carries an explicit rule id",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def load_all_rows(symbols, start, end, *, db_path):
    """One extraction per symbol. Returns {symbol: (dates, rows)} sorted asc."""
    out = {}
    for s in symbols:
        rows = load_dolt_rows(s, start, end, db_path=db_path)
        rows = sorted(rows, key=lambda r: str(r["date"])[:10])
        dates = [str(r["date"])[:10] for r in rows]
        out[s] = (dates, rows)
    return out


def build_close_panel(bundle):
    """Close panel from RAW Dolt prices. Signals using this are PRICE returns.

    Dividend/split adjustment is deliberately NOT applied here; total-return
    construction is a separate, point-in-time task. Recorded as a limitation.
    """
    series = {}
    for s, (dates, rows) in bundle.items():
        idx = pd.DatetimeIndex([pd.Timestamp(d) for d in dates]).tz_localize("UTC")
        series[s] = pd.Series([float(r["close"]) for r in rows], index=idx)
    panel = pd.DataFrame(series).sort_index()
    if panel.empty:
        raise ValueError("empty panel from dolt")
    return panel[sorted(panel.columns)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-path", default="/content/stocks")
    ap.add_argument("--symbols", default="SPY,QQQ,IWM,EFA,EEM,TLT,IEF,GLD,USO,UUP")
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2026-12-02")
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--cash", type=int, default=10_000_000)
    ap.add_argument("--cov-window", type=int, default=63)
    ap.add_argument("--cost-bps", type=int, default=5)
    ap.add_argument("--min-trade-bps", type=int, default=5)
    ap.add_argument("--band-frac", type=float, default=0.25)
    ap.add_argument("--risk-aversion", type=float, default=2.0)
    ap.add_argument("--order-notional-cents", type=int, default=100_000)
    ap.add_argument("--max-participation-frac", type=float, default=0.01)
    ap.add_argument("--tau-data-secs", type=int, default=DAILY_TAU_SECS)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--hierarchical", action="store_true",
                    help="Opt-in hierarchical Core/Tactical/Reserve path (default OFF).")
    ap.add_argument("--core-weights", default=None,
                    help="Comma-separated Core policy weights aligned to sorted symbols. "
                         "Required for --hierarchical; absent -> fail closed to cash.")
    ap.add_argument("--reserve-floor-frac", type=float, default=0.0)
    args = ap.parse_args()

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    print(f"extracting {len(symbols)} symbols from dolt (one query each)...",
          flush=True)
    bundle = load_all_rows(symbols, args.start, args.end, db_path=args.db_path)
    panel = build_close_panel(bundle)
    n_assets = len(panel.columns)
    syms = list(panel.columns)
    min_history = max(args.cov_window + 1, 22)
    if len(panel) < min_history + 1:
        raise ValueError(f"panel too short: {len(panel)} < {min_history+1}")
    start_idx = max(len(panel) - args.days, min_history)
    print(f"panel {len(panel)} sessions; simulating {len(panel)-start_idx}", flush=True)

    core_weights = None
    if args.core_weights is not None:
        core_weights = np.array([float(x) for x in args.core_weights.split(",")], dtype=float)
        if core_weights.size != n_assets:
            raise ValueError("--core-weights length must equal number of sorted symbols")

    workdir = args.workdir or tempfile.mkdtemp(prefix="quant_soak_")
    os.makedirs(workdir, exist_ok=True)

    first = panel.iloc[start_idx]
    if first.isna().any() or (first <= 0).any():
        raise ValueError("invalid first-day prices")
    first_prices = {s: int(round(first[s] * 100)) for s in syms}

    sx = build(workdir, cash=args.cash, positions={}, marks=first_prices,
               instruments=etf_instruments(syms))
    cfg, ledger = sx["cfg"], sx["ledger"]
    if ledger.state.nav() != args.cash:
        raise ValueError("starting NAV mismatch")

    trackers = {
        m: ContributionTracker(half_life_obs=60.0, kappa=1.0,
                               probation_obs=30, horizon_days=1)
        for m in ("momentum_21", "reversal_5")
    }
    store = os.path.join(workdir, "outcomes.json")
    queue = MaturityQueue.load(store)

    received = _now()
    rows, skipped = [], 0
    conservation_violations = 0
    divergence_days = 0
    blocked_without_rule = 0
    hier_refusals: list[dict] = []

    for i in range(start_idx, len(panel)):
        exec_date = panel.index[i]
        info_date = panel.index[i - 1]
        row = panel.iloc[i]
        if row.isna().any() or (row <= 0).any():
            skipped += 1
            continue
        prices = {s: int(round(row[s] * 100)) for s in syms}

        rets = panel.iloc[i - args.cov_window:i].pct_change(fill_method=None).dropna().values
        if len(rets) < 2:
            skipped += 1
            continue
        cov, shrink = ledoit_wolf_constant_correlation(rets)
        corr = np.corrcoef(rets, rowvar=False)
        avg_corr = float(corr[~np.eye(n_assets, dtype=bool)].mean()) if n_assets > 1 else 0.0
        vol_ann = float(rets.mean(axis=1).std(ddof=1) * math.sqrt(TRADING_DAYS))

        # MEASURED risk inputs. Cutoff is the LAST AVAILABLE BAR's session
        # close, not the panel date. Dolt may lag the panel by one or more
        # sessions; using the panel date as cutoff produces
        # "no_bars_available_at_cutoff" when the latest bar predates the info
        # date. MarketState.as_of matches the latest measurable bar so all
        # inputs are consistent.
        cutoff_day = str(info_date.date())
        measurements = {}
        for s in syms:
            dates, allrows = bundle[s]
            k = sum(1 for d in dates if d <= cutoff_day)
            if k < 20:
                continue
            try:
                slice_rows = allrows[:k]
                # received_at MUST be <= the decision cutoff so known_at does
                # not exceed it. Use the last row's date as a conservative
                # receipt time at exchange close, not wall-clock now.
                last_date = str(slice_rows[-1]["date"])[:10]
                safe_received = pd.Timestamp(last_date).tz_localize(
                    "America/New_York").tz_convert("UTC").isoformat()
                bars = dolt_bars(s, slice_rows, received_at=safe_received)
                if not bars:
                    continue
                last_ts = max(b.ts for b in bars)
                measurements[s] = measure_risk_inputs(
                    bars, s, last_ts, lag_basis="NOT_OBSERVED",
                    min_sessions=19)
            except Exception:
                continue

        # Derive the honest measurement cutoff from actual data, not the panel.
        meas_cut = max(
            (m.provenance["latest_session_close_ts"]
             for m in measurements.values() if m.measurement_valid),
            default=None,
        )
        if meas_cut is None:
            skipped += 1
            continue

        liq = derive_liquidity_state(
            measurements,
            order_notional_cents=args.order_notional_cents,
            max_participation_frac=args.max_participation_frac,
            tau_data_secs=args.tau_data_secs,
        )

        nav_prev = ledger.state.nav()
        peak = max(ledger.state.peak_nav, nav_prev)
        dd_bps = 0 if peak <= 0 else (peak - nav_prev) * 10_000 // peak

        ms = MarketState(
            as_of=meas_cut, avg_corr=avg_corr, vol_ann=vol_ann,
            liquidity_score=liq.liquidity_score,
            data_age_secs=liq.data_age_secs,
            tau_data_secs=liq.tau_data_secs,
            model_disagreement=None, n_assets=n_assets,
            drawdown_bps=dd_bps,
            drawdown_trigger_bps=cfg.mandate.drawdown_trigger_bps,
        )

        mom = panel[syms].iloc[i - 21:i].pct_change(fill_method=None).sum()
        rev = -panel[syms].iloc[i - 5:i].pct_change(fill_method=None).sum()
        # F7: arrays in sorted-symbol order (syms is sorted), never dicts.
        mom_vec = mom.reindex(syms).to_numpy(dtype=float)
        rev_vec = rev.reindex(syms).to_numpy(dtype=float)
        forecast = {
            "model_signals": {"momentum_21": mom_vec, "reversal_5": rev_vec},
            "cov": cov, "risk_aversion": args.risk_aversion, "horizon_days": 1,
            "current_weights": np.zeros(n_assets),
            "band_frac": args.band_frac,
        }

        # F3: explicit symbol-identity verification (never length-only).
        if sorted(prices.keys()) != syms:
            raise ValueError("soak symbol order does not match sorted price universe")

        # F5: bind cost_bps into the injected allocator so the optimizer
        # assumption and the execution charge move together with --cost-bps.
        if args.hierarchical:
            allocator = HierarchicalSessionAllocator(
                symbols=syms,
                core_weights=core_weights,
                cost_bps=args.cost_bps,
                reserve_policy=ReservePolicy(floor_frac=args.reserve_floor_frac),
                total_cash_cents=ledger.state.cash_settled + ledger.state.receivable_total(),
                unsettled_cents=ledger.state.receivable_total(),
                proposals=(),
                estimates=None,
            )
        else:
            allocator = partial(cost_aware_allocator, cost_bps=args.cost_bps)

        sr = run_paper_session(
            sx, ms, trackers, forecast,
            new_trade_date=ledger.state.trade_date + 1,
            new_mark_wall=int(exec_date.timestamp()) + 1,
            new_marks=prices,
            allocator=allocator,
            min_trade_bps=args.min_trade_bps, cost_bps=args.cost_bps,
            outcome_queue=queue, outcome_store_path=store,
            execution_as_of=exec_date.isoformat(),
            execution_price_source="next_session_close_proxy",
        )
        rep = sr.step

        if args.hierarchical:
            for r in allocator.refusals:
                hier_refusals.append({"date": str(exec_date.date()),
                                      "rule_id": r.rule_id, "detail": r.detail})

        nav_now = ledger.state.nav()
        recomputed = (ledger.state.cash_settled + ledger.state.receivable_total()
                      + sum(q * prices[s] for s, q in ledger.state.positions.items() if q))
        if nav_now != recomputed:
            conservation_violations += 1
        if getattr(rep, "execution_divergent", False):
            divergence_days += 1
        if rep.blocked and not rep.note:
            blocked_without_rule += 1

        rows.append({
            "date": exec_date, "information_date": info_date,
            "measurement_cutoff": meas_cut,
            "nav_cents": nav_now,
            "liquidity_score": liq.liquidity_score,
            "n_usable": liq.n_usable, "n_symbols": liq.n_symbols,
            "data_age_secs": liq.data_age_secs,
            "tau_data_secs": liq.tau_data_secs,
            "data_unknown": ms.data_unknown, "data_stale": ms.data_stale,
            "avg_corr": avg_corr, "vol_ann": vol_ann,
            "permits_new_risk": rep.permits_new_risk,
            "intents_submitted": rep.intents_submitted,
            "filled_orders": rep.filled_orders,
            "blocked": rep.blocked, "note": rep.note,
        })

    daily = pd.DataFrame(rows).set_index("date")
    if daily.empty:
        raise ValueError("no valid soak days")
    daily.to_csv(os.path.join(workdir, "daily.csv"))

    report = {
        "stage": "paper_soak_measured_inputs",
        "source": "dolt:post-no-preference",
        "period": [str(daily.index[0].date()), str(daily.index[-1].date())],
        "days": len(daily), "skipped_days": skipped,
        "starting_nav_cents": args.cash,
        "ending_nav_cents": int(daily["nav_cents"].iloc[-1]),
        "intents_submitted_total": int(daily["intents_submitted"].sum()),
        "policy_blocked_days": int((~daily["permits_new_risk"]).sum()),
        "data_unknown_days": int(daily["data_unknown"].sum()),
        "data_stale_days": int(daily["data_stale"].sum()),
        "mean_liquidity_score": float(daily["liquidity_score"].mean()),
        "pre_registered_criteria": list(CRITERIA),
        "criteria_results": {
            "accounting_conservation_violations": conservation_violations,
            "execution_divergence_days": divergence_days,
            "blocked_days_without_rule": blocked_without_rule,
        },
        "tracker_snapshots": {k: v.snapshot() for k, v in trackers.items()},
        "outcomes_pending": queue.pending_count(),
        "outcomes_matured": queue.matured_count(),
        "limitations": [
            "PRICE returns only; dividend/split adjustment NOT applied.",
            "feed_scope UNKNOWN; Dolt price/volume provenance undocumented.",
            "No quoted spreads; Corwin-Schultz remains a PROXY.",
            "Execution uses next-session close proxy, not next-open fills.",
            "Short window has negligible statistical power for edge.",
            "Sleeve observations remain DISABLED pending signed activation.",
            "Colab disk is ephemeral; a multi-month soak needs a durable host.",
        ],
        "workdir": workdir,
        "policy_changed": False,
        "feed_scope_promoted": False,
        "grants_authority": False,
    }
    if args.hierarchical:
        report["hierarchical"] = {
            "enabled": True,
            "core_weights_declared": core_weights is not None,
            "refusals": hier_refusals,
            "note": "Reachable-but-dormant pre-signature: the frozen authority gate "
                    "in cycle.py precedes the allocator injection point. No trades "
                    "is the honest outcome, not a gap.",
        }
        report["limitations"] = report["limitations"] + [
            "Hierarchical path opt-in; Tactical dormant until sleeve activation is signed.",
            "cost_bridge estimates not constructed from proxy spreads in this driver "
            "(measured spreads are a DATA gap); risk-adding cost vectors would refuse.",
        ]
    text = json.dumps(report, indent=2, sort_keys=True, default=str)
    print(text)
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
