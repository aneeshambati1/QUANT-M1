#!/usr/bin/env python3
"""Exploratory paper simulation. No alpha claim; Phase 2 SE remains disabled.

Mission 03 corrections:
  - DECISION/EXECUTION TIMELINE: signals use information through i-1; current
    weights, selector, cycle, and new_marks use PREVIOUS CLOSE prices[i-1].
    The i-th close is the OUTCOME for next-day drawdown and attribution, never
    the price at which today's orders are assumed to execute.
  - RISK-POLICY INPUTS: liquidity_score=None (unknown offline); data_age_secs=0
    is honest for an offline panel; model_disagreement is the std of available
    model signals when >= 2 present, else None.
  - ADAPTIVE LEARNING: receives observations from both probation (paired
    virtual marginal) AND active (run_paper_session LOO) paths, tagged with
    prediction-time regime. Chronologically protected via adaptive state
    schema v2 (last_update_as_of).
  - Probation and active attribution remain separate estimators (explicit
    transition, not silently mixed).
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quant_m1.system import build
from quant_m1.universe import etf_instruments
from quant_m1.meta.state import MarketState
from quant_m1.meta.contribution import ContributionTracker, weights as meta_weights
from quant_m1.allocate.cost_aware import cost_aware_allocator
from quant_m1.orchestrator.paper_loop import run_paper_session, run_paper_step
from quant_m1.portfolio.covariance import ledoit_wolf_constant_correlation
from quant_m1.meta.selector import select_weights_with_survivors, renormalize_available
from quant_m1.integration.selector_executor import apply_selector_weights
from quant_m1.research.signals import momentum_signal, reversal_signal
from quant_m1.research.survivor_factors import factor_integration_report
from quant_m1.meta.probation import ProbationEvaluator, paired_virtual_books
from quant_m1.meta.adaptive import AdaptiveFamilyWeights

MODEL_ID = "mom_21d_h1"
REV_ID = "rev_5d_h1"
MODEL_IDS = [MODEL_ID, REV_ID]
AUTHORITY_NOTE = "No model has earned positive authority"
TRADING_DAYS = 252

def load_panel(path: str) -> pd.DataFrame:
    close = pd.read_csv(path, index_col=0, parse_dates=True)
    close = close[sorted(close.columns.tolist())]
    idx = pd.to_datetime(close.index, utc=True, errors="coerce")
    if idx.isna().any():
        raise ValueError("panel contains invalid timestamps")
    close.index = idx
    if close.index.has_duplicates:
        raise ValueError("panel contains duplicate timestamps")
    if not close.index.is_monotonic_increasing:
        close = close.sort_index()
    return close

def _load_survivors_safe(path: str | None) -> pd.DataFrame | None:
    if path is None:
        return None
    try:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        if df.empty:
            return None
        idx = pd.to_datetime(df.index, utc=True, errors="coerce")
        if idx.isna().any() or idx.has_duplicates:
            return None
        df.index = idx
        return df.sort_index()
    except Exception:
        return None

def _survivors_before(survivors: pd.DataFrame, date: pd.Timestamp) -> pd.DataFrame:
    return survivors[survivors.index < date]

def _nav_cents(ledger, prices: dict) -> int:
    state = ledger.state
    return (state.cash_settled + state.receivable_total()
            + sum(q * prices[s] for s, q in state.positions.items() if q))

def prospective_drawdown_bps(ledger, prices: dict) -> int:
    nav = _nav_cents(ledger, prices)
    peak = max(ledger.state.peak_nav, nav)
    return 0 if peak <= 0 else (peak - nav) * 10_000 // peak

def current_weights(ledger, prices: dict, symbols: list) -> np.ndarray:
    nav = _nav_cents(ledger, prices)
    if nav <= 0:
        return np.zeros(len(symbols))
    weights = np.array([ledger.state.positions.get(symbol, 0) * prices[symbol] / nav
                        for symbol in symbols])
    weights = np.clip(weights, 0.0, None)
    if weights.sum() > 1.0:
        weights /= weights.sum()
    return weights

def _model_disagreement(model_signals: dict) -> float | None:
    """Std of per-asset model signals across available models. Returns None
    when fewer than 2 models are available (unknown, not fabricated as 0)."""
    arrays = [np.asarray(v, dtype=float) for v in model_signals.values()]
    if len(arrays) < 2:
        return None
    if any(a.shape != arrays[0].shape for a in arrays):
        return None
    stacked = np.stack(arrays)
    return float(np.std(stacked, axis=0, ddof=0).mean())

def run_simulation(
    panel: pd.DataFrame,
    *,
    days: int = 60,
    cash: int = 10_000_000,
    cov_window: int = 63,
    cost_bps: int = 5,
    min_trade_bps: int = 5,
    band_frac: float = 0.25,
    risk_aversion: float = 2.0,
    workdir: str | None = None,
    survivor_path: str | None = None,
    blend_alpha: float = 0.5,
    evaluate_probation: bool = False,
    probe_coefficient: float = 0.05,
    adaptive_meta: bool = False,
    adaptive_blend: float = 0.5,
    adaptive_state_path: str | None = None,
) -> dict:
    if isinstance(cash, bool) or not isinstance(cash, int) or cash <= 0:
        raise ValueError("cash must be positive integer cents")
    if days < 1 or cov_window < 3:
        raise ValueError("days must be >=1 and cov_window >=3")
    if not 0.0 <= band_frac <= 1.0:
        raise ValueError("band_frac must be in [0, 1]")
    if cost_bps < 0 or min_trade_bps < 0:
        raise ValueError("basis-point parameters must be nonnegative")
    for name, val in (("blend_alpha", blend_alpha), ("adaptive_blend", adaptive_blend),
                      ("probe_coefficient", probe_coefficient)):
        if (isinstance(val, bool) or not isinstance(val, (int, float))
                or not math.isfinite(val) or not 0.0 <= val <= 1.0):
            raise ValueError(f"{name} must be finite and in [0, 1]")

    symbols = sorted(panel.columns.tolist())
    if not symbols:
        raise ValueError("panel has no symbols")
    n_assets = len(symbols)
    min_history = max(cov_window + 1, 22)
    if len(panel) < min_history + 2:  # +2 so i-1 and i are both valid
        raise ValueError(f"panel too short: need >= {min_history + 2} rows")

    start_idx = max(len(panel) - days, min_history + 1)
    first_row = panel.iloc[start_idx - 1]  # decision prices for first sim day
    if first_row.isna().any() or (first_row <= 0).any():
        raise ValueError("invalid first decision-day prices")
    first_prices = {s: int(round(first_row[s] * 100)) for s in symbols}

    workdir = workdir or tempfile.mkdtemp(prefix="quant_sim_")
    os.makedirs(workdir, exist_ok=True)
    sx = build(workdir, cash=cash, positions={}, marks=first_prices,
               instruments=etf_instruments(symbols))
    cfg, ledger = sx["cfg"], sx["ledger"]
    if ledger.state.nav() != cash:
        raise ValueError("starting NAV differs from requested cash")

    trackers = {
        MODEL_ID: ContributionTracker(half_life_obs=60.0, kappa=1.0,
                                      probation_obs=30, horizon_days=1),
        REV_ID: ContributionTracker(half_life_obs=60.0, kappa=1.0,
                                    probation_obs=30, horizon_days=1),
    }

    survivors = _load_survivors_safe(survivor_path)
    survivor_wiring = survivors is not None
    signal_families = {"momentum": [MODEL_ID], "reversal": [REV_ID]}
    availability = {"momentum": True, "reversal": True, "carry": False}

    evaluator = ProbationEvaluator() if evaluate_probation else None
    adaptive = None
    if adaptive_meta:
        if adaptive_state_path and os.path.exists(adaptive_state_path):
            # Load and verify chronological provenance against sim start.
            sim_start = panel.index[start_idx].to_pydatetime()
            adaptive = AdaptiveFamilyWeights.load(adaptive_state_path, as_of=sim_start)
        else:
            adaptive = AdaptiveFamilyWeights()

    rows = []
    skipped = 0
    cumulative_cost = 0
    cumulative_notional = 0
    authority_blocks = 0
    intents_total = 0
    session = 0
    probation_obs_recorded = 0
    active_obs_recorded = 0

    for i in range(start_idx, len(panel)):
        date = panel.index[i]
        row = panel.iloc[i]
        prev_row = panel.iloc[i - 1]  # decision and execution use previous close
        if row.isna().any() or (row <= 0).any() or prev_row.isna().any() or (prev_row <= 0).any():
            skipped += 1
            continue
        # Decision/execution prices = previous close (no same-day lookahead).
        decision_prices = {s: int(round(prev_row[s] * 100)) for s in symbols}
        # Outcome prices = current close (only for attribution and next-day drawdown).
        outcome_prices = {s: int(round(row[s] * 100)) for s in symbols}
        session += 1

        returns = panel.iloc[i - cov_window:i].pct_change(fill_method=None).dropna().values
        covariance, shrinkage = ledoit_wolf_constant_correlation(returns)
        correlation = np.corrcoef(returns, rowvar=False)
        avg_corr = float(correlation[~np.eye(n_assets, dtype=bool)].mean()) if n_assets > 1 else 0.0
        vol_ann = float(returns.mean(axis=1).std(ddof=1) * math.sqrt(TRADING_DAYS))

        # Drawdown computed against the decision prices, not today's close.
        drawdown = prospective_drawdown_bps(ledger, decision_prices)

        # Signals end at i-1 (already the decision horizon).
        mom_sig = momentum_signal(panel, i - 1, 21)
        rev_sig = reversal_signal(panel, i - 1, 5)
        model_signals = {MODEL_ID: mom_sig, REV_ID: rev_sig}

        disagreement = _model_disagreement(model_signals)

        market_state = MarketState(
            as_of=date.isoformat(), avg_corr=avg_corr, vol_ann=vol_ann,
            liquidity_score=None,  # unknown offline; not fabricated as 1.0
            data_age_secs=0,       # honest for offline panel
            model_disagreement=disagreement,  # None when < 2 models, not 0.0
            n_assets=n_assets, drawdown_bps=drawdown,
            drawdown_trigger_bps=cfg.mandate.drawdown_trigger_bps,
        )

        survivor_active = False
        report = None
        if survivor_wiring:
            hist = _survivors_before(survivors, date)
            survivor_active = bool(len(hist) > 0)
            if survivor_active:
                report = factor_integration_report(hist, regime=market_state.regime.value)

        family_weights = select_weights_with_survivors(market_state, report, blend_alpha)
        if adaptive is not None:
            aw = adaptive.family_weights(market_state.regime.value)
            family_weights = {f: (1.0 - adaptive_blend) * family_weights.get(f, 0.0)
                              + adaptive_blend * aw.get(f, 0.0) for f in family_weights}
            tot = sum(family_weights.values())
            if tot > 0:
                family_weights = {f: v / tot for f, v in family_weights.items()}
        eff_family = renormalize_available(family_weights, availability)
        selector_weights = apply_selector_weights(eff_family, signal_families)

        # current_weights uses decision_prices (previous close), NOT today's.
        forecast = {
            "model_signals": model_signals,
            "selector_weights": selector_weights,
            "cov": covariance,
            "risk_aversion": risk_aversion,
            "horizon_days": 1,
            "current_weights": current_weights(ledger, decision_prices, symbols),
            "band_frac": band_frac,
        }

        # Probation: score prior predictions (outcome now known), then record
        # new paired virtual books for still-probation models.
        if evaluator is not None:
            for obs in evaluator.evaluate(session, outcome_prices):
                m = obs["model"]
                if m in trackers:
                    trackers[m].update(obs["value"], horizon_days=1)
                    probation_obs_recorded += 1
                if adaptive is not None:
                    fam = "momentum" if m == MODEL_ID else "reversal"
                    adaptive.update_from_observation(obs["regime"], fam, obs["value"])

            cw = meta_weights(trackers, horizon_days=1)
            mu_base = np.zeros(n_assets)
            if any(v > 0.0 for v in cw.values()):
                try:
                    from quant_m1.orchestrator.cycle import _selector_effective_weights
                    from quant_m1.orchestrator.mapping import blend_signals
                    eff = _selector_effective_weights(cw, selector_weights, model_signals)
                    mu_base = blend_signals(eff, model_signals)
                except (ValueError, KeyError, TypeError):
                    mu_base = np.zeros(n_assets)
            for name, t in trackers.items():
                if not t.eligible and t.horizon_days == 1:
                    books = paired_virtual_books(
                        mu_base, model_signals[name], covariance,
                        pi=probe_coefficient, allocator=cost_aware_allocator,
                        risk_aversion=risk_aversion)
                    if books is not None:
                        wb, wc = books
                        evaluator.record(
                            model_id=name, session=session, horizon_days=1,
                            regime=market_state.regime.value,
                            baseline_weights=wb, candidate_weights=wc,
                            symbols=symbols, entry_marks=decision_prices, cost_bps=cost_bps)

        # Run the paper session. new_marks = decision_prices: execution proxy
        # at previous close (close-to-close, honest about no OHLC). The i-th
        # close is NOT used as an execution price.
        session_rep = run_paper_session(
            sx, market_state, trackers, forecast,
            new_trade_date=ledger.state.trade_date + 1,
            new_mark_wall=int(date.timestamp()) + 1,
            new_marks=decision_prices, allocator=cost_aware_allocator,
            min_trade_bps=min_trade_bps, cost_bps=cost_bps, attribute=True,
        )
        report_step = session_rep.step

        # ACTIVE attribution: feed LOO contributions to adaptive learning
        # (previously skipped once models became eligible).
        if adaptive is not None and session_rep.attributed:
            for m in session_rep.attributed:
                v = session_rep.contributions.get(m)
                if v is None or not math.isfinite(v):
                    continue
                fam = "momentum" if m == MODEL_ID else "reversal"
                adaptive.update_from_observation(market_state.regime.value, fam, v)
                active_obs_recorded += 1

        # Advance marks to the outcome (today's close) for next day's
        # decision-side state only. No positions were filled at this price.
        # (Ledger.advance_session is already called by run_paper_session for
        # the decision marks; we do NOT call it again with outcome marks.)

        nav = ledger.state.nav()
        cash_value = ledger.state.cash_settled + ledger.state.receivable_total()
        gross_value = sum(q * decision_prices[s] for s, q in ledger.state.positions.items() if q)
        filled_cost = sum(order.filled_cost for order in ledger.state.working)
        filled_notional = sum(order.filled_notional for order in ledger.state.working)
        day_cost = filled_cost - cumulative_cost
        day_notional = filled_notional - cumulative_notional
        cumulative_cost, cumulative_notional = filled_cost, filled_notional

        intents_total += report_step.intents_submitted
        if AUTHORITY_NOTE in report_step.note:
            authority_blocks += 1

        rows.append({
            "date": date, "nav_cents": nav,
            "cash_frac": cash_value / nav if nav else 1.0,
            "gross_frac": gross_value / nav if nav else 0.0,
            "drawdown_bps": drawdown,
            "drawdown_trigger_bps": cfg.mandate.drawdown_trigger_bps,
            "avg_corr": avg_corr, "vol_ann": vol_ann,
            "shrinkage": float(shrinkage),
            "intents_submitted": report_step.intents_submitted,
            "intents_rejected": report_step.intents_rejected,
            "filled_orders": report_step.filled_orders,
            "cost_cents": day_cost,
            "executed_notional_cents": day_notional,
            "blocked": report_step.blocked, "note": report_step.note,
            "selector_weights": dict(selector_weights),
            "survivor_active": survivor_active,
            "liquidity_score": None,
            "model_disagreement": disagreement,
            "executed_at": "prev_close",
        })

    daily = pd.DataFrame(rows).set_index("date")
    if daily.empty:
        raise ValueError("no valid simulation days")
    ending_nav = int(daily["nav_cents"].iloc[-1])

    if adaptive is not None and adaptive_state_path:
        # Record simulation end as_of for chronological protection.
        sim_end = daily.index[-1].to_pydatetime()
        adaptive.save(adaptive_state_path, as_of=sim_end)

    first_close = panel.iloc[start_idx]
    last_close = panel.iloc[-1]
    buy_hold = last_close / first_close - 1.0
    benchmark = "SPY" if "SPY" in symbols else symbols[0]
    entry_cost = cost_bps / 10_000.0
    benchmark_gross = float(buy_hold[benchmark])
    benchmark_net = benchmark_gross - entry_cost
    baselines = {
        "cash": 0.0, "benchmark_symbol": benchmark,
        "benchmark_buy_hold_gross": benchmark_gross, "benchmark_buy_hold_net": benchmark_net,
        "equal_weight_gross": float(buy_hold.mean()),
        "equal_weight_net": float(buy_hold.mean()) - entry_cost,
    }
    if "SPY" in symbols:
        spy_gross = float(buy_hold["SPY"])
        baselines["spy_buy_hold_gross"] = spy_gross
        baselines["spy_buy_hold_net"] = spy_gross - entry_cost

    no_authority = not any(t.eligible for t in trackers.values())
    no_trades = intents_total == 0

    summary = {
        "period": (str(daily.index[0].date()), str(daily.index[-1].date())),
        "days": len(daily), "skipped_days": skipped,
        "starting_nav_cents": cash, "ending_nav_cents": ending_nav,
        "net_return": ending_nav / cash - 1.0,
        "total_cost_cents": cumulative_cost,
        "total_executed_notional_cents": cumulative_notional,
        "total_turnover": cumulative_notional / cash,
        "max_drawdown_bps": int(daily["drawdown_bps"].max()),
        "mean_cash_frac": float(daily["cash_frac"].mean()),
        "mean_gross_frac": float(daily["gross_frac"].mean()),
        "authority_blocks": authority_blocks, "intents_submitted_total": intents_total,
        "no_authority": no_authority, "no_trades": no_trades, "se_enabled": False,
        "baselines": baselines, "registered_symbols": symbols,
        "mandate_version": cfg.mandate.version, "config_digest": cfg.mandate.digest(),
        "model_id": MODEL_ID, "model_ids": MODEL_IDS,
        "tracker_snapshot": trackers[MODEL_ID].snapshot(),
        "tracker_snapshots": {k: v.snapshot() for k, v in trackers.items()},
        "workdir": workdir, "allocator": "cost_aware_allocator",
        "survivor_wiring": survivor_wiring, "blend_alpha": float(blend_alpha),
        "evaluate_probation": bool(evaluate_probation),
        "adaptive_meta": bool(adaptive_meta),
        "adaptive_params": adaptive.parameter_count() if adaptive is not None else 0,
        "adaptive_state_scalars": adaptive.state_scalar_count() if adaptive is not None else 0,
        "probation_obs_recorded": probation_obs_recorded,
        "active_obs_recorded": active_obs_recorded,
        "executed_at": "prev_close",
        "risk_inputs": {
            "liquidity_score": "unknown (None)",
            "model_disagreement": "computed or None",
            "data_age_secs": "0 (honest for offline)",
        },
    }
    daily.to_csv(os.path.join(workdir, "daily.csv"))
    return {"daily": daily, "summary": summary, "system": sx}

def format_report(result: dict) -> str:
    s = result["summary"]
    b = s["baselines"]
    lines = [
        "=" * 64,
        "QUANT-M1 EXPLORATORY SIMULATION — RESEARCH ONLY",
        f"Period: {s['period'][0]} -> {s['period'][1]} ({s['days']} days)",
        f"Starting NAV: ${s['starting_nav_cents']/100:,.2f}",
        f"Ending NAV: ${s['ending_nav_cents']/100:,.2f}",
        f"Net return: {s['net_return']:.2%}",
        f"Costs: ${s['total_cost_cents']/100:,.2f}",
        f"Turnover: {s['total_turnover']:.3f}x",
        f"Max drawdown: {s['max_drawdown_bps']} bp",
        f"Mean cash/gross: {s['mean_cash_frac']:.2%}/{s['mean_gross_frac']:.2%}",
        f"Intents: {s['intents_submitted_total']}",
        f"Authority-blocked days: {s['authority_blocks']}/{s['days']}",
        f"Allocator: {s['allocator']}",
        f"Survivor wiring: {s['survivor_wiring']} (blend_alpha={s['blend_alpha']:.2f})",
        f"Executed at: {s['executed_at']} (no same-day lookahead)",
        f"Adaptive: probation_obs={s['probation_obs_recorded']}, "
        f"active_obs={s['active_obs_recorded']}",
        "-" * 64,
        f"Cash baseline: {b['cash']:.2%}",
        f"{b['benchmark_symbol']} buy-and-hold gross/net: "
        f"{b['benchmark_buy_hold_gross']:.2%}/{b['benchmark_buy_hold_net']:.2%}",
        f"Equal-weight gross/net: {b['equal_weight_gross']:.2%}/{b['equal_weight_net']:.2%}",
        "-" * 64,
    ]
    if s["no_authority"] and s["no_trades"]:
        lines.extend([
            "RESULT: NO AUTHORITY / NO TRADES",
            "Trackers received no attribution observations and remain in probation.",
            "All-cash is fail-closed behavior, not a performance or edge result.",
        ])
    elif s["no_authority"]:
        lines.append("RESULT: NO AUTHORITY — investigate any submitted intents.")
    elif s["no_trades"]:
        lines.append("RESULT: AUTHORITY PRESENT / NO TRADES.")
    else:
        lines.append("TRADES OCCURRED — verify earned authority and Risk Kernel approval.")
    lines.extend([
        "-" * 64,
        "Limitations:",
        "- Back-adjusted, non-PIT panel; no confirmatory alpha claim.",
        "- Momentum/reversal magnitudes are uncalibrated placeholders.",
        "- Survivor factors are academic LS reference portfolios, not tradeable;",
        "  the 212-predictor battery is an external artifact, not reproduced here.",
        "- Liquidity, ADV, beta, and data age use assumptions.",
        "- Phase 2 SE path remains disabled pending null-suite pass and owner approval.",
        "- Cost-aware allocator engaged; friction reduction is mechanical, not alpha.",
        "- Probation and active attribution are separate estimators (explicit transition).",
        "=" * 64,
    ])
    return "\n".join(lines)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", default="evidence/panel_real_v1.csv")
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--cash", type=int, default=10_000_000)
    parser.add_argument("--cov-window", type=int, default=63)
    parser.add_argument("--cost-bps", type=int, default=5)
    parser.add_argument("--min-trade-bps", type=int, default=5)
    parser.add_argument("--band-frac", type=float, default=0.25)
    parser.add_argument("--survivor-path", default=None)
    parser.add_argument("--blend-alpha", type=float, default=0.5)
    parser.add_argument("--evaluate-probation", action="store_true")
    parser.add_argument("--probe-coefficient", type=float, default=0.05)
    parser.add_argument("--adaptive-meta", action="store_true")
    parser.add_argument("--adaptive-blend", type=float, default=0.5)
    parser.add_argument("--adaptive-state-path", default=None)
    args = parser.parse_args()

    panel = load_panel(args.panel)
    result = run_simulation(
        panel, days=args.days, cash=args.cash, cov_window=args.cov_window,
        cost_bps=args.cost_bps, min_trade_bps=args.min_trade_bps, band_frac=args.band_frac,
        survivor_path=args.survivor_path, blend_alpha=args.blend_alpha,
        evaluate_probation=args.evaluate_probation, probe_coefficient=args.probe_coefficient,
        adaptive_meta=args.adaptive_meta, adaptive_blend=args.adaptive_blend,
        adaptive_state_path=args.adaptive_state_path,
    )
    print(format_report(result))
    print(f"Daily ledger: {os.path.join(result['summary']['workdir'], 'daily.csv')}")

if __name__ == "__main__":
    main()
