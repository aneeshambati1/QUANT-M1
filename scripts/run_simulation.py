#!/usr/bin/env python3
"""Exploratory paper simulation. No alpha claim; Phase 2 SE remains disabled.

Causal convention:
- Decisions use information strictly through session i-1.
- MarketState.as_of is session i-1.
- Signals explicitly use as_of=i-1.
- The simulated execution/mark uses close[i], a next-session close proxy.
- close[i] becomes available for the next decision only after session i.

This is a daily-close research proxy, not a next-open execution simulation.
RESEARCH ONLY. No live order routing.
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
from quant_m1.meta.contribution import ContributionTracker
from quant_m1.allocate.cost_aware import cost_aware_allocator
from quant_m1.orchestrator.paper_loop import run_paper_step
from quant_m1.portfolio.covariance import ledoit_wolf_constant_correlation
from quant_m1.meta.selector import select_weights, renormalize_available
from quant_m1.integration.selector_executor import apply_selector_weights
from quant_m1.research.signals import momentum_signal, reversal_signal


MODEL_IDS = ["momentum_21", "reversal_5"]
AUTHORITY_NOTE = "No model has earned positive authority"
TRADING_DAYS = 252


def load_panel(path: str) -> pd.DataFrame:
    """Load and validate a close-price panel."""
    close = pd.read_csv(path, index_col=0, parse_dates=True)
    close = close[sorted(close.columns.tolist())]

    if close.index.tz is None:
        close.index = close.index.tz_localize("UTC")
    else:
        close.index = close.index.tz_convert("UTC")

    if close.index.has_duplicates:
        raise ValueError("panel contains duplicate timestamps")

    if not close.index.is_monotonic_increasing:
        close = close.sort_index()

    if close.empty:
        raise ValueError("panel is empty")

    if not close.index.is_monotonic_increasing:
        raise ValueError("panel timestamps must be increasing")

    return close


def _nav_cents(ledger, prices: dict) -> int:
    state = ledger.state
    return (
        state.cash_settled
        + state.receivable_total()
        + sum(
            q * prices[s]
            for s, q in state.positions.items()
            if q
        )
    )


def prospective_drawdown_bps(ledger, prices: dict) -> int:
    nav = _nav_cents(ledger, prices)
    peak = max(ledger.state.peak_nav, nav)

    if peak <= 0:
        return 0

    return (peak - nav) * 10_000 // peak


def current_weights(ledger, prices: dict, symbols: list) -> np.ndarray:
    nav = _nav_cents(ledger, prices)

    if nav <= 0:
        return np.zeros(len(symbols))

    weights = np.array(
        [
            ledger.state.positions.get(symbol, 0)
            * prices[symbol]
            / nav
            for symbol in symbols
        ],
        dtype=float,
    )

    weights = np.clip(weights, 0.0, None)

    if weights.sum() > 1.0:
        weights /= weights.sum()

    return weights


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
    adaptive_blend: float = 0.5,
) -> dict:
    if isinstance(cash, bool) or not isinstance(cash, int) or cash <= 0:
        raise ValueError("cash must be positive integer cents")

    if days < 1 or cov_window < 3:
        raise ValueError("days must be >=1 and cov_window >=3")

    if not 0.0 <= band_frac <= 1.0:
        raise ValueError("band_frac must be in [0, 1]")

    if cost_bps < 0 or min_trade_bps < 0:
        raise ValueError("basis-point parameters must be nonnegative")

    if not isinstance(panel, pd.DataFrame):
        raise TypeError("panel must be a pandas DataFrame")

    if panel.empty:
        raise ValueError("panel is empty")

    if panel.index.has_duplicates:
        raise ValueError("panel contains duplicate timestamps")

    if not panel.index.is_monotonic_increasing:
        panel = panel.sort_index()

    if panel.columns.has_duplicates:
        raise ValueError("panel contains duplicate symbols")

    if panel.isna().any().any():
        # Individual invalid simulation rows are skipped below, but the
        # panel's columns and index must still be structurally valid.
        pass

    symbols = sorted(panel.columns.tolist())

    if not symbols:
        raise ValueError("panel has no symbols")

    n_assets = len(symbols)
    min_history = max(cov_window + 1, 22)

    if len(panel) < min_history + 1:
        raise ValueError(
            f"panel too short: need >= {min_history + 1} rows"
        )

    start_idx = max(len(panel) - days, min_history)

    first_row = panel.iloc[start_idx]

    if first_row.isna().any() or (first_row <= 0).any():
        raise ValueError("invalid first simulation-day prices")

    first_prices = {
        s: int(round(first_row[s] * 100))
        for s in symbols
    }

    workdir = workdir or tempfile.mkdtemp(prefix="quant_sim_")
    os.makedirs(workdir, exist_ok=True)

    sx = build(
        workdir,
        cash=cash,
        positions={},
        marks=first_prices,
        instruments=etf_instruments(symbols),
    )

    cfg = sx["cfg"]
    ledger = sx["ledger"]

    if ledger.state.nav() != cash:
        raise ValueError("starting NAV differs from requested cash")

    trackers = {
        "momentum_21": ContributionTracker(
            half_life_obs=60.0,
            kappa=1.0,
            probation_obs=30,
            horizon_days=1,
        ),
        "reversal_5": ContributionTracker(
            half_life_obs=60.0,
            kappa=1.0,
            probation_obs=30,
            horizon_days=1,
        ),
    }

    rows = []
    skipped = 0
    cumulative_cost = 0
    cumulative_notional = 0
    authority_blocks = 0
    intents_total = 0

    # Initial decision prices are the previous session's close.
    prev_prices = {
        s: int(round(panel.iloc[start_idx - 1][s] * 100))
        for s in symbols
    }

    for i in range(start_idx, len(panel)):
        execution_date = panel.index[i]
        information_date = panel.index[i - 1]

        row = panel.iloc[i]

        if row.isna().any() or (row <= 0).any():
            skipped += 1
            continue

        # This session's close is the simulated execution/mark price.
        # It must not be used to construct this session's decision.
        prices = {
            s: int(round(row[s] * 100))
            for s in symbols
        }

        # All returns end at i-1. The slice excludes row i.
        returns = (
            panel.iloc[i - cov_window:i]
            .pct_change(fill_method=None)
            .dropna()
            .values
        )

        if len(returns) < 2:
            skipped += 1
            continue

        covariance, shrinkage = (
            ledoit_wolf_constant_correlation(returns)
        )

        correlation = np.corrcoef(returns, rowvar=False)

        if n_assets > 1:
            avg_corr = float(
                correlation[
                    ~np.eye(n_assets, dtype=bool)
                ].mean()
            )
        else:
            avg_corr = 0.0

        vol_ann = float(
            returns.mean(axis=1).std(ddof=1)
            * math.sqrt(TRADING_DAYS)
        )

        # Critical: MarketState.as_of is the information cutoff,
        # not the execution session.
        market_state = MarketState(
            as_of=information_date.isoformat(),
            avg_corr=avg_corr,
            vol_ann=vol_ann,
            liquidity_score=None,
            data_age_secs=None,
            model_disagreement=None,
            n_assets=n_assets,
            drawdown_bps=prospective_drawdown_bps(
                ledger,
                prev_prices,
            ),
            drawdown_trigger_bps=(
                cfg.mandate.drawdown_trigger_bps
            ),
        )

        # Critical: explicitly pass the last available information row.
        mom_sig = momentum_signal(
            panel,
            i,
            21,
            as_of=i - 1,
        )

        rev_sig = reversal_signal(
            panel,
            i,
            5,
            as_of=i - 1,
        )

        model_signals = {
            "momentum_21": mom_sig,
            "reversal_5": rev_sig,
        }

        selector_weights = select_weights(market_state)

        available = {
            "momentum": True,
            "reversal": True,
            "carry": False,
        }

        effective_family_weights = renormalize_available(
            selector_weights,
            available,
        )

        signal_families = {
            "momentum": ["momentum_21"],
            "reversal": ["reversal_5"],
        }

        signal_weights = apply_selector_weights(
            effective_family_weights,
            signal_families,
        )

        total_signal_weight = sum(signal_weights.values())

        if total_signal_weight > 0:
            signal_weights = {
                k: v / total_signal_weight
                for k, v in signal_weights.items()
            }
        else:
            signal_weights = {
                "momentum_21": 0.5,
                "reversal_5": 0.5,
            }

        forecast = {
            "model_signals": {
                k: v * signal_weights.get(k, 0.0)
                for k, v in model_signals.items()
            },
            "cov": covariance,
            "risk_aversion": risk_aversion,
            "horizon_days": 1,
            "current_weights": current_weights(
                ledger,
                prev_prices,
                symbols,
            ),
            "band_frac": band_frac,
        }

        def _attribution_fn(contribution: float) -> dict:
            return {
                k: contribution * weight
                for k, weight in signal_weights.items()
                if weight > 0
            }

        report = run_paper_step(
            sx,
            market_state,
            trackers,
            forecast,
            new_trade_date=ledger.state.trade_date + 1,
            new_mark_wall=int(execution_date.timestamp()) + 1,
            new_marks=prices,
            allocator=cost_aware_allocator,
            min_trade_bps=min_trade_bps,
            cost_bps=cost_bps,
            attribution=_attribution_fn,
        )

        nav = ledger.state.nav()

        cash_value = (
            ledger.state.cash_settled
            + ledger.state.receivable_total()
        )

        gross_value = sum(
            q * prices[s]
            for s, q in ledger.state.positions.items()
            if q
        )

        filled_cost = sum(
            order.filled_cost
            for order in ledger.state.working
        )

        filled_notional = sum(
            order.filled_notional
            for order in ledger.state.working
        )

        day_cost = filled_cost - cumulative_cost
        day_notional = filled_notional - cumulative_notional

        cumulative_cost = filled_cost
        cumulative_notional = filled_notional

        intents_total += report.intents_submitted

        if AUTHORITY_NOTE in report.note:
            authority_blocks += 1

        rows.append(
            {
                "date": execution_date,
                "information_date": information_date,
                "nav_cents": nav,
                "cash_frac": (
                    cash_value / nav if nav else 1.0
                ),
                "gross_frac": (
                    gross_value / nav if nav else 0.0
                ),
                "drawdown_bps": prospective_drawdown_bps(
                    ledger,
                    prices,
                ),
                "drawdown_trigger_bps": (
                    cfg.mandate.drawdown_trigger_bps
                ),
                "avg_corr": avg_corr,
                "vol_ann": vol_ann,
                "shrinkage": float(shrinkage),
                "intents_submitted": report.intents_submitted,
                "intents_rejected": report.intents_rejected,
                "filled_orders": report.filled_orders,
                "cost_cents": day_cost,
                "executed_notional_cents": day_notional,
                "blocked": report.blocked,
                "note": report.note,
            }
        )

        # Today's close becomes available only to the next iteration.
        prev_prices = prices

    daily = pd.DataFrame(rows).set_index("date")

    if daily.empty:
        raise ValueError("no valid simulation days")

    ending_nav = int(daily["nav_cents"].iloc[-1])

    first_close = panel.iloc[start_idx]
    last_close = panel.iloc[-1]

    buy_hold = last_close / first_close - 1.0

    benchmark = "SPY" if "SPY" in symbols else symbols[0]
    entry_cost = cost_bps / 10_000.0

    benchmark_gross = float(buy_hold[benchmark])
    benchmark_net = benchmark_gross - entry_cost

    baselines = {
        "cash": 0.0,
        "benchmark_symbol": benchmark,
        "benchmark_buy_hold_gross": benchmark_gross,
        "benchmark_buy_hold_net": benchmark_net,
        "equal_weight_gross": float(buy_hold.mean()),
        "equal_weight_net": (
            float(buy_hold.mean()) - entry_cost
        ),
    }

    if "SPY" in symbols:
        spy_gross = float(buy_hold["SPY"])
        baselines["spy_buy_hold_gross"] = spy_gross
        baselines["spy_buy_hold_net"] = (
            spy_gross - entry_cost
        )

    no_authority = not any(
        tracker.eligible
        for tracker in trackers.values()
    )

    no_trades = intents_total == 0

    summary = {
        "period": (
            str(daily.index[0].date()),
            str(daily.index[-1].date()),
        ),
        "days": len(daily),
        "skipped_days": skipped,
        "starting_nav_cents": cash,
        "ending_nav_cents": ending_nav,
        "net_return": ending_nav / cash - 1.0,
        "total_cost_cents": cumulative_cost,
        "total_executed_notional_cents": cumulative_notional,
        "total_turnover": cumulative_notional / cash,
        "max_drawdown_bps": int(
            daily["drawdown_bps"].max()
        ),
        "mean_cash_frac": float(
            daily["cash_frac"].mean()
        ),
        "mean_gross_frac": float(
            daily["gross_frac"].mean()
        ),
        "authority_blocks": authority_blocks,
        "intents_submitted_total": intents_total,
        "no_authority": no_authority,
        "no_trades": no_trades,
        "se_enabled": False,
        "baselines": baselines,
        "registered_symbols": symbols,
        "mandate_version": cfg.mandate.version,
        "config_digest": cfg.mandate.digest(),
        "model_ids": MODEL_IDS,
        "tracker_snapshots": {
            k: v.snapshot()
            for k, v in trackers.items()
        },
        "workdir": workdir,
        "allocator": "cost_aware_allocator",
        "execution_price_lag": "next_session_close_proxy",
        "decision_information_lag": "previous_close",
        "risk_policy_unknown": True,
    }

    daily.to_csv(os.path.join(workdir, "daily.csv"))

    return {
        "daily": daily,
        "summary": summary,
        "system": sx,
    }


def format_report(result: dict) -> str:
    summary = result["summary"]
    baselines = summary["baselines"]

    lines = [
        "=" * 64,
        "QUANT-M1 EXPLORATORY SIMULATION — RESEARCH ONLY",
        (
            f"Period: {summary['period'][0]} -> "
            f"{summary['period'][1]} "
            f"({summary['days']} days)"
        ),
        (
            f"Starting NAV: "
            f"${summary['starting_nav_cents'] / 100:,.2f}"
        ),
        (
            f"Ending NAV: "
            f"${summary['ending_nav_cents'] / 100:,.2f}"
        ),
        f"Net return: {summary['net_return']:.2%}",
        (
            f"Costs: "
            f"${summary['total_cost_cents'] / 100:,.2f}"
        ),
        f"Turnover: {summary['total_turnover']:.3f}x",
        (
            f"Max drawdown: "
            f"{summary['max_drawdown_bps']} bp"
        ),
        (
            f"Mean cash/gross: "
            f"{summary['mean_cash_frac']:.2%}/"
            f"{summary['mean_gross_frac']:.2%}"
        ),
        f"Intents: {summary['intents_submitted_total']}",
        (
            f"Authority-blocked days: "
            f"{summary['authority_blocks']}/"
            f"{summary['days']}"
        ),
        f"Allocator: {summary['allocator']}",
        (
            "Decision information cutoff: "
            f"{summary['decision_information_lag']}"
        ),
        (
            "Execution price: "
            f"{summary['execution_price_lag']}"
        ),
        "-" * 64,
        f"Cash baseline: {baselines['cash']:.2%}",
        (
            f"{baselines['benchmark_symbol']} buy-and-hold "
            f"gross/net: "
            f"{baselines['benchmark_buy_hold_gross']:.2%}/"
            f"{baselines['benchmark_buy_hold_net']:.2%}"
        ),
        (
            f"Equal-weight gross/net: "
            f"{baselines['equal_weight_gross']:.2%}/"
            f"{baselines['equal_weight_net']:.2%}"
        ),
        "-" * 64,
    ]

    if summary["no_authority"] and summary["no_trades"]:
        lines.extend(
            [
                "RESULT: NO AUTHORITY / NO TRADES",
                (
                    "Trackers received no valid earned authority "
                    "and remain in probation."
                ),
                (
                    "All-cash is fail-closed behavior, not a "
                    "performance or edge result."
                ),
            ]
        )
    elif summary["no_authority"]:
        lines.append(
            "RESULT: NO AUTHORITY — investigate submitted intents."
        )
    elif summary["no_trades"]:
        lines.append("RESULT: AUTHORITY PRESENT / NO TRADES.")
    else:
        lines.append(
            "TRADES OCCURRED — verify earned authority and "
            "Risk Kernel approval."
        )

    lines.extend(
        [
            "-" * 64,
            "Limitations:",
            "- Back-adjusted, non-PIT panel; no confirmatory alpha claim.",
            "- Momentum/reversal magnitudes are uncalibrated placeholders.",
            (
                "- Liquidity, ADV, beta, data age, and disagreement "
                "are UNKNOWN (None), not fabricated perfect values."
            ),
            (
                "- Execution uses close[i] as a next-session close "
                "proxy; it is not a next-open fill."
            ),
            (
                "- Phase 2 SE path remains disabled pending "
                "null-suite pass and owner approval."
            ),
            (
                "- Cost-aware allocator engaged; friction reduction "
                "is mechanical, not alpha."
            ),
            "=" * 64,
        ]
    )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--panel",
        default="evidence/panel_real_v1.csv",
    )
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--cash", type=int, default=10_000_000)
    parser.add_argument("--cov-window", type=int, default=63)
    parser.add_argument("--cost-bps", type=int, default=5)
    parser.add_argument("--min-trade-bps", type=int, default=5)
    parser.add_argument("--band-frac", type=float, default=0.25)

    args = parser.parse_args()

    panel = load_panel(args.panel)

    result = run_simulation(
        panel,
        days=args.days,
        cash=args.cash,
        cov_window=args.cov_window,
        cost_bps=args.cost_bps,
        min_trade_bps=args.min_trade_bps,
        band_frac=args.band_frac,
    )

    print(format_report(result))
    print(
        "Daily ledger: "
        f"{os.path.join(result['summary']['workdir'], 'daily.csv')}"
    )


if __name__ == "__main__":
    main()
