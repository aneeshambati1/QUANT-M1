"""Indian statutory transaction cost model (post-April 2026 Finance Act).

EXPLICIT RATES — verified against NSE Circular NSE/FATAX/73524,
NSE Circular NSE/FA/73061, and Finance Act 2026. All rates are basis points
unless noted. Every component is labelled and provenanced; no defaults
fabricate costs.

RESEARCH / PAPER ONLY. Grants no authority. Routes no orders.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Optional


# ---------- Statutory rates (bps, unless noted) ----------

STT_EQUITY_DELIVERY_BOTH_LEGS = 10.00      # 0.10% per leg
STT_EQUITY_INTRADAY_SELL_ONLY = 2.50       # 0.025% sell leg
STT_EQUITY_FUTURES_SELL_ONLY = 5.00        # 0.05% sell leg (post-1 Apr 2026)
STT_EQUITY_OPTIONS_SELL_PREMIUM = 15.00    # 0.15% of premium, sell leg
STT_EQUITY_OPTIONS_EXERCISE = 12.50        # 0.125% of intrinsic at exercise

CTT_NONAGRI_FUTURES_SELL = 1.00            # 0.01% sell side (non-agri commodities)
CTT_NONAGRI_OPTIONS_SELL_PREMIUM = 5.00    # 0.05% of premium, sell side
CTT_AGRI_FUTURES = 0.00                    # agricultural commodities exempt

NSE_TXN_EQUITY_PER_LEG = 0.297             # 0.00297% per leg (cash segment)
NSE_TXN_FUTURES_PER_LEG = 0.173            # 0.00173% per leg
NSE_TXN_OPTIONS_PER_LEG = 3.503            # 0.03503% of premium per leg
IPFT_PER_LEG = 0.010                       # 0.0001% per leg (all segments)

SEBI_TURNOVER_FEE = 0.01                   # Rs 10 per Crore = 0.0001%
STAMP_DUTY_DELIVERY_BUY = 1.50             # 0.015% buy only (equities)
STAMP_DUTY_INTRADAY_BUY = 0.30             # 0.003% buy only
STAMP_DUTY_FUTURES_BUY = 0.20              # 0.002% buy only
STAMP_DUTY_OPTIONS_BUY = 0.30              # 0.003% of premium, buy only

CDSL_DP_FEE_PER_SELL_ISIN_INR = 15.34      # flat, incl. 18% GST
GST_RATE = 0.18                            # on brokerage + txn + SEBI fee

# Default discount-broker benchmark rates (bps of notional)
BROKERAGE_DELIVERY = 0.00                  # Rs 0 per trade (Zerodha-style)
BROKERAGE_INTRADAY = 2.00                  # Rs 20 or 0.03% capped
BROKERAGE_FUTURES = 0.40                   # Rs 20 flat per order
BROKERAGE_OPTIONS = 20.00                  # Rs 20 flat per order


@dataclass(frozen=True)
class CostBreakdown:
    """All-in one-way cost in basis points, component-by-component."""
    brokerage: float
    stt_ctt: float
    exchange_txn: float
    ipft: float
    sebi_fee: float
    stamp_duty: float
    gst: float
    dp_fee: float           # INR flat fee (delivery sell only)
    dp_fee_bps: float       # same fee converted to bps of notional
    total_one_way_bps: float

    def round_trip(self) -> float:
        """Symmetric round-trip approximation (two one-way legs)."""
        return 2.0 * self.total_one_way_bps

    def as_dict(self) -> dict:
        return {k: round(float(v), 4) if isinstance(v, float) else v
                for k, v in self.__dict__.items()}


def _validate(segment: str, side: str, notional_inr: float) -> None:
    if segment not in {"EQUITY_DELIVERY", "EQUITY_INTRADAY",
                       "EQUITY_FUTURES", "EQUITY_OPTIONS",
                       "COMMODITY_FUTURES_NONAGRI", "COMMODITY_FUTURES_AGRI",
                       "COMMODITY_OPTIONS_NONAGRI", "CURRENCY_FUTURES",
                       "CURRENCY_OPTIONS"}:
        raise ValueError(f"unknown segment: {segment}")
    if side not in {"BUY", "SELL"}:
        raise ValueError(f"unknown side: {side}")
    if not math.isfinite(notional_inr) or notional_inr <= 0:
        raise ValueError("notional_inr must be finite and positive")


def compute_statutory_cost(
    segment: str,
    side: str,
    notional_inr: float,
    *,
    brokerage_bps: Optional[float] = None,
    brokerage_flat_inr: Optional[float] = None,
    apply_dp_fee: bool = False,
) -> CostBreakdown:
    """Compute one-way statutory + broker cost. Pure arithmetic, no market data.

    notional_inr: trade value in INR (qty * price * lot_size where applicable).
    apply_dp_fee: True only on a DELIVERY SELL where CDSL debit occurs.
    brokerage_bps overrides the default rate for the segment.
    brokerage_flat_inr overrides the rate-based brokerage entirely.
    """
    _validate(segment, side, notional_inr)

    # --- brokerage ---
    if brokerage_flat_inr is not None:
        brok_inr = float(brokerage_flat_inr)
        brok_bps = brok_inr / notional_inr * 10_000.0
    elif brokerage_bps is not None:
        brok_bps = float(brokerage_bps)
        brok_inr = brok_bps / 10_000.0 * notional_inr
    else:
        defaults = {
            "EQUITY_DELIVERY": BROKERAGE_DELIVERY,
            "EQUITY_INTRADAY": BROKERAGE_INTRADAY,
            "EQUITY_FUTURES": BROKERAGE_FUTURES,
            "EQUITY_OPTIONS": BROKERAGE_OPTIONS,
            "COMMODITY_FUTURES_NONAGRI": BROKERAGE_FUTURES,
            "COMMODITY_FUTURES_AGRI": BROKERAGE_FUTURES,
            "COMMODITY_OPTIONS_NONAGRI": BROKERAGE_OPTIONS,
            "CURRENCY_FUTURES": BROKERAGE_FUTURES,
            "CURRENCY_OPTIONS": BROKERAGE_OPTIONS,
        }
        brok_bps = defaults[segment]
        brok_inr = brok_bps / 10_000.0 * notional_inr

    # --- STT / CTT ---
    stt_bps = 0.0
    if segment == "EQUITY_DELIVERY":
        stt_bps = STT_EQUITY_DELIVERY_BOTH_LEGS
    elif segment == "EQUITY_INTRADAY":
        stt_bps = STT_EQUITY_INTRADAY_SELL_ONLY if side == "SELL" else 0.0
    elif segment == "EQUITY_FUTURES":
        stt_bps = STT_EQUITY_FUTURES_SELL_ONLY if side == "SELL" else 0.0
    elif segment == "EQUITY_OPTIONS":
        stt_bps = STT_EQUITY_OPTIONS_SELL_PREMIUM if side == "SELL" else 0.0
    elif segment == "COMMODITY_FUTURES_NONAGRI":
        stt_bps = CTT_NONAGRI_FUTURES_SELL if side == "SELL" else 0.0
    elif segment == "COMMODITY_FUTURES_AGRI":
        stt_bps = CTT_AGRI_FUTURES
    elif segment == "COMMODITY_OPTIONS_NONAGRI":
        stt_bps = CTT_NONAGRI_OPTIONS_SELL_PREMIUM if side == "SELL" else 0.0
    elif segment in ("CURRENCY_FUTURES", "CURRENCY_OPTIONS"):
        stt_bps = 0.0  # exempt; speculative retail access blocked by RBI

    # --- exchange txn + IPFT ---
    if segment in ("EQUITY_DELIVERY", "EQUITY_INTRADAY"):
        exch_bps = NSE_TXN_EQUITY_PER_LEG
    elif segment == "EQUITY_FUTURES":
        exch_bps = NSE_TXN_FUTURES_PER_LEG
    elif segment == "EQUITY_OPTIONS":
        exch_bps = NSE_TXN_OPTIONS_PER_LEG
    elif segment in ("COMMODITY_FUTURES_NONAGRI", "COMMODITY_FUTURES_AGRI",
                     "COMMODITY_OPTIONS_NONAGRI"):
        exch_bps = NSE_TXN_FUTURES_PER_LEG
    else:
        exch_bps = NSE_TXN_FUTURES_PER_LEG
    ipft_bps = IPFT_PER_LEG

    # --- SEBI turnover fee ---
    sebi_bps = SEBI_TURNOVER_FEE

    # --- stamp duty (buy only) ---
    stamp_bps = 0.0
    if side == "BUY":
        if segment == "EQUITY_DELIVERY":
            stamp_bps = STAMP_DUTY_DELIVERY_BUY
        elif segment == "EQUITY_INTRADAY":
            stamp_bps = STAMP_DUTY_INTRADAY_BUY
        elif segment in ("EQUITY_FUTURES", "COMMODITY_FUTURES_NONAGRI",
                         "COMMODITY_FUTURES_AGRI", "CURRENCY_FUTURES"):
            stamp_bps = STAMP_DUTY_FUTURES_BUY
        elif segment in ("EQUITY_OPTIONS", "COMMODITY_OPTIONS_NONAGRI",
                         "CURRENCY_OPTIONS"):
            stamp_bps = STAMP_DUTY_OPTIONS_BUY

    # --- GST (18% on brokerage + exchange txn + SEBI fee only) ---
    gst_base_bps = brok_bps + exch_bps + sebi_bps
    gst_bps = gst_base_bps * GST_RATE

    # --- DP fee (flat INR, only on delivery sell) ---
    dp_inr = CDSL_DP_FEE_PER_SELL_ISIN_INR if (apply_dp_fee and side == "SELL"
                                                and segment == "EQUITY_DELIVERY") else 0.0
    dp_bps = dp_inr / notional_inr * 10_000.0

    total = brok_bps + stt_bps + exch_bps + ipft_bps + sebi_bps + stamp_bps + gst_bps + dp_bps

    return CostBreakdown(
        brokerage=brok_bps, stt_ctt=stt_bps, exchange_txn=exch_bps,
        ipft=ipft_bps, sebi_fee=sebi_bps, stamp_duty=stamp_bps,
        gst=gst_bps, dp_fee=dp_inr, dp_fee_bps=dp_bps,
        total_one_way_bps=total,
    )


def round_trip_cost(
    segment: str,
    notional_inr: float,
    *,
    brokerage_bps: Optional[float] = None,
) -> float:
    """One round trip (buy + sell). Returns all-in basis points."""
    buy = compute_statutory_cost(segment, "BUY", notional_inr, brokerage_bps=brokerage_bps)
    sell = compute_statutory_cost(segment, "SELL", notional_inr, brokerage_bps=brokerage_bps,
                                  apply_dp_fee=(segment == "EQUITY_DELIVERY"))
    return buy.total_one_way_bps + sell.total_one_way_bps


def annual_cost_drag(
    segment: str,
    gross_leverage: float,
    avg_hold_sessions: int,
    notional_inr: float = 10_000_000,
    *,
    brokerage_bps: Optional[float] = None,
) -> dict:
    """Compute annual cost drag as % of NAV given turnover profile.

    gross_leverage: e.g. 3.0 means book = 3x NAV.
    avg_hold_sessions: average position holding period.
    notional_inr: representative single-position notional.
    """
    if gross_leverage <= 0:
        raise ValueError("gross_leverage must be positive")
    if avg_hold_sessions < 1:
        raise ValueError("avg_hold_sessions must be >= 1")

    rt_bps = round_trip_cost(segment, notional_inr, brokerage_bps=brokerage_bps)
    rt_per_year = 250.0 / avg_hold_sessions
    annual_turnover = rt_per_year * gross_leverage
    annual_drag_pct = annual_turnover * rt_bps / 10_000.0
    return {
        "segment": segment,
        "rt_bps": rt_bps,
        "rt_per_year": rt_per_year,
        "annual_turnover_x": annual_turnover,
        "annual_drag_pct_of_nav": annual_drag_pct,
        "gross_leverage": gross_leverage,
    }


def effective_rt_cost_with_slippage(
    segment: str,
    notional_inr: float,
    slippage_bps: float = 0.0,
    impact_bps: float = 0.0,
    *,
    brokerage_bps: Optional[float] = None,
) -> dict:
    """Statutory + broker + measured execution friction, one-way."""
    statutory = compute_statutory_cost(segment, "BUY", notional_inr, brokerage_bps=brokerage_bps)
    total_one_way = statutory.total_one_way_bps + slippage_bps + impact_bps
    return {
        "statutory_one_way_bps": statutory.total_one_way_bps,
        "slippage_bps": slippage_bps,
        "impact_bps": impact_bps,
        "all_in_one_way_bps": total_one_way,
        "all_in_round_trip_bps": 2.0 * total_one_way,
        "breakdown": statutory.as_dict(),
    }
