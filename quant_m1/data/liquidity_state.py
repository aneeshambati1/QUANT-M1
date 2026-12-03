"""Derive MarketState liquidity/age inputs from MEASURED risk inputs.

PURPOSE
  The runner historically passed liquidity_score=None and data_age_secs=None
  because a close-only panel cannot measure them, which made
  MarketState.data_unknown True and blocked all new risk (R2_DATA_UNKNOWN).
  With measured OHLCV available, those inputs can now be supplied HONESTLY.

WHAT THIS IS NOT
  - NOT a universal liquidity score. We explicitly rejected fabricating one.
    The score here is a DECLARED POLICY MAPPING with stated units: the fraction
    of mandate symbols whose measured ADV supports a declared order notional
    at a declared participation cap. It is a property of (panel, order size,
    cap), not an intrinsic market quality.
  - NOT a feed-scope promotion. If any symbol's measurement is not valid, or
    its feed scope is not the declared acceptable scope, that symbol does not
    count toward the score. UNKNOWN never becomes usable.
  - NOT authority. grants_authority=False; the Risk Kernel remains final.

DATA AGE AND CADENCE
  MarketState.tau_data_secs defaults to 120 seconds, which is an INTRADAY
  freshness budget. A daily-close decision system legitimately consumes bars
  tens of thousands of seconds old. This module therefore computes the age
  from the true exchange close and REQUIRES the caller to declare a cadence-
  appropriate tau explicitly. It never silently relaxes tau.

RESEARCH / PAPER ONLY. Grants no authority. Routes no orders.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

from .risk_inputs import RiskInputMeasurement

# One full trading day plus a settlement/publish buffer. A DAILY cadence budget,
# explicitly declared by the caller — never applied implicitly.
DAILY_TAU_SECS = 129_600  # 36 hours


def _finite(v: object) -> bool:
    return (isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(v))


@dataclass(frozen=True)
class LiquidityStateResult:
    """Measured inputs for MarketState, with explicit provenance."""
    liquidity_score: Optional[float]
    data_age_secs: Optional[int]
    tau_data_secs: int
    n_symbols: int
    n_usable: int
    reasons: tuple
    per_symbol: dict
    method: str
    grants_authority: bool = False
    permits_new_risk: bool = False

    def as_dict(self) -> dict:
        return {
            "liquidity_score": self.liquidity_score,
            "data_age_secs": self.data_age_secs,
            "tau_data_secs": self.tau_data_secs,
            "n_symbols": self.n_symbols,
            "n_usable": self.n_usable,
            "reasons": list(self.reasons),
            "per_symbol": dict(self.per_symbol),
            "method": self.method,
            "grants_authority": False,
            "permits_new_risk": False,
        }


METHOD = "fraction_of_symbols_supporting_declared_order_at_participation_cap"


def derive_liquidity_state(
    measurements: Mapping[str, RiskInputMeasurement],
    *,
    order_notional_cents: int,
    max_participation_frac: float,
    tau_data_secs: int,
    acceptable_feed_scopes: Sequence[str] = ("UNKNOWN", "IEX_ONLY", "CONSOLIDATED"),
) -> LiquidityStateResult:
    """Map measured ADV/age into MarketState inputs. FAIL CLOSED.

    A symbol counts as usable only when ALL hold:
      - measurement_valid is True
      - adv_cents is present and > 0
      - order_notional_cents / adv_cents <= max_participation_frac
      - feed_scope is in acceptable_feed_scopes (caller-declared)
      - data_age_secs is present

    liquidity_score = n_usable / n_symbols. If NO symbol is usable the score is
    0.0 (a genuine measured failure), and if there are no measurements at all
    the score is None (genuine UNKNOWN). Those are different states.

    data_age_secs is the MAXIMUM age across usable symbols — the worst case,
    never the average, so a single stale symbol cannot be hidden.

    tau_data_secs must be declared explicitly and >= 1. For a daily-close
    system pass DAILY_TAU_SECS; the intraday default of 120 would mark every
    daily bar stale.
    """
    if isinstance(order_notional_cents, bool) or not isinstance(order_notional_cents, int) \
            or order_notional_cents <= 0:
        raise ValueError("order_notional_cents must be a positive integer")
    if not _finite(max_participation_frac) or not (0 < max_participation_frac <= 1):
        raise ValueError("max_participation_frac must be in (0,1]")
    if isinstance(tau_data_secs, bool) or not isinstance(tau_data_secs, int) \
            or tau_data_secs < 1:
        raise ValueError("tau_data_secs must be an integer >= 1")
    scopes = tuple(acceptable_feed_scopes)
    if not scopes:
        raise ValueError("acceptable_feed_scopes must be non-empty")

    n = len(measurements)
    if n == 0:
        return LiquidityStateResult(
            None, None, tau_data_secs, 0, 0,
            ("no_measurements",), {}, METHOD)

    per: dict = {}
    reasons: list[str] = []
    usable = 0
    ages: list[int] = []

    for sym, m in measurements.items():
        if not isinstance(m, RiskInputMeasurement):
            per[sym] = {"usable": False, "reason": "bad_measurement_type"}
            reasons.append(f"{sym}:bad_measurement_type")
            continue
        entry: dict = {"feed_scope": m.feed_scope, "adv_cents": m.adv_cents}
        if not m.measurement_valid:
            entry.update(usable=False, reason="measurement_invalid")
            reasons.append(f"{sym}:measurement_invalid")
            per[sym] = entry
            continue
        if m.feed_scope not in scopes:
            entry.update(usable=False, reason=f"feed_scope_not_accepted:{m.feed_scope}")
            reasons.append(f"{sym}:feed_scope_not_accepted")
            per[sym] = entry
            continue
        adv = m.adv_cents
        if adv is None or adv <= 0:
            entry.update(usable=False, reason="adv_unavailable_or_zero")
            reasons.append(f"{sym}:adv_unavailable_or_zero")
            per[sym] = entry
            continue
        part = order_notional_cents / adv
        entry["participation_frac"] = part
        if part > max_participation_frac:
            entry.update(usable=False, reason="participation_exceeds_cap")
            reasons.append(f"{sym}:participation_exceeds_cap")
            per[sym] = entry
            continue
        age = m.data_age_secs
        if age is None:
            entry.update(usable=False, reason="data_age_unknown")
            reasons.append(f"{sym}:data_age_unknown")
            per[sym] = entry
            continue
        entry.update(usable=True, data_age_secs=age)
        per[sym] = entry
        usable += 1
        ages.append(int(age))

    score = usable / n
    max_age = max(ages) if ages else None
    if usable == 0:
        reasons.append("no_symbol_supports_declared_order")
    if max_age is not None and max_age > tau_data_secs:
        reasons.append(f"worst_age_exceeds_tau:{max_age}>{tau_data_secs}")

    return LiquidityStateResult(
        liquidity_score=float(score),
        data_age_secs=max_age,
        tau_data_secs=tau_data_secs,
        n_symbols=n, n_usable=usable,
        reasons=tuple(reasons), per_symbol=per, method=METHOD)
