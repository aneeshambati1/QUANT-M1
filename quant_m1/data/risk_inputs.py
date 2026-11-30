"""Measurement-only market risk inputs from daily OHLCV (Stage 1).

STAGE 1 OF A CONTROLLED UNLOCK: MEASURE AND AUDIT ONLY.

This module does NOT change the policy gate (R2_DATA_UNKNOWN is untouched),
does NOT grant authority, does NOT permit new risk, and deliberately does NOT
emit a universal [0,1] liquidity score. A universal score would be an arbitrary
invention; liquidity adequacy is instrument- and ORDER-SIZE-relative, so it is
assessed separately by assess_liquidity_adequacy() with caller-supplied,
pre-registered thresholds.

Separation of concerns:
  measure_risk_inputs()        -> raw measurements + integrity + provenance.
                                  `measurement_valid` means the MEASUREMENTS are
                                  sound, never that risk is permitted.
  assess_liquidity_adequacy()  -> explicit, order-size-relative judgement using
                                  thresholds the caller must pre-register.

Fail-closed contract:
  - Required OHLCV fields must be present, finite and consistent. Missing
    volume / high / low raises at the boundary (bars_from_rows) or is rejected
    by the existing pit.Bar validation.
  - A bare session DATE is refused: honest data-age requires the actual bar
    timestamp, not an assumed midnight.
  - Bars are filtered causally via pit.as_of_bars (ts <= cutoff AND
    known_at <= cutoff), with vendor revisions resolved deterministically.
  - Missing, stale, non-finite or inconsistent inputs yield an INVALID record
    with all measurements None and explicit reasons. Nothing is defaulted.

Provenance: every field is labelled MEASURED (arithmetic on observed values) or
PROXY (an estimator, not an observation). The high-low spread is the
Corwin-Schultz (2012) estimator and is ALWAYS labelled PROXY.

RESEARCH / PAPER ONLY. Grants no authority. Routes no orders.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable, Mapping, Optional, Sequence

from .pit import Bar, as_of_bars

SPREAD_PROXY_METHOD = "corwin_schultz_2012"


def _utc(value: str, name: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty ISO-8601 timestamp")
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{name} is not valid ISO-8601") from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return dt.astimezone(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _finite(value: object) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


_REQUIRED_ROW_FIELDS = ("ts", "open", "high", "low", "close", "volume", "known_at")


def bars_from_rows(
    symbol: str,
    rows: Iterable[Mapping],
    *,
    source: str,
    vintage_id: str,
    adj_factor: float = 1.0,
) -> list[Bar]:
    """Build validated pit.Bar objects from provider rows. Fail-closed boundary.

    Each row MUST carry ts (full timezone-aware ISO instant, NOT a bare date),
    open, high, low, close, volume and known_at. A missing field raises; it is
    never silently defaulted. OHLC consistency and positivity are enforced by
    the existing pit.Bar validation.
    """
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("symbol must be a non-empty string")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source is required for provenance")
    if not isinstance(vintage_id, str) or not vintage_id.strip():
        raise ValueError("vintage_id is required for provenance")

    out: list[Bar] = []
    for i, r in enumerate(rows):
        if not isinstance(r, Mapping):
            raise ValueError(f"row[{i}] must be a mapping")
        missing = [k for k in _REQUIRED_ROW_FIELDS if k not in r or r[k] is None]
        if missing:
            raise ValueError(f"row[{i}] missing required fields: {missing}")
        ts_raw = r["ts"]
        if not isinstance(ts_raw, str) or "T" not in ts_raw:
            raise ValueError(
                f"row[{i}] ts must be a full ISO instant with time-of-day; "
                "a bare session date cannot support honest data-age measurement"
            )
        out.append(Bar(
            symbol=symbol, ts=ts_raw,
            open=float(r["open"]), high=float(r["high"]),
            low=float(r["low"]), close=float(r["close"]),
            volume=float(r["volume"]), adj_factor=float(adj_factor),
            known_at=r["known_at"], source=source, vintage_id=vintage_id,
        ))
    return out


@dataclass(frozen=True)
class RiskInputMeasurement:
    """Structured measurement record. NEVER a permission or a score.

    measurement_valid describes MEASUREMENT INTEGRITY only. permits_new_risk and
    grants_authority are constant False: this record cannot unblock a gate.
    """
    symbol: str
    decision_ts: str
    measurement_valid: bool
    reasons: tuple[str, ...] = ()
    n_bars: int = 0
    window_start_ts: Optional[str] = None
    window_end_ts: Optional[str] = None
    adv_cents: Optional[int] = None
    adv_window_sessions: int = 0
    zero_volume_window: bool = False
    spread_proxy_bps: Optional[float] = None
    spread_proxy_method: str = SPREAD_PROXY_METHOD
    data_age_secs: Optional[int] = None
    availability_lag_secs: Optional[int] = None
    provenance: dict = field(default_factory=dict)
    permits_new_risk: bool = False
    grants_authority: bool = False

    def as_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "decision_ts": self.decision_ts,
            "measurement_valid": self.measurement_valid,
            "reasons": list(self.reasons),
            "n_bars": self.n_bars,
            "window_start_ts": self.window_start_ts,
            "window_end_ts": self.window_end_ts,
            "adv_cents": self.adv_cents,
            "adv_window_sessions": self.adv_window_sessions,
            "zero_volume_window": self.zero_volume_window,
            "spread_proxy_bps": self.spread_proxy_bps,
            "spread_proxy_method": self.spread_proxy_method,
            "data_age_secs": self.data_age_secs,
            "availability_lag_secs": self.availability_lag_secs,
            "provenance": dict(self.provenance),
            "permits_new_risk": False,
            "grants_authority": False,
        }


def _corwin_schultz_spread(bars: Sequence[Bar]) -> Optional[float]:
    """Corwin-Schultz (2012) high-low spread estimator. PROXY, not a quote.

    beta  = sum of ln(H/L)^2 over two consecutive sessions
    gamma = ln(two-session H / two-session L)^2
    alpha = (sqrt(2*beta) - sqrt(beta))/k - sqrt(gamma/k),  k = 3 - 2*sqrt(2)
    S     = 2*(exp(alpha) - 1)/(1 + exp(alpha)), truncated at 0
    Estimates are averaged over the available consecutive pairs.
    """
    if len(bars) < 2:
        return None
    k = 3.0 - 2.0 * math.sqrt(2.0)
    estimates: list[float] = []
    for i in range(1, len(bars)):
        p, c = bars[i - 1], bars[i]
        try:
            beta = (math.log(p.high / p.low) ** 2
                    + math.log(c.high / c.low) ** 2)
            hh = max(p.high, c.high)
            ll = min(p.low, c.low)
            gamma = math.log(hh / ll) ** 2
            alpha = (math.sqrt(2.0 * beta) - math.sqrt(beta)) / k - math.sqrt(gamma / k)
            s = 2.0 * (math.exp(alpha) - 1.0) / (1.0 + math.exp(alpha))
        except (ValueError, ZeroDivisionError, OverflowError):
            return None
        if not math.isfinite(s):
            return None
        estimates.append(max(0.0, s))
    if not estimates:
        return None
    return float(sum(estimates) / len(estimates))


def measure_risk_inputs(
    bars: Iterable[Bar],
    symbol: str,
    decision_ts: str,
    *,
    adv_window: int = 20,
    spread_window: int = 20,
    min_sessions: int = 20,
    max_data_age_secs: Optional[int] = None,
) -> RiskInputMeasurement:
    """Measure ADV, high-low spread PROXY and data age. MEASUREMENT ONLY.

    bars are filtered causally at decision_ts (ts <= cutoff AND known_at <=
    cutoff) with vendor revisions resolved by pit.as_of_bars.

    max_data_age_secs is OPTIONAL. When supplied, exceeding it invalidates the
    record ("stale_bars"). When omitted, age is measured and reported but not
    judged — freshness policy belongs to the caller, not to this module.

    Never emits a liquidity score. Never permits risk.
    """
    cut = _utc(decision_ts, "decision_ts")
    for name, value in (("adv_window", adv_window), ("spread_window", spread_window),
                        ("min_sessions", min_sessions)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            raise ValueError(f"{name} must be an integer >= 2")
    if max_data_age_secs is not None and (
        isinstance(max_data_age_secs, bool) or not isinstance(max_data_age_secs, int)
        or max_data_age_secs < 0
    ):
        raise ValueError("max_data_age_secs must be a nonnegative integer or None")

    available = as_of_bars(bars, symbol, decision_ts)
    prov_base = {"source": None, "vintage_id": None,
                 "field_labels": {
                     "adv_cents": "MEASURED",
                     "data_age_secs": "MEASURED",
                     "availability_lag_secs": "MEASURED",
                     "spread_proxy_bps": "PROXY",
                 },
                 "spread_estimator": SPREAD_PROXY_METHOD,
                 "note": "Measurement only; not a permission, not a score."}

    def invalid(reasons: Sequence[str], n: int = 0) -> RiskInputMeasurement:
        return RiskInputMeasurement(symbol=symbol, decision_ts=_iso(cut),
                                    measurement_valid=False,
                                    reasons=tuple(reasons), n_bars=n,
                                    provenance=prov_base)

    if not available:
        return invalid(["no_bars_available_at_cutoff"])
    if len(available) < min_sessions:
        return invalid([f"insufficient_sessions:{len(available)}<{min_sessions}"],
                       n=len(available))

    latest = available[-1]
    prov = dict(prov_base)
    prov["source"] = latest.source
    prov["vintage_id"] = latest.vintage_id
    prov["latest_known_at"] = latest.known_at
    prov["n_revisions_resolved"] = len(available)

    adv_tail = available[-adv_window:]
    spread_tail = available[-spread_window:]

    dollar_volumes = [b.volume * b.close for b in adv_tail]
    if not all(_finite(v) and v >= 0 for v in dollar_volumes):
        return invalid(["non_finite_or_negative_dollar_volume"], n=len(available))
    adv_usd = sum(dollar_volumes) / len(dollar_volumes)
    if not _finite(adv_usd):
        return invalid(["non_finite_adv"], n=len(available))
    adv_cents = int(round(adv_usd * 100))
    zero_volume = all(b.volume == 0 for b in adv_tail)

    spread = _corwin_schultz_spread(spread_tail)
    reasons: list[str] = []
    if spread is None:
        reasons.append("spread_proxy_unavailable")
    spread_bps = None if spread is None else float(spread * 10_000.0)
    if spread_bps is not None and not _finite(spread_bps):
        return invalid(["non_finite_spread_proxy"], n=len(available))

    latest_ts = _utc(latest.ts, "bar.ts")
    latest_known = _utc(latest.known_at, "bar.known_at")
    age = int((cut - latest_ts).total_seconds())
    lag = int((latest_known - latest_ts).total_seconds())
    if age < 0:
        return invalid(["bar_timestamp_after_decision"], n=len(available))
    if lag < 0:
        return invalid(["known_at_before_bar_timestamp"], n=len(available))
    if max_data_age_secs is not None and age > max_data_age_secs:
        reasons.append(f"stale_bars:{age}>{max_data_age_secs}")

    valid = not reasons
    return RiskInputMeasurement(
        symbol=symbol, decision_ts=_iso(cut),
        measurement_valid=valid, reasons=tuple(reasons),
        n_bars=len(available),
        window_start_ts=adv_tail[0].ts, window_end_ts=latest.ts,
        adv_cents=adv_cents if valid else None,
        adv_window_sessions=len(adv_tail),
        zero_volume_window=zero_volume,
        spread_proxy_bps=spread_bps if valid else None,
        data_age_secs=age if valid else None,
        availability_lag_secs=lag if valid else None,
        provenance=prov,
    )


def assess_liquidity_adequacy(
    measurement: RiskInputMeasurement,
    *,
    order_notional_cents: int,
    max_participation_frac: float,
    max_spread_bps: float,
    max_data_age_secs: int,
) -> dict:
    """Order-size-relative liquidity adequacy. NO defaults, NO authority.

    Every threshold is a REQUIRED keyword: the caller must pre-register them
    before examining strategy performance. Adequacy is a judgement about one
    intended order, not a universal instrument score, and never a permission.
    """
    if not isinstance(measurement, RiskInputMeasurement):
        return {"adequate": False, "reasons": ["invalid_measurement_object"],
                "grants_authority": False}
    if isinstance(order_notional_cents, bool) or not isinstance(order_notional_cents, int) \
            or order_notional_cents <= 0:
        raise ValueError("order_notional_cents must be a positive integer")
    for name, v in (("max_participation_frac", max_participation_frac),
                    ("max_spread_bps", max_spread_bps)):
        if not _finite(v) or v <= 0:
            raise ValueError(f"{name} must be finite and > 0")
    if isinstance(max_data_age_secs, bool) or not isinstance(max_data_age_secs, int) \
            or max_data_age_secs < 0:
        raise ValueError("max_data_age_secs must be a nonnegative integer")

    reasons: list[str] = []
    if not measurement.measurement_valid:
        reasons.append("measurement_invalid")
    adv = measurement.adv_cents
    participation = None
    if adv is None or adv <= 0:
        reasons.append("adv_unavailable_or_zero")
    else:
        participation = order_notional_cents / adv
        if participation > max_participation_frac:
            reasons.append("participation_exceeds_cap")
    sp = measurement.spread_proxy_bps
    if sp is None:
        reasons.append("spread_proxy_unavailable")
    elif sp > max_spread_bps:
        reasons.append("spread_proxy_exceeds_cap")
    age = measurement.data_age_secs
    if age is None:
        reasons.append("data_age_unknown")
    elif age > max_data_age_secs:
        reasons.append("data_age_exceeds_cap")

    return {
        "adequate": not reasons,
        "reasons": reasons,
        "participation_frac": participation,
        "order_notional_cents": order_notional_cents,
        "thresholds": {
            "max_participation_frac": max_participation_frac,
            "max_spread_bps": max_spread_bps,
            "max_data_age_secs": max_data_age_secs,
        },
        "spread_is_proxy": True,
        "grants_authority": False,
        "permits_new_risk": False,
    }
