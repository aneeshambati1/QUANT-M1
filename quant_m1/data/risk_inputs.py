"""Measurement-only market risk inputs from daily OHLCV (Stage 1, corrected).

MEASURE AND AUDIT ONLY. Does NOT change R2_DATA_UNKNOWN, does NOT modify
MarketState, does NOT grant authority, does NOT permit new risk, and does NOT
emit a universal [0,1] liquidity score.

Corrections applied after the Stage-2 audit:
  1. SESSION-CLOSE TIMESTAMPS. Vendors stamp daily bars at session START
     (Alpaca: midnight ET). Data age is therefore measured against the actual
     exchange CLOSE via exchange_calendars (DST and early closes handled), never
     a hard-coded hour offset. The raw vendor timestamp is preserved in
     provenance. Bars whose session has not yet CLOSED at the decision cutoff
     are excluded, so an in-progress session can never leak into measurement.
  2. BACKFILL vs OBSERVED AVAILABILITY. A self-stamped backfill known_at cannot
     yield a vendor latency. With lag_basis="NOT_OBSERVED" (default) the
     ingestion lag is None and labelled NOT_OBSERVED. Only genuine receipt or
     vendor-publication timestamps produce a lag, and it is named INGESTION lag
     unless the vendor supplies publication time.
  3. FEED SCOPE. feed_scope is IEX_ONLY, CONSOLIDATED or UNKNOWN and is recorded
     in provenance. Liquidity adequacy FAILS CLOSED unless CONSOLIDATED. IEX ADV
     remains visible as a venue-specific diagnostic, never as consolidated ADV.
     Consolidated volume still does not make Corwin-Schultz a quoted spread:
     adequacy additionally requires a separately supplied MEASURED quoted
     spread, so the proxy alone can never authorize an adequacy decision.
  4. n_revisions_resolved renamed to n_sessions (it counts sessions, not
     revisions).
  5. FEED-SCOPE / SOURCE CONSISTENCY. feed_scope is no longer blindly trusted.
     It is INFERRED from every bar's declared source; an explicit caller claim
     that contradicts the inferred scope invalidates the measurement, and bars
     with mixed scopes are rejected. Omitting feed_scope infers it. LIMITATION:
     this enforces CONSISTENCY between two declared provenance fields; it is not
     cryptographic proof of the vendor's actual feed. An unrecognized source
     yields UNKNOWN, which fails adequacy closed.

RESEARCH / PAPER ONLY. Grants no authority. Routes no orders.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from typing import Iterable, Mapping, Optional, Sequence

import pandas as pd

from .pit import Bar, as_of_bars

SPREAD_PROXY_METHOD = "corwin_schultz_2012"
FEED_SCOPES = ("IEX_ONLY", "CONSOLIDATED", "UNKNOWN")
LAG_BASES = ("NOT_OBSERVED", "SELF_STAMPED_RECEIPT", "VENDOR_PUBLICATION")

_SINGLE_VENUE_MARKERS = ("iex",)
_CONSOLIDATED_MARKERS = ("sip", "consolidated", "cta", "utp")


def infer_feed_scope(source: str) -> str:
    """Infer feed scope from a declared bar source. Unrecognized -> UNKNOWN.

    Consistency heuristic only; not proof of the vendor's actual entitlement.
    """
    s = (source or "").lower()
    if any(m in s for m in _SINGLE_VENUE_MARKERS):
        return "IEX_ONLY"
    if any(m in s for m in _CONSOLIDATED_MARKERS):
        return "CONSOLIDATED"
    return "UNKNOWN"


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


@lru_cache(maxsize=4)
def _calendar(name: str):
    import exchange_calendars as xcals
    return xcals.get_calendar(name)


@lru_cache(maxsize=8192)
def _session_close_iso(calendar_name: str, session_date: str) -> str:
    """Actual exchange close for a session date (DST/early-close aware)."""
    cal = _calendar(calendar_name)
    close = cal.session_close(pd.Timestamp(session_date))
    return _iso(close.to_pydatetime())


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
    open, high, low, close, volume and known_at. Missing fields raise; nothing
    is defaulted. OHLC consistency/positivity enforced by pit.Bar.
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
    """Structured measurement record. NEVER a permission or a score."""
    symbol: str
    decision_ts: str
    measurement_valid: bool
    reasons: tuple[str, ...] = ()
    n_bars: int = 0
    window_start_session: Optional[str] = None
    window_end_session: Optional[str] = None
    window_start_close_ts: Optional[str] = None
    window_end_close_ts: Optional[str] = None
    adv_cents: Optional[int] = None
    adv_window_sessions: int = 0
    zero_volume_window: bool = False
    spread_proxy_bps: Optional[float] = None
    spread_proxy_method: str = SPREAD_PROXY_METHOD
    data_age_secs: Optional[int] = None
    ingestion_lag_secs: Optional[int] = None
    lag_basis: str = "NOT_OBSERVED"
    feed_scope: str = "UNKNOWN"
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
            "window_start_session": self.window_start_session,
            "window_end_session": self.window_end_session,
            "window_start_close_ts": self.window_start_close_ts,
            "window_end_close_ts": self.window_end_close_ts,
            "adv_cents": self.adv_cents,
            "adv_window_sessions": self.adv_window_sessions,
            "zero_volume_window": self.zero_volume_window,
            "spread_proxy_bps": self.spread_proxy_bps,
            "spread_proxy_method": self.spread_proxy_method,
            "data_age_secs": self.data_age_secs,
            "ingestion_lag_secs": self.ingestion_lag_secs,
            "lag_basis": self.lag_basis,
            "feed_scope": self.feed_scope,
            "provenance": dict(self.provenance),
            "permits_new_risk": False,
            "grants_authority": False,
        }


def _corwin_schultz_spread(bars: Sequence[Bar]) -> Optional[float]:
    """Corwin-Schultz (2012) high-low spread estimator. PROXY, not a quote."""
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
    calendar_name: str = "XNYS",
    feed_scope: Optional[str] = None,
    lag_basis: str = "NOT_OBSERVED",
) -> RiskInputMeasurement:
    """Measure ADV, high-low spread PROXY and session-close-based data age.

    Bars are filtered causally by pit.as_of_bars (ts and known_at <= cutoff) and
    additionally by SESSION CLOSE <= cutoff, so an in-progress session is never
    used. Data age is measured from the exchange close, not the vendor stamp.

    feed_scope=None infers the scope from bar sources. An explicit claim must
    MATCH the inferred scope or the measurement is invalid. Mixed-source bars
    are rejected. Never emits a liquidity score. Never permits risk.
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
    if feed_scope is not None and feed_scope not in FEED_SCOPES:
        raise ValueError(f"feed_scope must be one of {FEED_SCOPES} or None")
    if lag_basis not in LAG_BASES:
        raise ValueError(f"lag_basis must be one of {LAG_BASES}")

    cal = _calendar(calendar_name)
    available = as_of_bars(bars, symbol, decision_ts)

    def prov_for(feed: str) -> dict:
        return {
            "source": None, "vintage_id": None, "calendar": calendar_name,
            "feed_scope": feed,
            "lag_basis": lag_basis,
            "field_labels": {
                "adv_cents": "MEASURED",
                "data_age_secs": "MEASURED",
                "ingestion_lag_secs": ("NOT_OBSERVED" if lag_basis == "NOT_OBSERVED"
                                       else "MEASURED"),
                "spread_proxy_bps": "PROXY",
            },
            "spread_estimator": SPREAD_PROXY_METHOD,
            "adv_is_consolidated": feed == "CONSOLIDATED",
            "note": "Measurement only; not a permission, not a score.",
        }

    def invalid(reasons: Sequence[str], n: int = 0,
                feed: str = "UNKNOWN") -> RiskInputMeasurement:
        return RiskInputMeasurement(symbol=symbol, decision_ts=_iso(cut),
                                    measurement_valid=False,
                                    reasons=tuple(reasons), n_bars=n,
                                    lag_basis=lag_basis, feed_scope=feed,
                                    provenance=prov_for(feed))

    if not available:
        return invalid(["no_bars_available_at_cutoff"])

    # Feed-scope / source consistency (fail closed on mislabel or mixed feeds).
    scopes = {infer_feed_scope(b.source) for b in available}
    if len(scopes) > 1:
        return invalid(["mixed_feed_scopes_in_bars"], n=len(available))
    inferred = next(iter(scopes))
    if feed_scope is None:
        effective = inferred
    elif feed_scope != inferred:
        return invalid(
            [f"feed_scope_source_mismatch:claimed={feed_scope},inferred={inferred}"],
            n=len(available), feed=inferred)
    else:
        effective = feed_scope

    # Map each vendor bar to its session and actual exchange close.
    mapped: list[tuple[Bar, str, str]] = []
    excluded_open = 0
    for b in available:
        local = pd.Timestamp(_utc(b.ts, "bar.ts")).tz_convert(cal.tz)
        session_date = local.date().isoformat()
        if not cal.is_session(pd.Timestamp(session_date)):
            return invalid([f"vendor_date_not_a_session:{session_date}"],
                           n=len(available), feed=effective)
        close_iso = _session_close_iso(calendar_name, session_date)
        if _utc(close_iso, "session_close") > cut:
            excluded_open += 1
            continue
        mapped.append((b, session_date, close_iso))

    if not mapped:
        return invalid(["no_closed_session_at_cutoff"], n=len(available), feed=effective)
    if len(mapped) < min_sessions:
        return invalid([f"insufficient_sessions:{len(mapped)}<{min_sessions}"],
                       n=len(mapped), feed=effective)

    latest_bar, latest_session, latest_close = mapped[-1]
    prov = prov_for(effective)
    prov["source"] = latest_bar.source
    prov["vintage_id"] = latest_bar.vintage_id
    prov["vendor_ts"] = latest_bar.ts
    prov["latest_session"] = latest_session
    prov["latest_session_close_ts"] = latest_close
    prov["latest_known_at"] = latest_bar.known_at
    prov["n_sessions"] = len(mapped)
    prov["n_excluded_unclosed_sessions"] = excluded_open
    prov["feed_scope_inferred_from_source"] = inferred

    adv_tail = [b for b, _, _ in mapped[-adv_window:]]
    spread_tail = [b for b, _, _ in mapped[-spread_window:]]

    dollar_volumes = [b.volume * b.close for b in adv_tail]
    if not all(_finite(v) and v >= 0 for v in dollar_volumes):
        return invalid(["non_finite_or_negative_dollar_volume"], n=len(mapped), feed=effective)
    adv_usd = sum(dollar_volumes) / len(dollar_volumes)
    if not _finite(adv_usd):
        return invalid(["non_finite_adv"], n=len(mapped), feed=effective)
    adv_cents = int(round(adv_usd * 100))
    zero_volume = all(b.volume == 0 for b in adv_tail)

    spread = _corwin_schultz_spread(spread_tail)
    reasons: list[str] = []
    if spread is None:
        reasons.append("spread_proxy_unavailable")
    spread_bps = None if spread is None else float(spread * 10_000.0)
    if spread_bps is not None and not _finite(spread_bps):
        return invalid(["non_finite_spread_proxy"], n=len(mapped), feed=effective)

    close_dt = _utc(latest_close, "session_close")
    age = int((cut - close_dt).total_seconds())
    if age < 0:
        return invalid(["session_close_after_decision"], n=len(mapped), feed=effective)

    lag: Optional[int] = None
    if lag_basis != "NOT_OBSERVED":
        lag = int((_utc(latest_bar.known_at, "bar.known_at") - close_dt).total_seconds())
        if lag < 0:
            reasons.append("receipt_before_session_close")

    if max_data_age_secs is not None and age > max_data_age_secs:
        reasons.append(f"stale_bars:{age}>{max_data_age_secs}")

    valid = not reasons
    return RiskInputMeasurement(
        symbol=symbol, decision_ts=_iso(cut),
        measurement_valid=valid, reasons=tuple(reasons),
        n_bars=len(mapped),
        window_start_session=mapped[-adv_window:][0][1],
        window_end_session=latest_session,
        window_start_close_ts=mapped[-adv_window:][0][2],
        window_end_close_ts=latest_close,
        adv_cents=adv_cents if valid else None,
        adv_window_sessions=len(adv_tail),
        zero_volume_window=zero_volume,
        spread_proxy_bps=spread_bps if valid else None,
        data_age_secs=age if valid else None,
        ingestion_lag_secs=lag if valid else None,
        lag_basis=lag_basis, feed_scope=effective,
        provenance=prov,
    )


def assess_liquidity_adequacy(
    measurement: RiskInputMeasurement,
    *,
    order_notional_cents: int,
    max_participation_frac: float,
    max_spread_bps: float,
    max_data_age_secs: int,
    quoted_spread_bps: Optional[float] = None,
) -> dict:
    """Order-size-relative adequacy. NO defaults, NO authority, FAIL CLOSED.

    Requires CONSOLIDATED feed scope AND a separately supplied MEASURED quoted
    spread. The Corwin-Schultz proxy is reported as a diagnostic only and can
    never satisfy the spread cap on its own.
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
    if quoted_spread_bps is not None and (not _finite(quoted_spread_bps)
                                          or quoted_spread_bps < 0):
        raise ValueError("quoted_spread_bps must be finite and >= 0 or None")

    reasons: list[str] = []
    if not measurement.measurement_valid:
        reasons.append("measurement_invalid")
    if measurement.feed_scope != "CONSOLIDATED":
        reasons.append(f"feed_scope_not_consolidated:{measurement.feed_scope}")

    adv = measurement.adv_cents
    participation = None
    if adv is None or adv <= 0:
        reasons.append("adv_unavailable_or_zero")
    else:
        participation = order_notional_cents / adv
        if participation > max_participation_frac:
            reasons.append("participation_exceeds_cap")

    if quoted_spread_bps is None:
        reasons.append("quoted_spread_unvalidated")
    elif quoted_spread_bps > max_spread_bps:
        reasons.append("quoted_spread_exceeds_cap")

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
        "feed_scope": measurement.feed_scope,
        "quoted_spread_bps": quoted_spread_bps,
        "spread_proxy_bps_diagnostic_only": measurement.spread_proxy_bps,
        "thresholds": {
            "max_participation_frac": max_participation_frac,
            "max_spread_bps": max_spread_bps,
            "max_data_age_secs": max_data_age_secs,
        },
        "grants_authority": False,
        "permits_new_risk": False,
    }
