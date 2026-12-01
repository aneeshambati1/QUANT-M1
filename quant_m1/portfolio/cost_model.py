"""Per-asset, order-size-dependent expected transaction cost (INTERFACE ONLY).

NOT A CALIBRATED COST MODEL. This module defines the measurement contract and
fails closed on unknown inputs. It contains no fitted impact coefficients and
invents no spread values. Calibration against paper fills is a SEPARATE, later,
versioned step.

WHY THIS EXISTS
  Net return, not gross return, is the objective. A small expected edge can be
  reversed by a modest cost-estimation error, so costs must be explicit,
  per-asset, order-size dependent, and honestly labelled.

COMPONENTS (kept separate; never summed into an opaque number)
  spread   : half-spread crossing cost. Requires a MEASURED quoted spread.
             A high-low estimator (Corwin-Schultz etc.) is a PROXY and may NOT
             be promoted to MEASURED.
  impact   : size-dependent market impact. Requires a frozen, versioned
             calibration. Uncalibrated -> UNKNOWN.
  fees     : explicit commissions/regulatory fees. Caller-supplied schedule.
  other    : any additional explicitly declared cost.

LABELS
  MEASURED : derived from an observed quantity (e.g. a real quote, a fee schedule).
  PROXY    : an estimator, not an observation. Usable for DIAGNOSIS only.
  UNKNOWN  : not available. Never defaulted to zero.

SAFETY SEMANTICS
  - Unknown or proxy-only costs BLOCK new/increased risk.
  - They must NOT block risk-REDUCING exits: refusing to let a position be
    reduced because its cost is unknown would trap risk. Exits are permitted
    with an explicit unquantified-cost flag.
  - grants_authority=False and permits_new_risk=False always. The Risk Kernel
    remains final; this module only informs a net-utility comparison.

UNITS
  All bps fields are basis points of traded notional. All *_cents fields are
  integer cents. Round-trip vs one-way is stated explicitly per component.

RESEARCH / PAPER ONLY. Grants no authority. Routes no orders.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Optional

LABELS = ("MEASURED", "PROXY", "UNKNOWN")
SIDES = ("BUY", "SELL")
INTENTS = ("ENTER", "INCREASE", "REDUCE", "EXIT", "HOLD")

# Intents that ADD risk. These require fully MEASURED costs.
_RISK_ADDING = frozenset({"ENTER", "INCREASE"})
# Intents that REMOVE risk. These must never be blocked by unknown cost.
_RISK_REDUCING = frozenset({"REDUCE", "EXIT"})


def _finite(v: object) -> bool:
    return (isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(v))


def _pos_int(v: object, name: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return v


@dataclass(frozen=True)
class CostComponent:
    """One cost component with an explicit label and provenance.

    bps is None when label != MEASURED and no honest estimate exists. A PROXY
    component MAY carry a bps value, but it is diagnostic and cannot authorize
    risk-adding trades.
    """
    name: str
    label: str
    bps: Optional[float]
    method: str
    source: Optional[str] = None
    as_of: Optional[str] = None
    calibration_version: Optional[str] = None
    round_trip: bool = False
    note: str = ""

    def __post_init__(self):
        if self.label not in LABELS:
            raise ValueError(f"label must be one of {LABELS}")
        if self.name not in ("spread", "impact", "fees", "other"):
            raise ValueError("name must be spread|impact|fees|other")
        if self.bps is not None and (not _finite(self.bps) or self.bps < 0):
            raise ValueError("bps must be finite and >= 0 or None")
        if self.label == "UNKNOWN" and self.bps is not None:
            raise ValueError("UNKNOWN component must not carry a numeric bps")
        if self.label == "MEASURED" and self.bps is None:
            raise ValueError("MEASURED component requires a numeric bps")
        if self.label == "MEASURED" and not self.source:
            raise ValueError("MEASURED component requires a source")

    @property
    def usable_for_risk_adding(self) -> bool:
        return self.label == "MEASURED" and self.bps is not None

    def as_dict(self) -> dict:
        return {
            "name": self.name, "label": self.label, "bps": self.bps,
            "method": self.method, "source": self.source, "as_of": self.as_of,
            "calibration_version": self.calibration_version,
            "round_trip": self.round_trip, "note": self.note,
            "usable_for_risk_adding": self.usable_for_risk_adding,
        }


def unknown_component(name: str, reason: str) -> CostComponent:
    """Explicit UNKNOWN. Never a zero default."""
    return CostComponent(name=name, label="UNKNOWN", bps=None,
                         method="unavailable", note=reason)


def measured_spread_component(
    quoted_spread_bps: float, *, source: str, as_of: str,
) -> CostComponent:
    """Half-spread crossing cost from a MEASURED quoted spread (one-way).

    quoted_spread_bps is the full bid-ask spread in bps; crossing costs half.
    A high-low estimator must NOT be passed here — use proxy_spread_component.
    """
    if not _finite(quoted_spread_bps) or quoted_spread_bps < 0:
        raise ValueError("quoted_spread_bps must be finite and >= 0")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source required for a MEASURED spread")
    if not isinstance(as_of, str) or not as_of.strip():
        raise ValueError("as_of required for a MEASURED spread")
    return CostComponent(
        name="spread", label="MEASURED", bps=float(quoted_spread_bps) / 2.0,
        method="quoted_half_spread", source=source, as_of=as_of,
        round_trip=False, note="One-way half-spread from a measured quote.")


def proxy_spread_component(
    proxy_spread_bps: float, *, method: str, source: str, as_of: str,
) -> CostComponent:
    """Diagnostic-only spread PROXY (e.g. Corwin-Schultz). Cannot add risk."""
    if not _finite(proxy_spread_bps) or proxy_spread_bps < 0:
        raise ValueError("proxy_spread_bps must be finite and >= 0")
    return CostComponent(
        name="spread", label="PROXY", bps=float(proxy_spread_bps) / 2.0,
        method=method, source=source, as_of=as_of, round_trip=False,
        note="ESTIMATOR, not a quote. Diagnostic only; cannot authorize risk.")


def fees_component(bps: float, *, schedule_id: str, as_of: str) -> CostComponent:
    """Explicit fee schedule in bps of notional (one-way)."""
    if not _finite(bps) or bps < 0:
        raise ValueError("fees bps must be finite and >= 0")
    return CostComponent(name="fees", label="MEASURED", bps=float(bps),
                         method="fee_schedule", source=schedule_id, as_of=as_of,
                         round_trip=False)


def impact_component(
    bps: float, *, calibration_version: str, source: str, as_of: str,
    participation_frac: float,
) -> CostComponent:
    """Size-dependent impact from a FROZEN calibration. No fitting here.

    Requires an explicit calibration_version; an uncalibrated impact must be
    declared UNKNOWN via unknown_component('impact', ...).
    """
    if not _finite(bps) or bps < 0:
        raise ValueError("impact bps must be finite and >= 0")
    if not isinstance(calibration_version, str) or not calibration_version.strip():
        raise ValueError("calibration_version required for MEASURED impact")
    if not _finite(participation_frac) or not (0 <= participation_frac <= 1):
        raise ValueError("participation_frac must be in [0,1]")
    return CostComponent(
        name="impact", label="MEASURED", bps=float(bps),
        method="frozen_calibration", source=source, as_of=as_of,
        calibration_version=calibration_version, round_trip=False,
        note=f"Calibrated at participation={participation_frac:.6f}.")


@dataclass(frozen=True)
class TradeCostEstimate:
    """Expected cost of ONE proposed trade, with explicit completeness."""
    symbol: str
    side: str
    intent: str
    notional_cents: int
    components: tuple
    total_measured_bps: Optional[float]
    total_measured_cents: Optional[int]
    complete: bool
    reasons: tuple = ()
    grants_authority: bool = False
    permits_new_risk: bool = False

    def as_dict(self) -> dict:
        return {
            "symbol": self.symbol, "side": self.side, "intent": self.intent,
            "notional_cents": self.notional_cents,
            "components": [c.as_dict() for c in self.components],
            "total_measured_bps": self.total_measured_bps,
            "total_measured_cents": self.total_measured_cents,
            "complete": self.complete, "reasons": list(self.reasons),
            "grants_authority": False, "permits_new_risk": False,
        }


def estimate_trade_cost(
    symbol: str,
    *,
    side: str,
    intent: str,
    notional_cents: int,
    spread: CostComponent,
    impact: CostComponent,
    fees: CostComponent,
    other: Optional[CostComponent] = None,
) -> TradeCostEstimate:
    """Assemble a per-trade cost estimate. NEVER invents a missing component.

    total_measured_* is populated ONLY when every component is MEASURED. A
    PROXY or UNKNOWN component leaves the total None and complete=False, so a
    partial number can never be mistaken for a full cost.
    """
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("symbol required")
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}")
    if intent not in INTENTS:
        raise ValueError(f"intent must be one of {INTENTS}")
    _pos_int(notional_cents, "notional_cents")

    comps = [spread, impact, fees] + ([other] if other is not None else [])
    for c in comps:
        if not isinstance(c, CostComponent):
            raise ValueError("all components must be CostComponent")
    names = [c.name for c in comps]
    if len(set(names)) != len(names):
        raise ValueError("duplicate cost component")

    reasons: list[str] = []
    for c in comps:
        if c.label == "UNKNOWN":
            reasons.append(f"{c.name}_unknown")
        elif c.label == "PROXY":
            reasons.append(f"{c.name}_proxy_only")

    complete = not reasons
    total_bps: Optional[float] = None
    total_cents: Optional[int] = None
    if complete:
        total_bps = float(sum(c.bps for c in comps))
        total_cents = int(math.ceil(notional_cents * total_bps / 10_000.0))

    return TradeCostEstimate(
        symbol=symbol, side=side, intent=intent,
        notional_cents=notional_cents, components=tuple(comps),
        total_measured_bps=total_bps, total_measured_cents=total_cents,
        complete=complete, reasons=tuple(reasons))


@dataclass(frozen=True)
class CostGateDecision:
    """Advisory gate on ONE trade. Grants no authority; Kernel remains final."""
    symbol: str
    intent: str
    blocks_risk_adding: bool
    allows_risk_reducing: bool
    unquantified_cost: bool
    reasons: tuple
    grants_authority: bool = False

    def as_dict(self) -> dict:
        return {
            "symbol": self.symbol, "intent": self.intent,
            "blocks_risk_adding": self.blocks_risk_adding,
            "allows_risk_reducing": self.allows_risk_reducing,
            "unquantified_cost": self.unquantified_cost,
            "reasons": list(self.reasons), "grants_authority": False,
        }


def cost_gate(estimate: TradeCostEstimate) -> CostGateDecision:
    """Unknown/proxy cost blocks ADDING risk, never blocks REDUCING it.

    Rationale: refusing to reduce a position because its cost is unknown would
    trap risk. Such exits proceed with unquantified_cost=True so the caller and
    the audit trail can see the cost was not measurable.
    """
    if not isinstance(estimate, TradeCostEstimate):
        raise ValueError("estimate must be a TradeCostEstimate")
    adding = estimate.intent in _RISK_ADDING
    reducing = estimate.intent in _RISK_REDUCING
    return CostGateDecision(
        symbol=estimate.symbol, intent=estimate.intent,
        blocks_risk_adding=bool(adding and not estimate.complete),
        allows_risk_reducing=bool(reducing),
        unquantified_cost=bool(not estimate.complete),
        reasons=estimate.reasons)


def worth_trading(
    estimate: TradeCostEstimate,
    *,
    expected_gross_bps: float,
    min_net_edge_bps: float,
    round_trip_cost_bps: Optional[float] = None,
) -> dict:
    """No-trade decision: is expected net benefit above a pre-registered floor?

    expected_gross_bps is the expected gross benefit of the trade over its
    intended holding horizon. Costs must be supplied on a matching basis; when
    round_trip_cost_bps is given it is used, otherwise the one-way measured
    total is doubled and flagged as an approximation.

    Fails closed: an incomplete estimate can never yield worth_trading=True for
    a risk-adding intent.
    """
    if not _finite(expected_gross_bps):
        raise ValueError("expected_gross_bps must be finite")
    if not _finite(min_net_edge_bps) or min_net_edge_bps < 0:
        raise ValueError("min_net_edge_bps must be finite and >= 0")

    gate = cost_gate(estimate)
    if round_trip_cost_bps is not None:
        if not _finite(round_trip_cost_bps) or round_trip_cost_bps < 0:
            raise ValueError("round_trip_cost_bps must be finite and >= 0")
        cost_bps = float(round_trip_cost_bps)
        basis = "explicit_round_trip"
    elif estimate.total_measured_bps is not None:
        cost_bps = 2.0 * estimate.total_measured_bps
        basis = "one_way_doubled_approximation"
    else:
        cost_bps = None
        basis = "unavailable"

    net = None if cost_bps is None else float(expected_gross_bps) - cost_bps
    adding = estimate.intent in _RISK_ADDING
    ok = (net is not None and net >= min_net_edge_bps
          and not (adding and gate.blocks_risk_adding))
    reasons = list(estimate.reasons)
    if net is None:
        reasons.append("cost_unavailable")
    elif net < min_net_edge_bps:
        reasons.append("net_edge_below_floor")
    if adding and gate.blocks_risk_adding:
        reasons.append("risk_adding_blocked_by_cost")

    return {
        "worth_trading": bool(ok),
        "expected_gross_bps": float(expected_gross_bps),
        "cost_bps": cost_bps,
        "cost_basis": basis,
        "expected_net_bps": net,
        "min_net_edge_bps": float(min_net_edge_bps),
        "reasons": reasons,
        "grants_authority": False,
        "permits_new_risk": False,
    }
