"""Deterministic QUANT decision cycle.

Forward:
MarketState -> policy -> horizon-matched meta weights -> signal blend
-> allocator -> CycleRecord

Backward:
realized marginal after-cost contribution -> tracker update

This module computes decisions only. It does not submit orders.
Execution must pass through the existing Risk Kernel.

Selector integration (additive, backward compatible):
  forecasts may optionally carry "selector_weights": {model_name: weight}.
  These are REGIME/FAMILY selection weights, distinct from the after-cost
  CONTRIBUTION weights returned by meta_weights. When present and valid, the
  effective blend weight for a model is contribution_weight * selector_weight,
  renormalized over models that (a) have a signal, (b) have positive
  contribution weight (authority), and (c) are selected. Invalid, empty, or
  zero-total selector output fails closed to no allocation. Selector weights
  can never grant authority to a probation/zero-contribution model. When the
  key is absent, behavior is identical to the pre-integration cycle.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping, Optional

import numpy as np

from ..allocate.engine import AllocationError
from ..allocate.optimize import OptimizationError
from ..meta.policy import decide
from ..meta.contribution import weights as meta_weights
from ..meta.state import MarketState
from .mapping import blend_signals
from .schedule import Phase, SessionSchedule

@dataclass
class CycleRecord:
    as_of: str
    phase: Optional[str]
    action: str
    rule_id: str
    reason: str
    permits_new_risk: bool
    model_weights: dict
    any_eligible_model: bool
    allocation: Optional[object]
    note: str = ""

    def as_dict(self) -> dict:
        allocation = None
        if self.allocation is not None:
            if hasattr(self.allocation, "as_dict"):
                allocation = self.allocation.as_dict()
            else:
                allocation = self.allocation

        return {
            "as_of": self.as_of,
            "phase": self.phase,
            "action": self.action,
            "rule_id": self.rule_id,
            "reason": self.reason,
            "permits_new_risk": self.permits_new_risk,
            "model_weights": dict(self.model_weights),
            "any_eligible_model": self.any_eligible_model,
            "allocation": allocation,
            "note": self.note,
        }

def _selector_effective_weights(
    contribution_weights: Mapping[str, float],
    selector_weights: Mapping,
    model_signals: Mapping,
) -> dict:
    """Combine contribution authority with regime selection, fail-closed.

    Returns effective blend weights normalized to sum to 1 over the models
    that have a signal, positive contribution weight, and a positive selector
    weight. Raises ValueError on any invalid selector input so the caller
    produces no allocation (cash) rather than guessing equal weights.
    """
    if not isinstance(selector_weights, Mapping):
        raise ValueError("selector_weights must be a mapping")
    if not selector_weights:
        raise ValueError("selector_weights must not be empty")

    sel: dict = {}
    for name, value in selector_weights.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0.0
        ):
            raise ValueError(f"invalid selector weight for model {name}")
        sel[name] = float(value)

    if sum(sel.values()) <= 0.0:
        raise ValueError("selector weights sum to zero")

    # A model is usable only if it has a signal AND earned contribution
    # authority AND was selected. Missing signals are dropped and the rest
    # renormalized (documented availability rule), never silently equal-weighted.
    available = [
        name
        for name in model_signals
        if contribution_weights.get(name, 0.0) > 0.0 and sel.get(name, 0.0) > 0.0
    ]
    if not available:
        raise ValueError("no selected model has both a signal and positive authority")

    raw = {name: contribution_weights[name] * sel[name] for name in available}
    total = sum(raw.values())
    if total <= 0.0:
        raise ValueError("effective selector/contribution weights sum to zero")

    return {name: value / total for name, value in raw.items()}

def run_cycle(
    state: MarketState,
    trackers: Mapping,
    forecasts: Optional[Mapping] = None,
    allocator: Optional[Callable] = None,
    schedule: Optional[SessionSchedule] = None,
    now_hour_utc: Optional[int] = None,
) -> CycleRecord:
    """Run one pure decision cycle.

    `forecasts` may contain:
      expected_returns: already blended expected-return vector
      model_signals: {model_name: expected-return vector}
      selector_weights: optional {model_name: regime selection weight}
      cov: covariance matrix for the SAME return horizon
      horizon_days: forecast/observation horizon
      risk_aversion, current_weights, band_frac

    If model_signals is supplied, they are blended with tracker (contribution)
    weights, optionally tilted by valid selector_weights. Otherwise
    expected_returns is treated as an already blended vector.

    Missing/invalid data fails closed: no allocation is produced.
    """
    phase = None
    if schedule is not None and now_hour_utc is not None:
        phase = schedule.phase_at(now_hour_utc).value

    decision = decide(state)

    horizon_days = None
    if forecasts is not None:
        horizon_days = forecasts.get("horizon_days")

    allocation = None
    note = ""
    try:
        w = meta_weights(trackers, horizon_days=horizon_days)
    except (ValueError, TypeError) as exc:
        return CycleRecord(
            as_of=state.as_of, phase=phase, action=decision.action.value,
            rule_id=decision.rule_id, reason=decision.reason,
            permits_new_risk=decision.permits_new_risk, model_weights={},
            any_eligible_model=False, allocation=None,
            note=f"Tracker weight resolution failed: {type(exc).__name__}; no allocation.",
        )
    eligible = any(value > 0.0 for value in w.values())

    if not decision.permits_new_risk:
        note = (
            "Policy prohibits new risk. Existing risk reduction, if permitted, "
            "must be handled by the separate risk-reduction path."
        )

    elif not eligible:
        note = "No model has earned positive authority; cash is a position."

    elif allocator is None or forecasts is None:
        note = "Allocator or forecasts unavailable; no allocation."

    else:
        if "cov" not in forecasts:
            note = "Covariance unavailable; no allocation."
        else:
            try:
                selector_applied = False
                if "model_signals" in forecasts:
                    model_signals = forecasts["model_signals"]
                    selector = forecasts.get("selector_weights")
                    if selector is None:
                        expected_returns = blend_signals(w, model_signals)
                    else:
                        effective = _selector_effective_weights(w, selector, model_signals)
                        expected_returns = blend_signals(effective, model_signals)
                        selector_applied = True
                elif "expected_returns" in forecasts:
                    expected_returns = np.asarray(
                        forecasts["expected_returns"], dtype=float
                    )
                else:
                    note = "Expected returns unavailable; no allocation."
                    expected_returns = None

                if expected_returns is not None:
                    cov = np.asarray(forecasts["cov"], dtype=float)

                    if (
                        expected_returns.ndim != 1
                        or cov.shape != (
                            expected_returns.size,
                            expected_returns.size,
                        )
                        or not np.all(np.isfinite(expected_returns))
                        or not np.all(np.isfinite(cov))
                    ):
                        note = "Forecast shape or finite-value validation failed."
                    else:
                        allocation = allocator(
                            expected_returns,
                            cov,
                            risk_aversion=forecasts.get("risk_aversion", 1.0),
                            current_weights=forecasts.get("current_weights"),
                            band_frac=forecasts.get("band_frac", 0.0),
                        )

                        if not getattr(allocation, "solver_ok", False):
                            allocation = None
                            note = "Allocator did not validate; no new allocation."
                        elif selector_applied:
                            note = (
                                "Model signals blended by horizon-matched after-cost "
                                "contribution weights tilted by regime selector weights."
                            )
                        else:
                            note = (
                                "Model signals blended by horizon-matched "
                                "after-cost contribution weights."
                            )

            except (ValueError, KeyError, TypeError, AllocationError, OptimizationError) as exc:
                allocation = None
                note = f"Forecast validation failed: {type(exc).__name__}."

    return CycleRecord(
        as_of=state.as_of,
        phase=phase,
        action=decision.action.value,
        rule_id=decision.rule_id,
        reason=decision.reason,
        permits_new_risk=decision.permits_new_risk,
        model_weights=dict(w),
        any_eligible_model=eligible,
        allocation=allocation,
        note=note,
    )

def apply_realized(
    trackers: Mapping,
    contributions: Mapping[str, float],
    *,
    horizon_days: Optional[int] = None,
) -> dict:
    """Backward pass using paired marginal after-cost contribution.

    Each tracker has a fixed observation horizon. If horizon_days is supplied,
    it must match the tracker's configured horizon. Different horizons must
    use separate trackers, e.g. model_5d and model_21d.
    """
    updated = []
    decayed = []

    for name, tracker in trackers.items():
        if name in contributions:
            tracker.update(
                contributions[name],
                horizon_days=horizon_days,
            )
            updated.append(name)
        else:
            tracker.decay_idle(1)
            decayed.append(name)

    return {"updated": updated, "decayed": decayed}
