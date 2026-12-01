"""Bridge: cost_model estimates -> per-asset cost_bps for the EXISTING allocator.

ADVISORY ONLY. This module does NOT modify solve_allocation or
cost_aware_allocator, does NOT add fields to AllocationResult, and does NOT
grant authority. The Risk Kernel remains final.

WHY A BRIDGE AND NOT AN EDIT
  cost_aware_allocator already accepts a per-asset cost_bps vector and a
  per-asset band_frac vector. solve_allocation deliberately keeps cost OUT of
  the smooth objective (L1 is non-smooth for SLSQP) and applies a post-solve
  no-trade band instead. Both are verified modules; the honest integration is
  to supply better INPUTS, not to rewrite them.

SAFETY SEMANTICS (mirrors portfolio.cost_model)
  - A risk-ADDING asset (target weight > current weight) with incomplete cost
    blocks the whole vector: build_cost_vector returns ok=False and no vector.
    Partial costs must never be silently coerced to a number.
  - Risk-REDUCING assets are never blocked by unknown cost. Their cost is
    reported as unquantified so the audit trail shows it was not measurable.
  - PROXY components can never satisfy a risk-adding requirement.

UNITS
  cost_bps here is ONE-WAY basis points of traded notional, matching the
  existing allocator's convention. Round-trip conversion is the caller's
  responsibility and must be stated explicitly.

RESEARCH / PAPER ONLY. Grants no authority. Routes no orders.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import numpy as np

from ..portfolio.cost_model import TradeCostEstimate, cost_gate


@dataclass(frozen=True)
class CostVectorResult:
    """Per-asset one-way cost vector, or a fail-closed refusal."""
    ok: bool
    cost_bps: Optional[np.ndarray]
    reasons: tuple
    unquantified_symbols: tuple
    blocked_symbols: tuple
    grants_authority: bool = False
    permits_new_risk: bool = False

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "cost_bps": None if self.cost_bps is None else [float(x) for x in self.cost_bps],
            "reasons": list(self.reasons),
            "unquantified_symbols": list(self.unquantified_symbols),
            "blocked_symbols": list(self.blocked_symbols),
            "grants_authority": False,
            "permits_new_risk": False,
        }


def build_cost_vector(
    symbols: Sequence[str],
    estimates: Mapping[str, TradeCostEstimate],
    *,
    current_weights: Sequence[float],
    target_weights: Sequence[float],
    tol: float = 1e-9,
) -> CostVectorResult:
    """Assemble a per-asset one-way cost_bps vector for cost_aware_allocator.

    symbols defines the ordering. current/target weights determine whether each
    asset is risk-adding, risk-reducing, or unchanged.

    Fails closed (ok=False, cost_bps=None) when:
      - a risk-adding symbol has no estimate, or an incomplete estimate;
      - inputs are malformed or weights are not long-only / gross<=1.

    A risk-reducing symbol with incomplete cost contributes 0.0 to the vector
    BUT is listed in unquantified_symbols. Zero here means "no measured cost
    charged", never "cost is known to be zero"; the flag preserves that
    distinction for the caller and the audit trail.
    """
    syms = list(symbols)
    n = len(syms)
    if n < 1:
        return CostVectorResult(False, None, ("empty_symbol_list",), (), ())
    if len(set(syms)) != n:
        return CostVectorResult(False, None, ("duplicate_symbols",), (), ())

    w0 = np.asarray(current_weights, dtype=float)
    wt = np.asarray(target_weights, dtype=float)
    if w0.shape != (n,) or wt.shape != (n,):
        return CostVectorResult(False, None, ("weight_shape_mismatch",), (), ())
    if not np.all(np.isfinite(w0)) or not np.all(np.isfinite(wt)):
        return CostVectorResult(False, None, ("non_finite_weights",), (), ())
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and > 0")
    for name, w in (("current_weights", w0), ("target_weights", wt)):
        if np.any(w < -tol) or float(w.sum()) > 1.0 + tol:
            return CostVectorResult(False, None, (f"{name}_infeasible",), (), ())

    vec = np.zeros(n)
    reasons: list[str] = []
    unquantified: list[str] = []
    blocked: list[str] = []

    for i, s in enumerate(syms):
        delta = float(wt[i]) - float(w0[i])
        adding = delta > tol
        reducing = delta < -tol
        est = estimates.get(s)

        if est is None:
            if adding:
                blocked.append(s)
                reasons.append(f"{s}:missing_estimate")
            elif reducing:
                unquantified.append(s)
                reasons.append(f"{s}:missing_estimate_reducing")
            continue

        if not isinstance(est, TradeCostEstimate):
            return CostVectorResult(False, None, (f"{s}:bad_estimate_type",), (), ())
        if est.symbol != s:
            return CostVectorResult(False, None, (f"{s}:symbol_mismatch",), (), ())

        gate = cost_gate(est)
        if est.complete and est.total_measured_bps is not None:
            vec[i] = float(est.total_measured_bps)
            continue

        if adding and gate.blocks_risk_adding:
            blocked.append(s)
            reasons.extend(f"{s}:{r}" for r in est.reasons)
        elif reducing:
            unquantified.append(s)
            reasons.extend(f"{s}:{r}" for r in est.reasons)
        # unchanged with incomplete cost: no trade, no charge, no block

    if blocked:
        return CostVectorResult(False, None, tuple(reasons),
                                tuple(unquantified), tuple(blocked))
    return CostVectorResult(True, vec, tuple(reasons),
                            tuple(unquantified), ())


def allocate_with_costs(
    expected_returns,
    cov,
    *,
    symbols: Sequence[str],
    estimates: Mapping[str, TradeCostEstimate],
    current_weights: Sequence[float],
    target_hint: Sequence[float],
    allocator,
    risk_aversion: float = 1.0,
    band_frac=0.0,
):
    """Call the EXISTING allocator with a cost-model-derived per-asset vector.

    target_hint is used ONLY to classify risk-adding vs risk-reducing for the
    safety gate; it is not passed to the optimizer and does not constrain it.

    Returns (allocation_or_None, CostVectorResult). When the cost vector fails
    closed, NO allocation is produced and the allocator is never called.

    The allocator is injected, so this works with cost_aware_allocator (which
    accepts a cost_bps vector) without importing or modifying it.
    """
    cv = build_cost_vector(symbols, estimates,
                           current_weights=current_weights,
                           target_weights=target_hint)
    if not cv.ok:
        return None, cv
    alloc = allocator(expected_returns, cov, risk_aversion=risk_aversion,
                      current_weights=current_weights, band_frac=band_frac,
                      cost_bps=cv.cost_bps)
    return alloc, cv
