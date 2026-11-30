"""Composition layer: hierarchical allocation -> existing execution path.

This module COMPOSES the Batch 3 components (reserve buckets, hierarchical
allocator, rotation, exits) into a single target-weight proposal, then adapts
it to the AllocationResult interface consumed by the EXISTING
execution.generate_intents / dispatch_intents. The Risk Kernel remains the
final authority; nothing here authorizes or submits orders.

It does NOT modify cycle.py or execution.py. The legacy run_cycle path remains
available and unchanged. Callers opt into the hierarchical path explicitly.

Fail-closed: if no tactical strategy is eligible, tactical=0 and the Core book
(or cash) is proposed. If the underlying allocator fails validation, the
result is marked solver_ok=False and generate_intents produces no orders.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import numpy as np

from ..allocate.engine import AllocationResult
from ..portfolio.hierarchical import (
    HierarchicalConfig,
    HierarchicalResult,
    StrategyProposal,
    allocate_hierarchical,
)
from ..portfolio.reserve import CashBuckets, ReservePolicy, allocate_buckets


@dataclass(frozen=True)
class HierarchicalDecision:
    """Adapter exposing the AllocationResult interface plus sleeve metadata."""
    weights: np.ndarray
    invested_frac: float
    cash_frac: float
    expected_return: float
    variance: float
    turnover: float
    band_applied: bool
    solver_ok: bool
    tactical_frac: float
    selected_strategies: tuple
    grants_authority: bool = False

    def as_dict(self) -> dict:
        return {
            "weights": [float(x) for x in self.weights],
            "invested_frac": self.invested_frac,
            "cash_frac": self.cash_frac,
            "expected_return": self.expected_return,
            "variance": self.variance,
            "turnover": self.turnover,
            "band_applied": self.band_applied,
            "solver_ok": self.solver_ok,
            "tactical_frac": self.tactical_frac,
            "selected_strategies": list(self.selected_strategies),
            "grants_authority": False,
        }


def decide_hierarchical(
    core_weights: np.ndarray,
    proposals: Sequence[StrategyProposal],
    cov: np.ndarray,
    current_weights: np.ndarray,
    *,
    config: Optional[HierarchicalConfig] = None,
    risk_aversion: float = 2.0,
    band_frac: float = 0.0,
) -> HierarchicalDecision:
    """Produce a hierarchical target compatible with generate_intents.

    The returned object has .weights and .solver_ok, so the existing
    execution.generate_intents can consume it directly. No order is created
    here; the caller passes the result through generate_intents ->
    dispatch_intents -> Risk Kernel.
    """
    res: HierarchicalResult = allocate_hierarchical(
        core_weights, proposals, cov, current_weights,
        config=config, risk_aversion=risk_aversion, band_frac=band_frac,
    )
    base = res.base
    return HierarchicalDecision(
        weights=base.weights,
        invested_frac=base.invested_frac,
        cash_frac=base.cash_frac,
        expected_return=base.expected_return,
        variance=base.variance,
        turnover=base.turnover,
        band_applied=base.band_applied,
        solver_ok=base.solver_ok,
        tactical_frac=res.tactical_frac,
        selected_strategies=res.selected_strategies,
    )


def reserve_aware_core(
    total_cash_cents: int,
    unsettled_cents: int,
    policy: ReservePolicy,
    core_target_weights: np.ndarray,
) -> tuple[np.ndarray, CashBuckets]:
    """Scale Core targets so invested capital never exceeds settled spendable.

    Returns (scaled_core_weights, buckets). The floor and unsettled are never
    used for sizing. This is a proposal; the Risk Kernel still validates.
    """
    buckets = allocate_buckets(total_cash_cents, unsettled_cents, policy)
    core = np.asarray(core_target_weights, dtype=float)
    if core.ndim != 1 or np.any(core < 0) or not np.all(np.isfinite(core)):
        raise ValueError("core_target_weights must be finite long-only 1D")
    gross = float(core.sum())
    if gross <= 0:
        return np.zeros_like(core), buckets
    if total_cash_cents <= 0:
        return np.zeros_like(core), buckets
    spendable_frac = buckets.settled_spendable() / total_cash_cents
    if gross > spendable_frac:
        core = core * (spendable_frac / gross)
    return core, buckets
