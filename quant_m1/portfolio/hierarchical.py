"""Hierarchical Opportunity-Routed Multi-Sleeve allocation (Mission 3, F1-F5).

Three levels:
  L1 Core / Tactical / Reserve split. No forced tactical percentage; if no
     eligible tactical opportunity exists, w_tactical = 0 and capital stays in
     Core/Cash.
  L2 Strategy allocation among Category C/D strategies with satisfied data,
     activation true, veto clear, positive net utility, caps available.
  L3 Aggregate all strategy + core targets into ONE portfolio target vector,
     net against current holdings (never opposing buy/sell same asset across
     sleeves), then delegate to the existing cost-aware allocator.

This module WRAPS cost_aware_allocator; it does not replace it. The Risk Kernel
remains final authority. No live capital. Long-only, gross <= 1.

Net utility per session (F4):
  net_utility_rate = (phi*mu - kappa*unc - round_trip_cost - gamma_tail*tail) / horizon
All inputs explicit; missing uncertainty/tail stay None and block eligibility
(fail-closed) rather than being fabricated as zero.

ADDITIVE (owner-approved, F2 Option 1): optional `expected_returns`, `bounds`,
and `cost_bps_vector`. When expected_returns is None (default) the delegation
is byte-for-byte the legacy target-tracking call. When provided, genuine
forecasts drive solve_cost_aware and frozen sleeve caps bind the SOLVED weights
via hard upper bounds (default bound = capped netted target, floored at current
holdings so risk reduction stays feasible). No validated allocation is mutated
post-hoc; bounds are enforced inside the solver's own validation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

import numpy as np

from ..allocate.cost_aware import cost_aware_allocator
from ..allocate.optimize import CostAwareResult, OptimizationError, solve_cost_aware


def _finite(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


@dataclass(frozen=True)
class StrategyProposal:
    """A strategy's proposed instrument exposures and utility inputs.

    target_weights: per-asset weight vector (fractions of NAV), long-only.
    phi: evidence shrinkage in [0,1].
    expected_gross_return: conditional expected gross return over horizon.
    uncertainty: estimated std of outcome (None -> ineligible).
    round_trip_cost: estimated round-trip cost fraction (already includes cost;
        the optimizer's switching penalty is separate).
    conditional_tail_loss: conditional tail loss fraction (None -> ineligible
        if gamma_tail > 0).
    horizon_sessions: expected holding horizon in sessions (>= 1).
    category: 'C' or 'D' only for ordinary tactical.
    activated: bool; vetoed: bool.
    max_allocation_frac: strategy cap.
    """
    strategy_id: str
    target_weights: np.ndarray
    phi: float
    expected_gross_return: float
    uncertainty: Optional[float]
    round_trip_cost: float
    conditional_tail_loss: Optional[float]
    horizon_sessions: int
    category: str
    activated: bool
    vetoed: bool
    max_allocation_frac: float

    def __post_init__(self) -> None:
        if not isinstance(self.strategy_id, str) or not self.strategy_id:
            raise ValueError("strategy_id required")
        w = np.asarray(self.target_weights, dtype=float)
        if w.ndim != 1 or w.size < 1 or not np.all(np.isfinite(w)) or np.any(w < 0):
            raise ValueError("target_weights must be finite long-only 1D")
        if float(w.sum()) > 1.0 + 1e-9:
            raise ValueError("target_weights gross must be <= 1")
        object.__setattr__(self, "target_weights", w)
        if not _finite(self.phi) or not 0.0 <= self.phi <= 1.0:
            raise ValueError("phi must be in [0,1]")
        if not _finite(self.expected_gross_return):
            raise ValueError("expected_gross_return must be finite")
        if self.uncertainty is not None and (not _finite(self.uncertainty) or self.uncertainty < 0):
            raise ValueError("uncertainty must be finite >= 0 or None")
        if not _finite(self.round_trip_cost) or self.round_trip_cost < 0:
            raise ValueError("round_trip_cost must be finite >= 0")
        if self.conditional_tail_loss is not None and (not _finite(self.conditional_tail_loss) or self.conditional_tail_loss < 0):
            raise ValueError("conditional_tail_loss must be finite >= 0 or None")
        if isinstance(self.horizon_sessions, bool) or not isinstance(self.horizon_sessions, int) or self.horizon_sessions < 1:
            raise ValueError("horizon_sessions must be integer >= 1")
        if self.category not in ("C", "D"):
            raise ValueError("ordinary tactical requires category C or D")
        if not isinstance(self.activated, bool) or not isinstance(self.vetoed, bool):
            raise ValueError("activated/vetoed must be bool")
        if not _finite(self.max_allocation_frac) or not 0.0 <= self.max_allocation_frac <= 1.0:
            raise ValueError("max_allocation_frac must be in [0,1]")


@dataclass(frozen=True)
class HierarchicalConfig:
    max_tactical_frac: float = 0.5
    kappa_uncertainty: float = 1.0
    gamma_tail: float = 0.5
    min_net_utility_rate: float = 0.0
    cash_reserve_floor_frac: float = 0.0
    max_asset_concentration: float = 1.0
    switching_cost_bps: float = 5.0

    def __post_init__(self) -> None:
        for name in ("max_tactical_frac", "cash_reserve_floor_frac", "max_asset_concentration"):
            v = getattr(self, name)
            if not _finite(v) or not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be in [0,1]")
        for name in ("kappa_uncertainty", "gamma_tail", "switching_cost_bps"):
            v = getattr(self, name)
            if not _finite(v) or v < 0:
                raise ValueError(f"{name} must be finite >= 0")
        if not _finite(self.min_net_utility_rate):
            raise ValueError("min_net_utility_rate must be finite")


def net_utility_rate(p: StrategyProposal, cfg: HierarchicalConfig) -> Optional[float]:
    """Per-session net utility. None if required inputs unknown (fail-closed)."""
    if p.uncertainty is None:
        return None
    if cfg.gamma_tail > 0 and p.conditional_tail_loss is None:
        return None
    tail = p.conditional_tail_loss if p.conditional_tail_loss is not None else 0.0
    numerator = (
        p.phi * p.expected_gross_return
        - cfg.kappa_uncertainty * p.uncertainty
        - p.round_trip_cost
        - cfg.gamma_tail * tail
    )
    return numerator / p.horizon_sessions


def eligible_proposals(
    proposals: Sequence[StrategyProposal], cfg: HierarchicalConfig
) -> list[tuple[StrategyProposal, float]]:
    """Filter to eligible (activated, not vetoed, C/D, positive net utility)."""
    out = []
    for p in proposals:
        if not p.activated or p.vetoed:
            continue
        if p.category not in ("C", "D"):
            continue
        u = net_utility_rate(p, cfg)
        if u is None or u <= cfg.min_net_utility_rate:
            continue
        out.append((p, u))
    return out


@dataclass
class HierarchicalResult:
    base: CostAwareResult
    core_weights: np.ndarray
    tactical_weights: np.ndarray
    tactical_frac: float
    selected_strategies: tuple[str, ...]
    netted_target: np.ndarray
    grants_authority: bool = False

    @property
    def weights(self) -> np.ndarray:
        return self.base.weights

    @property
    def solver_ok(self) -> bool:
        return self.base.solver_ok

    def as_dict(self) -> dict:
        d = self.base.as_dict()
        d.update({
            "core_weights": [float(x) for x in self.core_weights],
            "tactical_weights": [float(x) for x in self.tactical_weights],
            "tactical_frac": self.tactical_frac,
            "selected_strategies": list(self.selected_strategies),
            "netted_target": [float(x) for x in self.netted_target],
            "grants_authority": False,
        })
        return d


def allocate_hierarchical(
    core_weights: np.ndarray,
    proposals: Sequence[StrategyProposal],
    cov: np.ndarray,
    current_weights: np.ndarray,
    *,
    config: Optional[HierarchicalConfig] = None,
    risk_aversion: float = 2.0,
    cost_bps: float = 5.0,
    band_frac: float = 0.0,
    expected_returns=None,
    bounds=None,
    cost_bps_vector=None,
) -> HierarchicalResult:
    """L1/L2/L3 allocation. Wraps cost_aware_allocator. Fail-closed.

    If no eligible tactical proposal exists, tactical_frac=0 and the result is
    the Core book (plus cash). Never creates opposing cross-sleeve trades:
    targets are summed into one vector before netting against current holdings.

    DEFAULT (expected_returns is None): byte-for-byte legacy behavior; the
    netted target is delegated to cost_aware_allocator exactly as before. The
    `cost_bps` parameter remains unused by the legacy path (effective cost is
    config.switching_cost_bps); callers bind that config field explicitly (F1).

    OPT-IN (expected_returns provided): genuine forecasts drive solve_cost_aware
    and hard upper bounds bind the solved weights (F2 Option 1). Every proposal
    target vector must be exactly length n (F6) or the call fails closed.
    """
    cfg = config or HierarchicalConfig()
    core = np.asarray(core_weights, dtype=float)
    w0 = np.asarray(current_weights, dtype=float)
    C = np.asarray(cov, dtype=float)
    n = core.size
    if core.ndim != 1 or n < 1:
        raise OptimizationError("core_weights must be non-empty 1D")
    if w0.shape != (n,) or C.shape != (n, n):
        raise OptimizationError("shape mismatch")
    if not np.all(np.isfinite(core)) or np.any(core < 0) or core.sum() > 1.0 + 1e-9:
        raise OptimizationError("core_weights must be feasible long-only gross<=1")

    eligible = eligible_proposals(proposals, cfg)

    # L2: weight eligible strategies by positive net utility, capped.
    tactical = np.zeros(n)
    selected: list[str] = []
    if eligible:
        utilities = np.array([u for _, u in eligible], dtype=float)
        total_u = float(utilities.sum())
        raw_alloc = utilities / total_u if total_u > 0 else np.zeros(len(eligible))
        # Apply per-strategy caps then global tactical cap.
        capped = []
        for (p, _), a in zip(eligible, raw_alloc):
            capped.append(min(a, p.max_allocation_frac))
        capped = np.array(capped, dtype=float)
        s = float(capped.sum())
        if s > cfg.max_tactical_frac:
            capped = capped * (cfg.max_tactical_frac / s)
        for (p, _), a in zip(eligible, capped):
            if a > 0:
                tactical += a * p.target_weights
                selected.append(p.strategy_id)

    tactical_frac = float(tactical.sum())
    if tactical_frac > cfg.max_tactical_frac + 1e-9:
        tactical = tactical * (cfg.max_tactical_frac / tactical_frac)
        tactical_frac = float(tactical.sum())

    # L3: single netted target = core + tactical, capped per asset, gross<=1.
    target = core + tactical
    target = np.minimum(target, cfg.max_asset_concentration)
    gross = float(target.sum())
    max_gross = 1.0 - cfg.cash_reserve_floor_frac
    if gross > max_gross:
        target = target * (max_gross / gross)

    # Delegate to existing cost-aware allocator (switching cost inside objective).
    if expected_returns is None:
        # DEFAULT PATH — byte-for-byte unchanged legacy target-tracking call.
        base = cost_aware_allocator(
            target, C, risk_aversion=risk_aversion,
            current_weights=w0, band_frac=band_frac,
            cost_bps=cfg.switching_cost_bps,
        )
    else:
        # OPT-IN PATH (F2 Option 1): genuine expected returns drive the solve;
        # frozen sleeve caps bind the SOLVED weights via hard upper bounds.
        mu = np.asarray(expected_returns, dtype=float)
        if mu.ndim != 1 or mu.size != n:
            raise OptimizationError("expected_returns must be 1D of length n")
        if not np.all(np.isfinite(mu)):
            raise OptimizationError("expected_returns must be finite")
        # F6: refuse any proposal whose target vector is not exactly length n
        # (a size-1 vector would otherwise broadcast silently across assets).
        for p in proposals:
            tw = np.asarray(p.target_weights, dtype=float)
            if tw.shape != (n,):
                raise OptimizationError(
                    f"proposal {p.strategy_id} target_weights size {tw.size} != n {n}"
                )
        # Hard upper bounds. Default to the capped netted target, but never below
        # current holdings so risk REDUCTION remains feasible (caps bind additions).
        if bounds is None:
            ub = np.maximum(target, w0)
        else:
            ub = np.asarray(bounds, dtype=float)
            if ub.shape != (n,) or not np.all(np.isfinite(ub)) or np.any(ub < 0):
                raise OptimizationError("bounds must be finite non-negative 1D of length n")
        # Per-asset cost vector (cost_bridge) overrides the scalar switching cost.
        if cost_bps_vector is not None:
            c = np.asarray(cost_bps_vector, dtype=float)
            if c.shape != (n,) or not np.all(np.isfinite(c)) or np.any(c < 0):
                raise OptimizationError("cost_bps_vector must be finite non-negative 1D of length n")
        else:
            c = np.full(n, float(cfg.switching_cost_bps))
        # Mirror cost_aware_allocator band normalization for the direct solve.
        b = None
        if band_frac is not None:
            bf = np.asarray(band_frac, dtype=float)
            if bf.ndim == 0:
                bf = np.full(n, float(bf))
            if bf.shape != (n,) or not np.all(np.isfinite(bf)) or np.any(bf < 0):
                raise OptimizationError("band_frac must be finite non-negative scalar or 1D of length n")
            if np.any(bf > 0):
                b = bf
        base = solve_cost_aware(
            mu, C, w0, c, risk_aversion=risk_aversion,
            band_frac=b, max_gross=1.0, bounds=ub,
        )

    return HierarchicalResult(
        base=base,
        core_weights=core,
        tactical_weights=tactical,
        tactical_frac=tactical_frac,
        selected_strategies=tuple(selected),
        netted_target=target,
    )
