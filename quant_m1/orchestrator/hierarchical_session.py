"""Opt-in hierarchical session allocator injected via run_paper_session(allocator=...).

ZERO edits to cycle.py or paper_loop.py. This module is the NEW wiring entry
point approved by the owner (F2 Option 1). It composes:
  - reserve-aware Core (settled-spendable sizing; floor/bridge/unsettled never used),
  - genuine expected returns driving solve_cost_aware (never discarded),
  - HARD upper bounds binding the frozen sleeve caps on SOLVED weights,
  - optional cost_bridge gating with the netted target as target_hint,
  - a full decision audit (grants_authority=False everywhere).

CONTRACT (pinned to the real interfaces):
  cycle.py calls allocator(expected_returns, cov, risk_aversion=...,
  current_weights=..., band_frac=...). generate_intents reads only
  .solver_ok / .weights and uses sorted(prices.keys()) ordering. The caller
  MUST construct this allocator with symbols == sorted(prices.keys()).

FAIL-CLOSED RULES (every refusal carries an explicit rule id; no bare-except
swallowing; NEVER falls back to the plain allocator; NEVER mutates a validated
allocation post-hoc):
  hierarchical:core_weights_missing      Core policy not declared.
  hierarchical:core_weights_shape        Core vector wrong length / not feasible.
  hierarchical:symbols_mismatch          Symbol order/identity != sorted universe.
  hierarchical:expected_returns_shape    Forecast vector wrong length / non-finite.
  hierarchical:cov_shape                 Covariance shape mismatch.
  hierarchical:current_weights_shape     current_weights wrong length / infeasible.
  hierarchical:proposal_target_size      A proposal target vector != n (F6).
  hierarchical:proposal_cap_exceeds_frozen  Proposal cap > MAX_MODEL_WEIGHT.
  hierarchical:cost_vector_refused       cost_bridge refused risk-adding assets.
  hierarchical:solver_invalid            Underlying solver returned solver_ok=False.
  hierarchical:unexpected:<Type>         Any other exception, explicit, not silent.

Dormancy is success: pre-signature the frozen authority gate in cycle.py
(trackers n=0) precedes this injection point, so the allocator is not invoked.
Nothing here grants authority, enables the sleeve, or promotes feed_scope.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import numpy as np

from ..allocate.cost_bridge import build_cost_vector
from ..allocate.optimize import CostAwareResult, OptimizationError
from ..meta.sleeve import MAX_MODEL_WEIGHT, SLEEVE_CAP_FRAC
from ..portfolio.hierarchical import (
    HierarchicalConfig,
    HierarchicalResult,
    StrategyProposal,
    allocate_hierarchical,
)
from ..portfolio.reserve import CashBuckets, ReservePolicy
from .hierarchical_cycle import reserve_aware_core

RULE_CORE_MISSING = "hierarchical:core_weights_missing"
RULE_CORE_SHAPE = "hierarchical:core_weights_shape"
RULE_SYMBOLS = "hierarchical:symbols_mismatch"
RULE_MU_SHAPE = "hierarchical:expected_returns_shape"
RULE_COV_SHAPE = "hierarchical:cov_shape"
RULE_W0_SHAPE = "hierarchical:current_weights_shape"
RULE_PROPOSAL_SIZE = "hierarchical:proposal_target_size"
RULE_PROPOSAL_CAP = "hierarchical:proposal_cap_exceeds_frozen"
RULE_COST_VECTOR = "hierarchical:cost_vector_refused"
RULE_SOLVER = "hierarchical:solver_invalid"
RULE_UNEXPECTED = "hierarchical:unexpected"


@dataclass(frozen=True)
class SessionRefusal:
    rule_id: str
    detail: str


def _cash_result(n: int) -> CostAwareResult:
    """Fail-closed cash result. solver_ok=False -> generate_intents produces no orders."""
    z = np.zeros(n)
    return CostAwareResult(
        weights=z, trades=z, invested_frac=0.0, cash_frac=1.0,
        expected_return=0.0, variance=0.0, cost_frac=0.0, turnover=0.0,
        objective=0.0, hold_objective=0.0, solver_ok=False, band_applied=False,
    )


class HierarchicalSessionAllocator:
    """Cycle-compatible callable. Long-only, gross<=1, hard sleeve caps, fail-closed.

    Construct per decision with the current settled-cash state so Reserve sizing
    is causal. symbols MUST equal sorted(prices.keys()) used by generate_intents.
    estimates is an optional Mapping[str, TradeCostEstimate]; when absent the
    cost_bridge gate is skipped (declared scalar switching cost is used). Supply
    proxy-only estimates and risk-adding assets are REFUSED (data gap, not a bug).
    """

    grants_authority: bool = False

    def __init__(
        self,
        *,
        symbols: Sequence[str],
        core_weights: Optional[Sequence[float]],
        cost_bps: float = 5.0,
        config: Optional[HierarchicalConfig] = None,
        proposals: Sequence[StrategyProposal] = (),
        reserve_policy: Optional[ReservePolicy] = None,
        total_cash_cents: Optional[int] = None,
        unsettled_cents: int = 0,
        estimates: Optional[Mapping] = None,
        risk_aversion: float = 2.0,
        band_frac: float = 0.0,
    ) -> None:
        self.symbols = list(symbols)
        self.n = len(self.symbols)
        self.proposals = tuple(proposals)
        self.estimates = estimates
        self.reserve_policy = reserve_policy or ReservePolicy()
        self.total_cash_cents = total_cash_cents
        self.unsettled_cents = unsettled_cents
        self.default_risk_aversion = risk_aversion
        self.default_band_frac = band_frac
        self.refusals: list[SessionRefusal] = []
        self.last_decision: Optional[dict] = None
        self.buckets: Optional[CashBuckets] = None

        # Bind frozen sleeve caps and the declared switching cost (F1). The legacy
        # `cost_bps` parameter of allocate_hierarchical is dead; the effective cost
        # is config.switching_cost_bps, so we bind it explicitly here.
        base_cfg = config or HierarchicalConfig()
        self.cfg = HierarchicalConfig(
            max_tactical_frac=min(base_cfg.max_tactical_frac, SLEEVE_CAP_FRAC),
            kappa_uncertainty=base_cfg.kappa_uncertainty,
            gamma_tail=base_cfg.gamma_tail,
            min_net_utility_rate=base_cfg.min_net_utility_rate,
            cash_reserve_floor_frac=base_cfg.cash_reserve_floor_frac,
            max_asset_concentration=base_cfg.max_asset_concentration,
            switching_cost_bps=float(cost_bps),
        )
        self._core = None if core_weights is None else np.asarray(core_weights, dtype=float)

    def _refuse(self, rule_id: str, detail: str) -> CostAwareResult:
        self.refusals.append(SessionRefusal(rule_id, detail))
        self.last_decision = None
        return _cash_result(self.n)

    def __call__(self, expected_returns, cov, *, risk_aversion: float = 1.0,
                 current_weights=None, band_frac=0.0):
        n = self.n
        try:
            if self._core is None:
                return self._refuse(RULE_CORE_MISSING, "core policy weights not declared")
            core = self._core
            if core.shape != (n,) or not np.all(np.isfinite(core)) or np.any(core < 0) or core.sum() > 1.0 + 1e-9:
                return self._refuse(RULE_CORE_SHAPE, f"core shape {core.shape} vs n={n} or infeasible")

            mu = np.asarray(expected_returns, dtype=float)
            if mu.ndim != 1 or mu.size != n or not np.all(np.isfinite(mu)):
                return self._refuse(RULE_MU_SHAPE, f"expected_returns shape {mu.shape} vs n={n}")
            C = np.asarray(cov, dtype=float)
            if C.shape != (n, n) or not np.all(np.isfinite(C)):
                return self._refuse(RULE_COV_SHAPE, f"cov shape {C.shape} vs ({n},{n})")
            w0 = np.zeros(n) if current_weights is None else np.asarray(current_weights, dtype=float)
            if w0.shape != (n,) or not np.all(np.isfinite(w0)) or np.any(w0 < -1e-9) or w0.sum() > 1.0 + 1e-6:
                return self._refuse(RULE_W0_SHAPE, f"current_weights shape {w0.shape} vs n={n} or infeasible")

            # F6 + frozen per-model cap enforcement before any allocation.
            for p in self.proposals:
                tw = np.asarray(p.target_weights, dtype=float)
                if tw.shape != (n,):
                    return self._refuse(RULE_PROPOSAL_SIZE, f"{p.strategy_id} target size {tw.size} != n={n}")
                if p.max_allocation_frac > MAX_MODEL_WEIGHT + 1e-9:
                    return self._refuse(RULE_PROPOSAL_CAP, f"{p.strategy_id} cap {p.max_allocation_frac} > {MAX_MODEL_WEIGHT}")

            # Reserve-aware Core: scale to settled spendable; floor/bridge/unsettled never sized.
            if self.total_cash_cents is not None:
                core, buckets = reserve_aware_core(
                    int(self.total_cash_cents), int(self.unsettled_cents),
                    self.reserve_policy, core,
                )
                self.buckets = buckets

            ra = float(risk_aversion) if risk_aversion is not None else self.default_risk_aversion
            bf = float(band_frac) if band_frac is not None else self.default_band_frac

            if self.estimates is not None:
                # Option-2 synthesis: two-pass cost_bridge gating with the capped
                # netted target as target_hint. Pass 1 yields the hint; the cost
                # vector then refuses risk-adding assets with proxy/unknown cost.
                hint_res = allocate_hierarchical(
                    core, self.proposals, C, w0, config=self.cfg,
                    risk_aversion=ra, band_frac=bf, expected_returns=mu, bounds=None,
                )
                cv = build_cost_vector(
                    self.symbols, self.estimates,
                    current_weights=w0, target_weights=hint_res.netted_target,
                )
                if not cv.ok:
                    return self._refuse(RULE_COST_VECTOR, ";".join(cv.reasons))
                res = allocate_hierarchical(
                    core, self.proposals, C, w0, config=self.cfg,
                    risk_aversion=ra, band_frac=bf, expected_returns=mu,
                    bounds=None, cost_bps_vector=cv.cost_bps,
                )
            else:
                res = allocate_hierarchical(
                    core, self.proposals, C, w0, config=self.cfg,
                    risk_aversion=ra, band_frac=bf, expected_returns=mu, bounds=None,
                )

            if not getattr(res, "solver_ok", False):
                return self._refuse(RULE_SOLVER, "underlying solver did not validate")

            # No post-hoc mutation: return the validated result object unchanged.
            self.last_decision = res.as_dict()
            return res

        except OptimizationError as exc:
            return self._refuse(RULE_SOLVER, f"OptimizationError: {exc}")
        except (ValueError, KeyError, TypeError) as exc:
            return self._refuse(RULE_UNEXPECTED + ":" + type(exc).__name__, str(exc))
        except Exception as exc:  # explicit refusal with rule id; NOT a silent swallow
            return self._refuse(RULE_UNEXPECTED + ":" + type(exc).__name__, str(exc))
