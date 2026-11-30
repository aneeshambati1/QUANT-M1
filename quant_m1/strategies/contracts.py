"""Immutable Strategy Contract (Mission 2, E2).

Every strategy declares its identity, economic mechanism, data requirements,
evidence category, activation/veto predicates, horizon bounds, risk budget, and
attribution policy. A contract is frozen once created; changing it requires a
new version. A strategy may propose a position but cannot authorize capital.

This module grants no authority and routes no orders.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Mapping, Optional

from ..data.capabilities import DataTier


class ContractError(ValueError):
    """Raised when a strategy contract is invalid."""


class EvidenceCategory(Enum):
    INVALID = "A"          # integrity failure -> quarantine, zero capital
    INCONCLUSIVE = "B"     # integrity ok, insufficient evidence -> shadow only
    CONDITIONAL = "C"      # clean causal + conditional OOS evidence -> capped tactical
    ROBUST = "D"           # multi-regime + portfolio contribution -> higher paper cap


class StrategyStatus(Enum):
    REGISTERED = "registered"
    ACTIVE = "active"
    QUARANTINED = "quarantined"
    RETIRED = "retired"


# Predicate signature: (context_mapping) -> bool. Must be deterministic and
# must not mutate context. Activation True means opportunity condition holds;
# veto True means block. Unknown/missing context must fail closed inside the
# predicate (return False for activation, True for veto when uncertain).
Predicate = Callable[[Mapping], bool]


def _nonempty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{name} must be a non-empty string")
    return value


def _finite_nonneg(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ContractError(f"{name} must be a finite number")
    if value < 0:
        raise ContractError(f"{name} must be >= 0")
    return float(value)


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ContractError(f"{name} must be an integer >= 1")
    return value


@dataclass(frozen=True)
class StrategyContract:
    """Frozen, versioned strategy declaration.

    Fields mirror E2. Predicates are stored as callables; they are evaluated by
    the registry against a supplied context, never by this dataclass.
    """
    strategy_id: str
    version: str
    family_id: str
    economic_mechanism: str
    universe: str
    phase: int
    min_data_tier: DataTier
    required_fields: tuple[str, ...]
    evidence_category: EvidenceCategory
    activation_predicate: Predicate
    veto_predicates: tuple[Predicate, ...]
    horizon_min: int
    horizon_max: int
    thesis_invalidation: tuple[str, ...]
    entry_protocol: str
    exit_protocol: str
    liquidity_requirement: str
    cost_profile_bps: float
    max_allocation_frac: float
    risk_budget_frac: float
    attribution_policy: str
    status: StrategyStatus = StrategyStatus.REGISTERED

    def __post_init__(self) -> None:
        _nonempty_str(self.strategy_id, "strategy_id")
        _nonempty_str(self.version, "version")
        _nonempty_str(self.family_id, "family_id")
        _nonempty_str(self.economic_mechanism, "economic_mechanism")
        _nonempty_str(self.universe, "universe")
        _nonempty_str(self.entry_protocol, "entry_protocol")
        _nonempty_str(self.exit_protocol, "exit_protocol")
        _nonempty_str(self.liquidity_requirement, "liquidity_requirement")
        _nonempty_str(self.attribution_policy, "attribution_policy")

        if isinstance(self.phase, bool) or not isinstance(self.phase, int) or self.phase not in (1, 2):
            raise ContractError("phase must be 1 or 2")
        if not isinstance(self.min_data_tier, DataTier):
            raise ContractError("min_data_tier must be a DataTier")
        if not isinstance(self.evidence_category, EvidenceCategory):
            raise ContractError("evidence_category must be an EvidenceCategory")
        if not isinstance(self.status, StrategyStatus):
            raise ContractError("status must be a StrategyStatus")

        if not isinstance(self.required_fields, tuple) or any(
            not isinstance(f, str) or not f for f in self.required_fields
        ):
            raise ContractError("required_fields must be a tuple of non-empty strings")
        if not isinstance(self.veto_predicates, tuple) or any(
            not callable(v) for v in self.veto_predicates
        ):
            raise ContractError("veto_predicates must be a tuple of callables")
        if not callable(self.activation_predicate):
            raise ContractError("activation_predicate must be callable")
        if not isinstance(self.thesis_invalidation, tuple) or any(
            not isinstance(t, str) or not t for t in self.thesis_invalidation
        ):
            raise ContractError("thesis_invalidation must be a tuple of non-empty strings")

        hmin = _positive_int(self.horizon_min, "horizon_min")
        hmax = _positive_int(self.horizon_max, "horizon_max")
        if hmin > hmax:
            raise ContractError("horizon_min must be <= horizon_max")

        _finite_nonneg(self.cost_profile_bps, "cost_profile_bps")
        max_alloc = _finite_nonneg(self.max_allocation_frac, "max_allocation_frac")
        risk_budget = _finite_nonneg(self.risk_budget_frac, "risk_budget_frac")
        if max_alloc > 1.0:
            raise ContractError("max_allocation_frac must be <= 1")
        if risk_budget > 1.0:
            raise ContractError("risk_budget_frac must be <= 1")

    def key(self) -> tuple[str, str]:
        """Unique identity: (strategy_id, version)."""
        return (self.strategy_id, self.version)

    def is_invalid(self) -> bool:
        return self.evidence_category is EvidenceCategory.INVALID

    def allows_ordinary_tactical(self) -> bool:
        """Only Category C or D may compete for ordinary tactical paper capital.
        Category B is shadow/experimental only; A is quarantined."""
        return self.evidence_category in (EvidenceCategory.CONDITIONAL, EvidenceCategory.ROBUST)

    def snapshot(self) -> dict:
        return {
            "strategy_id": self.strategy_id,
            "version": self.version,
            "family_id": self.family_id,
            "phase": self.phase,
            "min_data_tier": int(self.min_data_tier),
            "evidence_category": self.evidence_category.value,
            "status": self.status.value,
            "horizon": [self.horizon_min, self.horizon_max],
            "max_allocation_frac": self.max_allocation_frac,
            "risk_budget_frac": self.risk_budget_frac,
            "required_fields": list(self.required_fields),
            "grants_authority": False,
        }
