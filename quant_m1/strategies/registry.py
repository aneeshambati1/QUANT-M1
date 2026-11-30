"""Fail-closed Strategy Registry (Mission 2, E3).

Unique (strategy_id, version) keys. Immutable contracts. Schema validation via
the contract dataclass. Explicit status. Data-availability and evidence-tier
verification before a strategy can be considered available. Activation/veto
handling against a supplied context. Audit-friendly snapshots.

A registered strategy never gains capital authority here. The Risk Kernel and
contribution trackers remain the only authority path. This module routes no
orders.
"""
from __future__ import annotations

from typing import Mapping, Optional

from ..data.capabilities import DataCapabilities, DataTier, verify_strategy_data
from .contracts import (
    ContractError,
    EvidenceCategory,
    StrategyContract,
    StrategyStatus,
)


class RegistryError(ValueError):
    """Raised on registry integrity violations."""


class StrategyRegistry:
    def __init__(self) -> None:
        self._contracts: dict[tuple[str, str], StrategyContract] = {}

    def register(self, contract: StrategyContract) -> None:
        if not isinstance(contract, StrategyContract):
            raise RegistryError("only StrategyContract instances may be registered")
        key = contract.key()
        if key in self._contracts:
            existing = self._contracts[key]
            if existing != contract:
                raise RegistryError(
                    f"contract {key} already registered with different terms; "
                    "use a new version"
                )
            return  # idempotent identical re-registration
        self._contracts[key] = contract

    def get(self, strategy_id: str, version: str) -> Optional[StrategyContract]:
        return self._contracts.get((strategy_id, version))

    def latest(self, strategy_id: str) -> Optional[StrategyContract]:
        versions = [c for (sid, _), c in self._contracts.items() if sid == strategy_id]
        if not versions:
            return None
        return sorted(versions, key=lambda c: c.version)[-1]

    def all(self) -> tuple[StrategyContract, ...]:
        return tuple(self._contracts.values())

    def quarantine(self, strategy_id: str, version: str) -> StrategyContract:
        """Return a quarantined copy (Category A behavior). Immutable original
        is replaced by a new frozen contract with QUARANTINED status."""
        c = self._require(strategy_id, version)
        q = StrategyContract(
            **{**c.__dict__, "status": StrategyStatus.QUARANTINED,
               "evidence_category": EvidenceCategory.INVALID}
        )
        self._contracts[(strategy_id, version)] = q
        return q

    def _require(self, strategy_id: str, version: str) -> StrategyContract:
        c = self.get(strategy_id, version)
        if c is None:
            raise RegistryError(f"unknown contract {strategy_id}:{version}")
        return c

    def availability(
        self,
        strategy_id: str,
        version: str,
        capabilities: DataCapabilities,
        context: Optional[Mapping] = None,
    ) -> dict:
        """Fail-closed availability decision.

        available is True ONLY when:
          - contract exists and is not quarantined/retired/invalid,
          - minimum data tier is satisfied,
          - all required fields are present in context,
          - activation predicate returns True,
          - no veto predicate returns True.

        Missing context or predicate errors fail closed (available=False).
        Ordinary-tactical eligibility additionally requires Category C/D.
        """
        c = self.get(strategy_id, version)
        if c is None:
            return {"available": False, "reason": "unknown_contract"}
        if c.status in (StrategyStatus.QUARANTINED, StrategyStatus.RETIRED):
            return {"available": False, "reason": f"status_{c.status.value}"}
        if c.is_invalid():
            return {"available": False, "reason": "evidence_invalid"}

        data_check = verify_strategy_data(capabilities, c.min_data_tier)
        if not data_check["available"]:
            return {"available": False, "reason": "insufficient_data_tier",
                    "missing": data_check["missing"]}

        ctx = context if isinstance(context, Mapping) else {}
        missing_fields = [f for f in c.required_fields if f not in ctx]
        if missing_fields:
            return {"available": False, "reason": "missing_required_fields",
                    "missing": missing_fields}

        try:
            activated = bool(c.activation_predicate(ctx))
        except Exception:
            return {"available": False, "reason": "activation_predicate_error"}
        if not activated:
            return {"available": False, "reason": "activation_condition_false"}

        for veto in c.veto_predicates:
            try:
                if bool(veto(ctx)):
                    return {"available": False, "reason": "veto_triggered"}
            except Exception:
                return {"available": False, "reason": "veto_predicate_error"}

        return {
            "available": True,
            "reason": "satisfied",
            "ordinary_tactical_eligible": c.allows_ordinary_tactical(),
            "evidence_category": c.evidence_category.value,
            "max_allocation_frac": c.max_allocation_frac,
        }

    def snapshot(self) -> dict:
        return {
            "n_contracts": len(self._contracts),
            "contracts": [c.snapshot() for c in self._contracts.values()],
            "grants_authority": False,
            "disclosure": "Registry only. No capital authority, no order routing.",
        }
