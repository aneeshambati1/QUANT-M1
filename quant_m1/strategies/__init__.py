"""Strategy contracts and fail-closed registry (Mission 2, E2/E3/E6).

A strategy may propose a position but can never authorize capital. The Risk
Kernel remains the final authority. This subpackage defines immutable strategy
contracts, a versioned registry, and data/evidence gating. It routes no orders.
"""

from .contracts import (
    EvidenceCategory,
    StrategyContract,
    StrategyStatus,
    ContractError,
)
from .registry import StrategyRegistry, RegistryError

__all__ = [
    "EvidenceCategory",
    "StrategyContract",
    "StrategyStatus",
    "ContractError",
    "StrategyRegistry",
    "RegistryError",
]
