"""Shared base for Phase 1 strategies (E6).

A strategy computes a causal signal from a price panel at an explicit cutoff.
It never uses future rows. Missing required data -> unavailable (fail-closed).
The expected-return interface returns a per-asset vector; magnitudes are
explicitly uncalibrated placeholders unless evidence is supplied. No authority.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from ...data.capabilities import DataCapabilities, DataTier
from ...research.signals import _validated_cutoff


@dataclass(frozen=True)
class StrategySignal:
    """Output of a strategy's causal computation.

    available: False when required data is missing (fail-closed).
    expected_returns: per-asset vector (uncalibrated placeholder magnitudes).
    activation: whether the opportunity condition holds at the cutoff.
    veto: whether a blocking condition holds.
    diagnostics: honest metadata (never fabricates unavailable inputs).
    """
    strategy_id: str
    available: bool
    expected_returns: Optional[np.ndarray]
    activation: bool
    veto: bool
    horizon_sessions: int
    diagnostics: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "strategy_id": self.strategy_id,
            "available": self.available,
            "activation": self.activation,
            "veto": self.veto,
            "horizon_sessions": self.horizon_sessions,
            "expected_returns": (
                [float(x) for x in self.expected_returns]
                if self.expected_returns is not None else None
            ),
            "diagnostics": self.diagnostics,
            "grants_authority": False,
        }


class Phase1Strategy:
    """Base class. Subclasses set metadata and implement _compute."""

    strategy_id: str = "BASE"
    family_id: str = "unknown"
    min_data_tier: DataTier = DataTier.TIER_0
    required_fields: tuple[str, ...] = ("close_prices",)
    horizon_min: int = 1
    horizon_max: int = 20

    def data_available(self, capabilities: DataCapabilities) -> bool:
        return capabilities.meets_minimum(self.min_data_tier)

    def compute(
        self,
        close: pd.DataFrame,
        i: int,
        *,
        as_of: int | None = None,
        capabilities: Optional[DataCapabilities] = None,
        extra: Optional[dict] = None,
    ) -> StrategySignal:
        """Validate cutoff, check data availability, then compute causally.

        extra carries optional verified inputs (volume, atr, spread). Missing
        required extras -> unavailable. Never substitutes future data.
        """
        cutoff = _validated_cutoff(close, i, as_of)
        caps = capabilities
        if caps is not None and not self.data_available(caps):
            return StrategySignal(
                self.strategy_id, False, None, False, True,
                self.horizon_min,
                {"reason": "insufficient_data_tier",
                 "min_tier": int(self.min_data_tier)},
            )
        return self._compute(close, cutoff, extra or {})

    def _compute(self, close: pd.DataFrame, cutoff: int, extra: dict) -> StrategySignal:
        raise NotImplementedError
