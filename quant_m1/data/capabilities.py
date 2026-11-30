"""Data-capability validation layer (Mission 2, E7).

Every strategy declares a minimum data tier. This module verifies whether the
actually-available data satisfies that tier. It never fabricates capabilities:
missing fields remain UNKNOWN/unavailable, and the current close-only non-PIT
ETF panel is classified strictly as Tier 0.

Tiers (monotonic; higher requires all lower-tier guarantees):
  Tier 0: close-only, non-PIT ETF panel (current frozen panel).
  Tier 1: PIT ETF OHLCV + corporate actions + delisted ETF coverage + vol data.
  Tier 2: PIT equity prices + fundamentals + earnings/consensus timestamps.
  Tier 3: timestamped event/news + intraday bars + spread/NBBO.
  Tier 4: forward shadow/paper capture + broker-confirmed execution info.

This module grants no authority and routes no orders. It is a pure predicate
layer used by the strategy registry and evidence framework to fail closed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Mapping, Optional


class DataTier(IntEnum):
    TIER_0 = 0
    TIER_1 = 1
    TIER_2 = 2
    TIER_3 = 3
    TIER_4 = 4


# Required capability flags per tier. A tier is satisfied only if ALL its
# required flags (and every lower tier's flags) are explicitly True.
_TIER_REQUIREMENTS: dict[DataTier, tuple[str, ...]] = {
    DataTier.TIER_0: ("close_prices",),
    DataTier.TIER_1: (
        "pit_timestamps", "ohlcv", "corporate_actions",
        "delisted_coverage", "volatility_data",
    ),
    DataTier.TIER_2: (
        "pit_equity_prices", "fundamentals",
        "earnings_timestamps", "consensus_timestamps",
    ),
    DataTier.TIER_3: (
        "event_publication_timestamps", "event_availability_timestamps",
        "intraday_bars", "spread_nbbo",
    ),
    DataTier.TIER_4: (
        "forward_paper_capture", "broker_confirmed_fills",
    ),
}

ALL_CAPABILITY_FLAGS: tuple[str, ...] = tuple(
    flag for tier in DataTier for flag in _TIER_REQUIREMENTS[tier]
)


def _is_true(value: object) -> bool:
    """Only explicit boolean True counts. Missing/None/1/'yes' do NOT."""
    return value is True


@dataclass(frozen=True)
class DataCapabilities:
    """Immutable snapshot of which data capabilities are verified available.

    Unknown or unverified capabilities are stored as False (fail-closed). The
    caller must set a flag True only when it has genuine verification. A
    close-only non-PIT panel sets only close_prices=True.
    """
    flags: Mapping[str, bool] = field(default_factory=dict)
    source_label: str = "unknown"

    def __post_init__(self) -> None:
        if not isinstance(self.flags, Mapping):
            raise ValueError("flags must be a mapping")
        normalized: dict[str, bool] = {}
        for key, value in self.flags.items():
            if not isinstance(key, str) or not key:
                raise ValueError("capability keys must be non-empty strings")
            normalized[key] = _is_true(value)
        object.__setattr__(self, "flags", normalized)
        if not isinstance(self.source_label, str) or not self.source_label.strip():
            raise ValueError("source_label must be a non-empty string")

    def has(self, flag: str) -> bool:
        return _is_true(self.flags.get(flag, False))

    def tier_satisfied(self, tier: DataTier) -> bool:
        """True only if every required flag for this tier AND all lower tiers
        is explicitly verified True."""
        if not isinstance(tier, DataTier):
            return False
        for required_tier in DataTier:
            if required_tier > tier:
                break
            for flag in _TIER_REQUIREMENTS[required_tier]:
                if not self.has(flag):
                    return False
        return True

    def highest_tier(self) -> DataTier:
        """Highest tier fully satisfied. Defaults to TIER_0 only if close
        prices are verified; otherwise raises (no usable data at all)."""
        if not self.has("close_prices"):
            raise ValueError("no close prices verified; no data tier available")
        best = DataTier.TIER_0
        for tier in DataTier:
            if self.tier_satisfied(tier):
                best = tier
        return best

    def meets_minimum(self, minimum: DataTier) -> bool:
        """Fail-closed predicate used by the registry."""
        if not isinstance(minimum, DataTier):
            return False
        return self.tier_satisfied(minimum)

    def missing_for(self, tier: DataTier) -> tuple[str, ...]:
        """Diagnostic: which required flags are missing for a target tier."""
        if not isinstance(tier, DataTier):
            return tuple(ALL_CAPABILITY_FLAGS)
        missing: list[str] = []
        for required_tier in DataTier:
            if required_tier > tier:
                break
            for flag in _TIER_REQUIREMENTS[required_tier]:
                if not self.has(flag):
                    missing.append(flag)
        return tuple(missing)

    def report(self) -> dict:
        return {
            "source_label": self.source_label,
            "verified_flags": sorted(k for k, v in self.flags.items() if v),
            "highest_tier": int(self.highest_tier()) if self.has("close_prices") else None,
            "grants_authority": False,
            "disclosure": "Capability verification only. No authority, no routing.",
        }


def current_close_only_panel() -> DataCapabilities:
    """The current frozen ETF panel: close-only, non-PIT. Tier 0 exactly.

    This is the honest classification of evidence/panel_real_v1.csv. It must
    never be upgraded without genuine PIT/OHLCV/corporate-action verification.
    """
    return DataCapabilities(
        flags={"close_prices": True},
        source_label="frozen_close_only_non_pit_etf_panel",
    )


def verify_strategy_data(
    capabilities: DataCapabilities, minimum_tier: DataTier
) -> dict:
    """Registry helper: returns availability + diagnostics, fail-closed.

    available is True only when the minimum tier is fully satisfied. Missing
    flags are reported honestly; nothing is fabricated.
    """
    if not isinstance(capabilities, DataCapabilities):
        return {"available": False, "reason": "invalid_capabilities", "missing": list(ALL_CAPABILITY_FLAGS)}
    if not isinstance(minimum_tier, DataTier):
        return {"available": False, "reason": "invalid_minimum_tier", "missing": []}
    available = capabilities.meets_minimum(minimum_tier)
    return {
        "available": bool(available),
        "minimum_tier": int(minimum_tier),
        "missing": list(capabilities.missing_for(minimum_tier)),
        "reason": "satisfied" if available else "insufficient_data_tier",
    }
