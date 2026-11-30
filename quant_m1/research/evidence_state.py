"""Evidence state machine (Mission 2, E4/E5).

Classifies a strategy into Category A/B/C/D and computes a bounded evidence
shrinkage factor. This is a research-governance layer: it decides what KIND of
paper activity a strategy may participate in, never granting live capital or
overriding the Risk Kernel.

Categories:
  A INVALID      -> integrity failure; zero capital; quarantine until repaired.
  B INCONCLUSIVE -> integrity ok, insufficient evidence; shadow/experimental only.
  C CONDITIONAL  -> clean causal + conditional OOS evidence; capped tactical paper.
  D ROBUST       -> multi-regime + portfolio contribution; higher paper cap.

Integrity failures (E4 Category A triggers) are hard vetoes: any one forces A
regardless of statistical evidence. Statistical diagnostics (DSR/PBO/SPA/MCS/
Shapley) are inputs, NOT universal pass/fail gates; there is no universal t>3.

Evidence shrinkage (E5) is a configurable bounded policy:
  phi = tier_cap * effective_sample_fraction * degradation_factor
  effective_sample_fraction = N_eff / (N_eff + N0)
All factors clamped to [0, 1]. This is a proposed engineering policy, not a
universally optimal formula; it must be evaluated via walk-forward tests.

This module grants no authority and routes no orders.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Optional


class EvidenceCategory(Enum):
    INVALID = "A"
    INCONCLUSIVE = "B"
    CONDITIONAL = "C"
    ROBUST = "D"


# Hard integrity vetoes (E4 Category A). Any True forces INVALID.
INTEGRITY_FLAGS: tuple[str, ...] = (
    "lookahead_leakage",
    "invalid_pit_provenance",
    "impossible_fill",
    "missing_cost_accounting",
    "broken_cash_conservation",
    "invalid_settlement",
    "timestamp_inversion",
    "risk_kernel_bypass",
    "data_lineage_corruption",
    "incorrect_execution_attribution",
)


def _clamp01(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return 0.0
    return float(max(0.0, min(1.0, value)))


def _is_true(value: object) -> bool:
    return value is True


@dataclass(frozen=True)
class ShrinkageConfig:
    """Explicit, bounded shrinkage policy parameters (no hidden constants)."""
    n0: float = 30.0
    tier_cap_conditional: float = 0.5
    tier_cap_robust: float = 1.0
    degradation_floor: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.n0, bool) or not isinstance(self.n0, (int, float)) or self.n0 <= 0:
            raise ValueError("n0 must be a positive number")
        for name in ("tier_cap_conditional", "tier_cap_robust", "degradation_floor"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f"{name} must be finite")
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.tier_cap_conditional > self.tier_cap_robust:
            raise ValueError("tier_cap_conditional must be <= tier_cap_robust")


@dataclass(frozen=True)
class EvidenceInputs:
    """Validated inputs for classification. Missing statistics stay None.

    integrity: mapping of INTEGRITY_FLAGS -> bool (True = failure detected).
    causal_integrity_clean: explicit bool; False/None blocks C/D.
    conditional_oos_positive: after-cost conditional OOS evidence positive.
    distinct_activating_conditions: count of distinct activating instances.
    conditional_tail_acceptable: bool.
    cost_stress_survived: bool.
    effective_sample_size: N_eff (float >= 0) or None.
    activation_predicate_stable: bool.
    multi_regime_evidence: bool (required for D).
    portfolio_contribution_proven: bool (required for D).
    degradation_factor: [0,1] decay from regime shift / decay diagnostics.
    """
    integrity: Mapping[str, bool] = field(default_factory=dict)
    causal_integrity_clean: Optional[bool] = None
    conditional_oos_positive: Optional[bool] = None
    distinct_activating_conditions: int = 0
    conditional_tail_acceptable: Optional[bool] = None
    cost_stress_survived: Optional[bool] = None
    effective_sample_size: Optional[float] = None
    activation_predicate_stable: Optional[bool] = None
    multi_regime_evidence: Optional[bool] = None
    portfolio_contribution_proven: Optional[bool] = None
    degradation_factor: float = 1.0
    min_distinct_conditions: int = 3
    min_effective_sample: float = 20.0

    def __post_init__(self) -> None:
        if not isinstance(self.integrity, Mapping):
            raise ValueError("integrity must be a mapping")
        if isinstance(self.distinct_activating_conditions, bool) or not isinstance(
            self.distinct_activating_conditions, int
        ) or self.distinct_activating_conditions < 0:
            raise ValueError("distinct_activating_conditions must be a nonnegative integer")
        if self.effective_sample_size is not None:
            if isinstance(self.effective_sample_size, bool) or not isinstance(
                self.effective_sample_size, (int, float)
            ) or not math.isfinite(self.effective_sample_size) or self.effective_sample_size < 0:
                raise ValueError("effective_sample_size must be finite and >= 0 or None")
        if isinstance(self.min_distinct_conditions, bool) or not isinstance(
            self.min_distinct_conditions, int
        ) or self.min_distinct_conditions < 1:
            raise ValueError("min_distinct_conditions must be an integer >= 1")
        if isinstance(self.min_effective_sample, bool) or not isinstance(
            self.min_effective_sample, (int, float)
        ) or self.min_effective_sample <= 0:
            raise ValueError("min_effective_sample must be positive")

    def has_integrity_failure(self) -> bool:
        return any(_is_true(self.integrity.get(flag, False)) for flag in INTEGRITY_FLAGS)


def classify(inputs: EvidenceInputs) -> EvidenceCategory:
    """Deterministic, fail-closed classification.

    Order:
      1. Any integrity failure -> A.
      2. Causal integrity not explicitly clean -> B (cannot reach C/D).
      3. Conditional requirements unmet -> B.
      4. Conditional met + multi-regime + portfolio contribution -> D.
      5. Conditional met otherwise -> C.
    Unknown/None booleans are treated as not-satisfied (fail closed).
    """
    if not isinstance(inputs, EvidenceInputs):
        return EvidenceCategory.INVALID
    if inputs.has_integrity_failure():
        return EvidenceCategory.INVALID
    if inputs.causal_integrity_clean is not True:
        return EvidenceCategory.INCONCLUSIVE

    conditional_ok = (
        inputs.conditional_oos_positive is True
        and inputs.distinct_activating_conditions >= inputs.min_distinct_conditions
        and inputs.conditional_tail_acceptable is True
        and inputs.cost_stress_survived is True
        and inputs.effective_sample_size is not None
        and inputs.effective_sample_size >= inputs.min_effective_sample
        and inputs.activation_predicate_stable is True
    )
    if not conditional_ok:
        return EvidenceCategory.INCONCLUSIVE

    if inputs.multi_regime_evidence is True and inputs.portfolio_contribution_proven is True:
        return EvidenceCategory.ROBUST
    return EvidenceCategory.CONDITIONAL


def evidence_shrinkage(
    category: EvidenceCategory,
    inputs: EvidenceInputs,
    config: Optional[ShrinkageConfig] = None,
) -> float:
    """Bounded phi in [0,1]. A and B yield 0 (no ordinary capital)."""
    cfg = config or ShrinkageConfig()
    if category in (EvidenceCategory.INVALID, EvidenceCategory.INCONCLUSIVE):
        return 0.0
    n_eff = inputs.effective_sample_size
    if n_eff is None or n_eff <= 0:
        return 0.0
    esfrac = _clamp01(n_eff / (n_eff + cfg.n0))
    degradation = _clamp01(max(cfg.degradation_floor, inputs.degradation_factor))
    tier_cap = (
        cfg.tier_cap_robust if category is EvidenceCategory.ROBUST
        else cfg.tier_cap_conditional
    )
    return _clamp01(tier_cap * esfrac * degradation)


def authority_envelope(category: EvidenceCategory) -> dict:
    """What kind of paper activity each category permits. No live capital."""
    if category is EvidenceCategory.INVALID:
        return {"ordinary_tactical": False, "shadow": False, "quarantine": True,
                "live_capital": False}
    if category is EvidenceCategory.INCONCLUSIVE:
        return {"ordinary_tactical": False, "shadow": True, "quarantine": False,
                "live_capital": False}
    if category is EvidenceCategory.CONDITIONAL:
        return {"ordinary_tactical": True, "shadow": True, "quarantine": False,
                "capped": True, "live_capital": False}
    return {"ordinary_tactical": True, "shadow": True, "quarantine": False,
            "capped": True, "higher_paper_cap": True, "live_capital": False}


def evaluate(
    inputs: EvidenceInputs, config: Optional[ShrinkageConfig] = None
) -> dict:
    """Full audit-friendly evaluation. Grants no authority."""
    category = classify(inputs)
    phi = evidence_shrinkage(category, inputs, config)
    return {
        "category": category.value,
        "phi": phi,
        "integrity_failure": inputs.has_integrity_failure(),
        "authority": authority_envelope(category),
        "grants_authority": False,
        "disclosure": "Evidence governance only. No live capital, no Risk Kernel override.",
    }
