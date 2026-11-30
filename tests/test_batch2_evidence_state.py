"""Batch 2 sub-step 2c: evidence state machine (E4/E5)."""
from __future__ import annotations

import pytest

from quant_m1.research.evidence_state import (
    EvidenceCategory,
    EvidenceInputs,
    ShrinkageConfig,
    INTEGRITY_FLAGS,
    classify,
    evidence_shrinkage,
    authority_envelope,
    evaluate,
)


def _conditional_inputs(**overrides):
    base = dict(
        integrity={},
        causal_integrity_clean=True,
        conditional_oos_positive=True,
        distinct_activating_conditions=5,
        conditional_tail_acceptable=True,
        cost_stress_survived=True,
        effective_sample_size=50.0,
        activation_predicate_stable=True,
        multi_regime_evidence=False,
        portfolio_contribution_proven=False,
        degradation_factor=1.0,
    )
    base.update(overrides)
    return EvidenceInputs(**base)


class TestClassification:
    def test_integrity_failure_forces_invalid(self):
        for flag in INTEGRITY_FLAGS:
            inp = _conditional_inputs(integrity={flag: True})
            assert classify(inp) is EvidenceCategory.INVALID

    def test_no_causal_clean_is_inconclusive(self):
        assert classify(_conditional_inputs(causal_integrity_clean=None)) is EvidenceCategory.INCONCLUSIVE
        assert classify(_conditional_inputs(causal_integrity_clean=False)) is EvidenceCategory.INCONCLUSIVE

    def test_conditional_met(self):
        assert classify(_conditional_inputs()) is EvidenceCategory.CONDITIONAL

    def test_insufficient_conditions_is_inconclusive(self):
        assert classify(_conditional_inputs(distinct_activating_conditions=1)) is EvidenceCategory.INCONCLUSIVE

    def test_insufficient_sample_is_inconclusive(self):
        assert classify(_conditional_inputs(effective_sample_size=5.0)) is EvidenceCategory.INCONCLUSIVE
        assert classify(_conditional_inputs(effective_sample_size=None)) is EvidenceCategory.INCONCLUSIVE

    def test_unknown_boolean_fails_closed(self):
        assert classify(_conditional_inputs(cost_stress_survived=None)) is EvidenceCategory.INCONCLUSIVE

    def test_robust_requires_multi_regime_and_contribution(self):
        assert classify(_conditional_inputs(multi_regime_evidence=True,
                                            portfolio_contribution_proven=True)) is EvidenceCategory.ROBUST
        assert classify(_conditional_inputs(multi_regime_evidence=True,
                                            portfolio_contribution_proven=False)) is EvidenceCategory.CONDITIONAL

    def test_invalid_input_object(self):
        assert classify("not_inputs") is EvidenceCategory.INVALID  # type: ignore[arg-type]


class TestShrinkage:
    def test_invalid_and_inconclusive_zero(self):
        assert evidence_shrinkage(EvidenceCategory.INVALID, _conditional_inputs()) == 0.0
        assert evidence_shrinkage(EvidenceCategory.INCONCLUSIVE, _conditional_inputs()) == 0.0

    def test_conditional_bounded(self):
        phi = evidence_shrinkage(EvidenceCategory.CONDITIONAL, _conditional_inputs())
        assert 0.0 <= phi <= 0.5

    def test_robust_higher_cap(self):
        inp = _conditional_inputs(multi_regime_evidence=True, portfolio_contribution_proven=True)
        phi_c = evidence_shrinkage(EvidenceCategory.CONDITIONAL, inp)
        phi_d = evidence_shrinkage(EvidenceCategory.ROBUST, inp)
        assert phi_d >= phi_c
        assert phi_d <= 1.0

    def test_degradation_reduces_phi(self):
        full = evidence_shrinkage(EvidenceCategory.CONDITIONAL, _conditional_inputs(degradation_factor=1.0))
        decayed = evidence_shrinkage(EvidenceCategory.CONDITIONAL, _conditional_inputs(degradation_factor=0.2))
        assert decayed < full

    def test_effective_sample_fraction_formula(self):
        cfg = ShrinkageConfig(n0=30.0, tier_cap_conditional=1.0, tier_cap_robust=1.0)
        inp = _conditional_inputs(effective_sample_size=30.0, degradation_factor=1.0)
        phi = evidence_shrinkage(EvidenceCategory.CONDITIONAL, inp, cfg)
        assert phi == pytest.approx(30.0 / (30.0 + 30.0))

    def test_config_validation(self):
        with pytest.raises(ValueError):
            ShrinkageConfig(n0=0)
        with pytest.raises(ValueError):
            ShrinkageConfig(tier_cap_conditional=0.9, tier_cap_robust=0.5)
        with pytest.raises(ValueError):
            ShrinkageConfig(tier_cap_robust=1.5)


class TestAuthorityEnvelope:
    def test_invalid_quarantine_no_live(self):
        env = authority_envelope(EvidenceCategory.INVALID)
        assert env["quarantine"] is True
        assert env["ordinary_tactical"] is False
        assert env["live_capital"] is False

    def test_inconclusive_shadow_only(self):
        env = authority_envelope(EvidenceCategory.INCONCLUSIVE)
        assert env["shadow"] is True
        assert env["ordinary_tactical"] is False
        assert env["live_capital"] is False

    def test_conditional_capped_tactical(self):
        env = authority_envelope(EvidenceCategory.CONDITIONAL)
        assert env["ordinary_tactical"] is True
        assert env["capped"] is True
        assert env["live_capital"] is False

    def test_robust_higher_paper_cap_no_live(self):
        env = authority_envelope(EvidenceCategory.ROBUST)
        assert env["higher_paper_cap"] is True
        assert env["live_capital"] is False

    def test_evaluate_no_authority(self):
        rep = evaluate(_conditional_inputs())
        assert rep["grants_authority"] is False
        assert rep["category"] == "C"
        assert 0.0 <= rep["phi"] <= 1.0
