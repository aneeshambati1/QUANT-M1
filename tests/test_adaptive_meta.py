"""Adaptive meta-weight system: bounds, reproducibility, safety."""
from __future__ import annotations

import numpy as np
import pytest

from quant_m1.meta.adaptive import AdaptiveFamilyWeights, REGIMES, FAMILIES
from quant_m1.meta.contribution import ContributionTracker
from quant_m1.meta.state import MarketState
from quant_m1.orchestrator.cycle import run_cycle
from quant_m1.allocate import solve_allocation

def test_parameter_count_is_45():
    a = AdaptiveFamilyWeights()
    assert a.parameter_count() == 45
    assert len(REGIMES) * len(FAMILIES) * 3 == 45

def test_weights_normalized_and_bounded():
    a = AdaptiveFamilyWeights()
    for r in REGIMES:
        w = a.family_weights(r)
        assert abs(sum(w.values()) - 1.0) < 1e-9
        assert all(0.0 <= v <= 1.0 for v in w.values())

def test_min_samples_gate_keeps_prior():
    a = AdaptiveFamilyWeights(min_samples=10)
    base = a.family_weights("calm")
    for _ in range(5):
        a.update_from_observation("calm", "momentum", 0.05)
    assert a.family_weights("calm") == base  # below min samples -> prior

def test_invalid_evidence_rejected():
    a = AdaptiveFamilyWeights()
    assert a.update_from_observation("calm", "momentum", float("nan")) is False
    assert a.update_from_observation("calm", "momentum", True) is False
    assert a.update_from_observation("nope", "momentum", 0.01) is False
    assert a._n[("calm", "momentum")] == 0

def test_reproducible_updates():
    a = AdaptiveFamilyWeights(); b = AdaptiveFamilyWeights()
    seq = [("calm", "momentum", 0.02), ("calm", "reversal", -0.01),
           ("elevated", "carry", 0.03)] * 15
    for r, f, v in seq:
        a.update_from_observation(r, f, v)
        b.update_from_observation(r, f, v)
    for r in REGIMES:
        assert a.family_weights(r) == b.family_weights(r)

def test_adaptation_is_bounded_under_extreme_evidence():
    a = AdaptiveFamilyWeights()
    for _ in range(500):
        a.update_from_observation("calm", "momentum", 100.0)
    w = a.family_weights("calm")
    assert abs(sum(w.values()) - 1.0) < 1e-9
    assert w["momentum"] < 1.0  # tilt capped; other families retain mass

def test_adaptive_cannot_grant_authority_to_probation():
    a = AdaptiveFamilyWeights()
    for _ in range(50):
        a.update_from_observation("calm", "momentum", 0.05)
    aw = a.family_weights("calm")
    trackers = {"m_prob": ContributionTracker()}  # probation, no authority
    state = MarketState(as_of="2026-11-26T15:00:00+00:00", avg_corr=0.4, vol_ann=0.15,
                        liquidity_score=1.0, data_age_secs=10, model_disagreement=0.1, n_assets=3)
    fc = {"model_signals": {"m_prob": np.array([0.06, 0.04, 0.02])},
          "selector_weights": {"m_prob": aw["momentum"]},
          "cov": np.eye(3) * 0.04, "horizon_days": 1, "risk_aversion": 4.0}
    rec = run_cycle(state, trackers, forecasts=fc, allocator=solve_allocation)
    assert rec.allocation is None  # selector tilt cannot bypass contribution authority

def test_snapshot_declares_no_authority_no_kernel():
    snap = AdaptiveFamilyWeights().snapshot()
    assert snap["grants_authority"] is False
    assert snap["modifies_risk_kernel"] is False
