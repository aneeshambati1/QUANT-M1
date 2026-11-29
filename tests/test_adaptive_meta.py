"""Adaptive meta-weight system: counts, bounds, reproducibility, persistence, safety."""
from __future__ import annotations

import numpy as np
import pytest

from quant_m1.meta.adaptive import AdaptiveFamilyWeights, REGIMES, FAMILIES
from quant_m1.meta.contribution import ContributionTracker, weights as meta_weights
from quant_m1.orchestrator.mapping import blend_signals

def test_counts_30_continuous_15_counters_45_total():
    a = AdaptiveFamilyWeights()
    assert a.parameter_count() == 30
    assert a.counter_count() == 15
    assert a.state_scalar_count() == 45

def test_weights_normalized_bounded():
    a = AdaptiveFamilyWeights()
    for r in REGIMES:
        w = a.family_weights(r)
        assert abs(sum(w.values()) - 1.0) < 1e-12
        assert all(0.0 <= v <= 1.0 for v in w.values())

def test_min_samples_gate():
    a = AdaptiveFamilyWeights(min_samples=10)
    base = a.family_weights("calm")
    for _ in range(5):
        a.update_from_observation("calm", "momentum", 0.05)
    assert a.family_weights("calm") == base

def test_invalid_evidence_rejected():
    a = AdaptiveFamilyWeights()
    assert a.update_from_observation("calm", "momentum", float("nan")) is False
    assert a.update_from_observation("calm", "momentum", True) is False
    assert a.update_from_observation("nope", "momentum", 0.01) is False
    assert a._n[("calm", "momentum")] == 0

def test_reproducible():
    a = AdaptiveFamilyWeights(); b = AdaptiveFamilyWeights()
    for r, f, v in [("calm", "momentum", 0.02), ("calm", "reversal", -0.01),
                    ("elevated", "carry", 0.03)] * 15:
        a.update_from_observation(r, f, v); b.update_from_observation(r, f, v)
    for r in REGIMES:
        assert a.family_weights(r) == b.family_weights(r)

def test_bounded_under_extreme_evidence():
    a = AdaptiveFamilyWeights()
    for _ in range(500):
        a.update_from_observation("calm", "momentum", 100.0)
    w = a.family_weights("calm")
    assert abs(sum(w.values()) - 1.0) < 1e-12
    assert w["momentum"] < 1.0 and w["reversal"] > 0.0 and w["carry"] > 0.0

def test_positive_evidence_tilts_toward_family():
    a = AdaptiveFamilyWeights(min_samples=5)
    before = a.family_weights("calm")["momentum"]
    for _ in range(40):
        a.update_from_observation("calm", "momentum", 0.02)
    assert a.family_weights("calm")["momentum"] > before

def test_persistence_round_trip(tmp_path):
    a = AdaptiveFamilyWeights()
    for _ in range(30):
        a.update_from_observation("calm", "momentum", 0.02)
    p = str(tmp_path / "adaptive.json")
    a.save(p)
    b = AdaptiveFamilyWeights.load(p)
    assert b.family_weights("calm") == a.family_weights("calm")
    assert b._n[("calm", "momentum")] == 30

def test_load_missing_is_fresh(tmp_path):
    b = AdaptiveFamilyWeights.load(str(tmp_path / "none.json"))
    assert all(b._n[k] == 0 for k in b._n)

def test_load_corrupt_rejected(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text('{"schema_version": 999}')
    with pytest.raises(ValueError):
        AdaptiveFamilyWeights.load(str(p))
    p.write_text('{"schema_version": 1, "state": {"calm|momentum": [0.1, -1.0, 3]}}')
    with pytest.raises(ValueError):
        AdaptiveFamilyWeights.load(str(p))

def test_adaptive_tilt_changes_real_blend():
    ta = ContributionTracker(half_life_obs=5.0, probation_obs=20, prior_std=0.001)
    tb = ContributionTracker(half_life_obs=5.0, probation_obs=20, prior_std=0.001)
    for _ in range(200):
        ta.update(0.01); tb.update(0.01)
    cw = meta_weights({"a": ta, "b": tb})
    sig = {"a": np.array([0.10, 0.01]), "b": np.array([0.01, 0.10])}
    ea = {m: cw[m] * s for m, s in {"a": 0.9, "b": 0.1}.items()}
    eb = {m: cw[m] * s for m, s in {"a": 0.1, "b": 0.9}.items()}
    ea = {m: v / sum(ea.values()) for m, v in ea.items()}
    eb = {m: v / sum(eb.values()) for m, v in eb.items()}
    ma = blend_signals(ea, sig); mb = blend_signals(eb, sig)
    assert ma[0] > mb[0] and mb[1] > ma[1]

def test_snapshot_declares_no_authority():
    s = AdaptiveFamilyWeights().snapshot()
    assert s["grants_authority"] is False and s["modifies_risk_kernel"] is False
    assert s["continuous_parameter_count"] == 30
