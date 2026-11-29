"""Adaptive chronological protection: future-dated state rejected."""
from __future__ import annotations
import pytest
from quant_m1.meta.adaptive import AdaptiveFamilyWeights

def test_future_dated_state_rejected(tmp_path):
    a = AdaptiveFamilyWeights()
    a.update_from_observation("calm", "momentum", 0.05, as_of="2026-12-31T00:00:00+00:00")
    p = str(tmp_path / "a.json")
    a.save(p)
    # Loading for a simulation starting BEFORE that update fails closed.
    with pytest.raises(ValueError, match="ADAPTIVE_STATE_FUTURE_DATED"):
        AdaptiveFamilyWeights.load(p, as_of="2026-01-01T00:00:00+00:00")
    # Loading for a simulation at or after is OK.
    b = AdaptiveFamilyWeights.load(p, as_of="2026-12-31T12:00:00+00:00")
    assert b._n[("calm", "momentum")] == 1

def test_unknown_schema_rejected(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text('{"schema_version": 999, "state": {}}')
    with pytest.raises(ValueError, match="ADAPTIVE_SCHEMA_UNKNOWN"):
        AdaptiveFamilyWeights.load(str(p))

def test_missing_file_returns_fresh():
    b = AdaptiveFamilyWeights.load("/tmp/nonexistent_adaptive.json")
    assert all(b._n[k] == 0 for k in b._n)

def test_last_update_tracked():
    a = AdaptiveFamilyWeights()
    assert a._last_update_utc is None
    a.update_from_observation("calm", "momentum", 0.05, as_of="2026-11-29T12:00:00+00:00")
    assert a._last_update_utc == "2026-11-29T12:00:00+00:00"
