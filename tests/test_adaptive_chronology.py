"""Adaptive chronological provenance."""
import os
from datetime import datetime, timedelta, timezone
import pytest
from quant_m1.meta.adaptive import AdaptiveFamilyWeights

def test_save_records_as_of(tmp_path):
    a = AdaptiveFamilyWeights()
    for _ in range(10):
        a.update_from_observation("calm", "momentum", 0.01)
    t = datetime(2026, 1, 15, tzinfo=timezone.utc)
    p = str(tmp_path / "a.json")
    a.save(p, as_of=t)
    assert a.last_update_as_of is not None

def test_load_future_state_rejected(tmp_path):
    a = AdaptiveFamilyWeights()
    for _ in range(10):
        a.update_from_observation("calm", "momentum", 0.01)
    future = datetime(2026, 6, 1, tzinfo=timezone.utc)
    a.save(str(tmp_path / "a.json"), as_of=future)
    earlier = datetime(2026, 1, 1, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="ADAPTIVE_STATE_FUTURE_DATED"):
        AdaptiveFamilyWeights.load(str(tmp_path / "a.json"), as_of=earlier)

def test_load_past_state_accepted(tmp_path):
    a = AdaptiveFamilyWeights()
    for _ in range(10):
        a.update_from_observation("calm", "momentum", 0.01)
    past = datetime(2026, 1, 1, tzinfo=timezone.utc)
    a.save(str(tmp_path / "a.json"), as_of=past)
    later = datetime(2026, 6, 1, tzinfo=timezone.utc)
    b = AdaptiveFamilyWeights.load(str(tmp_path / "a.json"), as_of=later)
    assert b._n[("calm", "momentum")] == 10

def test_load_no_as_of_accepts_any(tmp_path):
    a = AdaptiveFamilyWeights()
    for _ in range(5):
        a.update_from_observation("calm", "momentum", 0.01)
    a.save(str(tmp_path / "a.json"), as_of=datetime(2026, 6, 1, tzinfo=timezone.utc))
    # No as_of -> no check (backward compatible).
    b = AdaptiveFamilyWeights.load(str(tmp_path / "a.json"))
    assert b._n[("calm", "momentum")] == 5
