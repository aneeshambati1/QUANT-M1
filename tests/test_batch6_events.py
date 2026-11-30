"""Batch 6 sub-step 6a: bi-temporal event infrastructure (J1-J3)."""
from __future__ import annotations

import pytest

from quant_m1.research.events import (
    EventRecord,
    EventStore,
    EventError,
    dedup_key,
)


def _event(eid="evt.earnings.spy", **kw):
    base = dict(
        event_id=eid, parent_event_id=None,
        t_pub="2026-11-26T14:00:00+00:00",
        t_avail="2026-11-26T14:05:00+00:00",
        source_id="vendor_a", source_tier=2,
        asset_ids=("SPY",), sector_ids=("technology",),
        event_type="earnings_release",
        market_session_context="pre_market",
        novelty_score=0.8, is_duplicate=False,
        confidence_score=0.9, conflict_flag=False, revision=1,
    )
    base.update(kw)
    return EventRecord(**base)


class TestBiTemporal:
    def test_valid_event(self):
        e = _event()
        assert e.t_avail >= e.t_pub
        assert len(e.lineage_hash) == 64

    def test_avail_before_pub_rejected(self):
        with pytest.raises(EventError):
            _event(t_pub="2026-11-26T15:00:00+00:00",
                   t_avail="2026-11-26T14:00:00+00:00")

    def test_naive_timestamp_rejected(self):
        with pytest.raises(EventError):
            _event(t_pub="2026-11-26T14:00:00")

    def test_revision_gt1_requires_parent(self):
        with pytest.raises(EventError):
            _event(revision=2, parent_event_id=None)

    def test_bad_score_rejected(self):
        with pytest.raises(EventError):
            _event(novelty_score=1.5)

    def test_unknown_fields_rejected(self):
        with pytest.raises(EventError):
            EventRecord.from_mapping({**_event().to_dict(), "extra": 1})


class TestDedup:
    def test_syndicated_copy_flagged(self):
        store = EventStore(dedup_window_hours=72)
        e1 = _event(eid="evt.a", source_id="vendor_a")
        e2 = _event(eid="evt.b", source_id="vendor_b",
                    t_avail="2026-11-26T14:10:00+00:00")
        assert store.append(e1) is True   # new entry
        assert store.append(e2) is False  # syndicated duplicate
        assert store.get("evt.b").is_duplicate is True

    def test_same_key_different_entity_not_dup(self):
        store = EventStore()
        e1 = _event(eid="evt.a", asset_ids=("SPY",))
        e2 = _event(eid="evt.b", asset_ids=("QQQ",))
        assert store.append(e1) is True
        assert store.append(e2) is True  # different entity

    def test_outside_window_not_dup(self):
        store = EventStore(dedup_window_hours=1)
        e1 = _event(eid="evt.a")
        e2 = _event(eid="evt.b", t_pub="2026-11-27T14:00:00+00:00",
                    t_avail="2026-11-27T14:05:00+00:00")
        assert store.append(e1) is True
        assert store.append(e2) is True  # > 1h apart

    def test_dedup_key_deterministic(self):
        e1 = _event(source_id="a")
        e2 = _event(source_id="b")
        assert dedup_key(e1) == dedup_key(e2)


class TestRevision:
    def test_correction_preserves_original(self):
        store = EventStore()
        store.append(_event())
        corr = _event(revision=2, parent_event_id="evt.earnings.spy",
                      confidence_score=0.5, conflict_flag=True,
                      t_avail="2026-11-26T15:00:00+00:00")
        store.revise("evt.earnings.spy", corr)
        hist = store.history("evt.earnings.spy")
        assert len(hist) == 2
        assert hist[0].confidence_score == 0.9  # original preserved
        assert hist[1].conflict_flag is True

    def test_non_sequential_revision_rejected(self):
        store = EventStore()
        store.append(_event())
        bad = _event(revision=3, parent_event_id="evt.earnings.spy")
        with pytest.raises(EventError):
            store.revise("evt.earnings.spy", bad)


class TestStalenessConflict:
    def test_fresh_event_entry_eligible(self):
        store = EventStore()
        store.append(_event())
        res = store.entry_eligible("evt.earnings.spy",
                                   now_utc="2026-11-26T15:00:00+00:00",
                                   max_age_hours=24)
        assert res["eligible"] is True

    def test_stale_event_not_entry_but_veto(self):
        store = EventStore()
        store.append(_event())
        now = "2026-11-28T14:00:00+00:00"  # ~48h later
        res = store.entry_eligible("evt.earnings.spy", now_utc=now, max_age_hours=24)
        assert res["eligible"] is False
        assert res["reason"] == "stale_event"
        assert store.veto_eligible("evt.earnings.spy", now_utc=now) is True

    def test_conflict_quarantines_entry(self):
        store = EventStore()
        store.append(_event(conflict_flag=True))
        res = store.entry_eligible("evt.earnings.spy",
                                   now_utc="2026-11-26T15:00:00+00:00",
                                   max_age_hours=24)
        assert res["eligible"] is False
        assert res["reason"] == "conflict_quarantine"

    def test_duplicate_not_entry_eligible(self):
        store = EventStore()
        store.append(_event(eid="evt.a"))
        store.append(_event(eid="evt.b", t_avail="2026-11-26T14:10:00+00:00"))
        res = store.entry_eligible("evt.b",
                                   now_utc="2026-11-26T15:00:00+00:00",
                                   max_age_hours=24)
        assert res["eligible"] is False
        assert res["reason"] == "duplicate_syndication"

    def test_unavailable_event_cannot_veto(self):
        store = EventStore()
        store.append(_event())
        # now before t_avail
        assert store.veto_eligible("evt.earnings.spy",
                                   now_utc="2026-11-26T14:00:00+00:00") is False

    def test_no_authority(self):
        store = EventStore()
        assert store.snapshot()["grants_authority"] is False
