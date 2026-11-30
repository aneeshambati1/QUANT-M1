"""Bi-temporal event infrastructure (Mission 7, J1-J3). Phase 2.

Each event carries publication time (t_pub) and availability/ingestion time
(t_avail), source tier, asset/sector scope, novelty/duplicate/conflict flags,
and a lineage hash. Corrections are immutable revision records linked to a
parent; the original is never overwritten.

Deduplication: deterministic over an event/entity window (default 72h policy).
Staleness: strategy-specific limits; a stale event may still serve as a risk
veto but must not generate a new entry. Conflicts quarantine deterministically.

This module grants no authority, routes no orders, and fabricates no timestamps.
It is infrastructure only; T5/T6 remain disabled until verified Phase 2 data.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Mapping, Optional, Sequence

_EVENT_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{2,79}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

DEFAULT_DEDUP_WINDOW_HOURS = 72.0


class EventError(Exception):
    """Base error for invalid events or operations."""


def _utc(value: str, name: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise EventError(f"{name} must be a non-empty ISO-8601 timestamp")
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise EventError(f"{name} is not valid ISO-8601") from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise EventError(f"{name} must include a timezone")
    return dt.astimezone(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def _digest(value) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EventRecord:
    """Immutable bi-temporal event. Revisions link to parent_event_id.

    t_pub: original publication time. t_avail: ingestion/availability time.
    t_avail >= t_pub is required (cannot be available before publication).
    source_tier: integer provenance tier (higher = more trusted).
    novelty_score/confidence_score in [0,1]. is_duplicate/conflict_flag bool.
    lineage_hash binds the record content for tamper evidence.
    """
    event_id: str
    parent_event_id: Optional[str]
    t_pub: str
    t_avail: str
    source_id: str
    source_tier: int
    asset_ids: tuple[str, ...]
    sector_ids: tuple[str, ...]
    event_type: str
    market_session_context: str
    novelty_score: float
    is_duplicate: bool
    confidence_score: float
    conflict_flag: bool
    revision: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.event_id, str) or not _EVENT_ID.fullmatch(self.event_id):
            raise EventError("event_id must be a 3-80 char lowercase slug")
        if self.parent_event_id is not None:
            if not isinstance(self.parent_event_id, str) or not _EVENT_ID.fullmatch(self.parent_event_id):
                raise EventError("parent_event_id must be a valid slug or None")
        if isinstance(self.revision, bool) or not isinstance(self.revision, int) or self.revision < 1:
            raise EventError("revision must be integer >= 1")
        if self.revision > 1 and self.parent_event_id is None:
            raise EventError("revision > 1 requires parent_event_id")
        pub = _utc(self.t_pub, "t_pub")
        avail = _utc(self.t_avail, "t_avail")
        if avail < pub:
            raise EventError("t_avail cannot precede t_pub (bi-temporal integrity)")
        object.__setattr__(self, "t_pub", _iso(pub))
        object.__setattr__(self, "t_avail", _iso(avail))
        if not isinstance(self.source_id, str) or not self.source_id.strip():
            raise EventError("source_id required")
        if isinstance(self.source_tier, bool) or not isinstance(self.source_tier, int) or self.source_tier < 0:
            raise EventError("source_tier must be nonnegative integer")
        for name in ("asset_ids", "sector_ids"):
            v = getattr(self, name)
            if not isinstance(v, tuple) or any(not isinstance(x, str) or not x for x in v):
                raise EventError(f"{name} must be a tuple of non-empty strings")
        if not isinstance(self.event_type, str) or not self.event_type.strip():
            raise EventError("event_type required")
        if not isinstance(self.market_session_context, str):
            raise EventError("market_session_context must be a string")
        for name in ("novelty_score", "confidence_score"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= v <= 1.0:
                raise EventError(f"{name} must be in [0,1]")
        if not isinstance(self.is_duplicate, bool) or not isinstance(self.conflict_flag, bool):
            raise EventError("is_duplicate/conflict_flag must be bool")

    @property
    def lineage_hash(self) -> str:
        return _digest(self.to_dict())

    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "parent_event_id": self.parent_event_id,
            "t_pub": self.t_pub,
            "t_avail": self.t_avail,
            "source_id": self.source_id,
            "source_tier": self.source_tier,
            "asset_ids": list(self.asset_ids),
            "sector_ids": list(self.sector_ids),
            "event_type": self.event_type,
            "market_session_context": self.market_session_context,
            "novelty_score": self.novelty_score,
            "is_duplicate": self.is_duplicate,
            "confidence_score": self.confidence_score,
            "conflict_flag": self.conflict_flag,
            "revision": self.revision,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping) -> "EventRecord":
        if not isinstance(raw, Mapping):
            raise EventError("event payload must be an object")
        allowed = set(cls.__dataclass_fields__)
        extra, missing = set(raw) - allowed, allowed - set(raw)
        if extra or missing:
            raise EventError(f"event fields mismatch; missing={sorted(missing)}, extra={sorted(extra)}")
        d = dict(raw)
        d["asset_ids"] = tuple(raw["asset_ids"])
        d["sector_ids"] = tuple(raw["sector_ids"])
        return cls(**d)


def dedup_key(event: EventRecord) -> str:
    """Deterministic dedup key over entity/type (ignores source/timestamps).

    Syndicated copies of the same event share this key within the window.
    """
    return _digest({
        "event_type": event.event_type,
        "asset_ids": sorted(event.asset_ids),
        "sector_ids": sorted(event.sector_ids),
    })


class EventStore:
    """In-memory bi-temporal event store with dedup/staleness/conflict gates.

    append() adds an event; syndicated duplicates within the window are flagged
    is_duplicate and do NOT create a new entry signal. revise() links a
    correction to a parent (original preserved). entry_eligible() applies
    staleness + conflict + duplicate gates; a stale/conflicted event may still
    be used as a veto via veto_eligible().
    """

    def __init__(self, dedup_window_hours: float = DEFAULT_DEDUP_WINDOW_HOURS):
        if isinstance(dedup_window_hours, bool) or not isinstance(dedup_window_hours, (int, float)) or dedup_window_hours <= 0:
            raise EventError("dedup_window_hours must be positive")
        self.dedup_window = timedelta(hours=float(dedup_window_hours))
        self._events: dict[str, EventRecord] = {}
        self._history: dict[str, list[EventRecord]] = {}
        self._dedup_index: dict[str, list[EventRecord]] = {}

    def append(self, event: EventRecord) -> bool:
        """Append a revision-1 event. Returns True if it is a NEW entry signal.

        Syndicated duplicates within the window are stored but flagged and
        return False (no new entry). Idempotent on identical lineage hash.
        """
        if event.revision != 1:
            raise EventError("append() requires revision 1; use revise()")
        existing = self._events.get(event.event_id)
        if existing is not None:
            if existing.lineage_hash == event.lineage_hash:
                return False
            raise EventError("event_id exists; use revise() for corrections")

        key = dedup_key(event)
        avail = _utc(event.t_avail, "t_avail")
        is_dup = False
        for prior in self._dedup_index.get(key, []):
            prior_avail = _utc(prior.t_avail, "t_avail")
            if abs((avail - prior_avail).total_seconds()) <= self.dedup_window.total_seconds():
                is_dup = True
                break

        stored = event
        if is_dup and not event.is_duplicate:
            stored = EventRecord.from_mapping({**event.to_dict(), "is_duplicate": True})

        self._events[event.event_id] = stored
        self._history.setdefault(event.event_id, []).append(stored)
        self._dedup_index.setdefault(key, []).append(stored)
        return not is_dup

    def revise(self, parent_id: str, correction: EventRecord) -> bool:
        """Link a correction to parent. Original preserved in history."""
        if parent_id not in self._events:
            raise EventError(f"unknown parent event: {parent_id}")
        parent = self._events[parent_id]
        if correction.parent_event_id != parent_id:
            raise EventError("correction.parent_event_id must equal parent_id")
        if correction.revision != parent.revision + 1:
            raise EventError("correction revision must be parent.revision + 1")
        if correction.event_id != parent_id:
            raise EventError("revisions keep the same event_id")
        self._events[parent_id] = correction
        self._history.setdefault(parent_id, []).append(correction)
        return True

    def get(self, event_id: str) -> Optional[EventRecord]:
        return self._events.get(event_id)

    def history(self, event_id: str) -> list[EventRecord]:
        return list(self._history.get(event_id, []))

    def entry_eligible(self, event_id: str, *, now_utc: str,
                       max_age_hours: float) -> dict:
        """Gate a NEW entry on staleness/conflict/duplicate. Fail-closed.

        A stale event is NOT entry-eligible but may still be veto-eligible.
        """
        ev = self._events.get(event_id)
        if ev is None:
            return {"eligible": False, "reason": "unknown_event"}
        now = _utc(now_utc, "now_utc")
        avail = _utc(ev.t_avail, "t_avail")
        if avail > now:
            return {"eligible": False, "reason": "event_not_yet_available"}
        age_hours = (now - avail).total_seconds() / 3600.0
        if age_hours > max_age_hours:
            return {"eligible": False, "reason": "stale_event", "age_hours": age_hours}
        if ev.conflict_flag:
            return {"eligible": False, "reason": "conflict_quarantine"}
        if ev.is_duplicate:
            return {"eligible": False, "reason": "duplicate_syndication"}
        return {"eligible": True, "reason": "ok", "age_hours": age_hours}

    def veto_eligible(self, event_id: str, *, now_utc: str) -> bool:
        """A stale/conflicted event may still serve as a risk veto.

        Availability must still hold (cannot veto on unpublished info).
        """
        ev = self._events.get(event_id)
        if ev is None:
            return False
        now = _utc(now_utc, "now_utc")
        avail = _utc(ev.t_avail, "t_avail")
        return avail <= now

    def snapshot(self) -> dict:
        return {
            "n_events": len(self._events),
            "n_history": sum(len(h) for h in self._history.values()),
            "grants_authority": False,
            "disclosure": "Event infrastructure only. No authority, no routing.",
        }
