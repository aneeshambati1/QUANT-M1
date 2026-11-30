"""Versioned, curated research experience manual (Mission 6, I3).

Append-only / revision-linked records of research experience. Contradictory
experiences are NOT silently overwritten; a new revision links to its parent.
Retrieval returns only entries relevant to a specific market state / strategy
family. Manual content is ADVISORY CONTEXT, never trading authority.

Persistence is an append-only JSONL file with a SHA-256 hash chain (tamper-
evident, same convention as the research queue). It detects accidental or
partial alteration; it is not an authenticated signature against an adversary
who rewrites the whole file.

This module grants no authority, routes no orders, and never sets weights.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

GENESIS = "0" * 64
_EXPERIENCE_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{2,79}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

# Reuse the canonical regime/family vocabularies where possible.
REGIMES = ("calm", "elevated", "risk_off", "crisis", "unknown")
FAMILIES = ("momentum", "reversal", "carry", "multi_signal", "unknown")
EVIDENCE_CLASSES = ("A", "B", "C", "D")


class ManualError(Exception):
    """Base error for invalid manual records or operations."""


class ManualIntegrityError(ManualError):
    """Raised when the persistent chain cannot be verified."""


def _utc(value: str, name: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ManualError(f"{name} must be a non-empty ISO-8601 timestamp")
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ManualError(f"{name} is not valid ISO-8601") from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ManualError(f"{name} must include a timezone")
    return dt.astimezone(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ExperienceRecord:
    """One curated research experience. Immutable; revisions link to parent.

    Fields mirror I3. evidence_class uses the A/B/C/D governance vocabulary.
    applicable_regime / applicable_family scope retrieval. known_limitations
    and failure_conditions are mandatory honest disclosures.
    """
    experience_id: str
    revision: int
    parent_id: Optional[str]
    applicable_regime: str
    applicable_family: str
    observation: str
    interpretation: str
    evidence_class: str
    supporting_source: str
    known_limitations: str
    failure_conditions: str
    created_at: str

    def __post_init__(self) -> None:
        if not isinstance(self.experience_id, str) or not _EXPERIENCE_ID.fullmatch(self.experience_id):
            raise ManualError("experience_id must be a 3-80 char lowercase slug")
        if isinstance(self.revision, bool) or not isinstance(self.revision, int) or self.revision < 1:
            raise ManualError("revision must be an integer >= 1")
        if self.parent_id is not None:
            if not isinstance(self.parent_id, str) or not _EXPERIENCE_ID.fullmatch(self.parent_id):
                raise ManualError("parent_id must be a valid experience slug or None")
        if self.revision > 1 and self.parent_id is None:
            raise ManualError("revision > 1 requires a parent_id (revision-linked)")
        if self.applicable_regime not in REGIMES:
            raise ManualError(f"applicable_regime must be one of {REGIMES}")
        if self.applicable_family not in FAMILIES:
            raise ManualError(f"applicable_family must be one of {FAMILIES}")
        for name in ("observation", "interpretation", "supporting_source",
                     "known_limitations", "failure_conditions"):
            v = getattr(self, name)
            if not isinstance(v, str) or len(v.strip()) < 8:
                raise ManualError(f"{name} must contain at least 8 characters")
        if self.evidence_class not in EVIDENCE_CLASSES:
            raise ManualError(f"evidence_class must be one of {EVIDENCE_CLASSES}")
        created = _utc(self.created_at, "created_at")
        object.__setattr__(self, "created_at", _iso(created))

    def to_dict(self) -> dict:
        return {
            "experience_id": self.experience_id,
            "revision": self.revision,
            "parent_id": self.parent_id,
            "applicable_regime": self.applicable_regime,
            "applicable_family": self.applicable_family,
            "observation": self.observation,
            "interpretation": self.interpretation,
            "evidence_class": self.evidence_class,
            "supporting_source": self.supporting_source,
            "known_limitations": self.known_limitations,
            "failure_conditions": self.failure_conditions,
            "created_at": self.created_at,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "ExperienceRecord":
        if not isinstance(raw, Mapping):
            raise ManualError("experience payload must be an object")
        allowed = set(cls.__dataclass_fields__)
        extra, missing = set(raw) - allowed, allowed - set(raw)
        if extra or missing:
            raise ManualError(f"experience fields mismatch; missing={sorted(missing)}, extra={sorted(extra)}")
        return cls(**{k: raw[k] for k in allowed})

    @property
    def record_hash(self) -> str:
        return _digest(self.to_dict())


class ExperienceManual:
    """Append-only / revision-linked manual with hash-chain verification.

    add() appends a new record. revise() appends a new revision linked to a
    parent (never overwrites). retrieve() returns the LATEST revision per
    experience_id scoped to regime/family. Contradictions are preserved as
    separate records, not silently merged.
    """

    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self._events: list[dict] = []
        self._records: dict[str, ExperienceRecord] = {}  # latest per id
        self._history: dict[str, list[ExperienceRecord]] = {}
        self._load_and_replay()

    def _load_and_replay(self) -> None:
        if not self.path.exists():
            return
        previous = GENESIS
        events: list[dict] = []
        records: dict[str, ExperienceRecord] = {}
        history: dict[str, list[ExperienceRecord]] = {}
        for seq, line in enumerate(self.path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                raise ManualIntegrityError(f"blank event at sequence {seq}")
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ManualIntegrityError(f"invalid JSON at sequence {seq}") from exc
            required = {"seq", "kind", "timestamp", "payload", "prev_hash", "hash"}
            if not isinstance(rec, dict) or set(rec) != required:
                raise ManualIntegrityError(f"event fields invalid at {seq}")
            if (isinstance(rec["seq"], bool) or not isinstance(rec["seq"], int)
                    or rec["seq"] != seq or rec["prev_hash"] != previous):
                raise ManualIntegrityError(f"chain sequence/link error at {seq}")
            body = {k: rec[k] for k in ("seq", "kind", "timestamp", "payload", "prev_hash")}
            if rec["hash"] != _digest(body):
                raise ManualIntegrityError(f"hash mismatch at {seq}")
            if rec["kind"] != "EXPERIENCE":
                raise ManualIntegrityError(f"unknown event kind at {seq}")
            try:
                record = ExperienceRecord.from_mapping(rec["payload"])
            except ManualError as exc:
                raise ManualIntegrityError(f"invalid experience at {seq}: {exc}") from exc
            eid = record.experience_id
            if record.revision == 1:
                if eid in records:
                    raise ManualIntegrityError(f"duplicate revision-1 for {eid}")
            else:
                if record.parent_id not in records:
                    raise ManualIntegrityError(f"revision parent {record.parent_id} unknown at {seq}")
                prev_rev = records[record.parent_id].revision
                if record.revision != prev_rev + 1:
                    raise ManualIntegrityError(f"non-sequential revision for {eid}")
            records[eid] = record
            history.setdefault(eid, []).append(record)
            events.append(rec)
            previous = rec["hash"]
        self._events, self._records, self._history = events, records, history

    def _append(self, record: ExperienceRecord, now: datetime) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        previous = self._events[-1]["hash"] if self._events else GENESIS
        body = {"seq": len(self._events), "kind": "EXPERIENCE",
                "timestamp": _iso(now), "payload": record.to_dict(),
                "prev_hash": previous}
        rec = {**body, "hash": _digest(body)}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(_canonical(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self._events.append(rec)

    def add(self, record: ExperienceRecord, *, now_utc: Optional[str] = None) -> bool:
        """Append a new revision-1 experience. Idempotent on identical hash."""
        if record.revision != 1:
            raise ManualError("add() requires revision 1; use revise() for updates")
        now = _utc(now_utc, "now_utc") if now_utc else datetime.now(timezone.utc)
        if _utc(record.created_at, "created_at") > now:
            raise ManualError("experience creation time is in the future")
        existing = self._records.get(record.experience_id)
        if existing is not None:
            if existing.record_hash == record.record_hash:
                return False
            raise ManualError("experience_id exists; use revise() to add a revision")
        self._append(record, now)
        self._records[record.experience_id] = record
        self._history.setdefault(record.experience_id, []).append(record)
        return True

    def revise(self, parent_id: str, new_record: ExperienceRecord,
               *, now_utc: Optional[str] = None) -> bool:
        """Append a revision linked to parent. Never overwrites the parent."""
        if parent_id not in self._records:
            raise ManualError(f"unknown parent experience: {parent_id}")
        parent = self._records[parent_id]
        if new_record.parent_id != parent_id:
            raise ManualError("new_record.parent_id must equal parent_id")
        if new_record.revision != parent.revision + 1:
            raise ManualError("revision must be exactly parent.revision + 1")
        if new_record.experience_id != parent_id:
            raise ManualError("revisions keep the same experience_id")
        now = _utc(now_utc, "now_utc") if now_utc else datetime.now(timezone.utc)
        self._append(new_record, now)
        self._records[parent_id] = new_record
        self._history.setdefault(parent_id, []).append(new_record)
        return True

    def retrieve(self, *, regime: Optional[str] = None,
                 family: Optional[str] = None,
                 include_unknown: bool = True) -> list[ExperienceRecord]:
        """Latest revision per id, scoped to regime/family. Advisory context only.

        'unknown'-scoped entries are included by default (they apply broadly).
        """
        out = []
        for record in self._records.values():
            if regime is not None:
                if record.applicable_regime != regime and not (
                    include_unknown and record.applicable_regime == "unknown"
                ):
                    continue
            if family is not None:
                if record.applicable_family != family and not (
                    include_unknown and record.applicable_family == "unknown"
                ):
                    continue
            out.append(record)
        return sorted(out, key=lambda r: r.experience_id)

    def history(self, experience_id: str) -> list[ExperienceRecord]:
        return list(self._history.get(experience_id, []))

    def verify(self) -> bool:
        other = ExperienceManual(str(self.path))
        return other._events == self._events

    @property
    def event_count(self) -> int:
        return len(self._events)

    def snapshot(self) -> dict:
        return {
            "n_experiences": len(self._records),
            "n_events": len(self._events),
            "grants_authority": False,
            "disclosure": "Advisory research context only. No weights, no orders.",
        }
