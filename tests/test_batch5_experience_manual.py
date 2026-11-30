"""Batch 5 sub-step 5a: research experience manual (I3)."""
from __future__ import annotations

import pytest

from quant_m1.research.experience_manual import (
    ExperienceRecord,
    ExperienceManual,
    ManualError,
    ManualIntegrityError,
)


def _record(eid="exp.momentum.crash", **kw):
    base = dict(
        experience_id=eid, revision=1, parent_id=None,
        applicable_regime="crisis", applicable_family="momentum",
        observation="Momentum crashed during sharp correlation spikes in synthetic tests.",
        interpretation="Correlation regime shifts can invert momentum leadership quickly.",
        evidence_class="B",
        supporting_source="synthetic structural test batch4; not market validation",
        known_limitations="Close-only non-PIT panel; no live evidence; small sample.",
        failure_conditions="Fails when correlation mean-reverts faster than the holding horizon.",
        created_at="2026-11-26T21:00:00+00:00",
    )
    base.update(kw)
    return ExperienceRecord(**base)


class TestRecordValidation:
    def test_valid_record(self):
        r = _record()
        assert r.revision == 1
        assert r.evidence_class == "B"

    def test_revision_gt1_requires_parent(self):
        with pytest.raises(ManualError):
            _record(revision=2, parent_id=None)

    def test_bad_regime_rejected(self):
        with pytest.raises(ManualError):
            _record(applicable_regime="bull")

    def test_short_observation_rejected(self):
        with pytest.raises(ManualError):
            _record(observation="short")

    def test_bad_evidence_class_rejected(self):
        with pytest.raises(ManualError):
            _record(evidence_class="Z")

    def test_unknown_fields_rejected(self):
        with pytest.raises(ManualError):
            ExperienceRecord.from_mapping({**_record().to_dict(), "extra": 1})


class TestManualAppend:
    def test_add_and_retrieve(self, tmp_path):
        m = ExperienceManual(str(tmp_path / "manual.jsonl"))
        assert m.add(_record(), now_utc="2026-11-26T21:00:00+00:00") is True
        got = m.retrieve(regime="crisis", family="momentum")
        assert len(got) == 1
        assert got[0].experience_id == "exp.momentum.crash"

    def test_idempotent_identical_add(self, tmp_path):
        m = ExperienceManual(str(tmp_path / "manual.jsonl"))
        m.add(_record(), now_utc="2026-11-26T21:00:00+00:00")
        assert m.add(_record(), now_utc="2026-11-26T21:00:00+00:00") is False
        assert m.event_count == 1

    def test_duplicate_id_different_content_rejected(self, tmp_path):
        m = ExperienceManual(str(tmp_path / "manual.jsonl"))
        m.add(_record(), now_utc="2026-11-26T21:00:00+00:00")
        with pytest.raises(ManualError):
            m.add(_record(observation="A different observation about momentum crashes."),
                  now_utc="2026-11-26T21:00:00+00:00")

    def test_future_creation_rejected(self, tmp_path):
        m = ExperienceManual(str(tmp_path / "manual.jsonl"))
        with pytest.raises(ManualError):
            m.add(_record(created_at="2026-11-27T21:00:00+00:00"),
                  now_utc="2026-11-26T21:00:00+00:00")


class TestRevisionLinking:
    def test_revise_preserves_parent(self, tmp_path):
        m = ExperienceManual(str(tmp_path / "manual.jsonl"))
        m.add(_record(), now_utc="2026-11-26T21:00:00+00:00")
        rev2 = _record(revision=2, parent_id="exp.momentum.crash",
                       interpretation="Updated: correlation spikes invert momentum but recovery is fast.",
                       created_at="2026-11-27T21:00:00+00:00")
        m.revise("exp.momentum.crash", rev2, now_utc="2026-11-27T21:00:00+00:00")
        hist = m.history("exp.momentum.crash")
        assert len(hist) == 2
        assert hist[0].revision == 1  # parent preserved
        assert hist[1].revision == 2
        latest = m.retrieve(regime="crisis", family="momentum")[0]
        assert latest.revision == 2

    def test_non_sequential_revision_rejected(self, tmp_path):
        m = ExperienceManual(str(tmp_path / "manual.jsonl"))
        m.add(_record(), now_utc="2026-11-26T21:00:00+00:00")
        bad = _record(revision=3, parent_id="exp.momentum.crash")
        with pytest.raises(ManualError):
            m.revise("exp.momentum.crash", bad)

    def test_contradiction_not_overwritten(self, tmp_path):
        m = ExperienceManual(str(tmp_path / "manual.jsonl"))
        m.add(_record(), now_utc="2026-11-26T21:00:00+00:00")
        # A contradictory experience gets its OWN id, preserved separately.
        contra = _record(eid="exp.momentum.resilient",
                         observation="Momentum remained resilient in a different synthetic regime.",
                         interpretation="Leadership persisted despite moderate correlation rise.")
        m.add(contra, now_utc="2026-11-26T21:00:00+00:00")
        assert m.snapshot()["n_experiences"] == 2


class TestRetrievalScoping:
    def test_regime_scoping(self, tmp_path):
        m = ExperienceManual(str(tmp_path / "manual.jsonl"))
        m.add(_record(), now_utc="2026-11-26T21:00:00+00:00")
        m.add(_record(eid="exp.calm.carry", applicable_regime="calm",
                      applicable_family="carry",
                      observation="Carry signals were stable in calm synthetic regimes.",
                      interpretation="Low correlation favored carry persistence."),
              now_utc="2026-11-26T21:00:00+00:00")
        crisis = m.retrieve(regime="crisis")
        assert all(r.applicable_regime in ("crisis", "unknown") for r in crisis)
        assert any(r.experience_id == "exp.momentum.crash" for r in crisis)
        assert not any(r.experience_id == "exp.calm.carry" for r in crisis)

    def test_unknown_scope_included(self, tmp_path):
        m = ExperienceManual(str(tmp_path / "manual.jsonl"))
        m.add(_record(eid="exp.general.note", applicable_regime="unknown",
                      applicable_family="unknown",
                      observation="General note: costs dominate high-turnover strategies.",
                      interpretation="Turnover friction is a first-order effect."),
              now_utc="2026-11-26T21:00:00+00:00")
        got = m.retrieve(regime="crisis", family="momentum")
        assert any(r.experience_id == "exp.general.note" for r in got)


class TestPersistenceIntegrity:
    def test_reload_preserves_chain(self, tmp_path):
        path = str(tmp_path / "manual.jsonl")
        m = ExperienceManual(path)
        m.add(_record(), now_utc="2026-11-26T21:00:00+00:00")
        assert m.verify() is True
        m2 = ExperienceManual(path)
        assert m2.event_count == 1

    def test_tamper_detected(self, tmp_path):
        path = tmp_path / "manual.jsonl"
        m = ExperienceManual(str(path))
        m.add(_record(), now_utc="2026-11-26T21:00:00+00:00")
        lines = path.read_text().splitlines()
        import json
        rec = json.loads(lines[0])
        rec["payload"]["observation"] = "TAMPERED observation text here."
        lines[0] = json.dumps(rec)
        path.write_text("\n".join(lines) + "\n")
        with pytest.raises(ManualIntegrityError):
            ExperienceManual(str(path))

    def test_no_authority(self, tmp_path):
        m = ExperienceManual(str(tmp_path / "manual.jsonl"))
        assert m.snapshot()["grants_authority"] is False
