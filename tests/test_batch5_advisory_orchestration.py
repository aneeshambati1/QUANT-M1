"""Batch 5 sub-step 5b: advisory orchestration with manual context (I1/I2/I4)."""
from __future__ import annotations

import json

import pytest

from quant_m1.research.advisory_orchestration import (
    run_advisory_cycle,
    evidence_review,
    synthesize,
    submit_validated,
    _manual_context,
)
from quant_m1.research.experience_manual import ExperienceManual, ExperienceRecord
from quant_m1.research.night_shift import ResearchQueue


def _candidate_payload(cid="exp.test.momentum"):
    return {
        "candidate_id": cid,
        "created_at": "2026-11-26T21:00:00+00:00",
        "title": "Cross-sectional momentum in liquid ETFs",
        "hypothesis": "Trailing 21-session relative strength predicts next-week returns.",
        "mechanism": "Persistent investor underreaction to relative performance.",
        "signal_family": "cross_sectional_momentum",
        "universe": ["SPY", "QQQ", "TLT"],
        "lookback_sessions": 21, "skip_sessions": 1,
        "holding_sessions": 5, "rebalance_sessions": 5,
        "volatility_window": 21,
        "estimated_round_trip_cost_bps": 5.0,
        "falsification_rule": "Reject if after-cost HAC t-stat below Bonferroni threshold.",
        "evidence": [{
            "source": "synthetic_test", "raw_ref": "batch4_structural",
            "release_ts": "2026-11-20T21:00:00+00:00",
            "known_at": "2026-11-21T21:00:00+00:00",
            "vintage_id": "v1",
        }],
        "long_only": True, "max_gross": 1.0, "cash_allowed": True,
    }


def _good_client(system, user):
    if "proposer" in system:
        return json.dumps([_candidate_payload()])
    if "adversary" in system:
        return json.dumps({"lookahead_risk": False, "notes": "looks causal"})
    if "evidence reviewer" in system:
        return json.dumps({"pit_ok": True, "notes": "synthetic only"})
    if "methodologist" in system:
        return json.dumps({"suggestions": ["add cost stress ablation"]})
    if "synthesis" in system:
        return json.dumps({"summary": "one momentum proposal", "open_questions": ["cost realism?"]})
    return "{}"


def _failing_client(system, user):
    raise RuntimeError("provider down")


def _manual(tmp_path):
    m = ExperienceManual(str(tmp_path / "manual.jsonl"))
    m.add(ExperienceRecord(
        experience_id="exp.momentum.crash", revision=1, parent_id=None,
        applicable_regime="crisis", applicable_family="momentum",
        observation="Momentum crashed during correlation spikes in synthetic tests.",
        interpretation="Regime shifts invert leadership quickly.",
        evidence_class="B", supporting_source="batch4 synthetic",
        known_limitations="Close-only non-PIT; small sample.",
        failure_conditions="Fails when correlation mean-reverts fast.",
        created_at="2026-11-26T21:00:00+00:00",
    ), now_utc="2026-11-26T21:00:00+00:00")
    return m


class TestManualContext:
    def test_context_includes_scoped_entries(self, tmp_path):
        m = _manual(tmp_path)
        ctx = _manual_context(m, regime="crisis", family="momentum")
        assert "ADVISORY CONTEXT ONLY" in ctx
        assert "exp.momentum.crash" in ctx or "Momentum crashed" in ctx

    def test_empty_manual_empty_context(self, tmp_path):
        m = ExperienceManual(str(tmp_path / "empty.jsonl"))
        assert _manual_context(m, regime="crisis", family="momentum") == ""


class TestAdvisoryCycle:
    def test_full_cycle_good_client(self, tmp_path):
        res = run_advisory_cycle(_good_client, "research context",
                                 manual=_manual(tmp_path), regime="crisis", family="momentum")
        assert len(res.candidates) == 1
        assert len(res.reviews) == 1
        assert res.reviews[0]["adversarial"]["review_available"] is True
        assert res.reviews[0]["evidence"]["review_available"] is True
        assert res.synthesis["summary"] == "one momentum proposal"
        assert res.methodologist["suggestions"] == ["add cost stress ablation"]
        assert res.as_dict()["grants_authority"] is False

    def test_provider_failure_safe(self):
        res = run_advisory_cycle(_failing_client, "context")
        assert res.candidates == []
        assert any("proposer" in f for f in res.provider_failures)
        # No crash; deterministic process remains functional.
        assert res.synthesis["summary"] == ""

    def test_no_eval_exec_of_model_text(self, tmp_path):
        # A malicious client returning python code must be treated as invalid JSON.
        def evil(system, user):
            if "proposer" in system:
                return "__import__('os').system('echo hacked')"
            return "{}"
        res = run_advisory_cycle(evil, "context")
        assert res.candidates == []
        assert any("INVALID_JSON" in e for e in res.errors)

    def test_malformed_synthesis_conservative(self):
        def client(system, user):
            if "proposer" in system:
                return json.dumps([_candidate_payload()])
            if "synthesis" in system:
                return "not json"
            return "{}"
        res = run_advisory_cycle(client, "context")
        assert res.synthesis["summary"] == ""


class TestSubmission:
    def test_submit_validated_to_queue(self, tmp_path):
        q = ResearchQueue(str(tmp_path / "queue.jsonl"))
        res = run_advisory_cycle(_good_client, "context")
        out = submit_validated(q, res, now_utc="2026-11-26T21:00:00+00:00")
        assert out["added"] == 1
        assert q.event_count == 1

    def test_evidence_review_failure_flag(self):
        def fail(system, user):
            raise RuntimeError("down")
        from quant_m1.research.night_shift import ResearchCandidate
        cand = ResearchCandidate.from_mapping(_candidate_payload())
        rev = evidence_review(fail, cand)
        assert rev["review_available"] is False
        assert "provider_failure" in rev["notes"]
