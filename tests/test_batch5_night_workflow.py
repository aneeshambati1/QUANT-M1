"""Batch 5 sub-step 5c: night-shift workflow runner (I5)."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from quant_m1.research.night_workflow import run_night_workflow, WorkflowReport
from quant_m1.data.loader import PricePanel, content_hash


def _panel(pit=True):
    idx = pd.bdate_range("2020-01-01", periods=120, tz="UTC")
    syms = ["SPY", "QQQ", "TLT"]
    px = 100 * np.cumprod(1 + np.random.default_rng(1).normal(0.0005, 0.01, (120, 3)), axis=0)
    close = pd.DataFrame(px, index=idx, columns=syms)
    h = content_hash(close)
    return PricePanel(close=close, source="synthetic", vintage="v1",
                      content_hash=h, pit=pit)


def _candidate_payload(cid="exp.wf.momentum"):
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
        return json.dumps({"lookahead_risk": False, "notes": "causal"})
    if "evidence reviewer" in system:
        return json.dumps({"pit_ok": True, "notes": "synthetic"})
    if "methodologist" in system:
        return json.dumps({"suggestions": []})
    if "synthesis" in system:
        return json.dumps({"summary": "one proposal", "open_questions": []})
    return "{}"


def _failing_client(system, user):
    raise RuntimeError("provider down")


class TestWorkflow:
    def test_full_workflow_good_client(self, tmp_path):
        rep = run_night_workflow(
            queue_path=str(tmp_path / "q.jsonl"),
            manual_path=str(tmp_path / "m.jsonl"),
            panel=_panel(), client=_good_client,
            now_utc="2026-11-26T21:00:00+00:00", commit_sha="abc1234",
            report_path=str(tmp_path / "report.jsonl"),
        )
        assert rep.data_provenance_ok is True
        assert rep.queue_verified is True
        assert rep.n_candidates == 1
        assert rep.n_submitted == 1
        assert rep.grants_authority is False
        assert rep.halted_reason is None

    def test_non_pit_panel_halts(self, tmp_path):
        rep = run_night_workflow(
            queue_path=str(tmp_path / "q.jsonl"),
            manual_path=str(tmp_path / "m.jsonl"),
            panel=_panel(pit=False), client=_good_client,
            now_utc="2026-11-26T21:00:00+00:00", commit_sha="abc1234",
        )
        assert rep.data_provenance_ok is False
        assert rep.halted_reason == "DATA_PROVENANCE_FAILED"
        assert rep.n_submitted == 0

    def test_provider_failure_safe(self, tmp_path):
        rep = run_night_workflow(
            queue_path=str(tmp_path / "q.jsonl"),
            manual_path=str(tmp_path / "m.jsonl"),
            panel=_panel(), client=_failing_client,
            now_utc="2026-11-26T21:00:00+00:00", commit_sha="abc1234",
        )
        assert rep.n_candidates == 0
        assert rep.n_submitted == 0
        assert any("proposer" in f for f in rep.provider_failures)
        # Workflow still completes (no crash).
        assert rep.halted_reason is None

    def test_preregister_and_experiment_gating(self, tmp_path):
        prereg_calls, exp_calls = [], []
        rep = run_night_workflow(
            queue_path=str(tmp_path / "q.jsonl"),
            manual_path=str(tmp_path / "m.jsonl"),
            panel=_panel(), client=_good_client,
            now_utc="2026-11-26T21:00:00+00:00", commit_sha="abc1234",
            preregister_fn=lambda c: (prereg_calls.append(c.candidate_id) or True),
            data_satisfied_fn=lambda c: True,
            experiment_fn=lambda c: exp_calls.append(c.candidate_id),
        )
        assert rep.n_preregistered == 1
        assert rep.n_experiments_run == 1
        assert len(exp_calls) == 1

    def test_data_unsatisfied_skips_experiment(self, tmp_path):
        exp_calls = []
        rep = run_night_workflow(
            queue_path=str(tmp_path / "q.jsonl"),
            manual_path=str(tmp_path / "m.jsonl"),
            panel=_panel(), client=_good_client,
            now_utc="2026-11-26T21:00:00+00:00", commit_sha="abc1234",
            preregister_fn=lambda c: True,
            data_satisfied_fn=lambda c: False,
            experiment_fn=lambda c: exp_calls.append(c.candidate_id),
        )
        assert rep.n_preregistered == 1
        assert rep.n_experiments_run == 0
        assert exp_calls == []

    def test_no_prereg_skips_experiments(self, tmp_path):
        rep = run_night_workflow(
            queue_path=str(tmp_path / "q.jsonl"),
            manual_path=str(tmp_path / "m.jsonl"),
            panel=_panel(), client=_good_client,
            now_utc="2026-11-26T21:00:00+00:00", commit_sha="abc1234",
        )
        assert rep.n_preregistered == 0
        assert rep.n_experiments_run == 0

    def test_report_written_and_text(self, tmp_path):
        rp = tmp_path / "report.jsonl"
        rep = run_night_workflow(
            queue_path=str(tmp_path / "q.jsonl"),
            manual_path=str(tmp_path / "m.jsonl"),
            panel=_panel(), client=_good_client,
            now_utc="2026-11-26T21:00:00+00:00", commit_sha="abc1234",
            report_path=str(rp),
        )
        assert rp.exists()
        text = rep.to_text()
        assert "No authority granted" in text
        assert "advisory only" in text

    def test_morning_screen_runs(self, tmp_path):
        rep = run_night_workflow(
            queue_path=str(tmp_path / "q.jsonl"),
            manual_path=str(tmp_path / "m.jsonl"),
            panel=_panel(), client=_good_client,
            now_utc="2026-11-26T21:00:00+00:00", commit_sha="abc1234",
        )
        # Panel is PIT but may be stale vs now_utc; screen produces a status.
        assert rep.morning_screen_status is not None
