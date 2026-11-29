"""Probation cold-start progression and safety bounds."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_m1.meta.contribution import ContributionTracker
from quant_m1.meta.probation import ProbationEvaluator
from scripts.run_simulation import run_simulation

def _trending_panel(n=140, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n, tz="UTC")
    syms = ["SPY", "QQQ", "TLT", "GLD"]
    # Strong positive drift so momentum has genuine next-day continuation.
    rets = rng.normal(0.004, 0.004, (n, len(syms)))
    px = 100.0 * np.cumprod(1.0 + rets, axis=0)
    return pd.DataFrame(px, index=idx, columns=syms)

def test_evaluator_records_then_scores_after_horizon():
    ev = ProbationEvaluator()
    marks0 = {"A": 10_000, "B": 10_000}
    sig = np.array([0.05, 0.01])
    cov = np.eye(2) * 0.04
    assert ev.record(model_id="m", session=1, horizon_days=1, signal=sig,
                     cov=cov, marks=marks0, cost_bps=5) is True
    # Same session: horizon not complete -> no observation.
    assert ev.evaluate(1, {"A": 10_100, "B": 10_000}) == {}
    # Next session: outcome known -> scored after cost.
    out = ev.evaluate(2, {"A": 10_100, "B": 10_000})
    assert "m" in out
    assert out["m"] < 0.01  # gross ~1% minus round-trip cost

def test_duplicate_prediction_rejected():
    ev = ProbationEvaluator()
    marks = {"A": 10_000, "B": 10_000}
    sig = np.array([0.05, 0.01]); cov = np.eye(2) * 0.04
    assert ev.record(model_id="m", session=1, horizon_days=1, signal=sig,
                     cov=cov, marks=marks, cost_bps=5) is True
    assert ev.record(model_id="m", session=1, horizon_days=1, signal=sig,
                     cov=cov, marks=marks, cost_bps=5) is False

def test_missing_marks_skip_honestly():
    ev = ProbationEvaluator()
    ev.record(model_id="m", session=1, horizon_days=1, signal=np.array([0.05, 0.01]),
              cov=np.eye(2) * 0.04, marks={"A": 10_000, "B": 10_000}, cost_bps=5)
    assert ev.evaluate(2, {"A": 10_100}) == {}  # B missing -> no observation

def test_probation_progression_with_evidence(tmp_path):
    panel = _trending_panel()
    res = run_simulation(panel, days=80, cash=10_000_000, cost_bps=5,
                         evaluate_probation=True, workdir=str(tmp_path / "prog"))
    snap = res["summary"]["tracker_snapshots"]
    # At least one model accumulated valid observations and left probation.
    assert any(s["n"] >= 30 for s in snap.values())
    assert any(s["status"] in ("active", "demoted") for s in snap.values())

def test_no_authority_without_evidence_default(tmp_path):
    panel = _trending_panel()
    res = run_simulation(panel, days=40, cash=10_000_000,
                         workdir=str(tmp_path / "default"))
    s = res["summary"]
    assert s["no_authority"] is True
    assert s["intents_submitted_total"] == 0
    assert s["tracker_snapshot"]["n"] == 0
    assert s["tracker_snapshot"]["status"] == "probation"

def test_flat_noise_stays_probation(tmp_path):
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2020-01-01", periods=140, tz="UTC")
    syms = ["SPY", "QQQ", "TLT", "GLD"]
    px = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.0005, (140, 4)), axis=0)
    panel = pd.DataFrame(px, index=idx, columns=syms)
    res = run_simulation(panel, days=80, cash=10_000_000, cost_bps=5,
                         evaluate_probation=True, workdir=str(tmp_path / "noise"))
    # Costs dominate tiny noise -> no positive authority earned.
    assert res["summary"]["no_authority"] is True
