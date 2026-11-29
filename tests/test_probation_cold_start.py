"""Probation cold-start: paired marginal attribution, safety bounds, progression."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_m1.meta.probation import (
    ProbationEvaluator,
    marginal_observation,
    paired_virtual_books,
)
from quant_m1.allocate import solve_allocation
from scripts.run_simulation import run_simulation

SYM = ("A", "B")
ENTRY = {"A": 10_000, "B": 10_000}
COV = np.eye(2) * 0.04


def test_marginal_rejects_market_beta():
    val = marginal_observation(
        [1.0, 0.0], [0.8, 0.0], ENTRY, {"A": 11_000, "B": 11_000}, SYM, 0
    )
    assert val == pytest.approx(-0.02) and val < 0


def test_marginal_rewards_outperformance():
    val = marginal_observation(
        [0.5, 0.5], [1.0, 0.0], ENTRY, {"A": 11_000, "B": 10_000}, SYM, 0
    )
    assert val == pytest.approx(0.05)


def test_paired_books_market_beta_adds_nothing():
    wb, wc = paired_virtual_books(
        np.array([0.10, 0.10]),
        np.array([0.10, 0.10]),
        COV,
        pi=0.05,
        allocator=solve_allocation,
        risk_aversion=4.0,
    )
    assert abs(
        marginal_observation(
            wb, wc, ENTRY, {"A": 11_000, "B": 11_000}, SYM, 0
        )
    ) < 1e-9


def test_missing_exit_marks_expire_not_retained():
    ev = ProbationEvaluator()
    ev.record(
        model_id="m", session=1, horizon_days=1, regime="calm",
        baseline_weights=[0, 0], candidate_weights=[0.5, 0], symbols=SYM,
        entry_marks=ENTRY, cost_bps=5,
    )
    assert ev.evaluate(2, {"A": 10_100}) == []
    assert ev.pending == {} and ev.expired[0]["reason"] == "missing_exit_marks"
    assert ev.evaluate(3, {"A": 10_100, "B": 10_100}) == []


def test_overdue_never_scored():
    ev = ProbationEvaluator()
    ev.record(
        model_id="m", session=1, horizon_days=1, regime="calm",
        baseline_weights=[0, 0], candidate_weights=[0.5, 0], symbols=SYM,
        entry_marks=ENTRY, cost_bps=5,
    )
    assert ev.evaluate(5, {"A": 10_100, "B": 10_100}) == []
    assert ev.expired[0]["reason"] == "overdue"


def test_duplicate_rejected_after_completion():
    ev = ProbationEvaluator()
    kw = dict(
        model_id="m", session=1, horizon_days=1, regime="calm",
        baseline_weights=[0, 0], candidate_weights=[0.5, 0], symbols=SYM,
        entry_marks=ENTRY, cost_bps=5,
    )
    assert ev.record(**kw) is True
    ev.evaluate(2, {"A": 10_100, "B": 10_100})
    assert ev.record(**kw) is False


def test_multiple_completions_not_overwritten():
    ev = ProbationEvaluator()
    ev.record(
        model_id="m", session=1, horizon_days=2, regime="calm",
        baseline_weights=[0, 0], candidate_weights=[0.5, 0], symbols=SYM,
        entry_marks=ENTRY, cost_bps=0,
    )
    ev.record(
        model_id="m", session=2, horizon_days=1, regime="elevated",
        baseline_weights=[0, 0], candidate_weights=[0, 0.5], symbols=SYM,
        entry_marks=ENTRY, cost_bps=0,
    )
    out = ev.evaluate(3, {"A": 11_000, "B": 12_000})
    assert len(out) == 2
    assert {o["regime"] for o in out} == {"calm", "elevated"}


def test_regime_is_prediction_time():
    ev = ProbationEvaluator()
    ev.record(
        model_id="m", session=1, horizon_days=1, regime="risk_off",
        baseline_weights=[0, 0], candidate_weights=[0.5, 0], symbols=SYM,
        entry_marks=ENTRY, cost_bps=0,
    )
    assert ev.evaluate(2, {"A": 10_100, "B": 10_000})[0]["regime"] == "risk_off"


def test_leverage_and_short_rejected():
    ev = ProbationEvaluator()
    assert ev.record(
        model_id="m", session=1, horizon_days=1, regime="calm",
        baseline_weights=[0, 0], candidate_weights=[1.5, 0], symbols=SYM,
        entry_marks=ENTRY, cost_bps=0,
    ) is False
    assert ev.record(
        model_id="m", session=1, horizon_days=1, regime="calm",
        baseline_weights=[0, 0], candidate_weights=[-0.5, 0], symbols=SYM,
        entry_marks=ENTRY, cost_bps=0,
    ) is False


def _trending_panel(n=140, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n, tz="UTC")
    syms = ["SPY", "QQQ", "TLT", "GLD"]
    px = 100.0 * np.cumprod(
        1.0 + rng.normal(0.004, 0.004, (n, 4)), axis=0
    )
    return pd.DataFrame(px, index=idx, columns=syms)


def test_default_runner_stays_fail_closed(tmp_path):
    res = run_simulation(
        _trending_panel(), days=40, cash=10_000_000,
        workdir=str(tmp_path / "default"),
    )
    s = res["summary"]
    assert s["no_authority"] is True and s["intents_submitted_total"] == 0
    for snap in s["tracker_snapshots"].values():
        assert snap["n"] == 0 and snap["status"] == "probation"


def test_runner_has_no_probation_evaluator_api():
    """ProbationEvaluator is a separate lifecycle, not wired into the runner.

    The runner must not grow an evaluate_probation flag; probation evidence in
    the runner comes only from matured paired outcomes.
    """
    import inspect
    from scripts import run_simulation as rs

    params = inspect.signature(rs.run_simulation).parameters
    assert "evaluate_probation" not in params
    assert not hasattr(rs, "ProbationEvaluator")


def test_runner_probation_requires_matured_evidence(tmp_path):
    res = run_simulation(
        _trending_panel(), days=80, cash=10_000_000, cost_bps=5,
        workdir=str(tmp_path / "prog"),
    )
    snaps = res["summary"]["tracker_snapshots"]
    assert all(s["n"] == 0 for s in snaps.values())
    assert res["summary"]["outcomes_matured_this_run"] == 0
