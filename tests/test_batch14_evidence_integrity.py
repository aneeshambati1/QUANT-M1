"""Batch 14: evidence integrity. Fill-validity gate + STRONG maturity-ordering test.

The prior maturity test only asserted that the tracker count increased, which
passes under EITHER ordering. These tests assert the actual invariant: the
current step's decision must be identical whether or not an outcome matures at
that session.
"""
from __future__ import annotations

import numpy as np
import pytest

from quant_m1.meta.maturity import MaturityQueue
from quant_m1.meta.contribution import ContributionTracker
from quant_m1.meta.state import MarketState
from quant_m1.orchestrator.paper_loop import run_paper_session
from quant_m1.allocate import solve_allocation
from quant_m1.system import build

MARKS = {"A": 10_000, "B": 10_000, "C": 10_000}


def _state(liquidity=1.0, as_of="2026-11-26T21:00:00+00:00"):
    return MarketState(as_of=as_of, avg_corr=0.4, vol_ann=0.15,
                       liquidity_score=liquidity, data_age_secs=10,
                       model_disagreement=0.1, n_assets=3)


def _active():
    t = ContributionTracker(half_life_obs=5.0, probation_obs=20, prior_std=0.001)
    for _ in range(200):
        t.update(0.01)
    return t


def _fc():
    return {"expected_returns": np.array([0.06, 0.04, 0.02]),
            "cov": np.eye(3) * 0.04, "horizon_days": 1, "risk_aversion": 4.0}


def _seed(q):
    q.record_pending(obs_id="seed", model_id="m1",
                     decision_as_of="2026-11-25T21:00:00+00:00",
                     execution_as_of="2026-11-26T21:00:00+00:00",
                     fill_trade_date=101, horizon_days=1,
                     with_book={"cash_cents": 0, "positions": {"A": 10}},
                     without_book={"cash_cents": 100_000, "positions": {}},
                     starting_nav_cents=100_000, entry_marks={"A": 10_000})


def _run(tmpdir, *, seed):
    sx = build(str(tmpdir), cash=2_000_000, positions={}, marks=MARKS)
    t = _active()
    q = MaturityQueue()
    if seed:
        _seed(q)
    rep = run_paper_session(sx, _state(), {"m1": t}, _fc(),
                            new_trade_date=102, new_mark_wall=1_000_200,
                            new_marks=MARKS, allocator=solve_allocation,
                            outcome_queue=q, outcome_store_path=str(tmpdir / "o.json"))
    return rep, t


class TestMaturityOrderingStrong:
    def test_current_decision_identical_with_and_without_maturation(self, tmp_path):
        a_dir = tmp_path / "a"; a_dir.mkdir()
        b_dir = tmp_path / "b"; b_dir.mkdir()
        rep_a, t_a = _run(a_dir, seed=True)    # outcome matures this session
        rep_b, t_b = _run(b_dir, seed=False)   # nothing matures

        # The maturing outcome MUST have been applied...
        assert len(rep_a.matured) == 1
        assert len(rep_b.matured) == 0
        assert t_a.n == t_b.n + 1

        # ...but it must NOT have changed THIS session's decision or execution.
        sa, sb = rep_a.step, rep_b.step
        assert sa.action == sb.action
        assert sa.rule_id == sb.rule_id
        assert sa.permits_new_risk == sb.permits_new_risk
        assert sa.intents_generated == sb.intents_generated
        assert sa.intents_submitted == sb.intents_submitted
        assert sa.intents_rejected == sb.intents_rejected
        assert sa.filled_orders == sb.filled_orders
        assert sa.model_after == sb.model_after
        assert sa.baseline_after == sb.baseline_after


class TestFillValidityGate:
    def test_no_fill_creates_no_observation(self, tmp_path):
        # liquidity_score=None -> R2_DATA_UNKNOWN blocks -> no orders, no fills.
        sx = build(str(tmp_path), cash=2_000_000, positions={}, marks=MARKS)
        t = _active()
        q = MaturityQueue()
        rep = run_paper_session(sx, _state(liquidity=None), {"m1": t}, _fc(),
                                new_trade_date=102, new_mark_wall=1_000_200,
                                new_marks=MARKS, allocator=solve_allocation,
                                outcome_queue=q,
                                outcome_store_path=str(tmp_path / "o.json"))
        assert rep.step.filled_orders == 0
        assert rep.pending == []
        assert q.get(_obs_id("m1")) is None

    def test_filled_session_can_create_observation(self, tmp_path):
        sx = build(str(tmp_path), cash=2_000_000, positions={}, marks=MARKS)
        t = _active()
        q = MaturityQueue()
        rep = run_paper_session(sx, _state(), {"m1": t}, _fc(),
                                new_trade_date=102, new_mark_wall=1_000_200,
                                new_marks=MARKS, allocator=solve_allocation,
                                outcome_queue=q,
                                outcome_store_path=str(tmp_path / "o.json"))
        # When the with-book actually fills, an observation is legitimate.
        if rep.step.filled_orders > 0:
            assert len(rep.pending) >= 1


def _obs_id(model_id):
    from quant_m1.orchestrator.paper_loop import _observation_id
    return _observation_id(model_id, "2026-11-26T21:00:00+00:00", 102, 1)
