"""Mission 08 regression tests: delayed paired outcomes and causal timing."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from quant_m1.allocate import solve_allocation
from quant_m1.meta.contribution import ContributionTracker
from quant_m1.meta.maturity import MaturityQueue, book_nav
from quant_m1.meta.state import MarketState
from quant_m1.orchestrator.paper_loop import run_paper_session, run_paper_step
from quant_m1.research.signals import momentum_signal
from quant_m1.system import build
from scripts import run_simulation as rs

MARKS = {"A": 10_000, "B": 10_000, "C": 10_000}


def _state(as_of="2026-11-26T21:00:00+00:00"):
    return MarketState(
        as_of=as_of,
        avg_corr=0.4,
        vol_ann=0.15,
        liquidity_score=1.0,
        data_age_secs=10,
        model_disagreement=0.1,
        n_assets=3,
    )


def _active():
    tracker = ContributionTracker(
        half_life_obs=5.0, probation_obs=20, prior_std=0.001
    )
    for _ in range(200):
        tracker.update(0.01)
    return tracker


def _forecasts():
    return {
        "expected_returns": np.array([0.06, 0.04, 0.02]),
        "cov": np.eye(3) * 0.04,
        "horizon_days": 1,
        "risk_aversion": 4.0,
    }


def _panel(n=90, seed=5):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n, tz="UTC")
    syms = ["GLD", "QQQ", "SPY", "TLT"]
    px = 100.0 * np.cumprod(
        1.0 + rng.normal(0.002, 0.006, (n, 4)), axis=0
    )
    return pd.DataFrame(px, index=idx, columns=syms)


# --- queue lifecycle -------------------------------------------------------


def _pending(queue, obs_id="o1", fill=101, horizon=1):
    return queue.record_pending(
        obs_id=obs_id,
        model_id="m1",
        decision_as_of="2026-11-25T21:00:00+00:00",
        execution_as_of="2026-11-26T21:00:00+00:00",
        fill_trade_date=fill,
        horizon_days=horizon,
        with_book={"cash_cents": 0, "positions": {"A": 10}},
        without_book={"cash_cents": 100_000, "positions": {}},
        starting_nav_cents=100_000,
        entry_marks={"A": 10_000},
    )


def test_outcome_does_not_mature_before_horizon():
    queue = MaturityQueue()
    assert _pending(queue) is True
    assert queue.mature(101, {"A": 11_000}) == []
    assert queue.pending_count() == 1
    assert queue.matured_count() == 0


def test_outcome_matures_once_only():
    queue = MaturityQueue()
    _pending(queue)
    first = queue.mature(102, {"A": 11_000})
    assert len(first) == 1
    assert first[0]["value"] == pytest.approx(0.10)
    assert queue.mature(102, {"A": 12_000}) == []
    assert queue.mature(103, {"A": 12_000}) == []
    assert queue.matured_count() == 1


def test_missing_exit_mark_keeps_record_pending():
    queue = MaturityQueue()
    _pending(queue)
    assert queue.mature(102, {"B": 11_000}) == []
    assert queue.pending_count() == 1
    assert queue.get("o1")["limitation"]
    assert len(queue.mature(102, {"A": 11_000})) == 1


def test_duplicate_observation_id_rejected():
    queue = MaturityQueue()
    assert _pending(queue) is True
    assert _pending(queue) is False


def test_receivables_are_valued_in_paired_books():
    book = {
        "cash_cents": 1_000,
        "positions": {"A": 2},
        "receivables": [[102, 5_000]],
    }
    assert book_nav(book, {"A": 10_000}) == 26_000


def test_queue_survives_restart(tmp_path):
    path = str(tmp_path / "outcomes.json")
    queue = MaturityQueue()
    _pending(queue)
    queue.save(path)

    restored = MaturityQueue.load(path)
    assert restored.pending_count() == 1
    assert restored.matured_count() == 0
    assert len(restored.mature(102, {"A": 11_000})) == 1
    restored.save(path)

    again = MaturityQueue.load(path)
    assert again.matured_count() == 1
    assert again.mature(103, {"A": 12_000}) == []


def test_corrupt_record_fails_closed(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "records": {
                    "o1": {
                        "obs_id": "o1",
                        "model_id": "m1",
                        "decision_as_of": "2026-11-25T21:00:00+00:00",
                        "fill_trade_date": 101,
                        "horizon_days": 1,
                        "maturity_trade_date": 999,
                        "with_book": {"cash_cents": 0, "positions": {}},
                        "without_book": {"cash_cents": 0, "positions": {}},
                        "starting_nav_cents": 100,
                        "entry_marks": {},
                        "status": "pending",
                        "value": None,
                        "matured_trade_date": None,
                        "limitation": "",
                    }
                },
            }
        )
    )
    with pytest.raises(ValueError):
        MaturityQueue.load(str(path))


def test_unsupported_schema_rejected(tmp_path):
    path = tmp_path / "schema.json"
    path.write_text(json.dumps({"version": 99, "records": {}}))
    with pytest.raises(ValueError):
        MaturityQueue.load(str(path))


# --- paper loop integration ------------------------------------------------


def test_queued_session_defers_predictive_credit(tmp_path):
    sx = build(str(tmp_path), cash=2_000_000, positions={}, marks=MARKS)
    tracker = _active()
    before = tracker.n
    queue = MaturityQueue()
    store = str(tmp_path / "outcomes.json")

    report = run_paper_session(
        sx,
        _state(),
        {"m1": tracker},
        _forecasts(),
        new_trade_date=101,
        new_mark_wall=1_000_100,
        new_marks=MARKS,
        allocator=solve_allocation,
        outcome_queue=queue,
        outcome_store_path=store,
        execution_as_of="2026-11-26T21:00:00+00:00",
        execution_price_source="next_session_close_proxy",
    )

    assert report.step.intents_submitted > 0
    assert tracker.n == before
    assert report.attributed == []
    assert len(report.pending) == 1
    assert queue.pending_count() == 1
    assert report.step.predictive_status == "pending"


def test_queued_session_requires_store_path(tmp_path):
    sx = build(str(tmp_path), cash=2_000_000, positions={}, marks=MARKS)
    with pytest.raises(ValueError):
        run_paper_session(
            sx,
            _state(),
            {"m1": _active()},
            _forecasts(),
            new_trade_date=101,
            new_mark_wall=1_000_100,
            new_marks=MARKS,
            allocator=solve_allocation,
            outcome_queue=MaturityQueue(),
        )


def test_matured_outcome_updates_tracker_next_session(tmp_path):
    sx = build(str(tmp_path), cash=2_000_000, positions={}, marks=MARKS)
    tracker = _active()
    queue = MaturityQueue()
    store = str(tmp_path / "outcomes.json")

    first = run_paper_session(
        sx,
        _state(),
        {"m1": tracker},
        _forecasts(),
        new_trade_date=101,
        new_mark_wall=1_000_100,
        new_marks=MARKS,
        allocator=solve_allocation,
        outcome_queue=queue,
        outcome_store_path=store,
    )
    assert first.pending
    before = tracker.n

    second = run_paper_session(
        sx,
        _state("2026-11-27T21:00:00+00:00"),
        {"m1": tracker},
        _forecasts(),
        new_trade_date=102,
        new_mark_wall=1_000_200,
        new_marks=MARKS,
        allocator=solve_allocation,
        outcome_queue=queue,
        outcome_store_path=store,
    )
    assert len(second.matured) == 1
    assert tracker.n == before + 1
    assert "m1" in second.attributed


def test_legacy_immediate_callback_still_available(tmp_path):
    sx = build(str(tmp_path), cash=2_000_000, positions={}, marks=MARKS)
    tracker = _active()
    before = tracker.n
    run_paper_step(
        sx,
        _state(),
        {"m1": tracker},
        _forecasts(),
        new_trade_date=101,
        new_mark_wall=1_000_100,
        new_marks=MARKS,
        allocator=solve_allocation,
        attribution=lambda c: {"m1": c},
    )
    assert tracker.n == before + 1


def test_execution_timestamp_is_separate_from_cutoff(tmp_path):
    sx = build(str(tmp_path), cash=2_000_000, positions={}, marks=MARKS)
    report = run_paper_step(
        sx,
        _state(),
        {"m1": _active()},
        _forecasts(),
        new_trade_date=101,
        new_mark_wall=1_000_100,
        new_marks=MARKS,
        allocator=solve_allocation,
        execution_as_of="2026-11-27T21:00:00+00:00",
        execution_price_source="next_session_close_proxy",
    )
    assert report.decision_as_of == "2026-11-26T21:00:00+00:00"
    assert report.execution_as_of == "2026-11-27T21:00:00+00:00"
    assert report.execution_price_source == "next_session_close_proxy"


# --- signal integrity ------------------------------------------------------


def test_signal_uses_only_cutoff_information():
    panel = _panel()
    base = momentum_signal(panel, 60, 21, as_of=59)
    altered = panel.copy()
    altered.iloc[60:] *= 3.0
    assert np.array_equal(base, momentum_signal(altered, 60, 21, as_of=59))


def test_signal_rejects_duplicate_timestamps():
    panel = _panel(n=40)
    duplicated = pd.concat([panel.iloc[:20], panel.iloc[:20]])
    with pytest.raises(ValueError):
        momentum_signal(duplicated, 30, 5, as_of=29)


def test_signal_rejects_future_cutoff():
    panel = _panel(n=40)
    with pytest.raises(ValueError):
        momentum_signal(panel, 30, 5, as_of=31)


def test_signal_preserves_legacy_warmup_boundary():
    panel = _panel(n=40)
    assert np.all(momentum_signal(panel, 21, 21, as_of=21) == 0.0)
    assert np.any(momentum_signal(panel, 22, 21, as_of=22) != 0.0)


# --- runner contract -------------------------------------------------------


def test_runner_records_no_immediate_predictive_credit(tmp_path):
    result = rs.run_simulation(
        _panel(), days=15, workdir=str(tmp_path / "run")
    )
    summary = result["summary"]
    assert summary["predictive_attribution"] == "delayed_paired_horizon"
    assert summary["outcomes_matured_this_run"] == 0
    for snapshot in summary["tracker_snapshots"].values():
        assert snapshot["n"] == 0
        assert snapshot["status"] == "probation"


def test_runner_daily_rows_carry_honest_timing(tmp_path):
    panel = _panel()
    result = rs.run_simulation(panel, days=8, workdir=str(tmp_path))
    daily = result["daily"]
    assert (daily["execution_price_source"] == "next_session_close_proxy").all()
    for execution_ts, row in daily.iterrows():
        info_pos = panel.index.get_loc(pd.Timestamp(row["information_date"]))
        exec_pos = panel.index.get_loc(execution_ts)
        assert exec_pos == info_pos + 1
        assert pd.Timestamp(row["execution_as_of"]) == execution_ts


def test_runner_persists_outcome_store(tmp_path):
    workdir = str(tmp_path / "persist")
    result = rs.run_simulation(_panel(), days=10, workdir=workdir)
    store = result["summary"]["outcome_store"]
    loaded = MaturityQueue.load(store)
    assert loaded.pending_count() == result["summary"]["outcomes_pending"]
    assert loaded.matured_count() == result["summary"]["outcomes_matured"]
