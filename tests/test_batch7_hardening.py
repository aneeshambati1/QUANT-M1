"""Batch 7 hardening: mandatory data gate, 4-leg toll, spread criterion, vol unit."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from quant_m1.research.night_workflow import run_night_workflow
from quant_m1.data.loader import panel_from_frame
from quant_m1.portfolio.rotation import plan_rotation, four_leg_cost_cents
from quant_m1.portfolio.reserve import CashBuckets, ReservePolicy
from quant_m1.portfolio.exits import PositionState, trailing_stop_price
from quant_m1.strategies.phase1.t3_reversal import LiquidityShockReversalStrategy


def _panel():
    idx = pd.bdate_range("2020-01-01", periods=120, tz="UTC")
    px = 100 * np.cumprod(
        1 + np.random.default_rng(1).normal(0.0005, 0.01, (120, 3)), axis=0
    )
    return panel_from_frame(
        pd.DataFrame(px, index=idx, columns=["SPY", "QQQ", "TLT"]),
        source="syn", vintage="v1", pit=True, label="t",
    )


def _client(system, user):
    if "proposer" in system:
        return json.dumps([{
            "candidate_id": "exp.harden.mom",
            "created_at": "2026-11-26T21:00:00+00:00",
            "title": "Cross-sectional momentum in liquid ETFs",
            "hypothesis": "Trailing 21-session relative strength predicts next-week returns.",
            "mechanism": "Persistent investor underreaction to relative performance.",
            "signal_family": "cross_sectional_momentum",
            "universe": ["SPY", "QQQ", "TLT"],
            "lookback_sessions": 21, "skip_sessions": 1, "holding_sessions": 5,
            "rebalance_sessions": 5, "volatility_window": 21,
            "estimated_round_trip_cost_bps": 5.0,
            "falsification_rule": "Reject if after-cost HAC t-stat below Bonferroni threshold.",
            "evidence": [{"source": "s", "raw_ref": "r",
                          "release_ts": "2026-11-20T21:00:00+00:00",
                          "known_at": "2026-11-21T21:00:00+00:00", "vintage_id": "v1"}],
            "long_only": True, "max_gross": 1.0, "cash_allowed": True,
        }])
    return "{}"


class TestMandatoryDataGate:
    def test_experiment_without_gate_does_not_run(self, tmp_path):
        exp = []
        rep = run_night_workflow(
            queue_path=str(tmp_path / "q.jsonl"), manual_path=str(tmp_path / "m.jsonl"),
            panel=_panel(), client=_client,
            now_utc="2026-11-26T21:00:00+00:00", commit_sha="abc1234",
            preregister_fn=lambda c: True, experiment_fn=lambda c: exp.append(1),
            data_satisfied_fn=None,
        )
        assert rep.n_experiments_run == 0
        assert exp == []
        assert any("data_gate_missing" in e for e in rep.errors)

    def test_experiment_with_gate_runs(self, tmp_path):
        exp = []
        rep = run_night_workflow(
            queue_path=str(tmp_path / "q.jsonl"), manual_path=str(tmp_path / "m.jsonl"),
            panel=_panel(), client=_client,
            now_utc="2026-11-26T21:00:00+00:00", commit_sha="abc1234",
            preregister_fn=lambda c: True, experiment_fn=lambda c: exp.append(1),
            data_satisfied_fn=lambda c: True,
        )
        assert rep.n_experiments_run == 1
        assert len(exp) == 1


class TestFourLegToll:
    def test_four_leg_math(self):
        assert four_leg_cost_cents(200_000, 10) == 800

    def test_gain_below_toll_skips(self):
        b = CashBuckets(cash_free=1_000_000)
        plan = plan_rotation(200_000, b, [], ReservePolicy(),
                             expected_utility_gain_cents=500, cost_bps_per_leg=10)
        assert plan.skipped_reason == "four_leg_hurdle"
        assert plan.four_leg_cost_cents == 800

    def test_gain_above_toll_proceeds(self):
        b = CashBuckets(cash_free=1_000_000)
        plan = plan_rotation(200_000, b, [], ReservePolicy(),
                             expected_utility_gain_cents=5000, cost_bps_per_leg=10)
        assert plan.skipped_reason is None
        assert plan.four_leg_cost_cents == 800


class TestSpreadCriterion:
    def _close(self):
        idx = pd.bdate_range("2020-01-01", periods=60, tz="UTC")
        px = 100 * np.cumprod(1 + np.random.default_rng(2).normal(0, 0.02, (60, 2)), axis=0)
        return pd.DataFrame(px, index=idx, columns=["A", "B"])

    def test_wide_spread_blocks(self):
        s = LiquidityShockReversalStrategy(max_spread_bps=10)
        sig = s.compute(self._close(), 40, as_of=39, extra={
            "liquidity_stress": np.ones(2), "spread": np.full(2, 100.0),
            "adverse_event_veto": np.zeros(2, dtype=bool)})
        assert sig.activation is False

    def test_tight_spread_available(self):
        s = LiquidityShockReversalStrategy(max_spread_bps=50)
        sig = s.compute(self._close(), 40, as_of=39, extra={
            "liquidity_stress": np.ones(2), "spread": np.ones(2),
            "adverse_event_veto": np.zeros(2, dtype=bool)})
        assert sig.available is True


class TestVolUnit:
    def _state(self, **kw):
        base = dict(strategy_id="T", symbol="SPY", entry_price_cents=100_00,
                    current_price_cents=105_00, highest_mark_cents=106_00,
                    entry_vol=0.01, expected_remaining_return=0.02,
                    remaining_cost_frac=0.001, sessions_held=1, hard_max_sessions=5,
                    thesis_valid=True, invalidated_flag=False, risk_breached=False)
        base.update(kw)
        return PositionState(**base)

    def test_annualized_converted_to_per_session(self):
        per = self._state(entry_vol=0.01, vol_unit="per_session")
        ann = self._state(entry_vol=0.01 * np.sqrt(252), vol_unit="annualized")
        assert trailing_stop_price(per) == trailing_stop_price(ann)

    def test_bad_unit_rejected(self):
        with pytest.raises(ValueError):
            self._state(vol_unit="daily")
