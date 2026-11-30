"""Batch 3 sub-step 3e: hierarchical composition -> existing execution path."""
from __future__ import annotations

import numpy as np
import pytest

from quant_m1.orchestrator.hierarchical_cycle import (
    HierarchicalDecision,
    decide_hierarchical,
    reserve_aware_core,
)
from quant_m1.portfolio.hierarchical import StrategyProposal, HierarchicalConfig
from quant_m1.portfolio.reserve import ReservePolicy


def _cov():
    return np.array([[0.04, 0.01, 0.005],
                     [0.01, 0.03, 0.004],
                     [0.005, 0.004, 0.02]])


def _proposal(sid="T1", **kw):
    base = dict(
        strategy_id=sid,
        target_weights=np.array([0.3, 0.2, 0.1]),
        phi=0.5, expected_gross_return=0.10, uncertainty=0.02,
        round_trip_cost=0.001, conditional_tail_loss=0.01,
        horizon_sessions=5, category="C", activated=True, vetoed=False,
        max_allocation_frac=0.2,
    )
    base.update(kw)
    return StrategyProposal(**base)


class TestDecisionInterface:
    def test_exposes_allocation_result_interface(self):
        d = decide_hierarchical(np.array([0.3, 0.2, 0.1]), [], _cov(), np.zeros(3))
        # generate_intents requires .weights and .solver_ok
        assert hasattr(d, "weights")
        assert hasattr(d, "solver_ok")
        assert isinstance(d.as_dict(), dict)

    def test_no_tactical_when_none_eligible(self):
        d = decide_hierarchical(np.array([0.4, 0.3, 0.1]), [], _cov(), np.zeros(3))
        assert d.tactical_frac == 0.0
        assert d.selected_strategies == ()

    def test_tactical_when_eligible(self):
        d = decide_hierarchical(np.array([0.3, 0.2, 0.1]), [_proposal()], _cov(), np.zeros(3))
        assert d.tactical_frac > 0.0
        assert "T1" in d.selected_strategies

    def test_long_only_gross_le_one(self):
        d = decide_hierarchical(np.array([0.5, 0.4, 0.1]), [_proposal()], _cov(), np.zeros(3))
        assert np.all(d.weights >= -1e-9)
        assert float(d.weights.sum()) <= 1.0 + 1e-6

    def test_no_authority(self):
        d = decide_hierarchical(np.array([0.3, 0.3, 0.1]), [], _cov(), np.zeros(3))
        assert d.grants_authority is False
        assert d.as_dict()["grants_authority"] is False


class TestReserveAwareCore:
    def test_floor_not_invested(self):
        policy = ReservePolicy(floor_frac=0.2)
        core = np.array([0.6, 0.3, 0.1])  # gross 1.0
        scaled, buckets = reserve_aware_core(1_000_000, 0, policy, core)
        # spendable = 800000/1000000 = 0.8 -> core scaled to gross 0.8
        assert float(scaled.sum()) <= 0.8 + 1e-9
        assert buckets.reserve_floor == 200_000

    def test_unsettled_not_invested(self):
        policy = ReservePolicy()
        core = np.array([0.5, 0.5, 0.0])
        scaled, buckets = reserve_aware_core(1_000_000, 600_000, policy, core)
        # spendable = 400000/1000000 = 0.4
        assert float(scaled.sum()) <= 0.4 + 1e-9
        assert buckets.cash_unsettled == 600_000

    def test_zero_cash_zero_core(self):
        core = np.array([0.5, 0.5, 0.0])
        scaled, _ = reserve_aware_core(0, 0, ReservePolicy(), core)
        assert float(scaled.sum()) == 0.0

    def test_invalid_core_rejected(self):
        with pytest.raises(ValueError):
            reserve_aware_core(1_000_000, 0, ReservePolicy(), np.array([0.5, -0.1, 0.0]))


class TestExecutionCompatibility:
    def test_generate_intents_accepts_decision(self, tmp_path):
        # Prove the existing execution path consumes the hierarchical decision.
        from quant_m1.system import build
        from quant_m1.orchestrator.execution import generate_intents
        from quant_m1.universe import etf_instruments

        marks = {"A": 10_000, "B": 10_000, "C": 10_000}
        sx = build(str(tmp_path), cash=2_000_000, positions={}, marks=marks,
                   instruments=etf_instruments(["A", "B", "C"]))
        d = decide_hierarchical(np.array([0.3, 0.2, 0.1]), [], _cov(), np.zeros(3))
        intents, skipped = generate_intents(
            d, sx["ledger"], marks, sx["instruments"],
            min_trade_bps=10, cost_bps=5,
        )
        # Should produce intents without error; Kernel authorization is separate.
        assert isinstance(intents, list)
        assert isinstance(skipped, int)
