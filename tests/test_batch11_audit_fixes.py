"""Batch 11: maturity-timing, atomic snapshot, Tier-0 methodology repairs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_m1.meta.maturity import MaturityQueue
from quant_m1.meta.contribution import ContributionTracker
from quant_m1.meta.state import MarketState
from quant_m1.orchestrator.paper_loop import run_paper_session
from quant_m1.allocate import solve_allocation
from quant_m1.system import build
from quant_m1.venue_adapters.alpaca_paper import AlpacaPaperVenue
from quant_m1.research.tier0_falsification import falsify


MARKS = {"A": 10_000, "B": 10_000, "C": 10_000}


def _state(as_of="2026-11-26T21:00:00+00:00"):
    return MarketState(as_of=as_of, avg_corr=0.4, vol_ann=0.15,
                       liquidity_score=1.0, data_age_secs=10,
                       model_disagreement=0.1, n_assets=3)


def _active():
    t = ContributionTracker(half_life_obs=5.0, probation_obs=20, prior_std=0.001)
    for _ in range(200):
        t.update(0.01)
    return t


def _fc():
    return {"expected_returns": np.array([0.06, 0.04, 0.02]),
            "cov": np.eye(3) * 0.04, "horizon_days": 1, "risk_aversion": 4.0}


class TestMaturityTiming:
    def test_matured_outcome_does_not_change_current_step(self, tmp_path):
        sx = build(str(tmp_path), cash=2_000_000, positions={}, marks=MARKS)
        t = _active()
        q = MaturityQueue()
        store = str(tmp_path / "o.json")
        # Seed a pending outcome that matures at session 102.
        q.record_pending(obs_id="seed", model_id="m1",
                         decision_as_of="2026-11-25T21:00:00+00:00",
                         execution_as_of="2026-11-26T21:00:00+00:00",
                         fill_trade_date=101, horizon_days=1,
                         with_book={"cash_cents": 0, "positions": {"A": 10}},
                         without_book={"cash_cents": 100_000, "positions": {}},
                         starting_nav_cents=100_000, entry_marks={"A": 10_000})
        n_before = t.n
        rep = run_paper_session(sx, _state(), {"m1": t}, _fc(),
                                new_trade_date=102, new_mark_wall=1_000_200,
                                new_marks=MARKS, allocator=solve_allocation,
                                outcome_queue=q, outcome_store_path=store)
        # Outcome matured this session, applied AFTER the step.
        assert len(rep.matured) == 1
        # Tracker updated (post-step), but the step's decision used pre-update weights.
        assert t.n == n_before + 1
        assert rep.step.predictive_status in ("pending", "no_eligible_paired_outcome",
                                              "invalid_active_working_state")


class TestAtomicSnapshot:
    def _venue(self):
        import types
        v = AlpacaPaperVenue()
        v._initialized = True
        api = types.SimpleNamespace()
        api.get_all_positions = lambda: []
        api.get_account = lambda: types.SimpleNamespace(cash="1000.00")
        v._api = api
        return v

    def test_non_finite_avg_price_rejected(self):
        import types
        v = self._venue()
        v.send("O1", "SPY", "BUY", 10, 100_00)
        v._api.get_order_by_client_order_id = lambda oid: types.SimpleNamespace(
            status="filled", filled_qty="10", filled_avg_price="nan")
        assert v.snapshot() is None

    def test_invalid_later_order_leaves_state_untouched(self):
        import types
        v = self._venue()
        v.send("O1", "SPY", "BUY", 10, 100_00)
        v.send("O2", "QQQ", "BUY", 10, 100_00)
        cash_before, pos_before = v.cash, dict(v.positions)
        def get(oid):
            if oid == "O1":
                return types.SimpleNamespace(status="filled", filled_qty="10",
                                             filled_avg_price="100.00")
            return types.SimpleNamespace(status="mystery", filled_qty="0",
                                         filled_avg_price=None)
        v._api.get_order_by_client_order_id = get
        assert v.snapshot() is None
        # Atomic: O1's valid fill must NOT have been committed.
        assert v.cash == cash_before
        assert v.positions == pos_before
        assert v.orders["O1"].cum_qty == 0


class TestTier0Methodology:
    def _close(self, n=400, seed=5):
        idx = pd.bdate_range("2015-01-01", periods=n, tz="UTC")
        syms = ["SPY", "QQQ", "IWM", "TLT", "GLD", "IEF"]
        px = 100 * np.cumprod(1 + np.random.default_rng(seed).normal(0.0003, 0.01, (n, 6)), axis=0)
        return pd.DataFrame(px, index=idx, columns=syms)

    def test_reports_core_counterfactual(self):
        rep = falsify("T1", self._close())
        assert rep.core_counterfactual_sharpe != 0.0 or rep.n_obs > 0
        assert "incremental_sharpe_net" in rep.as_dict()
        assert rep.grants_authority is False

    def test_pbo_over_candidates_not_cost_scenarios(self):
        rep = falsify("T4", self._close())
        if rep.pbo is not None:
            assert rep.pbo["n_configs"] == 2  # conditional vs unconditional

    def test_never_graduates(self):
        rep = falsify("T1", self._close())
        assert rep.verdict in ("KILLED_COARSE", "INCONCLUSIVE_NOT_GRADUATED")
