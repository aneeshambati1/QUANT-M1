"""Batch 3 sub-step 3d: dynamic exits (H1)."""
from __future__ import annotations

import pytest

from quant_m1.portfolio.exits import (
    PositionState,
    ExitReason,
    ExitDecision,
    trailing_stop_price,
    hold_utility,
    exit_utility,
    decide_exit,
    partial_trim_fraction,
)


def _state(**kw):
    base = dict(
        strategy_id="T2", symbol="SPY",
        entry_price_cents=100_00, current_price_cents=105_00,
        highest_mark_cents=106_00, entry_vol=0.01,
        expected_remaining_return=0.02, remaining_cost_frac=0.001,
        sessions_held=3, hard_max_sessions=15,
        thesis_valid=True, invalidated_flag=False, risk_breached=False,
        trailing_atr_multiple=3.0, redeploy_utility=None,
        price_is_close_only=True,
    )
    base.update(kw)
    return PositionState(**base)


class TestTrailingStop:
    def test_stop_below_highest_mark(self):
        s = _state()
        stop = trailing_stop_price(s)
        assert stop < s.highest_mark_cents
        assert stop >= 1

    def test_stop_floored_at_one_cent(self):
        s = _state(entry_vol=10.0, trailing_atr_multiple=10.0)
        assert trailing_stop_price(s) == 1

    def test_higher_vol_wider_stop(self):
        tight = trailing_stop_price(_state(entry_vol=0.005))
        wide = trailing_stop_price(_state(entry_vol=0.02))
        assert wide < tight  # larger distance -> lower stop


class TestUtility:
    def test_hold_utility_net_of_cost(self):
        s = _state(expected_remaining_return=0.02, remaining_cost_frac=0.001)
        assert hold_utility(s) == pytest.approx(0.019)

    def test_unknown_return_none(self):
        assert hold_utility(_state(expected_remaining_return=None)) is None

    def test_exit_utility_cash_baseline_zero(self):
        assert exit_utility(_state(redeploy_utility=None)) == 0.0

    def test_exit_utility_redeploy(self):
        assert exit_utility(_state(redeploy_utility=0.05)) == 0.05


class TestExitDecisions:
    def test_hold_when_healthy(self):
        d = decide_exit(_state())
        assert d.reason is ExitReason.HOLD
        assert d.should_exit is False
        assert d.grants_authority is False

    def test_thesis_invalidation_exits(self):
        d = decide_exit(_state(thesis_valid=False))
        assert d.reason is ExitReason.THESIS_INVALIDATED
        assert d.should_exit is True
        assert d.trim_fraction == 1.0

    def test_explicit_invalidation_flag_exits(self):
        d = decide_exit(_state(invalidated_flag=True))
        assert d.reason is ExitReason.THESIS_INVALIDATED

    def test_risk_breach_exits(self):
        d = decide_exit(_state(risk_breached=True))
        assert d.reason is ExitReason.RISK_BREACH

    def test_hard_horizon_exits(self):
        d = decide_exit(_state(sessions_held=15, hard_max_sessions=15))
        assert d.reason is ExitReason.HARD_HORIZON

    def test_trailing_stop_exits(self):
        # current below trailing stop
        s = _state(current_price_cents=90_00, highest_mark_cents=106_00, entry_vol=0.05)
        d = decide_exit(s)
        assert d.reason is ExitReason.TRAILING_STOP

    def test_unknown_return_fails_closed(self):
        d = decide_exit(_state(expected_remaining_return=None))
        assert d.should_exit is True
        assert d.reason is ExitReason.UTILITY_NONPOSITIVE

    def test_nonpositive_utility_exits(self):
        d = decide_exit(_state(expected_remaining_return=0.0005, remaining_cost_frac=0.001))
        assert d.reason is ExitReason.UTILITY_NONPOSITIVE

    def test_rotation_when_redeploy_better(self):
        d = decide_exit(_state(expected_remaining_return=0.01, remaining_cost_frac=0.001,
                               redeploy_utility=0.05))
        assert d.reason is ExitReason.ROTATION

    def test_no_rotation_when_redeploy_worse(self):
        d = decide_exit(_state(expected_remaining_return=0.05, remaining_cost_frac=0.001,
                               redeploy_utility=0.01))
        assert d.reason is ExitReason.HOLD

    def test_close_only_limitation_flagged(self):
        d = decide_exit(_state(price_is_close_only=True))
        assert d.close_only_limitation is True

    def test_priority_thesis_over_horizon(self):
        d = decide_exit(_state(thesis_valid=False, sessions_held=99, hard_max_sessions=15))
        assert d.reason is ExitReason.THESIS_INVALIDATED


class TestPartialTrim:
    def test_trim_fraction_capped(self):
        assert partial_trim_fraction(_state(), 0.3) == pytest.approx(0.3)
        assert partial_trim_fraction(_state(), 1.5) == 1.0
        assert partial_trim_fraction(_state(), 0.0) == 0.0
        assert partial_trim_fraction(_state(), -0.1) == 0.0


class TestValidation:
    def test_highest_mark_below_current_rejected(self):
        with pytest.raises(ValueError):
            _state(current_price_cents=110_00, highest_mark_cents=100_00)

    def test_negative_price_rejected(self):
        with pytest.raises(ValueError):
            _state(entry_price_cents=0)

    def test_bad_horizon_rejected(self):
        with pytest.raises(ValueError):
            _state(hard_max_sessions=0)
