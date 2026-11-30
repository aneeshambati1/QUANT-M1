"""Batch 3 sub-step 3c: Core-to-Tactical rotation engine (G4)."""
from __future__ import annotations

import pytest

from quant_m1.portfolio.reserve import CashBuckets, ReservePolicy, allocate_buckets
from quant_m1.portfolio.rotation import (
    CoreHolding,
    RotationConfig,
    RotationPlan,
    rank_for_trimming,
    plan_rotation,
    apply_settled_proceeds,
)


def _holdings():
    return [
        CoreHolding("SPY", 500_000, retention_utility=0.9),
        CoreHolding("TLT", 300_000, retention_utility=0.2),
        CoreHolding("GLD", 200_000, retention_utility=0.5),
    ]


class TestRanking:
    def test_lowest_retention_first(self):
        ranked = rank_for_trimming(_holdings())
        assert ranked[0].symbol == "TLT"  # lowest utility 0.2
        assert ranked[-1].symbol == "SPY"  # highest 0.9

    def test_not_pro_rata(self):
        ranked = rank_for_trimming(_holdings())
        # Trimming should target TLT fully before touching SPY.
        assert ranked[0].market_value_cents == 300_000


class TestRotationFunding:
    def test_zero_request_skips(self):
        b = CashBuckets(cash_free=100_000)
        plan = plan_rotation(0, b, _holdings(), ReservePolicy())
        assert plan.skipped_reason == "zero_request"
        assert plan.tactical_buy_cents == 0

    def test_hysteresis_skip(self):
        b = CashBuckets(cash_free=100_000)
        cfg = RotationConfig(hysteresis_cents=500)
        plan = plan_rotation(50_000, b, _holdings(), ReservePolicy(),
                             config=cfg, expected_utility_gain_cents=100)
        assert plan.skipped_reason == "hysteresis_skip"

    def test_fully_funded_from_free_settled(self):
        b = CashBuckets(cash_free=100_000)
        plan = plan_rotation(50_000, b, _holdings(), ReservePolicy(),
                             expected_utility_gain_cents=1000)
        assert plan.tactical_buy_cents == 50_000
        assert plan.core_liquidation_cents == 0
        assert plan.trims == ()
        assert plan.skipped_reason is None

    def test_trim_required_when_insufficient_settled(self):
        b = CashBuckets(cash_free=10_000)
        plan = plan_rotation(200_000, b, _holdings(), ReservePolicy(),
                             expected_utility_gain_cents=5000)
        # Need 190000 from Core; lowest retention TLT(300k) trimmed first.
        assert plan.core_liquidation_cents == 190_000
        assert plan.trims[0].symbol == "TLT"
        assert plan.trims[0].sell_cents == 190_000
        # Buy deferred: only settled-now (10000) usable; proceeds T+1.
        assert plan.tactical_buy_cents == 10_000

    def test_never_spends_floor(self):
        policy = ReservePolicy(floor_frac=0.5)
        b = allocate_buckets(1_000_000, 0, policy)  # floor 500k, free 500k
        plan = plan_rotation(600_000, b, _holdings(), policy,
                             expected_utility_gain_cents=5000)
        # Free 500k used; remaining 100k from Core trim, NOT floor.
        assert plan.tactical_buy_cents == 500_000
        assert plan.core_liquidation_cents == 100_000

    def test_bridge_disabled_by_default(self):
        policy = ReservePolicy(bridge_frac=0.1)  # not enabled
        b = allocate_buckets(1_000_000, 0, policy)
        plan = plan_rotation(50_000, b, _holdings(), policy,
                             expected_utility_gain_cents=1000)
        assert plan.bridge_used_cents == 0

    def test_bridge_used_when_enabled_and_allowed(self):
        policy = ReservePolicy(floor_frac=0.05, bridge_frac=0.1, bridge_enabled=True)
        b = allocate_buckets(1_000_000, 0, policy)
        cfg = RotationConfig(allow_bridge=True)
        # Request more than free but within free+bridge.
        free = b.cash_free
        request = free + 10_000
        plan = plan_rotation(request, b, _holdings(), policy,
                             config=cfg, expected_utility_gain_cents=5000)
        assert plan.bridge_used_cents > 0
        assert plan.core_liquidation_cents == 0

    def test_unsettled_not_used_for_buy(self):
        b = CashBuckets(cash_free=10_000, cash_unsettled=500_000)
        plan = plan_rotation(200_000, b, _holdings(), ReservePolicy(),
                             expected_utility_gain_cents=5000)
        # Only 10000 settled usable now; unsettled 500k NOT spent.
        assert plan.tactical_buy_cents == 10_000

    def test_insufficient_core_reports_reason(self):
        b = CashBuckets(cash_free=0)
        tiny = [CoreHolding("X", 100, retention_utility=0.1)]
        plan = plan_rotation(1_000_000, b, tiny, ReservePolicy(),
                             expected_utility_gain_cents=5000)
        assert plan.skipped_reason == "insufficient_core_to_fund"

    def test_no_authority(self):
        b = CashBuckets(cash_free=100_000)
        plan = plan_rotation(50_000, b, _holdings(), ReservePolicy(),
                             expected_utility_gain_cents=1000)
        assert plan.grants_authority is False
        assert plan.as_dict()["grants_authority"] is False


class TestSettlementIntegration:
    def test_settled_proceeds_move_to_free(self):
        policy = ReservePolicy()
        b = CashBuckets(cash_free=10_000, cash_unsettled=190_000)
        after = apply_settled_proceeds(b, 190_000, policy)
        assert after.cash_unsettled == 0
        assert after.cash_free == 200_000
        assert after.total() == b.total()

    def test_conservation_preserved(self):
        policy = ReservePolicy(floor_frac=0.05, bridge_frac=0.05, bridge_enabled=True)
        b = allocate_buckets(1_000_000, 200_000, policy)
        after = apply_settled_proceeds(b, 200_000, policy)
        after.assert_conservation(1_000_000)
