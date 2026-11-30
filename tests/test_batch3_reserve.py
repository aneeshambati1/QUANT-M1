"""Batch 3 sub-step 3a: reserve policy + cash buckets (G1/G2/G3)."""
from __future__ import annotations

import pytest

from quant_m1.portfolio.reserve import (
    ReservePolicy,
    CashBuckets,
    allocate_buckets,
    settle_receivable,
    draw_bridge,
    bridge_draw_expired,
    buy_affordable,
)


class TestConservation:
    def test_exact_conservation(self):
        policy = ReservePolicy(floor_frac=0.05, bridge_frac=0.05, bridge_enabled=True)
        b = allocate_buckets(1_000_000, 200_000, policy)
        assert b.total() == 1_000_000
        b.assert_conservation(1_000_000)

    def test_unsettled_never_exceeds_total(self):
        with pytest.raises(ValueError):
            allocate_buckets(100, 200, ReservePolicy())

    def test_floor_funded_only_from_settled(self):
        # total 1000, unsettled 900 -> settled 100; floor target 500 but only 100 available
        policy = ReservePolicy(floor_frac=0.5)
        b = allocate_buckets(1000, 900, policy)
        assert b.reserve_floor == 100
        assert b.cash_free == 0
        assert b.cash_unsettled == 900
        assert b.total() == 1000

    def test_no_negative_buckets(self):
        with pytest.raises(ValueError):
            CashBuckets(cash_free=-1)


class TestFloorProtection:
    def test_floor_not_spendable(self):
        policy = ReservePolicy(floor_frac=0.1)
        b = allocate_buckets(1_000_000, 0, policy)
        assert b.reserve_floor == 100_000
        assert b.settled_spendable() == 900_000
        # Cannot buy using floor
        assert buy_affordable(b, 950_000, policy) is False

    def test_buy_requires_slippage_margin(self):
        policy = ReservePolicy(slippage_margin_bps=10)
        b = CashBuckets(cash_free=100_000)
        # 100000 notional + 100 margin = 100100 > 100000 free
        assert buy_affordable(b, 100_000, policy) is False
        assert buy_affordable(b, 99_900, policy) is True


class TestBridge:
    def test_bridge_disabled_by_default(self):
        policy = ReservePolicy(bridge_frac=0.05)
        b = allocate_buckets(1_000_000, 0, policy)
        assert b.reserve_bridge == 0
        with pytest.raises(ValueError):
            draw_bridge(b, 1000, 1, policy)

    def test_bridge_draw_and_replenish(self):
        policy = ReservePolicy(floor_frac=0.05, bridge_frac=0.05, bridge_enabled=True)
        b = allocate_buckets(1_000_000, 0, policy)
        bridge_before = b.reserve_bridge
        drawn = draw_bridge(b, 10_000, 5, policy)
        assert drawn.reserve_bridge == bridge_before - 10_000
        assert drawn.cash_free == b.cash_free + 10_000
        assert drawn.total() == b.total()
        # Simulate settlement replenishing bridge
        b2 = CashBuckets(reserve_floor=drawn.reserve_floor,
                         reserve_bridge=drawn.reserve_bridge,
                         cash_free=drawn.cash_free,
                         cash_unsettled=20_000)
        b2._bridge_draw_session = 5
        settled = settle_receivable(b2, 20_000, policy)
        assert settled.reserve_bridge >= drawn.reserve_bridge
        assert settled.total() == b2.total()

    def test_bridge_draw_cannot_exceed_balance(self):
        policy = ReservePolicy(bridge_frac=0.05, bridge_enabled=True)
        b = allocate_buckets(1_000_000, 0, policy)
        with pytest.raises(ValueError):
            draw_bridge(b, b.reserve_bridge + 1, 1, policy)

    def test_bridge_duration_limit(self):
        policy = ReservePolicy(bridge_frac=0.05, bridge_enabled=True,
                               max_bridge_draw_sessions=3)
        b = allocate_buckets(1_000_000, 0, policy)
        drawn = draw_bridge(b, 1000, 10, policy)
        assert bridge_draw_expired(drawn, 12, policy) is False
        assert bridge_draw_expired(drawn, 13, policy) is True

    def test_bridge_never_uses_unsettled(self):
        policy = ReservePolicy(bridge_frac=0.5, bridge_enabled=True)
        # settled only 100; bridge target 500 but capped at settled after floor
        b = allocate_buckets(1000, 900, policy)
        assert b.reserve_bridge <= 100
        assert b.cash_unsettled == 900


class TestSettlement:
    def test_settle_moves_to_free_and_conserves(self):
        policy = ReservePolicy()
        b = CashBuckets(cash_free=100, cash_unsettled=500)
        s = settle_receivable(b, 500, policy)
        assert s.cash_unsettled == 0
        assert s.cash_free == 600
        assert s.total() == 600

    def test_settle_more_than_unsettled_rejected(self):
        with pytest.raises(ValueError):
            settle_receivable(CashBuckets(cash_unsettled=100), 200, ReservePolicy())

    def test_same_day_unsettled_not_spendable(self):
        policy = ReservePolicy()
        b = allocate_buckets(1_000_000, 800_000, policy)
        # Only 200000 settled; cannot buy 800000 using unsettled
        assert buy_affordable(b, 800_000, policy) is False
