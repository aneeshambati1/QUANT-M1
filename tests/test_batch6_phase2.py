"""Batch 6 sub-step 6b: disabled T5/T6 contracts + Phase 2 data gates (E6/J4)."""
from __future__ import annotations

import pytest

from quant_m1.data.capabilities import DataTier, current_close_only_panel
from quant_m1.data.phase2_interfaces import (
    tier2_equity_capabilities,
    tier3_news_capabilities,
)
from quant_m1.strategies.phase2 import build_phase2_contracts, register_phase2
from quant_m1.strategies.registry import StrategyRegistry
from quant_m1.strategies.contracts import EvidenceCategory


class TestPhase2Contracts:
    def test_both_registered(self):
        reg = register_phase2(StrategyRegistry())
        ids = {c["strategy_id"] for c in reg.snapshot()["contracts"]}
        assert ids == {"T5", "T6"}

    def test_both_inconclusive(self):
        for c in build_phase2_contracts():
            assert c.evidence_category is EvidenceCategory.INCONCLUSIVE
            assert c.allows_ordinary_tactical() is False
            assert c.phase == 2

    def test_t5_requires_tier2(self):
        c = next(c for c in build_phase2_contracts() if c.strategy_id == "T5")
        assert c.min_data_tier == DataTier.TIER_2

    def test_t6_requires_tier3(self):
        c = next(c for c in build_phase2_contracts() if c.strategy_id == "T6")
        assert c.min_data_tier == DataTier.TIER_3

    def test_idempotent_registration(self):
        reg = StrategyRegistry()
        register_phase2(reg)
        register_phase2(reg)
        assert reg.snapshot()["n_contracts"] == 2


class TestDataGating:
    def test_unavailable_on_tier0(self):
        reg = register_phase2(StrategyRegistry())
        caps = current_close_only_panel()
        for sid in ("T5", "T6"):
            res = reg.availability(sid, "1.0.0", caps, context={})
            assert res["available"] is False
            assert res["reason"] == "insufficient_data_tier"

    def test_t5_unavailable_without_full_tier2(self):
        reg = register_phase2(StrategyRegistry())
        # Only equity flags, missing lower tiers -> still fails.
        caps = tier2_equity_capabilities(pit_equity_verified=True,
                                         earnings_timestamps_verified=True)
        res = reg.availability("T5", "1.0.0", caps, context={})
        assert res["available"] is False

    def test_t5_available_with_verified_tier2_and_context(self):
        reg = register_phase2(StrategyRegistry())
        caps = tier2_equity_capabilities(
            pit_equity_verified=True, fundamentals_verified=True,
            earnings_timestamps_verified=True, consensus_timestamps_verified=True,
            lower_tiers_verified=True,
        )
        ctx = {"earnings_verified": True, "consensus_verified": True,
               "pit_equity_verified": True, "surprise_signal": True}
        res = reg.availability("T5", "1.0.0", caps, context=ctx)
        assert res["available"] is True
        # Still Category B -> not ordinary tactical.
        assert res["ordinary_tactical_eligible"] is False

    def test_t6_available_with_verified_tier3_and_context(self):
        reg = register_phase2(StrategyRegistry())
        caps = tier3_news_capabilities(
            publication_ts_verified=True, availability_ts_verified=True,
            intraday_verified=True, spread_nbbo_verified=True,
            lower_tiers_verified=True,
        )
        ctx = {"news_timestamp_verified": True, "intraday_verified": True,
               "novelty_confirmed": True, "price_in_complete": False}
        res = reg.availability("T6", "1.0.0", caps, context=ctx)
        assert res["available"] is True

    def test_t6_stale_news_vetoes(self):
        reg = register_phase2(StrategyRegistry())
        caps = tier3_news_capabilities(
            publication_ts_verified=True, availability_ts_verified=True,
            intraday_verified=True, spread_nbbo_verified=True,
            lower_tiers_verified=True,
        )
        ctx = {"news_timestamp_verified": True, "intraday_verified": True,
               "novelty_confirmed": True, "price_in_complete": False,
               "news_stale": True}
        res = reg.availability("T6", "1.0.0", caps, context=ctx)
        assert res["available"] is False
        assert res["reason"] == "veto_triggered"

    def test_t6_duplicate_news_vetoes(self):
        reg = register_phase2(StrategyRegistry())
        caps = tier3_news_capabilities(
            publication_ts_verified=True, availability_ts_verified=True,
            intraday_verified=True, spread_nbbo_verified=True,
            lower_tiers_verified=True,
        )
        ctx = {"news_timestamp_verified": True, "intraday_verified": True,
               "novelty_confirmed": True, "price_in_complete": False,
               "news_duplicate": True}
        res = reg.availability("T6", "1.0.0", caps, context=ctx)
        assert res["available"] is False

    def test_no_authority(self):
        reg = register_phase2(StrategyRegistry())
        assert reg.snapshot()["grants_authority"] is False


class TestInterfaceFailClosed:
    def test_default_interfaces_tier0_only(self):
        c2 = tier2_equity_capabilities()
        c3 = tier3_news_capabilities()
        assert c2.meets_minimum(DataTier.TIER_2) is False
        assert c3.meets_minimum(DataTier.TIER_3) is False
        # Defaults set nothing verified -> not even Tier 0.
        assert c2.has("close_prices") is False

    def test_no_fabrication(self):
        # Passing only one flag must not satisfy the tier.
        c2 = tier2_equity_capabilities(pit_equity_verified=True)
        assert c2.meets_minimum(DataTier.TIER_2) is False
