"""Batch 2 sub-step 2a: data-capability gating (E7)."""
from __future__ import annotations

import pytest

from quant_m1.data.capabilities import (
    DataCapabilities,
    DataTier,
    current_close_only_panel,
    verify_strategy_data,
    ALL_CAPABILITY_FLAGS,
)


class TestTierGating:
    def test_close_only_is_tier_zero(self):
        caps = current_close_only_panel()
        assert caps.highest_tier() == DataTier.TIER_0
        assert caps.meets_minimum(DataTier.TIER_0) is True
        assert caps.meets_minimum(DataTier.TIER_1) is False

    def test_close_only_cannot_pass_tier1(self):
        caps = current_close_only_panel()
        result = verify_strategy_data(caps, DataTier.TIER_1)
        assert result["available"] is False
        assert "pit_timestamps" in result["missing"]
        assert result["reason"] == "insufficient_data_tier"

    def test_missing_flag_is_not_true(self):
        caps = DataCapabilities(flags={"close_prices": True, "ohlcv": 1, "pit_timestamps": "yes"})
        # Non-boolean truthy values must NOT count as verified.
        assert caps.has("ohlcv") is False
        assert caps.has("pit_timestamps") is False
        assert caps.meets_minimum(DataTier.TIER_1) is False

    def test_full_tier1_requires_all_lower_flags(self):
        flags = {
            "close_prices": True,
            "pit_timestamps": True, "ohlcv": True, "corporate_actions": True,
            "delisted_coverage": True, "volatility_data": True,
        }
        caps = DataCapabilities(flags=flags)
        assert caps.meets_minimum(DataTier.TIER_1) is True
        assert caps.meets_minimum(DataTier.TIER_2) is False
        assert caps.highest_tier() == DataTier.TIER_1

    def test_tier2_requires_tier1_too(self):
        # Tier-2 flags present but Tier-1 missing -> still fails Tier 2.
        flags = {
            "close_prices": True,
            "pit_equity_prices": True, "fundamentals": True,
            "earnings_timestamps": True, "consensus_timestamps": True,
        }
        caps = DataCapabilities(flags=flags)
        assert caps.meets_minimum(DataTier.TIER_2) is False
        assert "pit_timestamps" in caps.missing_for(DataTier.TIER_2)

    def test_no_close_prices_raises_on_highest(self):
        caps = DataCapabilities(flags={})
        with pytest.raises(ValueError):
            caps.highest_tier()
        assert caps.meets_minimum(DataTier.TIER_0) is False

    def test_invalid_inputs_fail_closed(self):
        caps = current_close_only_panel()
        assert caps.meets_minimum("tier1") is False  # type: ignore[arg-type]
        assert verify_strategy_data("not_caps", DataTier.TIER_1)["available"] is False  # type: ignore[arg-type]
        assert verify_strategy_data(caps, 99)["available"] is False  # type: ignore[arg-type]

    def test_report_is_honest_and_no_authority(self):
        caps = current_close_only_panel()
        rep = caps.report()
        assert rep["highest_tier"] == 0
        assert rep["grants_authority"] is False
        assert rep["verified_flags"] == ["close_prices"]

    def test_all_flags_enumerated(self):
        assert "close_prices" in ALL_CAPABILITY_FLAGS
        assert "broker_confirmed_fills" in ALL_CAPABILITY_FLAGS
        assert len(ALL_CAPABILITY_FLAGS) == len(set(ALL_CAPABILITY_FLAGS))
