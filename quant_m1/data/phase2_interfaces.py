"""Phase 2 data-capability interfaces (Mission 7, J4). Stubs, fail-closed.

These helpers construct DataCapabilities for verified Phase 2 inputs. They do
NOT fetch data; the caller must supply genuine verification flags. On the
current close-only panel, none of these tiers are satisfied. No fabrication.

T5 requires Tier 2 (PIT equity + fundamentals + earnings/consensus timestamps).
T6 requires Tier 3 (publication/availability timestamps + intraday + spread).
"""
from __future__ import annotations

from .capabilities import DataCapabilities, DataTier


def tier2_equity_capabilities(
    *,
    pit_equity_verified: bool = False,
    fundamentals_verified: bool = False,
    earnings_timestamps_verified: bool = False,
    consensus_timestamps_verified: bool = False,
    lower_tiers_verified: bool = False,
) -> DataCapabilities:
    """Build Tier-2 capabilities only from explicit verification.

    lower_tiers_verified must be True only if Tier-0/1 guarantees genuinely
    hold (close prices, PIT timestamps, OHLCV, corporate actions, delisted
    coverage, volatility data). Defaults False -> fail-closed.
    """
    flags = {
        "close_prices": lower_tiers_verified,
        "pit_timestamps": lower_tiers_verified,
        "ohlcv": lower_tiers_verified,
        "corporate_actions": lower_tiers_verified,
        "delisted_coverage": lower_tiers_verified,
        "volatility_data": lower_tiers_verified,
        "pit_equity_prices": pit_equity_verified,
        "fundamentals": fundamentals_verified,
        "earnings_timestamps": earnings_timestamps_verified,
        "consensus_timestamps": consensus_timestamps_verified,
    }
    return DataCapabilities(flags=flags, source_label="phase2_equity_interface")


def tier3_news_capabilities(
    *,
    publication_ts_verified: bool = False,
    availability_ts_verified: bool = False,
    intraday_verified: bool = False,
    spread_nbbo_verified: bool = False,
    lower_tiers_verified: bool = False,
) -> DataCapabilities:
    """Build Tier-3 capabilities only from explicit verification. Fail-closed."""
    flags = {
        "close_prices": lower_tiers_verified,
        "pit_timestamps": lower_tiers_verified,
        "ohlcv": lower_tiers_verified,
        "corporate_actions": lower_tiers_verified,
        "delisted_coverage": lower_tiers_verified,
        "volatility_data": lower_tiers_verified,
        "pit_equity_prices": lower_tiers_verified,
        "fundamentals": lower_tiers_verified,
        "earnings_timestamps": lower_tiers_verified,
        "consensus_timestamps": lower_tiers_verified,
        "event_publication_timestamps": publication_ts_verified,
        "event_availability_timestamps": availability_ts_verified,
        "intraday_bars": intraday_verified,
        "spread_nbbo": spread_nbbo_verified,
    }
    return DataCapabilities(flags=flags, source_label="phase2_news_interface")
