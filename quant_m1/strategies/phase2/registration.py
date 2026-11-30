"""Register disabled Phase 2 T5/T6 contracts (E6/J4).

Both start EvidenceCategory.INCONCLUSIVE (B) AND StrategyStatus.RETIRED-like
disabled state via a dedicated gate: they are REGISTERED but their activation
predicates require verified Phase 2 inputs that do not exist on Tier 0. The
registry's data-tier check blocks them before activation is even evaluated.

Named module-level predicates (stable identity) ensure idempotent registration.
No authority granted. No close-only ETF news backtests. No fabricated replay.
"""
from __future__ import annotations

from ...data.capabilities import DataTier
from ..contracts import EvidenceCategory, StrategyContract, StrategyStatus
from ..registry import StrategyRegistry


# --- Activation predicates: require verified Phase 2 inputs (fail-closed) ---

def _t5_activate(ctx):
    # Requires verified earnings surprise + consensus + PIT availability.
    return (
        ctx.get("earnings_verified", False) is True
        and ctx.get("consensus_verified", False) is True
        and ctx.get("pit_equity_verified", False) is True
        and ctx.get("surprise_signal", False) is True
    )


def _t6_activate(ctx):
    # Requires timestamped first-availability news + intraday confirmation.
    return (
        ctx.get("news_timestamp_verified", False) is True
        and ctx.get("intraday_verified", False) is True
        and ctx.get("novelty_confirmed", False) is True
        and ctx.get("price_in_complete", False) is False
    )


# --- Veto predicates (fail-closed on missing verification) ---

def _veto_missing_earnings(ctx):
    return ctx.get("earnings_verified", False) is not True


def _veto_missing_news_ts(ctx):
    return ctx.get("news_timestamp_verified", False) is not True


def _veto_stale_news(ctx):
    # Stale news must not generate a new entry (J3).
    return ctx.get("news_stale", False) is True


def _veto_duplicate_news(ctx):
    return ctx.get("news_duplicate", False) is True


def build_phase2_contracts() -> list[StrategyContract]:
    common = dict(
        version="1.0.0",
        phase=2,
        evidence_category=EvidenceCategory.INCONCLUSIVE,
        status=StrategyStatus.REGISTERED,
        attribution_policy="loo_incremental_utility",
        entry_protocol="verified_phase2_event_at_availability",
        exit_protocol="horizon_or_thesis_invalidation",
    )
    return [
        StrategyContract(
            strategy_id="T5", family_id="momentum",
            economic_mechanism="post-earnings announcement drift underreaction",
            universe="pit_individual_equities",
            min_data_tier=DataTier.TIER_2,
            required_fields=("earnings_verified", "consensus_verified",
                             "pit_equity_verified", "surprise_signal"),
            activation_predicate=_t5_activate,
            veto_predicates=(_veto_missing_earnings,),
            horizon_min=5, horizon_max=40,
            thesis_invalidation=("surprise_reversal", "guidance_contradiction"),
            liquidity_requirement="verified_equity_adv",
            cost_profile_bps=10.0, max_allocation_frac=0.05, risk_budget_frac=0.03,
            **common,
        ),
        StrategyContract(
            strategy_id="T6", family_id="multi_signal",
            economic_mechanism="timestamped news continuation before full price-in",
            universe="pit_equities_with_news",
            min_data_tier=DataTier.TIER_3,
            required_fields=("news_timestamp_verified", "intraday_verified",
                             "novelty_confirmed", "price_in_complete"),
            activation_predicate=_t6_activate,
            veto_predicates=(_veto_missing_news_ts, _veto_stale_news, _veto_duplicate_news),
            horizon_min=1, horizon_max=10,
            thesis_invalidation=("news_retraction", "full_price_in"),
            liquidity_requirement="verified_spread_nbbo",
            cost_profile_bps=15.0, max_allocation_frac=0.03, risk_budget_frac=0.02,
            **common,
        ),
    ]


def register_phase2(registry: StrategyRegistry) -> StrategyRegistry:
    for contract in build_phase2_contracts():
        registry.register(contract)
    return registry
