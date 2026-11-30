"""Register Phase 1 T1-T4 contracts into the strategy registry (E6).

All four start as EvidenceCategory.INCONCLUSIVE (B): no strategy has
demonstrated profitability. They are shadow/experimental only until validated
evidence promotes them. T2/T3 require Tier-1 data and are unavailable on the
current close-only panel. Registration grants no authority.

Predicates are module-level named functions (stable identity) so that repeated
builds produce equal contracts and registration is idempotent.
"""
from __future__ import annotations

from ...data.capabilities import DataTier
from ..contracts import EvidenceCategory, StrategyContract, StrategyStatus
from ..registry import StrategyRegistry


# --- Activation predicates (named, stable identity) ---

def _t1_activate(ctx):
    return ctx.get("dispersion", 0.0) > 0.0 and ctx.get("adv_verified", False) is True


def _t2_activate(ctx):
    return ctx.get("breakout_confirmed", False) is True


def _t3_activate(ctx):
    return ctx.get("dislocation_eligible", False) is True


def _t4_activate(ctx):
    return ctx.get("regime") in ("risk_off", "crisis")


# --- Veto predicates (named, stable identity, fail-closed) ---

def _veto_unknown_liquidity(ctx):
    return ctx.get("adv_verified", False) is not True


def _veto_unknown_regime(ctx):
    return ctx.get("avg_corr") is None


def _veto_missing_ohlcv(ctx):
    return ctx.get("ohlcv_verified", False) is not True


def _veto_missing_liquidity(ctx):
    return ctx.get("liquidity_verified", False) is not True


def build_phase1_contracts() -> list[StrategyContract]:
    common = dict(
        version="1.0.0",
        phase=1,
        evidence_category=EvidenceCategory.INCONCLUSIVE,
        status=StrategyStatus.REGISTERED,
        attribution_policy="loo_incremental_utility",
        entry_protocol="causal_signal_at_cutoff",
        exit_protocol="horizon_or_thesis_invalidation",
    )
    return [
        StrategyContract(
            strategy_id="T1", family_id="momentum",
            economic_mechanism="persistent relative sector leadership",
            universe="sector_thematic_etfs",
            min_data_tier=DataTier.TIER_0,
            required_fields=("sector_dispersion", "adv_verified"),
            activation_predicate=_t1_activate,
            veto_predicates=(_veto_unknown_liquidity,),
            horizon_min=5, horizon_max=25,
            thesis_invalidation=("leadership_reversal",),
            liquidity_requirement="verified_adv",
            cost_profile_bps=5.0, max_allocation_frac=0.10, risk_budget_frac=0.05,
            **common,
        ),
        StrategyContract(
            strategy_id="T2", family_id="momentum",
            economic_mechanism="volatility-normalized range breakout with volume confirmation",
            universe="liquid_etfs",
            min_data_tier=DataTier.TIER_1,
            required_fields=("ohlcv_verified",),
            activation_predicate=_t2_activate,
            veto_predicates=(_veto_missing_ohlcv,),
            horizon_min=2, horizon_max=15,
            thesis_invalidation=("breakout_failure", "volume_dry_up"),
            liquidity_requirement="verified_adv_and_volume",
            cost_profile_bps=7.0, max_allocation_frac=0.08, risk_budget_frac=0.04,
            **common,
        ),
        StrategyContract(
            strategy_id="T3", family_id="reversal",
            economic_mechanism="short-term liquidity-shock dislocation reversal",
            universe="broad_sector_etfs",
            min_data_tier=DataTier.TIER_1,
            required_fields=("liquidity_verified", "adverse_event_veto"),
            activation_predicate=_t3_activate,
            veto_predicates=(_veto_missing_liquidity,),
            horizon_min=1, horizon_max=5,
            thesis_invalidation=("adverse_event_confirmed", "continued_dislocation"),
            liquidity_requirement="verified_spread_and_stress",
            cost_profile_bps=10.0, max_allocation_frac=0.05, risk_budget_frac=0.03,
            **common,
        ),
        StrategyContract(
            strategy_id="T4", family_id="carry",
            economic_mechanism="volatility-regime defensive timing",
            universe="multi_asset_etfs",
            min_data_tier=DataTier.TIER_0,
            required_fields=("avg_corr",),
            activation_predicate=_t4_activate,
            veto_predicates=(_veto_unknown_regime,),
            horizon_min=3, horizon_max=20,
            thesis_invalidation=("regime_normalization",),
            liquidity_requirement="verified_adv",
            cost_profile_bps=5.0, max_allocation_frac=0.15, risk_budget_frac=0.06,
            **common,
        ),
    ]


def register_phase1(registry: StrategyRegistry) -> StrategyRegistry:
    for contract in build_phase1_contracts():
        registry.register(contract)
    return registry
