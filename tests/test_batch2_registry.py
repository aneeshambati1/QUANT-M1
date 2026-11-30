"""Batch 2 sub-step 2b: strategy contracts + fail-closed registry (E2/E3/E6)."""
from __future__ import annotations

import pytest

from quant_m1.data.capabilities import DataCapabilities, DataTier, current_close_only_panel
from quant_m1.strategies import (
    EvidenceCategory,
    StrategyContract,
    StrategyStatus,
    ContractError,
    StrategyRegistry,
    RegistryError,
)


def _always_true(ctx):
    return True


def _always_false(ctx):
    return False


def _contract(**overrides):
    base = dict(
        strategy_id="T1", version="1.0.0", family_id="momentum",
        economic_mechanism="relative leadership persistence",
        universe="sector_etfs", phase=1,
        min_data_tier=DataTier.TIER_1,
        required_fields=("sector_dispersion",),
        evidence_category=EvidenceCategory.CONDITIONAL,
        activation_predicate=_always_true,
        veto_predicates=(),
        horizon_min=5, horizon_max=25,
        thesis_invalidation=("leadership_reversal",),
        entry_protocol="rank_top_quintile",
        exit_protocol="horizon_or_invalidation",
        liquidity_requirement="adv_gt_1m_usd",
        cost_profile_bps=5.0,
        max_allocation_frac=0.10,
        risk_budget_frac=0.05,
        attribution_policy="loo_incremental_utility",
    )
    base.update(overrides)
    return StrategyContract(**base)


def _tier1_caps():
    return DataCapabilities(flags={
        "close_prices": True, "pit_timestamps": True, "ohlcv": True,
        "corporate_actions": True, "delisted_coverage": True, "volatility_data": True,
    })


class TestContract:
    def test_valid_contract_frozen(self):
        c = _contract()
        assert c.key() == ("T1", "1.0.0")
        with pytest.raises(Exception):
            c.strategy_id = "X"  # type: ignore[misc]

    def test_invalid_horizon_rejected(self):
        with pytest.raises(ContractError):
            _contract(horizon_min=30, horizon_max=10)

    def test_invalid_allocation_rejected(self):
        with pytest.raises(ContractError):
            _contract(max_allocation_frac=1.5)

    def test_invalid_phase_rejected(self):
        with pytest.raises(ContractError):
            _contract(phase=3)

    def test_category_gating(self):
        assert _contract(evidence_category=EvidenceCategory.CONDITIONAL).allows_ordinary_tactical() is True
        assert _contract(evidence_category=EvidenceCategory.ROBUST).allows_ordinary_tactical() is True
        assert _contract(evidence_category=EvidenceCategory.INCONCLUSIVE).allows_ordinary_tactical() is False
        assert _contract(evidence_category=EvidenceCategory.INVALID).allows_ordinary_tactical() is False


class TestRegistry:
    def test_register_and_get(self):
        r = StrategyRegistry()
        c = _contract()
        r.register(c)
        assert r.get("T1", "1.0.0") is c

    def test_duplicate_different_terms_rejected(self):
        r = StrategyRegistry()
        r.register(_contract())
        with pytest.raises(RegistryError):
            r.register(_contract(max_allocation_frac=0.2))

    def test_idempotent_identical_register(self):
        r = StrategyRegistry()
        c = _contract()
        r.register(c)
        r.register(c)
        assert r.snapshot()["n_contracts"] == 1

    def test_versioning(self):
        r = StrategyRegistry()
        r.register(_contract(version="1.0.0"))
        r.register(_contract(version="1.1.0", max_allocation_frac=0.12))
        assert r.latest("T1").version == "1.1.0"

    def test_close_only_panel_blocks_tier1_strategy(self):
        r = StrategyRegistry()
        r.register(_contract(min_data_tier=DataTier.TIER_1))
        result = r.availability("T1", "1.0.0", current_close_only_panel(),
                                context={"sector_dispersion": 0.3})
        assert result["available"] is False
        assert result["reason"] == "insufficient_data_tier"

    def test_available_when_all_conditions_met(self):
        r = StrategyRegistry()
        r.register(_contract())
        result = r.availability("T1", "1.0.0", _tier1_caps(),
                                context={"sector_dispersion": 0.3})
        assert result["available"] is True
        assert result["ordinary_tactical_eligible"] is True

    def test_missing_required_field_fails_closed(self):
        r = StrategyRegistry()
        r.register(_contract())
        result = r.availability("T1", "1.0.0", _tier1_caps(), context={})
        assert result["available"] is False
        assert result["reason"] == "missing_required_fields"

    def test_activation_false_blocks(self):
        r = StrategyRegistry()
        r.register(_contract(activation_predicate=_always_false))
        result = r.availability("T1", "1.0.0", _tier1_caps(),
                                context={"sector_dispersion": 0.3})
        assert result["available"] is False
        assert result["reason"] == "activation_condition_false"

    def test_veto_blocks(self):
        r = StrategyRegistry()
        r.register(_contract(veto_predicates=(_always_true,)))
        result = r.availability("T1", "1.0.0", _tier1_caps(),
                                context={"sector_dispersion": 0.3})
        assert result["available"] is False
        assert result["reason"] == "veto_triggered"

    def test_predicate_error_fails_closed(self):
        def boom(ctx):
            raise RuntimeError("x")
        r = StrategyRegistry()
        r.register(_contract(activation_predicate=boom))
        result = r.availability("T1", "1.0.0", _tier1_caps(),
                                context={"sector_dispersion": 0.3})
        assert result["available"] is False

    def test_quarantine_blocks_availability(self):
        r = StrategyRegistry()
        r.register(_contract())
        r.quarantine("T1", "1.0.0")
        result = r.availability("T1", "1.0.0", _tier1_caps(),
                                context={"sector_dispersion": 0.3})
        assert result["available"] is False
        assert result["reason"] == "status_quarantined"

    def test_category_b_not_ordinary_tactical(self):
        r = StrategyRegistry()
        r.register(_contract(evidence_category=EvidenceCategory.INCONCLUSIVE))
        result = r.availability("T1", "1.0.0", _tier1_caps(),
                                context={"sector_dispersion": 0.3})
        assert result["available"] is True
        assert result["ordinary_tactical_eligible"] is False

    def test_unknown_contract(self):
        r = StrategyRegistry()
        assert r.availability("NOPE", "1.0.0", _tier1_caps())["available"] is False

    def test_snapshot_no_authority(self):
        r = StrategyRegistry()
        r.register(_contract())
        snap = r.snapshot()
        assert snap["grants_authority"] is False
        assert snap["n_contracts"] == 1
