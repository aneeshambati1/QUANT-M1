"""Batch 3 sub-step 3b: PSD stress covariance + hierarchical allocation (F1-F6)."""
from __future__ import annotations

import numpy as np
import pytest

from quant_m1.portfolio.stress import stress_covariance, is_psd, nearest_psd
from quant_m1.portfolio.hierarchical import (
    StrategyProposal,
    HierarchicalConfig,
    HierarchicalResult,
    net_utility_rate,
    eligible_proposals,
    allocate_hierarchical,
)


def _cov():
    return np.array([[0.04, 0.01, 0.005],
                     [0.01, 0.03, 0.004],
                     [0.005, 0.004, 0.02]])


def _proposal(sid="T1", **kw):
    # Defaults chosen so net utility is POSITIVE:
    # 0.5*0.10 - 1.0*0.02 - 0.001 - 0.5*0.01 = 0.024 over 5 sessions > 0.
    base = dict(
        strategy_id=sid,
        target_weights=np.array([0.3, 0.2, 0.1]),
        phi=0.5,
        expected_gross_return=0.10,
        uncertainty=0.02,
        round_trip_cost=0.001,
        conditional_tail_loss=0.01,
        horizon_sessions=5,
        category="C",
        activated=True,
        vetoed=False,
        max_allocation_frac=0.2,
    )
    base.update(kw)
    return StrategyProposal(**base)


class TestStressCovariance:
    def test_output_is_psd(self):
        S = stress_covariance(_cov(), target_corr=0.7, vol_multiplier=1.5)
        assert is_psd(S)
        assert np.allclose(S, S.T)
        assert np.all(np.isfinite(S))

    def test_small_asset_count_psd(self):
        for n in (1, 2, 3):
            C = np.eye(n) * 0.04
            S = stress_covariance(C, target_corr=0.9, vol_multiplier=2.0)
            assert is_psd(S), f"failed PSD for n={n}"

    def test_vol_increases_under_stress(self):
        C = _cov()
        S = stress_covariance(C, vol_multiplier=1.5)
        assert np.all(np.diag(S) >= np.diag(C) - 1e-9)

    def test_blend_zero_preserves_original(self):
        C = _cov()
        S = stress_covariance(C, blend=0.0, vol_multiplier=1.0)
        assert np.allclose(S, C, atol=1e-8)

    def test_invalid_inputs_rejected(self):
        with pytest.raises(ValueError):
            stress_covariance(_cov(), target_corr=1.5)
        with pytest.raises(ValueError):
            stress_covariance(_cov(), vol_multiplier=0)
        with pytest.raises(ValueError):
            stress_covariance(_cov(), blend=2.0)

    def test_nearest_psd_fixes_indefinite(self):
        bad = np.array([[1.0, 2.0], [2.0, 1.0]])  # indefinite
        fixed = nearest_psd(bad)
        assert is_psd(fixed)


class TestNetUtility:
    def test_positive_utility(self):
        cfg = HierarchicalConfig()
        u = net_utility_rate(_proposal(), cfg)
        assert u is not None and u > 0

    def test_unknown_uncertainty_ineligible(self):
        cfg = HierarchicalConfig()
        assert net_utility_rate(_proposal(uncertainty=None), cfg) is None

    def test_unknown_tail_ineligible_when_gamma_positive(self):
        cfg = HierarchicalConfig(gamma_tail=0.5)
        assert net_utility_rate(_proposal(conditional_tail_loss=None), cfg) is None

    def test_vetoed_or_inactive_excluded(self):
        cfg = HierarchicalConfig()
        props = [_proposal(vetoed=True), _proposal(sid="T2", activated=False)]
        assert eligible_proposals(props, cfg) == []

    def test_negative_utility_excluded(self):
        cfg = HierarchicalConfig()
        # High uncertainty makes utility negative -> not eligible.
        props = [_proposal(uncertainty=0.5)]
        assert eligible_proposals(props, cfg) == []


class TestHierarchicalAllocation:
    def test_no_tactical_when_none_eligible(self):
        core = np.array([0.4, 0.3, 0.1])
        res = allocate_hierarchical(core, [], _cov(), np.zeros(3))
        assert res.tactical_frac == 0.0
        assert res.selected_strategies == ()
        assert res.solver_ok

    def test_tactical_present_when_eligible(self):
        core = np.array([0.3, 0.2, 0.1])
        res = allocate_hierarchical(core, [_proposal()], _cov(), np.zeros(3))
        assert res.tactical_frac > 0.0
        assert "T1" in res.selected_strategies

    def test_tactical_cap_enforced(self):
        cfg = HierarchicalConfig(max_tactical_frac=0.1)
        core = np.array([0.2, 0.2, 0.1])
        props = [_proposal(sid=f"T{i}", max_allocation_frac=0.5) for i in range(4)]
        res = allocate_hierarchical(core, props, _cov(), np.zeros(3), config=cfg)
        assert res.tactical_frac <= 0.1 + 1e-9

    def test_gross_never_exceeds_one(self):
        core = np.array([0.5, 0.4, 0.1])
        res = allocate_hierarchical(core, [_proposal()], _cov(), np.zeros(3))
        assert float(res.weights.sum()) <= 1.0 + 1e-6
        assert np.all(res.weights >= -1e-9)

    def test_cash_reserve_floor(self):
        cfg = HierarchicalConfig(cash_reserve_floor_frac=0.2)
        core = np.array([0.6, 0.4, 0.0])
        res = allocate_hierarchical(core, [_proposal()], _cov(), np.zeros(3), config=cfg)
        assert float(res.netted_target.sum()) <= 0.8 + 1e-9

    def test_no_authority_flag(self):
        res = allocate_hierarchical(np.array([0.3, 0.3, 0.1]), [], _cov(), np.zeros(3))
        assert res.grants_authority is False
        assert res.as_dict()["grants_authority"] is False

    def test_asset_concentration_cap(self):
        cfg = HierarchicalConfig(max_asset_concentration=0.4)
        core = np.array([0.7, 0.2, 0.1])
        res = allocate_hierarchical(core, [], _cov(), np.zeros(3), config=cfg)
        assert np.all(res.netted_target <= 0.4 + 1e-9)

    def test_invalid_core_rejected(self):
        with pytest.raises(Exception):
            allocate_hierarchical(np.array([0.8, 0.8, 0.0]), [], _cov(), np.zeros(3))
