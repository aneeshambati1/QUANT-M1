"""Batch 20: Euler risk attribution. Additivity, fail-closed tails, no authority."""
from __future__ import annotations

import numpy as np
import pytest

from quant_m1.portfolio.risk_attribution import (
    volatility_attribution, tail_attribution, concentration_report,
)
from quant_m1.portfolio.stress import stress_covariance

SYMS = ["A", "B", "C"]


def _cov():
    return np.array([[0.04, 0.01, 0.005],
                     [0.01, 0.09, 0.02],
                     [0.005, 0.02, 0.16]])


class TestVolAttribution:
    def test_components_sum_to_total(self):
        v = volatility_attribution(SYMS, [0.4, 0.4, 0.2], _cov())
        assert sum(v.component) == pytest.approx(v.total_vol, abs=1e-10)
        assert v.additive_error < 1e-10

    def test_percentages_sum_to_one(self):
        v = volatility_attribution(SYMS, [0.4, 0.4, 0.2], _cov())
        assert sum(v.component_pct) == pytest.approx(1.0, abs=1e-10)

    def test_all_cash_no_division_by_zero(self):
        v = volatility_attribution(SYMS, [0.0, 0.0, 0.0], _cov())
        assert v.total_vol == 0.0
        assert all(c == 0.0 for c in v.component)
        assert v.additive_error == 0.0

    def test_zero_weight_asset_has_zero_component(self):
        v = volatility_attribution(SYMS, [0.5, 0.5, 0.0], _cov())
        assert v.component[2] == 0.0

    def test_high_vol_asset_dominates_risk(self):
        v = volatility_attribution(SYMS, [0.34, 0.33, 0.33], _cov())
        assert v.component_pct[2] > v.component_pct[0]

    def test_stressed_covariance_still_additive(self):
        C = stress_covariance(_cov(), target_corr=0.9, vol_multiplier=2.0)
        v = volatility_attribution(SYMS, [0.4, 0.4, 0.2], C)
        assert sum(v.component) == pytest.approx(v.total_vol, abs=1e-9)

    def test_short_only_rejected(self):
        with pytest.raises(ValueError):
            volatility_attribution(SYMS, [-0.1, 0.5, 0.5], _cov())

    def test_leverage_rejected(self):
        with pytest.raises(ValueError):
            volatility_attribution(SYMS, [0.6, 0.6, 0.6], _cov())

    def test_shape_mismatch_rejected(self):
        with pytest.raises(ValueError):
            volatility_attribution(SYMS, [0.5, 0.5], _cov())

    def test_duplicate_symbols_rejected(self):
        with pytest.raises(ValueError):
            volatility_attribution(["A", "A", "C"], [0.3, 0.3, 0.4], _cov())

    def test_no_authority(self):
        d = volatility_attribution(SYMS, [0.4, 0.4, 0.2], _cov()).as_dict()
        assert d["grants_authority"] is False


class TestTailAttribution:
    def _scen(self, T=500, seed=3):
        rng = np.random.default_rng(seed)
        return rng.normal(-0.0005, 0.02, (T, 3))

    def test_es_components_sum_to_es(self):
        t = tail_attribution(SYMS, [0.4, 0.4, 0.2], self._scen())
        assert t.es_loss is not None
        assert sum(t.es_component) == pytest.approx(t.es_loss, abs=1e-10)

    def test_large_sample_is_reliable(self):
        t = tail_attribution(SYMS, [0.4, 0.4, 0.2], self._scen(T=2000))
        assert t.tail_estimates_reliable is True
        assert t.n_tail >= 20

    def test_small_tail_fails_closed(self):
        t = tail_attribution(SYMS, [0.4, 0.4, 0.2], self._scen(T=40),
                             min_tail_obs=50)
        assert t.tail_estimates_reliable is False
        assert any("tail_sample_below_floor" in r for r in t.reasons)

    def test_insufficient_scenarios(self):
        t = tail_attribution(SYMS, [0.4, 0.4, 0.2], np.zeros((1, 3)))
        assert t.es_loss is None
        assert t.tail_estimates_reliable is False

    def test_degenerate_scenarios_flagged(self):
        t = tail_attribution(SYMS, [0.4, 0.4, 0.2], np.zeros((100, 3)))
        assert t.tail_estimates_reliable is False
        assert "degenerate_scenarios" in t.reasons

    def test_non_finite_scenarios_rejected(self):
        R = self._scen()
        R[0, 0] = np.nan
        with pytest.raises(ValueError):
            tail_attribution(SYMS, [0.4, 0.4, 0.2], R)

    def test_bad_alpha_rejected(self):
        with pytest.raises(ValueError):
            tail_attribution(SYMS, [0.4, 0.4, 0.2], self._scen(), alpha=1.5)

    def test_no_scenarios_fabricated(self):
        t = tail_attribution(SYMS, [0.4, 0.4, 0.2], self._scen(T=100))
        assert t.n_scenarios == 100

    def test_no_authority(self):
        d = tail_attribution(SYMS, [0.4, 0.4, 0.2], self._scen()).as_dict()
        assert d["grants_authority"] is False


class TestConcentration:
    def test_risk_share_not_notional(self):
        v = volatility_attribution(SYMS, [0.34, 0.33, 0.33], _cov())
        rep = concentration_report(v, max_component_pct=0.40)
        assert rep["concentrated"] is True
        assert any(b["symbol"] == "C" for b in rep["breaches"])

    def test_threshold_required(self):
        v = volatility_attribution(SYMS, [0.4, 0.4, 0.2], _cov())
        with pytest.raises(TypeError):
            concentration_report(v)

    def test_no_authority(self):
        v = volatility_attribution(SYMS, [0.4, 0.4, 0.2], _cov())
        rep = concentration_report(v, max_component_pct=0.9)
        assert rep["grants_authority"] is False
        assert rep["permits_new_risk"] is False
