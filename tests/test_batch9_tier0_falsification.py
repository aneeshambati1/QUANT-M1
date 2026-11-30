"""Batch 9: Tier-0 coarse falsification (T1/T4), provisional only, no graduation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_m1.research.tier0_falsification import (
    falsify, stationary_bootstrap_ci, purged_walk_forward, LABEL,
)


def _close(n=400, seed=5):
    idx = pd.bdate_range("2015-01-01", periods=n, tz="UTC")
    syms = ["SPY", "QQQ", "IWM", "TLT", "GLD", "IEF"]
    px = 100 * np.cumprod(1 + np.random.default_rng(seed).normal(0.0003, 0.01, (n, 6)), axis=0)
    return pd.DataFrame(px, index=idx, columns=syms)


class TestFalsification:
    def test_t1_provisional_label(self):
        rep = falsify("T1", _close())
        assert rep.label == LABEL
        assert rep.grants_authority is False
        assert rep.verdict in ("KILLED_COARSE", "INCONCLUSIVE_NOT_GRADUATED")

    def test_t4_provisional_label(self):
        rep = falsify("T4", _close())
        assert rep.label == LABEL
        assert rep.verdict in ("KILLED_COARSE", "INCONCLUSIVE_NOT_GRADUATED")

    def test_cost_curve_monotone(self):
        rep = falsify("T1", _close())
        assert rep.cost_curve["2x"]["sharpe_net"] <= rep.cost_curve["1x"]["sharpe_net"] + 1e-9

    def test_never_graduates(self):
        rep = falsify("T1", _close())
        assert "GRADUATED" not in rep.verdict or rep.verdict == "INCONCLUSIVE_NOT_GRADUATED"

    def test_unknown_hypothesis_rejected(self):
        with pytest.raises(ValueError):
            falsify("T2", _close())  # T2 requires Tier-1, not Tier-0

    def test_insufficient_data_rejected(self):
        with pytest.raises(ValueError):
            falsify("T1", _close(n=80))


class TestHelpers:
    def test_bootstrap_ci_ordered(self):
        r = np.random.default_rng(1).normal(0.0005, 0.01, 300)
        lo, hi = stationary_bootstrap_ci(r, n_boot=500)
        assert lo <= hi

    def test_walk_forward_purged(self):
        folds = purged_walk_forward(300, 3, horizon=5, embargo=5)
        assert len(folds) >= 1
        for tr, te in folds:
            assert set(tr).isdisjoint(set(te))
