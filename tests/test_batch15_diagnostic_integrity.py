"""Batch 15: DSR withheld unless trials declared; PBO failure surfaced."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_m1.research.tier0_falsification import falsify


def _close(n=400, seed=5):
    idx = pd.bdate_range("2015-01-01", periods=n, tz="UTC")
    syms = ["SPY", "QQQ", "IWM", "TLT", "GLD", "IEF"]
    px = 100 * np.cumprod(1 + np.random.default_rng(seed).normal(0.0003, 0.01, (n, 6)), axis=0)
    return pd.DataFrame(px, index=idx, columns=syms)


class TestTrialCountDeclaration:
    def test_undeclared_trials_withholds_dsr(self):
        rep = falsify("T1", _close())
        assert rep.dsr["valid"] is False
        assert rep.dsr["reason"] == "n_trials_not_declared"
        assert rep.n_trials_declared is None
        assert rep.diagnostics_complete is False

    def test_declared_trials_computes_dsr(self):
        rep = falsify("T1", _close(), n_trials=13)
        assert rep.dsr["valid"] is True
        assert rep.n_trials_declared == 13
        assert "dsr" in rep.dsr

    def test_larger_trial_count_raises_hurdle(self):
        a = falsify("T1", _close(), n_trials=4)
        b = falsify("T1", _close(), n_trials=200)
        assert b.dsr["sr_hurdle_annualised"] >= a.dsr["sr_hurdle_annualised"]

    def test_invalid_trial_count_rejected(self):
        with pytest.raises(ValueError):
            falsify("T1", _close(), n_trials=0)


class TestPboSurfaced:
    def test_pbo_status_present(self):
        rep = falsify("T4", _close(), n_trials=13)
        assert rep.pbo_status in ("ok", "error")
        if rep.pbo_status == "error":
            assert rep.pbo_error is not None
            assert rep.pbo is None
            assert rep.diagnostics_complete is False
        else:
            assert rep.pbo is not None

    def test_report_exposes_diagnostic_fields(self):
        d = falsify("T1", _close()).as_dict()
        for k in ("pbo_status", "pbo_error", "diagnostics_complete", "n_trials_declared"):
            assert k in d
        assert d["grants_authority"] is False
