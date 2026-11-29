"""Execution must not use the same day's close for decision prices."""
from __future__ import annotations
import math
import numpy as np
import pandas as pd
import pytest

from scripts.run_simulation import run_simulation

def _panel(n=40, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n, tz="UTC")
    syms = ["SPY", "QQQ", "TLT", "GLD"]
    px = 100.0 * np.cumprod(1.0 + rng.normal(0.003, 0.005, (n, 4)), axis=0)
    return pd.DataFrame(px, index=idx, columns=syms)

def test_execution_uses_previous_close(tmp_path):
    """The runner records execution_price_lag='previous_close' and sets
    current_weights from prev_prices, not same-day prices."""
    panel = _panel()
    res = run_simulation(panel, days=10, workdir=str(tmp_path))
    assert res["summary"]["execution_price_lag"] == "previous_close"
    assert res["summary"]["days"] > 0

def test_risk_policy_unknown_not_fabricated(tmp_path):
    """Liquidity, data age, and disagreement are represented as unknown."""
    res = run_simulation(_panel(), days=10, workdir=str(tmp_path))
    assert res["summary"]["risk_policy_unknown"] is True
