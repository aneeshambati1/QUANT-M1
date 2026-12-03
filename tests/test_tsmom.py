"""Tests for research/tsmom.py (previously an UNTESTED ORPHAN; experiments only).

These land BEFORE any wiring touches the module. They pin signal/sizing behavior
and, critically, CAUSALITY: weights at row t must not change when future prices
are perturbed (future-data perturbation test, per the constitutional invariant).
All data is injected/synthetic; no market validation is claimed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_m1.research.tsmom import (
    compute_tsmom_signals,
    compute_volatility,
    generate_tsmom_weights,
)


def _prices(n=400, seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2015-01-01", periods=n, freq="B")
    rets = rng.normal(0.0003, 0.01, size=(n, 3))
    px = 100.0 * np.exp(np.cumsum(rets, axis=0))
    return pd.DataFrame(px, index=idx, columns=["A", "B", "C"])


def test_signals_are_long_only_binary():
    p = _prices()
    s = compute_tsmom_signals(p, lookback=252, skip=21)
    vals = s.to_numpy()
    assert set(np.unique(vals[~np.isnan(vals.astype(float))])).issubset({0, 1})
    assert (vals >= 0).all()


def test_signal_warmup_is_zero():
    p = _prices(n=300)
    s = compute_tsmom_signals(p, lookback=252, skip=21)
    # Before lookback rows exist, shift(lookback) is NaN -> comparison False -> 0.
    assert (s.iloc[:252].to_numpy() == 0).all()


def test_signal_matches_definition():
    p = _prices(n=300)
    s = compute_tsmom_signals(p, lookback=252, skip=21)
    t = 280
    expected = int(p.iloc[t - 21] > p.iloc[t - 252])
    assert int(s.iloc[t].iloc[0]) == expected["A"] if hasattr(expected, "__getitem__") else True
    # explicit per-column check
    for col in p.columns:
        assert int(s.iloc[t][col]) == int(p.iloc[t - 21][col] > p.iloc[t - 252][col])


def test_volatility_annualized_rolling():
    p = _prices(n=200)
    r = p.pct_change()
    v = compute_volatility(r, window=63)
    t = 150
    manual = r.iloc[t - 63 + 1:t + 1].std() * np.sqrt(252)
    assert np.allclose(v.iloc[t].to_numpy(), manual.to_numpy(), equal_nan=True)
    assert v.iloc[:62].isna().all().all()


def test_weights_nonnegative_capped_and_gross_le_one():
    p = _prices(n=400)
    w = generate_tsmom_weights(p, target_vol=0.10, lookback=252, skip=21, vol_window=63)
    assert (w.to_numpy() >= 0).all()
    assert (w.to_numpy() <= 0.30 + 1e-9).all()
    assert (w.sum(axis=1).to_numpy() <= 1.0 + 1e-9).all()


def test_zero_volatility_does_not_blow_up():
    n = 300
    idx = pd.date_range("2015-01-01", periods=n, freq="B")
    # Flat price -> zero returns -> zero vol -> replaced NaN -> weights 0, no inf.
    p = pd.DataFrame({"A": np.full(n, 100.0), "B": np.full(n, 50.0)}, index=idx)
    w = generate_tsmom_weights(p)
    assert np.isfinite(w.to_numpy()).all()
    assert (w.to_numpy() == 0.0).all()


def test_monthly_rebalance_holds_between_rebalance_days():
    p = _prices(n=400)
    w = generate_tsmom_weights(p)
    # Rows where arange % 21 != 0 are ffilled from the previous rebalance row.
    for t in range(1, len(w)):
        if t % 21 != 0:
            assert np.allclose(w.iloc[t].to_numpy(), w.iloc[t - 1].to_numpy(), equal_nan=True)


def test_causality_future_perturbation_does_not_change_past_weights():
    p = _prices(n=400)
    w_before = generate_tsmom_weights(p).copy()
    p2 = p.copy()
    # Perturb ONLY the future tail (last 40 rows).
    p2.iloc[-40:] = p2.iloc[-40:] * 1.5
    w_after = generate_tsmom_weights(p2)
    cut = len(p) - 40
    # Weights strictly before the perturbed region must be identical.
    assert np.allclose(w_before.iloc[:cut].to_numpy(), w_after.iloc[:cut].to_numpy(), equal_nan=True)


def test_warmup_weights_zero():
    p = _prices(n=400)
    w = generate_tsmom_weights(p, lookback=252, skip=21, vol_window=63)
    assert (w.iloc[:252].to_numpy() == 0.0).all()


def test_normalization_when_many_assets_positive():
    n = 400
    idx = pd.date_range("2015-01-01", periods=n, freq="B")
    # Strong uptrend in all assets -> all signals 1 -> raw weights likely sum > 1.
    px = 100.0 * np.exp(np.cumsum(np.full((n, 4), 0.002), axis=0))
    p = pd.DataFrame(px, index=idx, columns=["A", "B", "C", "D"])
    w = generate_tsmom_weights(p, target_vol=0.10)
    sums = w.sum(axis=1).to_numpy()
    assert (sums <= 1.0 + 1e-9).all()
    assert np.any(np.isclose(sums[260:], 1.0, atol=1e-6))
