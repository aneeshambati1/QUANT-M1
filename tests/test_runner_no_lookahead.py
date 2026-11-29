"""Causal execution contract for the offline close-only simulation.

Convention (documented, not a real executable price): decision information is
strictly through session i-1; the simulated fill proxy is close[i]
(next_session_close_proxy). These tests prove BEHAVIOR, not metadata labels.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import pytest

from scripts.run_simulation import run_simulation

def _panel(n=80, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n, tz="UTC")
    syms = ["SPY", "QQQ", "TLT", "GLD"]
    px = 100.0 * np.cumprod(1.0 + rng.normal(0.003, 0.005, (n, 4)), axis=0)
    return pd.DataFrame(px, index=idx, columns=syms)

def test_execution_metadata_is_honest(tmp_path):
    res = run_simulation(_panel(), days=10, workdir=str(tmp_path))
    assert res["summary"]["execution_price_lag"] == "next_session_close_proxy"
    assert res["summary"]["decision_information_lag"] == "previous_close"
    assert res["summary"]["days"] > 0

def test_risk_policy_unknown_not_fabricated(tmp_path):
    res = run_simulation(_panel(), days=10, workdir=str(tmp_path))
    assert res["summary"]["risk_policy_unknown"] is True

def test_future_close_perturbation_does_not_change_prior_decisions(tmp_path):
    """Alter close[t+1..]: every decision row strictly before t+1 must be identical."""
    panel = _panel(n=80)
    base = run_simulation(panel, days=20, workdir=str(tmp_path / "a"))
    perturbed = panel.copy()
    cut = len(panel) - 5                      # perturb the last 5 sessions
    perturbed.iloc[cut:] *= 1.37
    alt = run_simulation(perturbed, days=20, workdir=str(tmp_path / "b"))
    d1, d2 = base["daily"], alt["daily"]
    cutoff_date = panel.index[cut]
    prior1 = d1[d1.index < cutoff_date]
    prior2 = d2[d2.index < cutoff_date]
    cols = ["intents_submitted", "intents_rejected", "filled_orders",
            "cost_cents", "executed_notional_cents", "avg_corr", "vol_ann"]
    pd.testing.assert_frame_equal(prior1[cols], prior2[cols])

def test_signal_cutoff_precedes_fill_session(tmp_path):
    """MarketState.as_of must equal the LAST INFORMATION session (i-1), not the
    fill session i: the decision cannot be stamped with data it did not have."""
    import quant_m1.orchestrator.paper_loop as pl
    captured = []
    real = pl.run_paper_step
    def spy(sx, market_state, *a, **kw):
        captured.append((market_state.as_of, kw.get("new_marks")))
        return real(sx, market_state, *a, **kw)
    pl.run_paper_step = spy
    try:
        panel = _panel(n=80)
        run_simulation(panel, days=5, workdir=str(tmp_path))
    finally:
        pl.run_paper_step = real
    assert captured
    for as_of, marks in captured:
        ts = pd.Timestamp(as_of)
        pos = panel.index.get_loc(ts)
        fill_row = panel.iloc[pos + 1]
        assert marks == {s: int(round(fill_row[s] * 100)) for s in panel.columns}
