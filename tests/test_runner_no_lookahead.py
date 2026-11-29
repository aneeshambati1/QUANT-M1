"""Causal execution contract for the offline close-only simulation.

Decision information is strictly through session i-1; the simulated fill proxy
is close[i] (next_session_close_proxy). These tests prove BEHAVIOR, not labels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scripts import run_simulation as rs


def _panel(n=80, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n, tz="UTC")
    syms = ["SPY", "QQQ", "TLT", "GLD"]
    px = 100.0 * np.cumprod(
        1.0 + rng.normal(0.003, 0.005, (n, 4)), axis=0
    )
    return pd.DataFrame(px, index=idx, columns=syms)


def test_execution_metadata_is_honest(tmp_path):
    res = rs.run_simulation(_panel(), days=10, workdir=str(tmp_path))
    assert res["summary"]["execution_price_lag"] == "next_session_close_proxy"
    assert res["summary"]["decision_information_lag"] == "previous_close"
    assert res["summary"]["days"] > 0


def test_risk_policy_unknown_not_fabricated(tmp_path):
    res = rs.run_simulation(_panel(), days=10, workdir=str(tmp_path))
    assert res["summary"]["risk_policy_unknown"] is True


def test_future_close_perturbation_does_not_change_prior_decisions(tmp_path):
    panel = _panel(n=80)
    base = rs.run_simulation(panel, days=20, workdir=str(tmp_path / "a"))
    perturbed = panel.copy()
    cut = len(panel) - 5
    perturbed.iloc[cut:] *= 1.37
    alt = rs.run_simulation(perturbed, days=20, workdir=str(tmp_path / "b"))

    cutoff_date = panel.index[cut]
    prior1 = base["daily"][base["daily"].index < cutoff_date]
    prior2 = alt["daily"][alt["daily"].index < cutoff_date]
    cols = [
        "intents_submitted",
        "intents_rejected",
        "filled_orders",
        "cost_cents",
        "executed_notional_cents",
        "avg_corr",
        "vol_ann",
    ]
    pd.testing.assert_frame_equal(prior1[cols], prior2[cols])


def test_signal_cutoff_precedes_fill_session(tmp_path, monkeypatch):
    """MarketState.as_of is the LAST INFORMATION session, not the fill session."""
    captured = []
    real = rs.run_paper_session

    def spy(sx, market_state, *args, **kwargs):
        captured.append(
            (
                market_state.as_of,
                kwargs.get("new_marks"),
                kwargs.get("execution_as_of"),
            )
        )
        return real(sx, market_state, *args, **kwargs)

    monkeypatch.setattr(rs, "run_paper_session", spy)

    panel = _panel(n=80)
    rs.run_simulation(panel, days=5, workdir=str(tmp_path))

    assert captured
    for as_of, marks, execution_as_of in captured:
        pos = panel.index.get_loc(pd.Timestamp(as_of))
        fill_row = panel.iloc[pos + 1]
        assert marks == {
            s: int(round(fill_row[s] * 100)) for s in panel.columns
        }
        assert pd.Timestamp(execution_as_of) == panel.index[pos + 1]
        assert pd.Timestamp(execution_as_of) > pd.Timestamp(as_of)
