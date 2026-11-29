"""Runner contract tests (current architecture).

The experimental runner-level survivor wiring (_load_survivors_safe /
survivor_path / blend_alpha in scripts.run_simulation) was removed. Survivor
factor integration now lives ONLY in the research layer:
quant_m1.research.survivor_factors + quant_m1.meta.selector, covered by
tests/test_survivor_wiring.py and tests/test_survivor_timezone.py.

These tests therefore assert the CURRENT runner contract: no survivor API,
canonical MODEL_IDS / tracker_snapshots keys, fail-closed cold start, and
research-only disclosures. No compatibility aliases are introduced.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import pytest
from scripts import run_simulation as rs

def _synthetic_panel(n=200):
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2020-01-01", periods=n, tz="UTC")
    syms = ["SPY", "QQQ", "TLT", "GLD"]
    px = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, (n, 4)), axis=0))
    return pd.DataFrame(px, index=idx, columns=syms)

def test_runner_has_no_survivor_api():
    """Survivor wiring is research-layer only; the runner must not regrow it."""
    for name in ("_load_survivors_safe", "_survivors_before"):
        assert not hasattr(rs, name)
    import inspect
    params = inspect.signature(rs.run_simulation).parameters
    assert "survivor_path" not in params and "blend_alpha" not in params

def test_research_layer_owns_safe_loader_and_pit_filter():
    from quant_m1.research.survivor_factors import load_survivors_safe, survivors_before
    assert callable(load_survivors_safe) and callable(survivors_before)

def test_runner_cold_start_fail_closed(tmp_path):
    res = rs.run_simulation(_synthetic_panel(), days=30, workdir=str(tmp_path))
    s = res["summary"]
    assert s["no_authority"] is True
    assert s["intents_submitted_total"] == 0
    assert s["ending_nav_cents"] == s["starting_nav_cents"]
    assert s["total_cost_cents"] == 0

def test_runner_summary_canonical_keys(tmp_path):
    res = rs.run_simulation(_synthetic_panel(), days=10, workdir=str(tmp_path))
    s = res["summary"]
    assert s["model_ids"] == rs.MODEL_IDS
    assert set(s["tracker_snapshots"]) == set(rs.MODEL_IDS)
    for snap in s["tracker_snapshots"].values():
        # Trackers may receive observations from the runner's attribution
        # path; they must remain in probation at cold start.
        assert snap["status"] == "probation"
    assert "tracker_snapshot" not in s   # stale singular key must not return
    assert "survivor_wiring" not in s and "blend_alpha" not in s

def test_runner_report_is_research_only(tmp_path):
    res = rs.run_simulation(_synthetic_panel(), days=10, workdir=str(tmp_path))
    report = rs.format_report(res)
    assert "NO AUTHORITY / NO TRADES" in report
    assert "non-PIT" in report
