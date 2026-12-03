"""Golden OFF-path tests proving the driver fixes do not change legacy behavior.

Two layers:
  1. ALWAYS-RUN (offline, injected data): the F5 partial binding at the default
     cost_bps is byte-identical to the legacy direct allocator; a non-default
     cost_bps moves the optimizer assumption (F5 fix works).
  2. COLAB-GATED (skipped offline so the suite stays fully offline): re-runs the
     40-day measured soak with the hierarchical path OFF and compares EVERY
     operational field to evidence/paper_soak_v1.json (workdir excluded because
     it is an ephemeral temp path). This is the owner's golden-output requirement.

INVOCATION NOTE: the soak loads warmup history from --start (driver default
2024-01-01); --days 40 selects the LAST 40 sessions (2026-10-07..2026-12-02).
Do NOT set --start to the evaluation window start: that truncates warmup and the
driver correctly raises "panel too short: 40 < 65". The golden test therefore
omits --start and relies on the driver default, exactly as v1 was produced.
The comparison assumes the same Dolt clone vintage as v1.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from functools import partial

import numpy as np
import pytest

from quant_m1.allocate.cost_aware import cost_aware_allocator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V1 = os.path.join(ROOT, "evidence", "paper_soak_v1.json")
DB = os.environ.get("QUANT_SOAK_DB", "/content/stocks")

OPERATIONAL_FIELDS = [
    "criteria_results", "data_stale_days", "data_unknown_days", "days",
    "ending_nav_cents", "feed_scope_promoted", "grants_authority",
    "intents_submitted_total", "limitations", "mean_liquidity_score",
    "outcomes_matured", "outcomes_pending", "period", "policy_blocked_days",
    "policy_changed", "pre_registered_criteria", "skipped_days", "source",
    "stage", "starting_nav_cents", "tracker_snapshots",
]


def test_f5_default_binding_is_byte_identical():
    mu = np.array([0.05, 0.02, 0.01])
    cov = np.eye(3) * 0.04
    kw = dict(risk_aversion=2.0, current_weights=np.zeros(3), band_frac=0.25)
    legacy = cost_aware_allocator(mu, cov, **kw)
    bound = partial(cost_aware_allocator, cost_bps=5)(mu, cov, **kw)
    assert legacy.as_dict() == bound.as_dict()


def test_f5_nondefault_cost_bps_moves_optimizer_assumption():
    mu = np.array([0.05, 0.02, 0.01])
    cov = np.eye(3) * 0.04
    kw = dict(risk_aversion=2.0, current_weights=np.zeros(3), band_frac=0.0)
    cheap = partial(cost_aware_allocator, cost_bps=5)(mu, cov, **kw)
    dear = partial(cost_aware_allocator, cost_bps=200)(mu, cov, **kw)
    assert dear.as_dict() == cost_aware_allocator(mu, cov, cost_bps=200, **kw).as_dict()
    # Higher cost must not increase turnover/objective benefit; it changes the solve.
    assert dear.cost_frac >= cheap.cost_frac or dear.turnover <= cheap.turnover
    assert dear.as_dict() != cheap.as_dict()


@pytest.mark.skipif(not os.path.isdir(DB), reason=f"measured Dolt clone absent at {DB}; offline suite skips soak golden")
def test_off_path_soak_matches_v1_every_operational_field():
    with open(V1, encoding="utf-8") as fh:
        v1 = json.load(fh)
    with tempfile.TemporaryDirectory(prefix="quant_golden_") as td:
        out = os.path.join(td, "soak_off.json")
        # Omit --start: driver default 2024-01-01 provides warmup history;
        # --days 40 selects the last 40 sessions, reproducing the v1 period.
        cmd = [
            sys.executable, os.path.join(ROOT, "scripts", "run_paper_soak.py"),
            "--db-path", DB, "--end", "2026-12-02",
            "--days", "40", "--json-out", out,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        assert proc.returncode == 0, proc.stderr[-2000:]
        with open(out, encoding="utf-8") as fh:
            got = json.load(fh)
    for field in OPERATIONAL_FIELDS:
        assert got[field] == v1[field], f"OFF-path mismatch on {field}: {got[field]} != {v1[field]}"
    assert got["criteria_results"]["accounting_conservation_violations"] == 0
    assert got["criteria_results"]["execution_divergence_days"] == 0
    assert got["criteria_results"]["blocked_days_without_rule"] == 0
    assert got["data_unknown_days"] == 0
    assert got["feed_scope_promoted"] is False
    assert got["grants_authority"] is False
    assert "hierarchical" not in got  # OFF path adds no hierarchical keys
