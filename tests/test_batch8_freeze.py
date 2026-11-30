"""Batch 8: freeze script registers H1-H4 before OOS; idempotent; no results."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_m1.data.loader import panel_from_frame
from quant_m1.research.governor import TrialLedger
from scripts.freeze_sleeve_protocol import freeze, FROZEN_HYPOTHESES


def _panel():
    idx = pd.bdate_range("2015-01-01", periods=300, tz="UTC")
    syms = ["SPY", "QQQ", "TLT", "GLD"]
    px = 100 * np.cumprod(1 + np.random.default_rng(3).normal(0.0003, 0.01, (300, 4)), axis=0)
    return panel_from_frame(pd.DataFrame(px, index=idx, columns=syms),
                            source="syn", vintage="frozen_v1", pit=False, label="freeze")


class TestFreeze:
    def test_registers_four_hypotheses(self, tmp_path):
        led_path = str(tmp_path / "led.jsonl")
        m = freeze(led_path, _panel(), commit="abc1234")
        assert m["n_trials_total"] == 4
        assert all(r["status"] == "frozen" for r in m["registered"])
        led = TrialLedger(led_path)
        assert led.n_trials() == 4
        # Freeze only: NO results recorded.
        assert led.results() == []

    def test_idempotent_refreeze(self, tmp_path):
        led_path = str(tmp_path / "led.jsonl")
        p = _panel()
        freeze(led_path, p, commit="abc1234")
        m2 = freeze(led_path, p, commit="abc1234")
        assert all(r["status"] == "already_frozen" for r in m2["registered"])
        assert TrialLedger(led_path).n_trials() == 4

    def test_commit_required(self, tmp_path):
        with pytest.raises(Exception):
            freeze(str(tmp_path / "led.jsonl"), _panel(), commit="")

    def test_configs_carry_cost_and_tier(self, tmp_path):
        led_path = str(tmp_path / "led.jsonl")
        freeze(led_path, _panel(), commit="abc1234")
        led = TrialLedger(led_path)
        for t in led.trials():
            cfg = t["config"]
            assert cfg["cost_bps_per_leg"] == 10
            assert "tier_min" in cfg
            assert "fingerprint" in cfg

    def test_no_authority(self, tmp_path):
        m = freeze(str(tmp_path / "led.jsonl"), _panel(), commit="abc1234")
        assert m["grants_authority"] is False

    def test_hypothesis_ids_match_registry_families(self):
        ids = {h["trial_id"] for h in FROZEN_HYPOTHESES}
        assert ids == {"sleeve_H1_T1", "sleeve_H2_T2", "sleeve_H3_T3", "sleeve_H4_T4"}
