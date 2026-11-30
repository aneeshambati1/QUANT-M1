"""Batch 1 persistence foundations: adaptive dedup + prediction-time regime."""
from __future__ import annotations

import json

import pytest

from quant_m1.meta.adaptive import AdaptiveFamilyWeights, REGIMES, FAMILIES
from quant_m1.meta.maturity import MaturityQueue


def _book(cash=0, positions=None):
    return {"cash_cents": cash, "positions": positions or {}}


def _pending(queue, obs_id="o1", regime="unknown", fill=101, horizon=1):
    return queue.record_pending(
        obs_id=obs_id,
        model_id="m1",
        decision_as_of="2026-11-25T21:00:00+00:00",
        execution_as_of="2026-11-26T21:00:00+00:00",
        fill_trade_date=fill,
        horizon_days=horizon,
        with_book=_book(0, {"A": 10}),
        without_book=_book(100_000, {}),
        starting_nav_cents=100_000,
        entry_marks={"A": 10_000},
        prediction_regime=regime,
    )


class TestAdaptiveDedupPersistence:
    def test_duplicate_rejected_in_memory(self):
        a = AdaptiveFamilyWeights()
        assert a.update_from_observation("calm", "momentum", 0.01, observation_id="x") is True
        assert a.update_from_observation("calm", "momentum", 0.01, observation_id="x") is False

    def test_seen_obs_survives_restart(self, tmp_path):
        path = str(tmp_path / "adaptive.json")
        a = AdaptiveFamilyWeights()
        a.update_from_observation("calm", "momentum", 0.01,
                                  as_of="2026-11-26T21:00:00+00:00", observation_id="x")
        a.save(path)

        restored = AdaptiveFamilyWeights.load(path)
        assert restored.update_from_observation("calm", "momentum", 0.01,
                                                observation_id="x") is False
        assert restored.update_from_observation("calm", "momentum", 0.02,
                                                as_of="2026-11-27T21:00:00+00:00",
                                                observation_id="y") is True

    def test_old_file_without_seen_obs_migrates_empty(self, tmp_path):
        path = tmp_path / "old.json"
        legacy = {
            "schema_version": 2,
            "hyper": {},
            "state": {f"{r}|{f}": [0.0, 1.0, 0] for r in REGIMES for f in FAMILIES},
            "last_update_utc": None,
        }
        path.write_text(json.dumps(legacy))
        restored = AdaptiveFamilyWeights.load(str(path))
        assert restored.snapshot()["seen_observation_count"] == 0
        assert restored.update_from_observation("calm", "momentum", 0.01,
                                                observation_id="new") is True

    def test_corrupt_seen_obs_rejected(self, tmp_path):
        path = tmp_path / "bad.json"
        legacy = {
            "schema_version": 2,
            "hyper": {},
            "state": {f"{r}|{f}": [0.0, 1.0, 0] for r in REGIMES for f in FAMILIES},
            "last_update_utc": None,
            "seen_obs": [1, 2, 3],
        }
        path.write_text(json.dumps(legacy))
        with pytest.raises(ValueError):
            AdaptiveFamilyWeights.load(str(path))

    def test_insufficient_samples_stays_near_prior(self):
        a = AdaptiveFamilyWeights(min_samples=10)
        for i in range(3):
            a.update_from_observation("calm", "momentum", 0.05, observation_id=f"o{i}")
        w = a.family_weights("calm")
        assert abs(sum(w.values()) - 1.0) < 1e-9
        from quant_m1.meta.adaptive import PRIOR
        for f in FAMILIES:
            assert w[f] == pytest.approx(PRIOR["calm"][f], abs=1e-9)


class TestMaturityPredictionRegime:
    def test_default_regime_is_unknown(self):
        q = MaturityQueue()
        assert q.record_pending(
            obs_id="o1", model_id="m1",
            decision_as_of="2026-11-25T21:00:00+00:00",
            execution_as_of="2026-11-26T21:00:00+00:00",
            fill_trade_date=101, horizon_days=1,
            with_book=_book(0, {"A": 10}), without_book=_book(100_000, {}),
            starting_nav_cents=100_000, entry_marks={"A": 10_000},
        ) is True
        assert q.get("o1")["prediction_regime"] == "unknown"

    def test_explicit_regime_persists_and_matures(self, tmp_path):
        path = str(tmp_path / "outcomes.json")
        q = MaturityQueue()
        _pending(q, regime="risk_off")
        q.save(path)

        restored = MaturityQueue.load(path)
        assert restored.get("o1")["prediction_regime"] == "risk_off"
        matured = restored.mature(102, {"A": 11_000})
        assert len(matured) == 1
        assert matured[0]["prediction_regime"] == "risk_off"

    def test_old_record_without_regime_defaults_unknown(self, tmp_path):
        path = tmp_path / "old.json"
        legacy = {
            "version": 1,
            "records": {
                "o1": {
                    "obs_id": "o1", "model_id": "m1",
                    "decision_as_of": "2026-11-25T21:00:00+00:00",
                    "execution_as_of": "2026-11-26T21:00:00+00:00",
                    "fill_trade_date": 101, "horizon_days": 1, "maturity_trade_date": 102,
                    "with_book": _book(0, {"A": 10}),
                    "without_book": _book(100_000, {}),
                    "starting_nav_cents": 100_000,
                    "entry_marks": {"A": 10_000},
                    "price_source": "session_close_proxy",
                    "status": "pending", "value": None,
                    "matured_trade_date": None, "limitation": "",
                }
            },
        }
        path.write_text(json.dumps(legacy))
        restored = MaturityQueue.load(str(path))
        assert restored.get("o1")["prediction_regime"] == "unknown"

    def test_chronology_validator_not_weakened(self):
        q = MaturityQueue()
        with pytest.raises(ValueError):
            q.record_pending(
                obs_id="bad", model_id="m1",
                decision_as_of="2026-11-26T21:00:00+00:00",
                execution_as_of="2026-11-26T21:00:00+00:00",
                fill_trade_date=101, horizon_days=1,
                with_book=_book(0, {"A": 10}), without_book=_book(100_000, {}),
                starting_nav_cents=100_000, entry_marks={"A": 10_000},
            )
