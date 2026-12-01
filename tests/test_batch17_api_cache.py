"""Batch 17: payload cache + daily call-budget guard. Plumbing only."""
from __future__ import annotations

import json
import os

import pytest

from quant_m1.data.adapters.api_cache import ApiCache, cache_key


def _cache(tmp_path):
    return ApiCache(str(tmp_path / "cache"))


class TestBudget:
    def test_cap_required(self, tmp_path):
        c = _cache(tmp_path)
        with pytest.raises(ValueError):
            c.fetch("p", "SPY", {}, lambda: [1], daily_cap=0)

    def test_first_call_charges_budget(self, tmp_path):
        c = _cache(tmp_path)
        calls = []
        r = c.fetch("p", "SPY", {"a": 1}, lambda: calls.append(1) or [{"x": 1}],
                    daily_cap=2)
        assert r.cache_hit is False
        assert len(calls) == 1
        assert c.calls_today() == 1

    def test_cache_hit_is_free(self, tmp_path):
        c = _cache(tmp_path)
        calls = []
        c.fetch("p", "SPY", {"a": 1}, lambda: calls.append(1) or [{"x": 1}],
                daily_cap=1)
        r2 = c.fetch("p", "SPY", {"a": 1}, lambda: calls.append(1) or [{"x": 2}],
                     daily_cap=1)
        assert r2.cache_hit is True
        assert len(calls) == 1           # loader NOT invoked again
        assert c.calls_today() == 1      # budget unchanged
        assert r2.payload == [{"x": 1}]  # original payload preserved

    def test_cap_enforced(self, tmp_path):
        c = _cache(tmp_path)
        c.fetch("p", "SPY", {"a": 1}, lambda: [1], daily_cap=1)
        with pytest.raises(RuntimeError, match="API_DAILY_CAP_REACHED"):
            c.fetch("p", "QQQ", {"a": 1}, lambda: [2], daily_cap=1)

    def test_failed_call_still_charges(self, tmp_path):
        c = _cache(tmp_path)
        def boom():
            raise RuntimeError("HTTP 402")
        with pytest.raises(RuntimeError):
            c.fetch("p", "QQQ", {}, boom, daily_cap=5)
        assert c.calls_today() == 1
        assert c.report()["failed_calls_total"] == 1

    def test_refresh_charges_again(self, tmp_path):
        c = _cache(tmp_path)
        c.fetch("p", "SPY", {}, lambda: [{"v": 1}], daily_cap=5)
        r = c.fetch("p", "SPY", {}, lambda: [{"v": 2}], daily_cap=5,
                    allow_refresh=True)
        assert r.cache_hit is False
        assert c.calls_today() == 2
        assert r.payload == [{"v": 2}]


class TestIntegrity:
    def test_key_is_deterministic_and_order_independent(self):
        a = cache_key("p", "SPY", {"x": 1, "y": 2})
        b = cache_key("p", "SPY", {"y": 2, "x": 1})
        assert a == b
        assert a != cache_key("p", "QQQ", {"x": 1, "y": 2})

    def test_credentials_rejected_in_params(self, tmp_path):
        c = _cache(tmp_path)
        for bad in ({"apikey": "k"}, {"token": "t"}, {"secret": "s"}):
            with pytest.raises(ValueError, match="credentials"):
                c.fetch("p", "SPY", bad, lambda: [1], daily_cap=5)

    def test_tampered_payload_detected(self, tmp_path):
        c = _cache(tmp_path)
        r = c.fetch("p", "SPY", {}, lambda: [{"x": 1}], daily_cap=5)
        p = os.path.join(c.payload_dir, f"{r.key}.json")
        rec = json.load(open(p))
        rec["payload"] = [{"x": 999}]
        json.dump(rec, open(p, "w"))
        with pytest.raises(ValueError, match="CACHE_PAYLOAD_TAMPERED"):
            c.fetch("p", "SPY", {}, lambda: [1], daily_cap=5)

    def test_ledger_append_only(self, tmp_path):
        c = _cache(tmp_path)
        c.fetch("p", "SPY", {"i": 1}, lambda: [1], daily_cap=5)
        c.fetch("p", "SPY", {"i": 2}, lambda: [2], daily_cap=5)
        lines = open(c.ledger_path).read().strip().splitlines()
        assert len(lines) == 2

    def test_report_no_authority(self, tmp_path):
        c = _cache(tmp_path)
        c.fetch("p", "SPY", {}, lambda: [1], daily_cap=5)
        rep = c.report()
        assert rep["n_cached_payloads"] == 1
        assert rep["grants_authority"] is False

    def test_persistence_across_instances(self, tmp_path):
        root = str(tmp_path / "cache")
        ApiCache(root).fetch("p", "SPY", {}, lambda: [{"x": 1}], daily_cap=1)
        c2 = ApiCache(root)
        assert c2.calls_today() == 1
        r = c2.fetch("p", "SPY", {}, lambda: [{"x": 2}], daily_cap=1)
        assert r.cache_hit is True
