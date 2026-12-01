"""Disk cache + daily call-budget guard for metered market-data APIs.

PURPOSE: never pay twice for the same payload, and never silently exhaust a
quota. Every network fetch is recorded in an append-only ledger; re-analysis
reads from disk at zero API cost.

Design:
  - Payloads are content-addressed by (provider, symbol, params) and stored as
    JSON with a receipt timestamp and a SHA-256 of the raw body.
  - The budget ledger counts ACTUAL network calls per UTC day and refuses to
    exceed a caller-declared cap. It fails CLOSED: no cap -> no fetch allowed.
  - Cache hits do NOT consume budget. Cache misses do.
  - A cached payload is never silently refreshed; use allow_refresh=True to
    permit a deliberate re-fetch, which is then budget-charged.

This module grants no authority, routes no orders, and makes no claim about
data provenance or feed scope. It is plumbing only.

RESEARCH / PAPER ONLY.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Optional


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def cache_key(provider: str, symbol: str, params: dict) -> str:
    """Deterministic content address for a request. Secrets must NOT be in params."""
    body = {"provider": provider, "symbol": symbol, "params": params}
    return hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class FetchResult:
    payload: object
    cache_hit: bool
    key: str
    received_at: str
    calls_used_today: int
    grants_authority: bool = False

    def as_dict(self) -> dict:
        return {
            "cache_hit": self.cache_hit,
            "key": self.key,
            "received_at": self.received_at,
            "calls_used_today": self.calls_used_today,
            "grants_authority": False,
        }


class ApiCache:
    """Content-addressed payload cache with an append-only daily call ledger.

    root/
      payloads/<key>.json     {"key","provider","symbol","params","received_at","sha256","payload"}
      calls.jsonl             one record per ACTUAL network call
    """

    def __init__(self, root: str):
        if not isinstance(root, str) or not root.strip():
            raise ValueError("root must be a non-empty path")
        self.root = root
        self.payload_dir = os.path.join(root, "payloads")
        self.ledger_path = os.path.join(root, "calls.jsonl")
        os.makedirs(self.payload_dir, exist_ok=True)
        if not os.path.exists(self.ledger_path):
            open(self.ledger_path, "w").close()

    # ------------------------------------------------------------ ledger

    def _read_calls(self) -> list[dict]:
        out: list[dict] = []
        with open(self.ledger_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out

    def calls_today(self) -> int:
        today = _today()
        return sum(1 for r in self._read_calls() if r.get("utc_date") == today)

    def _record_call(self, provider: str, symbol: str, key: str,
                     ok: bool, note: str = "") -> None:
        rec = {"utc_date": _today(), "ts": _now(), "provider": provider,
               "symbol": symbol, "key": key, "ok": bool(ok), "note": note}
        with open(self.ledger_path, "a", encoding="utf-8") as fh:
            fh.write(_canonical(rec) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    # ----------------------------------------------------------- payloads

    def _path(self, key: str) -> str:
        return os.path.join(self.payload_dir, f"{key}.json")

    def get(self, key: str) -> Optional[dict]:
        p = self._path(key)
        if not os.path.exists(p):
            return None
        with open(p, "r", encoding="utf-8") as fh:
            rec = json.load(fh)
        body = _canonical(rec.get("payload"))
        if hashlib.sha256(body.encode("utf-8")).hexdigest() != rec.get("sha256"):
            raise ValueError(f"CACHE_PAYLOAD_TAMPERED:{key}")
        return rec

    def put(self, key: str, provider: str, symbol: str, params: dict,
            payload: object, received_at: str) -> None:
        body = _canonical(payload)
        rec = {"key": key, "provider": provider, "symbol": symbol,
               "params": params, "received_at": received_at,
               "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
               "payload": payload}
        tmp = self._path(key) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(_canonical(rec))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self._path(key))

    # -------------------------------------------------------------- fetch

    def fetch(
        self,
        provider: str,
        symbol: str,
        params: dict,
        loader: Callable[[], object],
        *,
        daily_cap: int,
        allow_refresh: bool = False,
    ) -> FetchResult:
        """Return a payload, from cache when possible, else via loader().

        daily_cap is REQUIRED and must be >= 1: an undeclared budget must never
        authorize unlimited network calls. Cache hits are free. A failed loader
        still consumes budget (the request was made) and is recorded as ok=False.
        """
        if isinstance(daily_cap, bool) or not isinstance(daily_cap, int) or daily_cap < 1:
            raise ValueError("daily_cap must be an integer >= 1")
        if not isinstance(provider, str) or not provider.strip():
            raise ValueError("provider required")
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError("symbol required")
        if not isinstance(params, dict):
            raise ValueError("params must be a dict")
        if any("key" in k.lower() or "token" in k.lower() or "secret" in k.lower()
               for k in params):
            raise ValueError("params must not contain credentials")

        key = cache_key(provider, symbol, params)
        if not allow_refresh:
            hit = self.get(key)
            if hit is not None:
                return FetchResult(payload=hit["payload"], cache_hit=True, key=key,
                                   received_at=hit["received_at"],
                                   calls_used_today=self.calls_today())

        used = self.calls_today()
        if used >= daily_cap:
            raise RuntimeError(
                f"API_DAILY_CAP_REACHED:{used}/{daily_cap}; use cached payloads "
                "or raise the cap explicitly"
            )

        received = _now()
        try:
            payload = loader()
        except Exception as exc:
            self._record_call(provider, symbol, key, ok=False,
                              note=f"{type(exc).__name__}")
            raise
        self._record_call(provider, symbol, key, ok=True)
        self.put(key, provider, symbol, params, payload, received)
        return FetchResult(payload=payload, cache_hit=False, key=key,
                           received_at=received,
                           calls_used_today=self.calls_today())

    def report(self) -> dict:
        calls = self._read_calls()
        return {
            "root": self.root,
            "n_cached_payloads": len(os.listdir(self.payload_dir)),
            "n_calls_total": len(calls),
            "calls_today": self.calls_today(),
            "failed_calls_total": sum(1 for r in calls if not r.get("ok")),
            "grants_authority": False,
        }
