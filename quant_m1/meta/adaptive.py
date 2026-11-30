"""Compact, bounded, reproducible adaptive family-weight meta system.

Learned continuous statistics: per (regime, family) an EMA mean of validated
after-cost marginal advantage and an EMA variance (uncertainty).
5 regimes x 3 families x 2 = 30 continuous adaptive statistics, plus 15 integer
observation counters = 45 stored scalars. NOT neural-network weights.

Updates use only validated, finite observations from completed horizons, tagged
with the PREDICTION-TIME regime supplied by the caller. Duplicate observation_id
is rejected; chronology regression (as_of earlier than the last update) is
rejected. Never learns from self-confidence, unverified fills, or future info.

Outputs family selection weights only. Cannot grant model allocation authority
and cannot modify the Risk Kernel. State persists/restores deterministically;
corrupt or future-dated state is rejected (chronological protection).

Batch 1 (D1.3): the seen-observation identifier set is now persisted so a
restored system cannot count the same observation twice. Pre-upgrade persisted
files that lack the identifier set migrate to an empty set; observations made
before the upgrade cannot be recovered and are documented as a limitation.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone

REGIMES = ("calm", "elevated", "risk_off", "crisis", "unknown")
FAMILIES = ("momentum", "reversal", "carry")
SCHEMA_VERSION = 2

PRIOR = {
    "calm":     {"momentum": 0.50, "reversal": 0.20, "carry": 0.30},
    "elevated": {"momentum": 0.35, "reversal": 0.25, "carry": 0.40},
    "risk_off": {"momentum": 0.20, "reversal": 0.20, "carry": 0.60},
    "crisis":   {"momentum": 0.10, "reversal": 0.10, "carry": 0.80},
    "unknown":  {"momentum": 1 / 3, "reversal": 1 / 3, "carry": 1 / 3},
}

@dataclass
class AdaptiveFamilyWeights:
    ema_lambda: float = 0.10
    shrink_k: float = 20.0
    beta: float = 2.0
    tilt_cap: float = 1.0
    min_samples: int = 10
    var_floor: float = 1e-8
    _mean: dict = field(default_factory=dict)
    _var: dict = field(default_factory=dict)
    _n: dict = field(default_factory=dict)
    _seen_obs: set = field(default_factory=set)
    _last_update_utc: str | None = field(default=None, repr=False)

    def __post_init__(self):
        if not (0.0 < self.ema_lambda <= 1.0):
            raise ValueError("ema_lambda must be in (0, 1]")
        if self.shrink_k <= 0 or self.beta < 0 or self.tilt_cap < 0:
            raise ValueError("invalid hyperparameters")
        if isinstance(self.min_samples, bool) or not isinstance(self.min_samples, int) or self.min_samples < 1:
            raise ValueError("min_samples must be an integer >= 1")
        if self.var_floor <= 0:
            raise ValueError("var_floor must be > 0")
        for r in REGIMES:
            for f in FAMILIES:
                self._mean.setdefault((r, f), 0.0)
                self._var.setdefault((r, f), 1.0)
                self._n.setdefault((r, f), 0)

    def parameter_count(self) -> int:
        return len(self._mean) + len(self._var)  # 30

    def counter_count(self) -> int:
        return len(self._n)  # 15

    def state_scalar_count(self) -> int:
        return self.parameter_count() + self.counter_count()  # 45

    def _now_utc_iso(self) -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def update_from_observation(self, regime: str, family: str, value: float,
                                  as_of: str | None = None,
                                  observation_id: str | None = None) -> bool:
        if regime not in REGIMES or family not in FAMILIES:
            return False
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return False
        if observation_id is not None and observation_id in self._seen_obs:
            return False  # duplicate observation: never count twice
        if as_of is not None and self._last_update_utc is not None and as_of < self._last_update_utc:
            return False  # chronology regression
        key = (regime, family)
        lam = self.ema_lambda
        prev = self._mean[key]
        self._mean[key] = (1.0 - lam) * prev + lam * float(value)
        resid = float(value) - prev
        self._var[key] = max(self.var_floor, (1.0 - lam) * self._var[key] + lam * resid * resid)
        self._n[key] += 1
        if observation_id is not None:
            self._seen_obs.add(observation_id)
        self._last_update_utc = as_of if as_of else self._now_utc_iso()
        return True

    def _conf(self, regime: str, family: str) -> float:
        key = (regime, family)
        n = self._n[key]
        if n < self.min_samples:
            return 0.0
        shrink = n / (n + self.shrink_k)
        std = math.sqrt(self._var[key] + self.var_floor)
        return shrink * self._mean[key] / std

    def family_weights(self, regime: str) -> dict:
        r = regime if regime in REGIMES else "unknown"
        prior = PRIOR[r]
        logits = {}
        for f in FAMILIES:
            tilt = max(-self.tilt_cap, min(self.tilt_cap, self.beta * self._conf(r, f)))
            logits[f] = math.log(max(prior[f], 1e-12)) + tilt
        m = max(logits.values())
        exps = {f: math.exp(logits[f] - m) for f in FAMILIES}
        tot = sum(exps.values())
        return {f: exps[f] / tot for f in FAMILIES}

    def snapshot(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "continuous_parameter_count": self.parameter_count(),
            "counter_count": self.counter_count(),
            "state_scalar_count": self.state_scalar_count(),
            "regimes": list(REGIMES),
            "families": list(FAMILIES),
            "state": {f"{r}:{f}": {"mean": self._mean[(r, f)], "var": self._var[(r, f)], "n": self._n[(r, f)]}
                      for r in REGIMES for f in FAMILIES},
            "last_update_utc": self._last_update_utc,
            "seen_observation_count": len(self._seen_obs),
            "grants_authority": False,
            "modifies_risk_kernel": False,
        }

    def save(self, path: str) -> None:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "hyper": {"ema_lambda": self.ema_lambda, "shrink_k": self.shrink_k, "beta": self.beta,
                      "tilt_cap": self.tilt_cap, "min_samples": self.min_samples, "var_floor": self.var_floor},
            "state": {f"{r}|{f}": [self._mean[(r, f)], self._var[(r, f)], self._n[(r, f)]]
                      for r in REGIMES for f in FAMILIES},
            "last_update_utc": self._last_update_utc,
            "seen_obs": sorted(self._seen_obs),
        }
        d = os.path.dirname(path) or "."
        os.makedirs(d, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(payload, fh, sort_keys=True)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str, *, as_of: str | None = None) -> "AdaptiveFamilyWeights":
        if not os.path.exists(path):
            return cls()
        with open(path) as fh:
            payload = json.load(fh)
        sv = payload.get("schema_version")
        if sv not in (1, SCHEMA_VERSION):
            raise ValueError("ADAPTIVE_SCHEMA_UNKNOWN")
        hyper = payload.get("hyper", {})
        obj = cls(**hyper) if hyper else cls()
        state = payload.get("state", {})
        for r in REGIMES:
            for f in FAMILIES:
                entry = state.get(f"{r}|{f}")
                if entry is None or len(entry) != 3:
                    raise ValueError("ADAPTIVE_STATE_INCOMPLETE")
                mean, var, n = entry
                if (isinstance(mean, bool) or not isinstance(mean, (int, float)) or not math.isfinite(mean)
                        or isinstance(var, bool) or not isinstance(var, (int, float)) or not math.isfinite(var) or var <= 0
                        or isinstance(n, bool) or not isinstance(n, int) or n < 0):
                    raise ValueError("ADAPTIVE_STATE_INVALID")
                obj._mean[(r, f)] = float(mean)
                obj._var[(r, f)] = float(var)
                obj._n[(r, f)] = int(n)

        seen = payload.get("seen_obs", [])
        if not isinstance(seen, list) or any(not isinstance(x, str) for x in seen):
            raise ValueError("ADAPTIVE_STATE_INVALID")
        obj._seen_obs = set(seen)

        last = payload.get("last_update_utc")
        if last is not None and as_of is not None:
            try:
                last_dt = datetime.fromisoformat(last)
                as_of_dt = datetime.fromisoformat(as_of)
            except (TypeError, ValueError):
                raise ValueError("ADAPTIVE_TIMESTAMP_INVALID")
            if last_dt > as_of_dt:
                raise ValueError("ADAPTIVE_STATE_FUTURE_DATED")
        obj._last_update_utc = last
        return obj
