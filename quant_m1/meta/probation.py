"""Bounded, causal probation evaluation (virtual only, no authority).

A probation model has no real allocation authority. To let it earn evidence
without fabricating fills or using future information, we record a VIRTUAL
long-only/unlevered target at decision time (data <= t-1), then score it only
after the stated horizon completes, using realized marks and honest round-trip
costs. Observations feed ContributionTracker.update; eligibility still requires
the tracker's probation count and positive lower confidence bound.

This module places no orders, touches no Risk Kernel, and grants no authority.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from ..allocate.engine import solve_allocation

@dataclass
class _Pending:
    model_id: str
    session: int
    horizon_days: int
    weights: np.ndarray
    symbols: tuple
    entry_marks: dict
    cost_bps: int
    gross: float

@dataclass
class ProbationEvaluator:
    """Record-then-evaluate virtual probation observations, deterministically."""
    pending: dict = field(default_factory=dict)
    last_completed: dict = field(default_factory=dict)

    def record(self, *, model_id: str, session: int, horizon_days: int,
               signal, cov, marks: Mapping[str, int], cost_bps: int,
               risk_aversion: float = 2.0) -> bool:
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("model_id must be non-empty")
        if isinstance(session, bool) or not isinstance(session, int) or session < 0:
            raise ValueError("session must be a nonnegative integer")
        if isinstance(horizon_days, bool) or not isinstance(horizon_days, int) or horizon_days < 1:
            raise ValueError("horizon_days must be an integer >= 1")
        if isinstance(cost_bps, bool) or not isinstance(cost_bps, int) or cost_bps < 0:
            raise ValueError("cost_bps must be a nonnegative integer")
        key = (model_id, session, horizon_days)
        if key in self.pending:
            return False  # duplicate prediction rejected
        sig = np.asarray(signal, dtype=float)
        C = np.asarray(cov, dtype=float)
        if sig.ndim != 1 or sig.size < 1 or not np.all(np.isfinite(sig)):
            return False
        if C.shape != (sig.size, sig.size) or not np.all(np.isfinite(C)):
            return False
        symbols = tuple(sorted(marks))
        if len(symbols) != sig.size:
            return False
        if any(not isinstance(marks[s], int) or marks[s] <= 0 for s in symbols):
            return False
        try:
            res = solve_allocation(sig, C, risk_aversion=risk_aversion)
        except Exception:
            return False
        if not getattr(res, "solver_ok", False):
            return False
        w = np.clip(np.asarray(res.weights, dtype=float), 0.0, None)
        if w.sum() > 1.0:
            w = w / w.sum()
        gross = float(w.sum())
        if gross <= 0.0:
            return False  # no virtual exposure -> no observation
        self.pending[key] = _Pending(
            model_id=model_id, session=session, horizon_days=horizon_days,
            weights=w, symbols=symbols, entry_marks=dict(marks),
            cost_bps=cost_bps, gross=gross,
        )
        return True

    def evaluate(self, session: int, marks: Mapping[str, int]) -> dict:
        """Score predictions whose horizon has completed. Returns {model: net}."""
        if isinstance(session, bool) or not isinstance(session, int):
            raise ValueError("session must be an integer")
        completed = {}
        done_keys = []
        for key, p in self.pending.items():
            if session < p.session + p.horizon_days:
                continue  # outcome not yet available
            if any(s not in marks for s in p.symbols):
                continue  # missing data -> skip honestly, no observation
            if any(not isinstance(marks[s], int) or marks[s] <= 0 for s in p.symbols):
                continue
            gross_ret = 0.0
            for w, s in zip(p.weights, p.symbols):
                gross_ret += float(w) * (marks[s] / p.entry_marks[s] - 1.0)
            # Round-trip cost on entry + exit turnover (from flat -> gross -> flat).
            cost = 2.0 * p.gross * (p.cost_bps / 10_000.0)
            net = gross_ret - cost
            if math.isfinite(net):
                completed[p.model_id] = net
            done_keys.append(key)
        for key in done_keys:
            del self.pending[key]
        self.last_completed = dict(completed)
        return completed
