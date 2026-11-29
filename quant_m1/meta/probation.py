"""Bounded, causal probation evaluation via PAIRED marginal attribution.

A probation model has no real allocation authority. To let it earn evidence
without fabricating fills or using future information, the caller computes two
VIRTUAL long-only/unlevered target books at decision time (data <= t-1):

  baseline  = the system WITHOUT the probation model (eligible-model blend,
              or cash when nothing is eligible)
  candidate = the system WITH the probation model added at a bounded
              evaluation coefficient pi

The observation scored after the horizon completes is the PAIRED after-cost
marginal contribution, not a standalone return:

  dR = sum_i (w_cand_i - w_base_i) * R_i
       - 2 * cost_bps * (gross_cand - gross_base) / 10_000

where R_i = exit_mark_i / entry_mark_i - 1 over the declared horizon. A model
that merely rides a rising market adds nothing versus the baseline book.

Correctness rules enforced here:
  * one-shot predictions: a (model, session, horizon) key is never reused, even
    after completion or expiry;
  * exact-horizon scoring: scored only at the completion session; if exit marks
    are missing/invalid then, it EXPIRES and is never scored over a longer window;
  * lossless aggregation: simultaneous completions are returned as a list;
  * prediction-time regime is stored and returned for adaptive attribution.

Places no orders, touches no Risk Kernel, grants no authority. Eligibility still
requires ContributionTracker probation count and positive lower confidence bound.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

_GROSS_TOL = 1e-9

@dataclass
class _Pending:
    model_id: str
    session: int
    horizon_days: int
    regime: str
    symbols: tuple
    entry_marks: dict
    w_base: np.ndarray
    w_cand: np.ndarray
    gross_base: float
    gross_cand: float
    cost_bps: int

def marginal_observation(w_base, w_cand, entry_marks: Mapping[str, int],
                         exit_marks: Mapping[str, int], symbols, cost_bps: int) -> float:
    """Pure paired after-cost marginal contribution over one completed horizon."""
    wb = np.asarray(w_base, dtype=float)
    wc = np.asarray(w_cand, dtype=float)
    gross_diff = 0.0
    for i, s in enumerate(symbols):
        gross_diff += (wc[i] - wb[i]) * (exit_marks[s] / entry_marks[s] - 1.0)
    cost_diff = 2.0 * cost_bps * (float(wc.sum()) - float(wb.sum())) / 10_000.0
    return gross_diff - cost_diff

def paired_virtual_books(mu_base, prob_signal, cov, *, pi: float, allocator,
                         risk_aversion: float = 2.0, current_weights=None,
                         band_frac: float = 0.0):
    """Baseline (without probation model) and candidate (with it at bounded pi)
    virtual target books using the SAME allocator. Returns (w_base, w_cand)
    long-only/unlevered vectors, or None on invalid input / failed validation.
    pi <= 0 yields no evaluation. This is the add-one-in counterpart of LOO."""
    if isinstance(pi, bool) or not isinstance(pi, (int, float)) or not (0.0 <= pi <= 1.0) or pi <= 0.0:
        return None
    mb = np.asarray(mu_base, dtype=float)
    ps = np.asarray(prob_signal, dtype=float)
    C = np.asarray(cov, dtype=float)
    if mb.ndim != 1 or mb.size < 1 or ps.shape != mb.shape:
        return None
    if not (np.all(np.isfinite(mb)) and np.all(np.isfinite(ps)) and np.all(np.isfinite(C))):
        return None
    if C.shape != (mb.size, mb.size):
        return None
    mu_cand = (1.0 - pi) * mb + pi * ps
    try:
        base = allocator(mb, C, risk_aversion=risk_aversion,
                         current_weights=current_weights, band_frac=band_frac)
        cand = allocator(mu_cand, C, risk_aversion=risk_aversion,
                         current_weights=current_weights, band_frac=band_frac)
    except Exception:
        return None
    if not getattr(base, "solver_ok", False) or not getattr(cand, "solver_ok", False):
        return None
    wb = np.clip(np.asarray(base.weights, dtype=float), 0.0, None)
    wc = np.clip(np.asarray(cand.weights, dtype=float), 0.0, None)
    if wb.sum() > 1.0:
        wb = wb / wb.sum()
    if wc.sum() > 1.0:
        wc = wc / wc.sum()
    return wb, wc

@dataclass
class ProbationEvaluator:
    """Record-then-evaluate paired virtual probation observations."""
    pending: dict = field(default_factory=dict)
    _seen: set = field(default_factory=set)
    last_completed: list = field(default_factory=list)
    expired: list = field(default_factory=list)

    def record(self, *, model_id: str, session: int, horizon_days: int, regime: str,
               baseline_weights, candidate_weights, symbols,
               entry_marks: Mapping[str, int], cost_bps: int) -> bool:
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("model_id must be non-empty")
        if not isinstance(regime, str) or not regime:
            raise ValueError("regime must be non-empty")
        if isinstance(session, bool) or not isinstance(session, int) or session < 0:
            raise ValueError("session must be a nonnegative integer")
        if isinstance(horizon_days, bool) or not isinstance(horizon_days, int) or horizon_days < 1:
            raise ValueError("horizon_days must be an integer >= 1")
        if isinstance(cost_bps, bool) or not isinstance(cost_bps, int) or cost_bps < 0:
            raise ValueError("cost_bps must be a nonnegative integer")
        key = (model_id, session, horizon_days)
        if key in self.pending or key in self._seen:
            return False  # one-shot: never reuse a prediction key
        symbols = tuple(symbols)
        wb = np.asarray(baseline_weights, dtype=float)
        wc = np.asarray(candidate_weights, dtype=float)
        if wb.shape != (len(symbols),) or wc.shape != (len(symbols),):
            return False
        if not (np.all(np.isfinite(wb)) and np.all(np.isfinite(wc))):
            return False
        if np.any(wb < -_GROSS_TOL) or np.any(wc < -_GROSS_TOL):
            return False  # long-only
        if wb.sum() > 1.0 + _GROSS_TOL or wc.sum() > 1.0 + _GROSS_TOL:
            return False  # no leverage
        if any(not isinstance(entry_marks.get(s), int) or entry_marks[s] <= 0 for s in symbols):
            return False
        self.pending[key] = _Pending(
            model_id=model_id, session=session, horizon_days=horizon_days,
            regime=regime, symbols=symbols, entry_marks=dict(entry_marks),
            w_base=np.clip(wb, 0.0, None), w_cand=np.clip(wc, 0.0, None),
            gross_base=float(wb.sum()), gross_cand=float(wc.sum()), cost_bps=cost_bps,
        )
        return True

    def evaluate(self, session: int, marks: Mapping[str, int]) -> list:
        """Score predictions due NOW; expire overdue/invalid ones. Returns a list
        of {"model", "regime", "value"} so no observation is overwritten."""
        if isinstance(session, bool) or not isinstance(session, int):
            raise ValueError("session must be an integer")
        completed = []
        drop = []
        for key, p in self.pending.items():
            due_at = p.session + p.horizon_days
            if session < due_at:
                continue  # outcome not yet available
            if session > due_at:
                self.expired.append({"model": p.model_id, "session": p.session, "reason": "overdue"})
                drop.append(key)
                continue
            if any(s not in marks or not isinstance(marks[s], int) or marks[s] <= 0 for s in p.symbols):
                self.expired.append({"model": p.model_id, "session": p.session, "reason": "missing_exit_marks"})
                drop.append(key)
                continue
            val = marginal_observation(p.w_base, p.w_cand, p.entry_marks, marks, p.symbols, p.cost_bps)
            if math.isfinite(val):
                completed.append({"model": p.model_id, "regime": p.regime, "value": val})
            drop.append(key)
        for key in drop:
            self._seen.add(key)
            del self.pending[key]
        self.last_completed = list(completed)
        return completed
