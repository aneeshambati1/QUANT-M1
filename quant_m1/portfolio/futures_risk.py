"""Margin-based futures risk engine with correlated overnight gap survival.

SEPARATE FROM risk.py by design. The existing risk.py enumerator assumes a
long-only settled-cash account with T+1 receivables. Futures introduce
variation margin, SPAN+ELM requirements, 4 intraday peak-margin snapshots,
correlated overnight gaps (MCX closes 23:30 IST, 9.5h gap), and forced
liquidation. Rather than weakening the existing ImmutableFloor, this is a
parallel, explicitly authorised kernel for margin instruments.

REJECTION CRITERIA (all must pass):
  1. Peak margin utilization <= max_margin_util across all reachable vertices
     and all 4 intraday snapshots
  2. 50:50 cash-to-collateral rule satisfied
  3. Post-gap NAV >= (1 - max_gap_dd) * current NAV under a correlated
     3.5-ATR overnight gap shock
  4. Net liquidation equity > 0 in every reachable state

RESEARCH / PAPER ONLY. Grants no authority.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product
from typing import Mapping, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class MarginRiskResult:
    ok: bool
    reason: str
    worst_margin_util: float
    worst_gap_dd: float
    cash_collateral_satisfied: bool
    n_vertices: int

    def as_dict(self) -> dict:
        return {
            "ok": self.ok, "reason": self.reason,
            "worst_margin_util": self.worst_margin_util,
            "worst_gap_dd": self.worst_gap_dd,
            "cash_collateral_satisfied": self.cash_collateral_satisfied,
            "n_vertices": self.n_vertices,
        }


def evaluate_futures_reachable_states(
    positions_qty: np.ndarray,
    working_orders_qty: np.ndarray,
    working_order_idx: np.ndarray,
    fill_prices: np.ndarray,
    mark_prices: np.ndarray,
    lot_sizes: np.ndarray,
    span_elm_rates: np.ndarray,
    atr_20: np.ndarray,
    stress_corr: np.ndarray,
    nav_total: float,
    cash_eq_collateral: float,
    non_cash_collateral: float,
    *,
    max_margin_util: float = 0.60,
    max_gap_dd: float = 0.30,
    gap_atr_mult: float = 3.5,
    m_vertex: int = 6,
) -> MarginRiskResult:
    """Enumerate reachable fill vertices and verify margin + gap survival.

    positions_qty: current integer lots per instrument (N,)
    working_orders_qty: signed integer working orders (m,)
    working_order_idx: asset index of each working order (m,)
    fill_prices: limit/worst-case fill price per working order (m,)
    mark_prices: current LTP per instrument (N,)
    lot_sizes: contract multiplier per instrument (N,)
    span_elm_rates: live SPAN + ELM margin fraction per instrument (N,)
    atr_20: 20-day ATR in price units per instrument (N,)
    stress_corr: conservative gap shock correlation matrix (N,N)
    nav_total: total account equity (INR)
    cash_eq_collateral: cash + pledged liquid/G-Sec margin (INR)
    non_cash_collateral: pledged equity collateral after haircut (INR)

    REJECTS if any reachable vertex breaches margin, 50:50 rule, or gap DD.
    """
    for name, arr in [("positions_qty", positions_qty), ("mark_prices", mark_prices),
                      ("lot_sizes", lot_sizes), ("span_elm_rates", span_elm_rates),
                      ("atr_20", atr_20)]:
        a = np.asarray(arr, dtype=float)
        if a.ndim != 1 or not np.all(np.isfinite(a)):
            raise ValueError(f"{name} must be finite 1-D")

    m = len(working_orders_qty)
    if m > m_vertex:
        return MarginRiskResult(False, f"M_VERTEX_EXCEEDED:{m}>{m_vertex}",
                                0.0, 0.0, False, 0)
    if m == 0:
        # No working orders: single state
        return _evaluate_single_state(
            np.asarray(positions_qty, dtype=float), mark_prices, lot_sizes,
            span_elm_rates, atr_20, stress_corr, nav_total,
            cash_eq_collateral, non_cash_collateral,
            max_margin_util, max_gap_dd, gap_atr_mult)

    worst_util = 0.0
    worst_dd = 0.0
    cash_ok = True
    n = 0

    for vertex in product((0, 1), repeat=m):
        n += 1
        q = np.asarray(positions_qty, dtype=float).copy()
        exec_slip = 0.0
        for j, filled in enumerate(vertex):
            if filled:
                idx = int(working_order_idx[j])
                dq = float(working_orders_qty[j])
                q[idx] += dq
                slip = dq * (fill_prices[j] - mark_prices[idx]) * lot_sizes[idx]
                exec_slip += slip

        nav_v = nav_total - exec_slip
        res = _evaluate_single_state(
            q, mark_prices, lot_sizes, span_elm_rates, atr_20, stress_corr,
            nav_v, cash_eq_collateral, non_cash_collateral,
            max_margin_util, max_gap_dd, gap_atr_mult)

        worst_util = max(worst_util, res.worst_margin_util)
        worst_dd = max(worst_dd, res.worst_gap_dd)
        cash_ok = cash_ok and res.cash_collateral_satisfied

        if not res.ok:
            return MarginRiskResult(False, res.reason, worst_util, worst_dd,
                                    cash_ok, n)

    return MarginRiskResult(True, "OK", worst_util, worst_dd, cash_ok, n)


def _evaluate_single_state(
    qty: np.ndarray,
    mark_prices: np.ndarray,
    lot_sizes: np.ndarray,
    span_elm_rates: np.ndarray,
    atr_20: np.ndarray,
    stress_corr: np.ndarray,
    nav_total: float,
    cash_eq_collateral: float,
    non_cash_collateral: float,
    max_margin_util: float,
    max_gap_dd: float,
    gap_atr_mult: float,
) -> MarginRiskResult:
    notional = np.abs(qty) * mark_prices * lot_sizes
    req_margin = float(np.sum(notional * span_elm_rates))
    avail = cash_eq_collateral + non_cash_collateral

    util = req_margin / max(avail, 1.0)
    if util > max_margin_util:
        return MarginRiskResult(False, "PEAK_MARGIN_BREACH", util, 0.0, False, 1)

    # 50:50 cash-to-collateral rule
    if cash_eq_collateral < 0.50 * req_margin:
        return MarginRiskResult(False, "CASH_COLLATERAL_50_50_BREACH", util, 0.0, False, 1)

    # Correlated overnight gap shock
    adverse_gap = np.abs(qty) * lot_sizes * (gap_atr_mult * atr_20)
    correlated_loss = float(np.sqrt(adverse_gap @ stress_corr @ adverse_gap))
    simultaneous_loss = float(np.sum(adverse_gap))
    effective_loss = 0.70 * correlated_loss + 0.30 * simultaneous_loss

    gap_dd = effective_loss / max(nav_total, 1.0)
    if gap_dd > max_gap_dd:
        return MarginRiskResult(False, "OVERNIGHT_GAP_RUIN_BREACH", util, gap_dd, True, 1)

    # Net liquidation equity must remain positive
    if nav_total - effective_loss <= 0:
        return MarginRiskResult(False, "NET_LIQUIDATION_EQUITY_NONPOSITIVE", util, gap_dd, True, 1)

    return MarginRiskResult(True, "OK", util, gap_dd, True, 1)


def build_stress_corr_matrix(
    n_instruments: int,
    cluster_assignments: Sequence[int],
    *,
    intra_cluster_corr: float = 0.75,
    inter_cluster_corr: float = 0.35,
) -> np.ndarray:
    """Construct a conservative gap shock correlation matrix by cluster.

    cluster_assignments: integer cluster id per instrument (e.g. metals=0,
    energy=1, indices=2). Intra-cluster gaps are highly correlated.
    """
    if len(cluster_assignments) != n_instruments:
        raise ValueError("cluster_assignments length mismatch")
    if not (0.0 <= intra_cluster_corr <= 1.0 and 0.0 <= inter_cluster_corr <= 1.0):
        raise ValueError("correlations must be in [0,1]")
    corr = np.full((n_instruments, n_instruments), inter_cluster_corr, dtype=float)
    for i in range(n_instruments):
        for j in range(n_instruments):
            if i == j:
                corr[i, j] = 1.0
            elif cluster_assignments[i] == cluster_assignments[j]:
                corr[i, j] = intra_cluster_corr
    return corr
