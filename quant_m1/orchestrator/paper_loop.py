"""Paper-session orchestration with optional delayed paired attribution.

Execution always passes through the existing Risk Kernel and Gateway. Immediate
NAV movement is an execution/accounting diagnostic. When an outcome_queue is
supplied, predictive tracker updates wait for a complete future horizon.

Legacy callers that supply no outcome_queue retain the historical callback and
immediate leave-one-out behavior.

Batch 1: pending outcomes carry the prediction-time regime. When an optional
AdaptiveFamilyWeights and model->family map are supplied, ONLY matured records
update adaptive statistics, under the regime persisted at prediction time and
deduplicated by observation id. This grants no authority and routes no orders.

Maturity timing fix: an outcome that matures at the current session's close is
applied to trackers/adaptive AFTER the current step's decision, so it can only
influence the NEXT decision, never the decision whose execution uses that same
close. The maturity calculation itself is unchanged.

Evidence-validity fix: a paired observation is recorded ONLY when at least one
side of the pair produced a broker-confirmed fill. An empty pair (neither book
filled) carries no execution information and must never create an observation,
because it would inflate the observation count toward probation/eligibility
without any actual traded evidence.

RESEARCH / PAPER ONLY. No live transport and no real-capital deployment.
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import tempfile
from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional

from ..meta.maturity import MaturityQueue
from ..meta.state import MarketState
from .cycle import apply_realized, run_cycle
from .execution import dispatch_intents, generate_intents

_ACCEPTED_FILL = frozenset({"APPLIED", "SNAPSHOT_RECONCILED"})

@dataclass
class PaperStepReport:
    trade_date: int
    action: str
    rule_id: str
    permits_new_risk: bool
    intents_generated: int
    intents_submitted: int
    intents_rejected: int
    filled_orders: int
    starting_nav: int
    baseline_after: int
    model_after: int
    ensemble_contribution: float
    blocked: bool
    note: str = ""
    rejection_reasons: list = field(default_factory=list)
    decision_as_of: str = ""
    execution_as_of: str = ""
    execution_price_source: str = "session_marks"
    predictive_status: str = "not_requested"

    def as_dict(self) -> dict:
        return {
            "trade_date": self.trade_date, "action": self.action,
            "rule_id": self.rule_id, "permits_new_risk": self.permits_new_risk,
            "intents_generated": self.intents_generated,
            "intents_submitted": self.intents_submitted,
            "intents_rejected": self.intents_rejected,
            "filled_orders": self.filled_orders,
            "starting_nav": self.starting_nav,
            "baseline_after": self.baseline_after,
            "model_after": self.model_after,
            "ensemble_contribution": self.ensemble_contribution,
            "blocked": self.blocked, "note": self.note,
            "rejection_reasons": list(self.rejection_reasons),
            "decision_as_of": self.decision_as_of,
            "execution_as_of": self.execution_as_of,
            "execution_price_source": self.execution_price_source,
            "predictive_status": self.predictive_status,
        }

@dataclass
class PaperSessionReport:
    step: PaperStepReport
    contributions: dict
    attributed: list
    pending: list = field(default_factory=list)
    matured: list = field(default_factory=list)
    adaptive_updated: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"step": self.step.as_dict(),
                "contributions": dict(self.contributions),
                "attributed": list(self.attributed),
                "pending": list(self.pending),
                "matured": copy.deepcopy(self.matured),
                "adaptive_updated": list(self.adaptive_updated)}

def _cash_equivalent(ledger) -> int:
    return ledger.state.cash_settled + ledger.state.receivable_total()

def _book_state(ledger) -> dict:
    return {"cash_cents": int(ledger.state.cash_settled),
            "positions": {s: int(q) for s, q in ledger.state.positions.items()},
            "receivables": [[int(d), int(a)] for d, a in ledger.state.receivables]}

def _capture_start(sx) -> dict:
    ledger = sx["ledger"]
    return {"cash_settled": ledger.state.cash_settled,
            "positions": dict(ledger.state.positions),
            "marks": dict(ledger.state.marks),
            "receivables": tuple(ledger.state.receivables),
            "peak_nav": ledger.state.peak_nav,
            "trade_date": ledger.state.trade_date,
            "mark_wall": ledger.state.mark_wall,
            "last_settled_session": ledger.last_settled_session}

def _clean_start(ledger) -> bool:
    return not ledger.working_active() and not any(
        v != 0 for v in ledger.reserved.values())

def _advance_session(sx, new_trade_date: int, new_mark_wall: int,
                     new_marks: Mapping[str, int]) -> None:
    ledger, gw, clock = sx["ledger"], sx["gw"], sx["clock"]
    with sx["lock"]:
        if clock.wall < ledger.state.mark_wall:
            clock.advance_wall(ledger.state.mark_wall - clock.wall)

        if ledger.state.trade_date == new_trade_date:
            if (ledger.state.mark_wall != new_mark_wall
                    or dict(ledger.state.marks) != dict(new_marks)):
                raise ValueError("SESSION_CONFLICT")
            return

        if new_trade_date <= ledger.state.trade_date:
            raise ValueError("SESSION_REGRESSION_OR_STASIS")
        if new_mark_wall < ledger.state.mark_wall:
            raise ValueError("MARK_WALL_REGRESSION")

        if clock.wall < new_mark_wall:
            clock.advance_wall(new_mark_wall - clock.wall)
        ledger.advance_session(new_trade_date, new_mark_wall, dict(new_marks))
        gw.log.append("SESSION_ADVANCE",
                      {"trade_date": new_trade_date, "mark_wall": new_mark_wall},
                      clock.next())
        gw._persist()

def run_paper_step(
    sx: Mapping,
    market_state: MarketState,
    trackers: Mapping,
    forecasts: Mapping,
    *,
    new_trade_date: int,
    new_mark_wall: int,
    new_marks: Mapping[str, int],
    allocator: Callable,
    min_trade_bps: int = 10,
    cost_bps: int = 10,
    attribution: Optional[Callable[[float], Mapping[str, float]]] = None,
    outcome_queue: Optional[MaturityQueue] = None,
    execution_as_of: Optional[str] = None,
    execution_price_source: str = "session_marks",
) -> PaperStepReport:
    """Execute one paper step without changing the fill model.

    execution_as_of is the timestamp of the price actually used for marks and
    fills; it defaults to market_state.as_of only for legacy callers.
    attribution is the legacy immediate callback and is ignored when
    outcome_queue is supplied.
    """
    ledger, gw, venue = sx["ledger"], sx["gw"], sx["venue"]
    instruments = sx["instruments"]

    if not isinstance(execution_price_source, str) or not execution_price_source:
        raise ValueError("execution_price_source must be a non-empty string")

    resolved_execution_as_of = (market_state.as_of if execution_as_of is None
                                else execution_as_of)
    if not isinstance(resolved_execution_as_of, str) or not resolved_execution_as_of:
        raise ValueError("execution_as_of must be a non-empty ISO timestamp")

    if gw._divergence_latched:
        nav = ledger.state.nav()
        return PaperStepReport(
            trade_date=new_trade_date, action="latch_freeze",
            rule_id="R1_EXECUTION_DIVERGENT", permits_new_risk=False,
            intents_generated=0, intents_submitted=0, intents_rejected=0,
            filled_orders=0, starting_nav=nav, baseline_after=nav,
            model_after=nav, ensemble_contribution=0.0, blocked=True,
            note="Divergence latched; no new risk, no learning.",
            decision_as_of=market_state.as_of,
            execution_as_of=resolved_execution_as_of,
            execution_price_source=execution_price_source,
            predictive_status="blocked",
        )

    starting_positions = dict(ledger.state.positions)
    starting_cash = _cash_equivalent(ledger)
    starting_nav = ledger.state.nav()
    if starting_nav <= 0:
        raise ValueError("starting NAV must be positive")

    for sym, qty in starting_positions.items():
        if qty and sym not in new_marks:
            raise ValueError(f"new_marks missing held symbol {sym}")
    if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0
           for v in new_marks.values()):
        raise ValueError("new_marks must be positive integer cents")

    baseline_after = starting_cash + sum(
        qty * new_marks[sym] for sym, qty in starting_positions.items() if qty)

    _advance_session(sx, new_trade_date, new_mark_wall, new_marks)
    rec = run_cycle(market_state, trackers, forecasts=forecasts, allocator=allocator)

    generated = submitted = rejected = filled = 0
    reasons: list = []
    note = rec.note

    if rec.allocation is not None and rec.permits_new_risk:
        intents, skipped = generate_intents(
            rec.allocation, ledger, dict(new_marks), instruments,
            min_trade_bps=min_trade_bps, cost_bps=cost_bps)
        generated = len(intents)
        report = dispatch_intents(
            intents, sx["kernel"], gw, ledger, sx["flags"], sx["clock"],
            watchdog_stop=False, skipped_dust_trades=skipped)
        submitted = report.intents_submitted
        rejected = report.intents_rejected
        reasons = list(report.rejection_reasons)

        # Real paper venues report fills through poll_fills(); the mock venue
        # retains its deterministic incremental fill helper for unit tests.
        if hasattr(venue, "poll_fills"):
            for ev in venue.poll_fills():
                outcome = gw.process(ev)
                if outcome in _ACCEPTED_FILL:
                    filled += 1
                else:
                    note = f"fill processing outcome: {outcome}"
                    break
            # Reconcile broker connectivity even when no fills occurred, so an
            # incomplete snapshot fail-closes the gateway rather than silently
            # leaving it connected. Mock path below is unchanged.
            gw._reconcile_snapshot()
        else:
            snap = venue.snapshot() or {}
            venue_orders = snap.get("orders", {})
            for o in list(ledger.state.working):
                if o.terminal or o.remaining <= 0:
                    continue
                vo = venue_orders.get(o.order_id)
                if vo is None or vo["cum_qty"] >= o.qty:
                    continue
                ev = venue.fill(o.order_id, o.remaining, price=o.price)
                outcome = gw.process(ev)
                if outcome in _ACCEPTED_FILL:
                    filled += 1
                else:
                    note = f"fill processing outcome: {outcome}"
                    break

    model_after = ledger.state.nav()
    immediate_contribution = (model_after - baseline_after) / starting_nav

    if gw._divergence_latched:
        return PaperStepReport(
            trade_date=new_trade_date, action=rec.action, rule_id=rec.rule_id,
            permits_new_risk=rec.permits_new_risk, intents_generated=generated,
            intents_submitted=submitted, intents_rejected=rejected,
            filled_orders=filled, starting_nav=starting_nav,
            baseline_after=baseline_after, model_after=model_after,
            ensemble_contribution=0.0, blocked=True,
            note="Divergence latched during step; contribution not learned.",
            rejection_reasons=reasons,
            decision_as_of=market_state.as_of,
            execution_as_of=resolved_execution_as_of,
            execution_price_source=execution_price_source,
            predictive_status="blocked",
        )

    predictive_status = "not_requested"
    if outcome_queue is not None:
        predictive_status = "deferred_to_paired_lifecycle"
    elif attribution is not None:
        apply_realized(trackers, dict(attribution(immediate_contribution)))
        predictive_status = "legacy_immediate_callback"

    return PaperStepReport(
        trade_date=new_trade_date, action=rec.action, rule_id=rec.rule_id,
        permits_new_risk=rec.permits_new_risk, intents_generated=generated,
        intents_submitted=submitted, intents_rejected=rejected,
        filled_orders=filled, starting_nav=starting_nav,
        baseline_after=baseline_after, model_after=model_after,
        ensemble_contribution=immediate_contribution, blocked=False,
        note=note, rejection_reasons=reasons,
        decision_as_of=market_state.as_of,
        execution_as_of=resolved_execution_as_of,
        execution_price_source=execution_price_source,
        predictive_status=predictive_status,
    )

def _shadow_system(real_sx, start: Mapping, tmpdir: str):
    """Isolated counterfactual bound to the REAL mandate/universe.

    Builds with the real instruments/marks/allowlist/product classes; shares the
    real cfg object read-only on every holder; binds the shadow ledger to the
    real mandate version/digest via propagate_config. The shadow owns its
    ledger/gateway/venue/workdir; real_sx is never mutated.
    """
    from ..system import build as _build
    real_cfg = real_sx["cfg"]
    sx = _build(
        tmpdir, cash=start["cash_settled"], positions=dict(start["positions"]),
        marks=dict(start["marks"]), trade_date=start["trade_date"],
        mark_wall=start["mark_wall"], instruments=real_sx["instruments"],
        scenarios=real_sx["scenarios"], allowlist=real_cfg.mandate.allowlist,
        product_classes=real_cfg.mandate.product_classes)
    sx["cfg"] = real_cfg
    sx["instruments"] = real_sx["instruments"]
    sx["scenarios"] = real_sx["scenarios"]
    for comp in ("kernel", "gw"):
        sx[comp].cfg = real_cfg
        sx[comp].instruments = real_sx["instruments"]
        sx[comp].scenarios = real_sx["scenarios"]
    sx["ledger"].propagate_config(real_cfg.mandate.version, real_cfg.mandate.digest())
    sx["ledger"].state.receivables = tuple(start["receivables"])
    sx["ledger"].state.peak_nav = start["peak_nav"]
    sx["ledger"].last_settled_session = start.get("last_settled_session", -1)
    sx["ledger"].persist()
    return sx

def _observation_id(model_id, decision_as_of, fill_trade_date, horizon_days) -> str:
    payload = json.dumps({"model_id": model_id, "decision_as_of": decision_as_of,
                          "fill_trade_date": fill_trade_date,
                          "horizon_days": horizon_days},
                         sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

def _apply_matured(trackers: Mapping, matured: list, *,
                   adaptive=None, model_family_map: Optional[Mapping] = None,
                   adaptive_as_of: Optional[str] = None) -> tuple[list, list]:
    """Update trackers from matured records; optionally update adaptive stats.

    Adaptive learning uses ONLY matured records, the persisted prediction-time
    regime, and the stable observation id for deduplication. It never grants
    authority. Returns (tracker_updated, adaptive_updated).
    """
    updated = []
    adaptive_updated = []
    for rec in matured:
        tracker = trackers.get(rec["model_id"])
        if tracker is not None:
            tracker.update(rec["value"], horizon_days=rec["horizon_days"])
            updated.append(rec["model_id"])
        if adaptive is not None and model_family_map:
            family = model_family_map.get(rec["model_id"])
            if family is not None:
                accepted = adaptive.update_from_observation(
                    regime=rec.get("prediction_regime", "unknown"),
                    family=family,
                    value=rec["value"],
                    as_of=adaptive_as_of,
                    observation_id=rec["obs_id"],
                )
                if accepted:
                    adaptive_updated.append(rec["model_id"])
    return updated, adaptive_updated

def _legacy_loo(sx, start, market_state, trackers, forecasts, step, *,
                new_trade_date, new_mark_wall, new_marks, allocator,
                min_trade_bps, cost_bps, execution_as_of, execution_price_source) -> dict:
    contributions: dict = {}
    active = [name for name, t in trackers.items()
              if getattr(t, "eligible", False) and getattr(t, "horizon_days", 1) == 1]
    for m in active:
        without = {k: t for k, t in trackers.items() if k != m}
        tmp = tempfile.mkdtemp(prefix="quant_shadow_")
        try:
            shadow = _shadow_system(sx, start, tmp)
            sh = run_paper_step(
                shadow, market_state, without, forecasts,
                new_trade_date=new_trade_date, new_mark_wall=new_mark_wall,
                new_marks=new_marks, allocator=allocator,
                min_trade_bps=min_trade_bps, cost_bps=cost_bps,
                execution_as_of=execution_as_of,
                execution_price_source=execution_price_source)
            if not sh.blocked:
                contributions[m] = (step.model_after - sh.model_after) / step.starting_nav
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return contributions

def run_paper_session(sx, market_state, trackers, forecasts, *, new_trade_date,
                      new_mark_wall, new_marks, allocator, min_trade_bps=10,
                      cost_bps=10, attribute=True,
                      outcome_queue: Optional[MaturityQueue] = None,
                      outcome_store_path: Optional[str] = None,
                      execution_as_of: Optional[str] = None,
                      execution_price_source: str = "session_marks",
                      adaptive=None,
                      model_family_map: Optional[Mapping] = None,
                      adaptive_as_of: Optional[str] = None):
    """Run one paper session; optionally record delayed paired outcomes.

    With outcome_queue, each active model is compared against a book rebuilt
    from the identical pre-decision state. Both post-execution books are stored
    as pending; only matured records update trackers. outcome_store_path is
    required with outcome_queue so pending records survive restart.

    The queue receives the caller's execution_as_of verbatim. When the caller
    supplies none, the queue stores None rather than inventing an execution
    time from the decision cutoff.

    Batch 1: pending records persist the prediction-time regime
    (market_state.regime). When adaptive + model_family_map are supplied, only
    matured records update adaptive statistics under that persisted regime.

    Maturity timing fix: outcomes maturing at this session are computed here
    but applied to trackers/adaptive AFTER run_paper_step, so they influence
    only the NEXT decision, never the current one whose execution uses the
    same close.

    Evidence-validity fix: a pair in which NEITHER book produced a confirmed
    fill is skipped. No observation is created, so the observation count can
    never be inflated by sessions with no traded evidence.
    """
    if outcome_queue is not None and outcome_store_path is None:
        raise ValueError("outcome_store_path is required with outcome_queue")

    ledger = sx["ledger"]
    start = _capture_start(sx)
    prediction_regime = getattr(getattr(market_state, "regime", None), "value", "unknown")

    # Compute maturation now, but DEFER applying it until after the step.
    if outcome_queue is not None:
        matured_before = outcome_queue.mature(new_trade_date, new_marks)
        if matured_before:
            outcome_queue.save(outcome_store_path)
    else:
        matured_before = []

    step = run_paper_step(
        sx, market_state, trackers, forecasts, new_trade_date=new_trade_date,
        new_mark_wall=new_mark_wall, new_marks=new_marks, allocator=allocator,
        min_trade_bps=min_trade_bps, cost_bps=cost_bps,
        outcome_queue=outcome_queue, execution_as_of=execution_as_of,
        execution_price_source=execution_price_source)

    # Apply matured outcomes AFTER the current decision (next-session effect).
    attributed, adaptive_updated = _apply_matured(
        trackers, matured_before, adaptive=adaptive,
        model_family_map=model_family_map, adaptive_as_of=adaptive_as_of)

    contributions: dict = {}
    pending: list = []

    if not attribute or step.blocked or step.starting_nav <= 0:
        return PaperSessionReport(step=step, contributions=contributions,
                                  attributed=attributed, pending=pending,
                                  matured=matured_before,
                                  adaptive_updated=adaptive_updated)

    if outcome_queue is None:
        contributions = _legacy_loo(
            sx, start, market_state, trackers, forecasts, step,
            new_trade_date=new_trade_date, new_mark_wall=new_mark_wall,
            new_marks=new_marks, allocator=allocator,
            min_trade_bps=min_trade_bps, cost_bps=cost_bps,
            execution_as_of=execution_as_of,
            execution_price_source=execution_price_source)
        if contributions:
            apply_realized(trackers, contributions, horizon_days=1)
            attributed.extend(contributions)
        return PaperSessionReport(step=step, contributions=contributions,
                                  attributed=attributed,
                                  adaptive_updated=adaptive_updated)

    if not _clean_start(ledger):
        step.predictive_status = "invalid_active_working_state"
        return PaperSessionReport(step=step, contributions={},
                                  attributed=attributed, matured=matured_before,
                                  adaptive_updated=adaptive_updated)

    active = [name for name, t in trackers.items() if getattr(t, "eligible", False)]

    for model_id in active:
        horizon_days = getattr(trackers[model_id], "horizon_days", 1)
        obs_id = _observation_id(model_id, market_state.as_of,
                                 new_trade_date, horizon_days)
        if outcome_queue.get(obs_id) is not None:
            continue
        without = {k: v for k, v in trackers.items() if k != model_id}
        tmp = tempfile.mkdtemp(prefix="quant_shadow_")
        try:
            shadow = _shadow_system(sx, start, tmp)
            sh = run_paper_step(
                shadow, market_state, without, forecasts,
                new_trade_date=new_trade_date, new_mark_wall=new_mark_wall,
                new_marks=new_marks, allocator=allocator,
                min_trade_bps=min_trade_bps, cost_bps=cost_bps,
                outcome_queue=outcome_queue, execution_as_of=execution_as_of,
                execution_price_source=execution_price_source)
            if sh.blocked:
                continue
            # EVIDENCE VALIDITY: an empty pair carries no execution information.
            # Neither book filled -> no observation may be created.
            if step.filled_orders == 0 and sh.filled_orders == 0:
                continue
            recorded = outcome_queue.record_pending(
                obs_id=obs_id, model_id=model_id,
                decision_as_of=market_state.as_of,
                execution_as_of=execution_as_of,
                fill_trade_date=new_trade_date, horizon_days=horizon_days,
                with_book=_book_state(ledger),
                without_book=_book_state(shadow["ledger"]),
                starting_nav_cents=step.starting_nav,
                entry_marks=dict(new_marks),
                price_source=execution_price_source,
                prediction_regime=prediction_regime)
            if recorded:
                pending.append(obs_id)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    if pending:
        outcome_queue.save(outcome_store_path)
        step.predictive_status = "pending"
    elif not matured_before:
        step.predictive_status = "no_eligible_paired_outcome"

    return PaperSessionReport(step=step, contributions=contributions,
                              attributed=attributed, pending=pending,
                              matured=matured_before,
                              adaptive_updated=adaptive_updated)

def run_paper_sessions(sx, sessions, trackers, *, allocator, min_trade_bps=10,
                       cost_bps=10, attribute=True,
                       outcome_queue: Optional[MaturityQueue] = None,
                       outcome_store_path: Optional[str] = None,
                       execution_price_source: str = "session_marks",
                       adaptive=None, model_family_map: Optional[Mapping] = None):
    reports = []
    for (market_state, forecasts, date, wall, marks) in sessions:
        rep = run_paper_session(
            sx, market_state, trackers, forecasts, new_trade_date=date,
            new_mark_wall=wall, new_marks=marks, allocator=allocator,
            min_trade_bps=min_trade_bps, cost_bps=cost_bps, attribute=attribute,
            outcome_queue=outcome_queue, outcome_store_path=outcome_store_path,
            execution_price_source=execution_price_source,
            adaptive=adaptive, model_family_map=model_family_map)
        reports.append(rep)
        if rep.step.blocked:
            break
    return reports
