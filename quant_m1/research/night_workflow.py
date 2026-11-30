"""Deterministic night-shift research workflow runner (Mission 6, I5).

Sequences the complete workflow using EXISTING components:
  1. Detect market close via exchange calendar (CalendarSessionSchedule).
  2. Load new verified data (caller-supplied PricePanel; provenance checked).
  3. Check data provenance and freshness.
  4. Restore previous research state (ResearchQueue reload + verify).
  5. Retrieve relevant manual entries (ExperienceManual scoped retrieval).
  6. Generate hypotheses (advisory_orchestration.run_advisory_cycle).
  7. Run adversarial review (within the advisory cycle).
  8. Convert accepted ideas into structured candidates (schema-validated).
  9. Pre-register experiments (caller-supplied prereg callable; gated).
 10. Run only experiments whose data requirements are satisfied (caller fn).
 11. Store reproducible outputs and manifests (append-only report).
 12. Revalidate relevant data before next session (morning screen).
 13. Produce a human-readable research report.

This module does NOT call LLMs/vendors directly (injected client/callables),
does not estimate expected returns, create weights/orders, or promote strategies.
Provider failure is safe. A queue pass is NOT alpha evidence or authority.

The existing PaperDaemon handles paper EXECUTION sessions; this runner handles
the RESEARCH intake workflow. They are distinct and complementary.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Optional

from .advisory_orchestration import run_advisory_cycle, submit_validated
from .experience_manual import ExperienceManual
from .night_shift import ResearchQueue, CandidateStatus

def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

@dataclass
class WorkflowReport:
    started_at: str
    phase: str
    data_provenance_ok: bool
    queue_verified: bool
    n_manual_entries: int
    n_candidates: int
    n_submitted: int
    n_preregistered: int
    n_experiments_run: int
    morning_screen_status: Optional[str]
    provider_failures: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    halted_reason: Optional[str] = None
    grants_authority: bool = False

    def as_dict(self) -> dict:
        return {
            "started_at": self.started_at,
            "phase": self.phase,
            "data_provenance_ok": self.data_provenance_ok,
            "queue_verified": self.queue_verified,
            "n_manual_entries": self.n_manual_entries,
            "n_candidates": self.n_candidates,
            "n_submitted": self.n_submitted,
            "n_preregistered": self.n_preregistered,
            "n_experiments_run": self.n_experiments_run,
            "morning_screen_status": self.morning_screen_status,
            "provider_failures": list(self.provider_failures),
            "errors": list(self.errors),
            "halted_reason": self.halted_reason,
            "grants_authority": False,
        }

    def to_text(self) -> str:
        lines = [
            "QUANT-M1 NIGHT-SHIFT RESEARCH REPORT (advisory only)",
            f"Started: {self.started_at}  Phase: {self.phase}",
            f"Data provenance OK: {self.data_provenance_ok}",
            f"Queue verified: {self.queue_verified}",
            f"Manual entries retrieved: {self.n_manual_entries}",
            f"Candidates generated: {self.n_candidates}",
            f"Submitted to governed queue: {self.n_submitted}",
            f"Pre-registered: {self.n_preregistered}",
            f"Experiments run (data-satisfied only): {self.n_experiments_run}",
            f"Morning screen: {self.morning_screen_status}",
        ]
        if self.provider_failures:
            lines.append(f"Provider failures (safe): {self.provider_failures}")
        if self.errors:
            lines.append(f"Errors: {self.errors}")
        if self.halted_reason:
            lines.append(f"HALTED: {self.halted_reason}")
        lines.append("No authority granted. No orders. Queue pass is not alpha evidence.")
        return "\n".join(lines)

def _check_provenance(panel) -> tuple[bool, list[str]]:
    """Verify panel provenance/freshness flags. Fail-closed on missing."""
    reasons = []
    if panel is None:
        return False, ["PANEL_MISSING"]
    if getattr(panel, "pit", None) is not True:
        reasons.append("PANEL_NOT_POINT_IN_TIME")
    if not getattr(panel, "source", None):
        reasons.append("PANEL_SOURCE_MISSING")
    if not getattr(panel, "vintage", None):
        reasons.append("PANEL_VINTAGE_MISSING")
    if not getattr(panel, "content_hash", None):
        reasons.append("PANEL_HASH_MISSING")
    return (len(reasons) == 0), reasons

def run_night_workflow(
    *,
    queue_path: str,
    manual_path: str,
    panel,
    client: Callable[[str, str], str],
    now_utc: str,
    commit_sha: str,
    schedule=None,
    regime: Optional[str] = None,
    family: Optional[str] = None,
    base_context: str = "",
    preregister_fn: Optional[Callable] = None,
    experiment_fn: Optional[Callable] = None,
    data_satisfied_fn: Optional[Callable] = None,
    report_path: Optional[str] = None,
    allowed_symbols=None,
) -> WorkflowReport:
    """Run the deterministic research workflow. Advisory-only, fail-closed.

    preregister_fn(candidate) -> bool : owner-governed pre-registration step.
    experiment_fn(candidate) -> result : runs a pre-registered experiment.
    data_satisfied_fn(candidate) -> bool : gates experiments on data capability.
    preregister_fn absent -> pre-registration/experiment steps skipped.
    experiment_fn supplied -> data_satisfied_fn is MANDATORY; if absent the
    experiment is NOT run (fail-closed), never fabricated.
    """
    report = WorkflowReport(
        started_at=now_utc, phase="night_research",
        data_provenance_ok=False, queue_verified=False,
        n_manual_entries=0, n_candidates=0, n_submitted=0,
        n_preregistered=0, n_experiments_run=0, morning_screen_status=None,
    )

    # 1. Phase detection (if schedule supplied).
    if schedule is not None:
        try:
            import pandas as pd
            phase = schedule.phase_at_ts(pd.Timestamp(now_utc))
            report.phase = phase.value
        except Exception as exc:
            report.errors.append(f"schedule:{type(exc).__name__}")

    # 2-3. Data provenance/freshness.
    prov_ok, prov_reasons = _check_provenance(panel)
    report.data_provenance_ok = prov_ok
    if not prov_ok:
        report.errors.extend(prov_reasons)
        report.halted_reason = "DATA_PROVENANCE_FAILED"
        _write_report(report_path, report)
        return report

    # 4. Restore + verify research state.
    try:
        queue = ResearchQueue(queue_path, **({"allowed_symbols": allowed_symbols} if allowed_symbols else {}))
        report.queue_verified = queue.verify()
    except Exception as exc:
        report.errors.append(f"queue_restore:{type(exc).__name__}")
        report.halted_reason = "QUEUE_RESTORE_FAILED"
        _write_report(report_path, report)
        return report
    if not report.queue_verified:
        report.halted_reason = "QUEUE_INTEGRITY_FAILED"
        _write_report(report_path, report)
        return report

    # 5. Manual retrieval.
    manual = ExperienceManual(manual_path)
    entries = manual.retrieve(regime=regime, family=family)
    report.n_manual_entries = len(entries)

    # 6-8. Advisory cycle (propose + adversarial + evidence + synthesis).
    adv = run_advisory_cycle(client, base_context, manual=manual,
                             regime=regime, family=family)
    report.n_candidates = len(adv.candidates)
    report.provider_failures = list(adv.provider_failures)
    report.errors.extend(adv.errors)

    # Submit validated candidates to governed queue.
    sub = submit_validated(queue, adv, now_utc=now_utc)
    report.n_submitted = sub.get("added", 0)

    # 9-10. Pre-register + run only data-satisfied experiments.
    for cand in adv.candidates:
        if preregister_fn is None:
            continue
        try:
            if not preregister_fn(cand):
                continue
            report.n_preregistered += 1
        except Exception as exc:
            report.errors.append(f"preregister:{cand.candidate_id}:{type(exc).__name__}")
            continue
        if experiment_fn is not None:
            # Data gate is MANDATORY whenever an experiment runner is supplied.
            if data_satisfied_fn is None:
                report.errors.append(f"data_gate_missing:{cand.candidate_id}")
                continue
            try:
                if not data_satisfied_fn(cand):
                    continue
            except Exception as exc:
                report.errors.append(f"data_gate:{cand.candidate_id}:{type(exc).__name__}")
                continue
            try:
                experiment_fn(cand)
                report.n_experiments_run += 1
            except Exception as exc:
                report.errors.append(f"experiment:{cand.candidate_id}:{type(exc).__name__}")

    # 12. Morning revalidation of submitted candidates.
    statuses = []
    for cand in adv.candidates:
        try:
            res = queue.screen_morning(cand.candidate_id, panel,
                                       commit_sha=commit_sha, now_utc=now_utc)
            statuses.append(res.status.value)
        except Exception as exc:
            report.errors.append(f"morning_screen:{cand.candidate_id}:{type(exc).__name__}")
    report.morning_screen_status = ",".join(statuses) if statuses else None

    # 11/13. Store report.
    _write_report(report_path, report)
    return report

def _write_report(path: Optional[str], report: WorkflowReport) -> None:
    if not path:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(report.as_dict(), sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())
