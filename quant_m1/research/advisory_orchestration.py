"""Provider-neutral advisory orchestration with manual context (Mission 6, I1/I2/I4).

Composes the EXISTING ai_advisory roles (proposer, adversary, methodologist)
with two additional advisory roles (evidence reviewer, synthesis coordinator),
injecting scoped experience-manual entries as context. All clients are injected
callables (system, user) -> str. No network dependency here; offline-testable.

Hard rules (constitution):
  - AI output is untrusted. It never sets weights, grants execution, promotes
    evidence, or modifies protocols.
  - Proposals become ResearchCandidate objects validated by night_shift, then
    enter the governed ResearchQueue via ai_advisory.submit.
  - No eval/exec of model text. Unknown fields rejected by the schema.
  - Provider failure leaves the deterministic research process functional:
    a failing client yields an empty/error result, never a crash or a fabricated
    candidate.
  - Manual content is advisory context only.

This module grants no authority and routes no orders.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, Optional

from . import ai_advisory
from .experience_manual import ExperienceManual
from .night_shift import ResearchCandidate, ResearchQueue

Client = Callable[[str, str], str]


def _manual_context(manual: Optional[ExperienceManual], *,
                    regime: Optional[str], family: Optional[str],
                    max_entries: int = 8) -> str:
    """Render scoped manual entries as advisory context text. Never authority."""
    if manual is None:
        return ""
    entries = manual.retrieve(regime=regime, family=family)[:max_entries]
    if not entries:
        return ""
    lines = ["Relevant curated research experience (ADVISORY CONTEXT ONLY):"]
    for e in entries:
        lines.append(
            f"- [{e.evidence_class}] {e.applicable_regime}/{e.applicable_family}: "
            f"{e.observation} | interpretation: {e.interpretation} | "
            f"limitations: {e.known_limitations} | fails when: {e.failure_conditions}"
        )
    return "\n".join(lines)


@dataclass
class OrchestrationResult:
    candidates: list
    errors: list
    reviews: list
    methodologist: dict
    synthesis: dict
    provider_failures: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "candidates": [c.to_dict() for c in self.candidates],
            "errors": list(self.errors),
            "reviews": list(self.reviews),
            "methodologist": self.methodologist,
            "synthesis": self.synthesis,
            "provider_failures": list(self.provider_failures),
            "grants_authority": False,
        }


def evidence_review(
    client: Client,
    candidate: ResearchCandidate,
    *,
    model: str = "unspecified",
    audit_path: Optional[str] = None,
) -> dict:
    """Advisory evidence review: assess provenance/quality. Never promotes.

    A malformed/failing response yields a conservative review_unavailable flag.
    """
    system = (
        "You are a quant evidence reviewer. Assess the cited evidence for "
        "provenance quality, point-in-time correctness, and whether it genuinely "
        "supports the hypothesis. Return ONLY a JSON object with boolean flags "
        "and a 'notes' string. Do NOT promote or approve anything."
    )
    user = json.dumps(candidate.to_dict(), sort_keys=True)
    try:
        raw = client(system, user)
    except Exception as exc:
        return {"review_available": False, "notes": f"provider_failure:{type(exc).__name__}"}
    ai_advisory._audit(audit_path, {"role": "evidence_reviewer", "model": model,
                                    "system": system, "user": user, "response": raw})
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return {"review_available": True, **parsed}
    except (json.JSONDecodeError, TypeError):
        pass
    return {"review_available": False, "notes": "review_unavailable"}


def synthesize(
    client: Client,
    candidates: list,
    reviews: list,
    *,
    model: str = "unspecified",
    audit_path: Optional[str] = None,
) -> dict:
    """Advisory synthesis: summarize themes/contradictions. No decisions.

    Returns a JSON object with a 'summary' string and 'open_questions' array.
    Failing/malformed response yields an empty conservative summary.
    """
    system = (
        "You are a research synthesis coordinator. Summarize themes and "
        "contradictions across the proposals and reviews. Return ONLY a JSON "
        "object with a 'summary' string and an 'open_questions' array of strings. "
        "Do NOT select, promote, or allocate anything."
    )
    payload = {
        "candidates": [c.to_dict() for c in candidates],
        "reviews": reviews,
    }
    user = json.dumps(payload, sort_keys=True)
    try:
        raw = client(system, user)
    except Exception as exc:
        return {"summary": "", "open_questions": [],
                "provider_failure": type(exc).__name__}
    ai_advisory._audit(audit_path, {"role": "synthesis", "model": model,
                                    "system": system, "user": user, "response": raw})
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and isinstance(parsed.get("summary"), str):
            return parsed
    except (json.JSONDecodeError, TypeError):
        pass
    return {"summary": "", "open_questions": []}


def run_advisory_cycle(
    client: Client,
    base_context: str,
    *,
    manual: Optional[ExperienceManual] = None,
    regime: Optional[str] = None,
    family: Optional[str] = None,
    model: str = "unspecified",
    max_candidates: int = 5,
    audit_path: Optional[str] = None,
    protocol_summary: str = "",
) -> OrchestrationResult:
    """One advisory cycle: propose -> adversarial + evidence review -> synthesize.

    Provider failure at any stage is captured, never fatal. The deterministic
    research process remains functional. Nothing here submits to the queue;
    call submit_validated() separately (owner-governed).
    """
    failures: list[str] = []
    context = base_context
    mc = _manual_context(manual, regime=regime, family=family)
    if mc:
        context = f"{base_context}\n\n{mc}"

    # Propose (existing role). Capture provider failure.
    try:
        prop = ai_advisory.propose(client, context, model=model,
                                   max_candidates=max_candidates, audit_path=audit_path)
        candidates, errors = prop.candidates, prop.errors
    except Exception as exc:
        failures.append(f"proposer:{type(exc).__name__}")
        candidates, errors = [], [f"proposer_provider_failure:{type(exc).__name__}"]

    # Adversarial + evidence review per candidate.
    reviews = []
    for cand in candidates:
        try:
            adv = ai_advisory.adversarial_review(client, cand, model=model, audit_path=audit_path)
        except Exception as exc:
            adv = {"review_available": False, "notes": f"provider_failure:{type(exc).__name__}"}
            failures.append(f"adversary:{type(exc).__name__}")
        ev = evidence_review(client, cand, model=model, audit_path=audit_path)
        if not ev.get("review_available", False):
            failures.append("evidence_reviewer:unavailable")
        reviews.append({"candidate_id": cand.candidate_id, "adversarial": adv, "evidence": ev})

    # Methodologist (existing role).
    try:
        meth = ai_advisory.methodologist_suggestions(client, protocol_summary or context,
                                                     model=model, audit_path=audit_path)
    except Exception as exc:
        meth = {"suggestions": []}
        failures.append(f"methodologist:{type(exc).__name__}")

    # Synthesis (new role).
    synth = synthesize(client, candidates, reviews, model=model, audit_path=audit_path)
    if synth.get("provider_failure"):
        failures.append(f"synthesis:{synth['provider_failure']}")

    return OrchestrationResult(candidates, errors, reviews, meth, synth, failures)


def submit_validated(queue: ResearchQueue, result: OrchestrationResult, *, now_utc: str) -> dict:
    """Add validated candidates to the governed queue (re-validates). Owner step."""
    adapted = ai_advisory.AdvisoryResult(result.candidates, result.errors, [])
    return ai_advisory.submit(queue, adapted, now_utc=now_utc)
