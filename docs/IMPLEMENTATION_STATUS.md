# QUANT-M1 — Implementation Status (HOR-MSA Directive)

**Document type:** Additive implementation record. Does NOT supersede `RESULTS.md`
(frozen research memo pinned to commit `acd7fa4`, 2026-11-27) or
`docs/DEFECT_REGISTER.md`. Those remain the authoritative historical research
and defect records. This document records the engineering implementation of the
HOR-MSA directive (Batches 0–6) only.

**Status:** PAPER / RESEARCH ONLY. NO TRADEABLE EDGE DEMONSTRATED. NO LIVE CAPITAL.

---

## 1. Scope and Constitution

This record covers the engineering implementation of the HOR-MSA architecture
directive. The following constitutional invariants were preserved throughout
and are verified by the test suite:

- **Paper-only.** No live real-money execution, no production deployment, no
  margin, no leverage, no short positions. The Alpaca adapter remains
  structurally restricted to the paper endpoint (`paper=True` hardcoded).
- **Independent Risk Kernel.** The deterministic Risk Kernel remains the final
  authority. No strategy, optimizer, adaptive system, meta-model, exploration
  sleeve, or AI agent overrides a risk rejection, authorizes an order directly,
  modifies settlement state, bypasses broker reconciliation, or clears a
  divergence latch. Every new component reports `grants_authority=False`.
- **Causal data integrity.** Decisions use information available before the
  decision timestamp. Missing information remains UNKNOWN (None), never
  fabricated as zero. Future-data perturbation tests prove earlier decisions do
  not change.
- **Frozen research integrity.** Frozen evidence, trials, protocols, Batch A/E
  parameters, and data manifests were not modified. Phase 2 null-suite remains
  independently reproducible and DISABLED pending owner activation.
- **Preserve existing behavior.** New capabilities were added as additive
  layers. Legacy paths (`run_cycle`, `cost_aware_allocator`, `solve_allocation`,
  `MarketState`, `SettlementBook`, `ResearchQueue`, `PaperDaemon`) remain intact.

---

## 2. Batch Summary

| Batch | Scope | Result |
|---|---|---|
| 0 | Execution repair: Alpaca cumulative-fill accounting, complete-or-None broker snapshots, broker-confirmed cancellation; survivor UTC filter; maturity fixture chronology | Landed |
| 1 | Adaptive meta-system: seen-observation dedup persistence, prediction-time regime persistence, functional `adaptive_blend`, matured-only learning | Landed |
| 2 | Causal market state + strategy registry + evidence framework: data-capability tiers, immutable contracts, fail-closed registry, A/B/C/D evidence state machine, causal `MarketStateVector` | Landed |
| 3 | Hierarchical capital allocation: reserve cash buckets, PSD-safe stress covariance, Core/Tactical/Reserve allocator, rotation engine, dynamic exits, execution-compatible composition | Landed |
| 4 | Phase 1 strategies T1–T4 implemented and registered (Category B), honestly data-gated | Landed |
| 5 | Research intelligence: versioned experience manual, provider-neutral advisory orchestration (5 roles), night-shift workflow runner | Landed |
| 6 | Phase 2 infrastructure: bi-temporal event schema, dedup/staleness/conflict gates, disabled T5/T6 contracts, Phase 2 data-capability interfaces | Landed |

---

## 3. Module Map (new/changed)

### Batch 0 — Execution repair
- `quant_m1/venue_adapters/alpaca_paper.py` — cumulative-notional deltas
  (difference of cumulative notionals, not delta_qty × latest avg);
  complete-or-None snapshots; broker-confirmed cancel lifecycle; unknown
  statuses fail closed; transient failure recoverable.
- `quant_m1/orchestrator/paper_loop.py` — real-venue path uses `poll_fills()`
  and reconciles connectivity even on zero-fill polls; prediction-time regime
  persisted; optional adaptive learning from matured records only.
- `scripts/run_simulation.py` — `_survivors_before` normalizes both sides to
  UTC, strict `<` preserved; functional `adaptive_blend`.
- `quant_m1/meta/maturity.py` — optional `prediction_regime` (default unknown).
- Tests: `test_alpaca_paper_venue.py`, `test_mission08_maturity.py`,
  `test_batch1_adaptive_maturity.py`.

### Batch 1 — Adaptive meta-system
- `quant_m1/meta/adaptive.py` — `_seen_obs` persisted/restored; duplicate
  observation rejected across restart; corrupt/future-dated state rejected.
- `quant_m1/meta/maturity.py` — `prediction_regime` field.
- `scripts/run_simulation.py` — `adaptive_blend` validated [0,1], blends
  survivor-selected and adaptive family weights; persists adaptive state only
  on validated matured updates.

### Batch 2 — State, registry, evidence
- `quant_m1/data/capabilities.py` — DataTier 0–4; fail-closed capability flags;
  close-only non-PIT panel classified Tier 0.
- `quant_m1/strategies/contracts.py` — immutable versioned StrategyContract.
- `quant_m1/strategies/registry.py` — unique keys, fail-closed availability
  (data tier + required fields + activation + veto), Category C/D ordinary
  tactical eligibility.
- `quant_m1/research/evidence_state.py` — A/B/C/D classification; integrity
  failures force A; bounded configurable evidence shrinkage; no universal t>3.
- `quant_m1/meta/state.py` — original MarketState preserved verbatim; appended
  causal MarketStateVector + feature helpers (UNKNOWN preserved, timestamps
  validated ≤ as_of).
- Tests: `test_batch2_capabilities.py`, `test_batch2_registry.py`,
  `test_batch2_evidence_state.py`, `test_batch2_state_vector.py`.

### Batch 3 — Hierarchical allocation
- `quant_m1/portfolio/reserve.py` — four mutually exclusive integer-cent cash
  buckets; exact conservation; floor never spendable; bridge disabled by
  default, settled-only draws, duration limit, replenishment priority.
- `quant_m1/portfolio/stress.py` — PSD-safe stress covariance (constant-corr
  blend + eigenvalue floor; never elementwise max(rho,0.70)).
- `quant_m1/portfolio/hierarchical.py` — Core/Tactical/Reserve; no forced
  tactical %; only C/D eligible; positive net utility required; single netted
  target; wraps cost_aware_allocator.
- `quant_m1/portfolio/rotation.py` — settlement-aware Core→Tactical trimming;
  retention-utility ranking (not pro-rata); hysteresis; T+1 deferral;
  insufficient-Core reported fail-closed.
- `quant_m1/portfolio/exits.py` — V_hold vs V_exit; thesis invalidation, risk
  breach, trailing stop, hard horizon, rotation; close-only limitation flagged.
- `quant_m1/orchestrator/hierarchical_cycle.py` — AllocationResult-compatible
  composition consumed by existing generate_intents/dispatch_intents.
- Tests: `test_batch3_reserve.py`, `test_batch3_hierarchical.py`,
  `test_batch3_rotation.py`, `test_batch3_exits.py`,
  `test_batch3_hierarchical_cycle.py`.

### Batch 4 — Phase 1 strategies
- `quant_m1/strategies/phase1/{base,t1_rotation,t2_breakout,t3_reversal,t4_defensive,registration}.py`
  — causal signals; T2/T3 require Tier 1 (unavailable on Tier 0); all registered
  Category B; named predicates for idempotent registration.
- Tests: `test_batch4_phase1_a.py`, `test_batch4_phase1_b.py`.

### Batch 5 — Research intelligence
- `quant_m1/research/experience_manual.py` — append-only/revision-linked,
  hash-chained, scoped retrieval, contradictions preserved, advisory only.
- `quant_m1/research/advisory_orchestration.py` — proposer/methodologist/
  adversary/evidence-reviewer/synthesis; injected clients; manual context;
  no eval/exec; provider failure safe.
- `quant_m1/research/night_workflow.py` — 13-step workflow sequencing existing
  components; provenance fail-closed; data-gated experiments; morning screen.
- Tests: `test_batch5_experience_manual.py`,
  `test_batch5_advisory_orchestration.py`, `test_batch5_night_workflow.py`.

### Batch 6 — Phase 2 infrastructure
- `quant_m1/research/events.py` — bi-temporal EventRecord (t_pub/t_avail),
  immutable revisions, deterministic dedup window, staleness/conflict gates,
  stale events veto-eligible but not entry-eligible.
- `quant_m1/strategies/phase2/registration.py` — T5 (Tier 2), T6 (Tier 3),
  Category B, unavailable on Tier 0; stale/duplicate news veto.
- `quant_m1/data/phase2_interfaces.py` — fail-closed Tier 2/3 capability builders.
- Tests: `test_batch6_events.py`, `test_batch6_phase2.py`.

---

## 4. Verified Invariants (test-backed)

- No future data changes earlier decisions (causality perturbation tests).
- No order bypasses the Risk Kernel (composition feeds existing dispatch).
- Long-only, gross ≤ 1, no leverage (allocator + hierarchical tests).
- Exact cash conservation; floor never spent; unsettled never spent same-day.
- No fill before broker confirmation; no final cancellation before broker
  confirmation; no duplicate fill accounting (Alpaca lifecycle tests).
- No learning before maturity; no duplicate adaptive observation across restart.
- No Tactical allocation when activation conditions fail; Core unchanged when
  registry empty.
- Unknown liquidity/IV/spread/event-veto fail closed.
- AI advisory only; malicious model text treated as invalid JSON, never executed.
- Frozen evidence/protocols untouched.

---

## 5. Honest Limitations (NOT defects; activation is governance-gated)

1. **Data tier.** The current frozen panel is close-only, non-PIT (Tier 0).
   T2/T3 (Tier 1) and T5/T6 (Tier 2/3) cannot activate on it. No confirmatory
   alpha claim is made. See `docs/PIT_DATA_ACCEPTANCE_SPEC.md` and
   `docs/ROUND_9A_PIT_DATA_READINESS_SPEC.md`.
2. **No earned authority yet.** The simulation runner reports NO AUTHORITY /
   NO TRADES because provisional models have not earned observations through
   validated completed-horizon outcomes. This is correct fail-closed behavior.
3. **Sleeve observation write path gated OFF.** Activation depends on the
   pre-registered null-suite and explicit owner approval (Batch E protocol).
4. **CVaR constraint deferred.** Requires reliable scenario observations;
   fabricating scenarios on close-only data is prohibited.
5. **Components built and tested, not auto-wired into the live decision path.**
   Hierarchical allocation, exits, rotation, and the advisory workflow are
   additive and opt-in. Wiring them into `run_paper_session` and enabling
   provisional exploration is a separate, owner-approved activation step.
6. **Phase 2 promotion/probe infrastructure remains DISABLED** pending the
   frozen v4 3/6 null-suite and owner activation (see RESULTS.md §6 and
   DEFECT_REGISTER.md section F).

---

## 6. Recommended Next Steps (owner-governed)

1. Confirm the CI `tests` workflow is green at the final commit (Actions tab).
2. Acquire genuine PIT data to unlock Tier 1+ strategies; re-run data-capability
   verification before any activation.
3. Pre-register and pass the null-suite for any provisional-exploration
   activation; obtain explicit owner approval before enabling sleeve writes.
4. Wire hierarchical allocation/exits/rotation into the paper session driver
   only after the above gates; keep the Risk Kernel as final authority.
5. Keep `RESULTS.md` and `DEFECT_REGISTER.md` as the historical research/defect
   records; update them only with verified findings at a verified HEAD.

---

## 7. Audit-Fix Record (post-Batch 6 red-team remediation)

An independent red-team audit of the landed architecture identified concrete
defects. Each was verified against HEAD, fixed with a regression test, and the
full suite re-run on a clean clone. Authoritative local result: **1000 passed,
0 failed**. (The GitHub Actions API exhibited cache lag during this period;
the clean-clone local run is the reliable verification. Confirm the CI run at
the final commit in the Actions tab.)

### 7.1 Defects fixed (production code)

| Defect | Fix | Regression test |
|---|---|---|
| Maturity timing: outcomes maturing at the current close were applied to trackers BEFORE `run_cycle`, leaking same-close information into that session's weights | `run_paper_session` now computes maturation pre-step but applies tracker/adaptive updates AFTER `run_paper_step` (next-session effect only) | `test_batch11_audit_fixes.py::TestMaturityTiming` |
| Non-atomic Alpaca snapshot: local positions/cash/orders mutated before all orders validated; a later invalid order left partial mutation | `snapshot()` stages all reads, validates every order, commits only if fully valid; added `math.isfinite(avg_usd)` guard rejecting NaN/inf broker prices | `test_batch11_audit_fixes.py::TestAtomicSnapshot` |
| Tier-0 methodology mismatch: standalone Sharpe instead of Core-counterfactual hurdle; unconditional T1; correlation-only T4; fixed assumed turnover; PBO over cost scenarios | `tier0_falsification.py` now: conditional T1 low-vol-uptrend gate; T4 vol-state trigger; actual-turnover costs; incremental-vs-Core hurdle; PBO over genuine candidates (conditional vs unconditional) | `test_batch11_audit_fixes.py::TestTier0Methodology` |

### 7.2 Supporting additions (additive, no behavior change to legacy path)

- `scripts/freeze_sleeve_protocol.py` — pre-registers H1–H4 in the hash-chained
  `TrialLedger` BEFORE any OOS run; idempotent; records no results; grants no
  authority. Test: `test_batch8_freeze.py`.
- `quant_m1/research/tier0_falsification.py` — coarse negative falsification of
  T1/T4 only; labelled PROVISIONAL_EXPLORATORY; never graduates. Test:
  `test_batch9_tier0_falsification.py`.
- `quant_m1/data/adapters/free_ohlcv.py` — provider-neutral free-feed OHLCV
  adapter reusing the drift-safe archive; conservative capability flags
  (`delisted_coverage`/`pit_timestamps` False unless explicitly verified), so a
  free feed can never pass as Tier-1. Test: `test_batch10_free_ohlcv.py`.
- `docs/EXPERIMENTAL_SLEEVE_PROTOCOL.md` — pre-registration draft for a virtual,
  paper-only Category B experimental sleeve (owner's conditional-sleeve idea as
  a falsification program, not a capital rule).

### 7.3 Test-fixture corrections (tests only; production code was correct)

- Drift test scaled the whole OHLC bar (not just close) so OHLC integrity holds
  and drift is detected.
- Atomic-snapshot fake API gained `submit_order` so `send()` succeeds offline.

### 7.4 Verification

- Clean-clone full suite: **1000 passed, 0 failed**.
- Constitution intact: paper-only, Risk Kernel final, no fabricated data, no
  edge claim, frozen evidence untouched.
- CI at the final commit: confirm in the Actions tab (API cache lag prevented
  remote confirmation here).

---

*Risk Disclosure: This repository contains no investment advice, no profitability
claims, and no live capital routing. All historical backtests are provisional,
gross of realistic market impact, and subject to unquantified sampling
uncertainty. The system is a research and measurement instrument, not a deployed
trading bot. Implementation completeness does not imply trading edge.*
