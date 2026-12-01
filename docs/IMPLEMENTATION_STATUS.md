# QUANT-M1 — Implementation Status (HOR-MSA Directive)

**Document type:** Additive implementation record. Does NOT supersede `RESULTS.md`
(frozen research memo pinned to commit `acd7fa4`, 2026-11-27) or
`docs/DEFECT_REGISTER.md`. Those remain the authoritative historical research
and defect records. This document records engineering implementation only.

**Status:** PAPER / RESEARCH ONLY. NO TRADEABLE EDGE DEMONSTRATED. NO LIVE CAPITAL.

**Authoritative test count:** the GitHub Actions `tests` workflow at the current
HEAD. Historical counts in earlier memos are superseded. Local clean-clone
full-suite runs progressed 709 → 965 → 1036 → 1067 → 1079 → 1102 → 1137 passed /
0 failed. Verify CI in the Actions tab; the commits/runs API exhibited caching
lag during implementation, so local clean-clone runs were used as interim
evidence. Raw-file fetches also served stale content on several occasions —
always confirm against a fresh clone, not a cached view.

---

## 1. Scope and Constitution

Constitutional invariants preserved throughout and verified by the test suite:

- **Paper-only.** No live real-money execution, no margin, no leverage, no short
  positions. The Alpaca adapter remains structurally restricted to the paper
  endpoint (`paper=True` hardcoded).
- **Independent Risk Kernel.** The deterministic Risk Kernel remains final
  authority. No strategy, optimizer, adaptive system, meta-model, exploration
  sleeve, cost model, risk-attribution module, or AI agent overrides a risk
  rejection, authorizes an order directly, modifies settlement state, bypasses
  broker reconciliation, or clears a divergence latch. Every new component
  reports `grants_authority=False`.
- **Causal data integrity.** Decisions use information available before the
  decision timestamp. Missing information remains UNKNOWN (None), never
  fabricated as zero. Future-data perturbation tests prove earlier decisions do
  not change.
- **Frozen research integrity.** Frozen evidence, trials, protocols, Batch A/E
  parameters, and data manifests were not modified. Phase 2 null-suite remains
  independently reproducible and DISABLED pending owner activation.
- **Preserve existing behavior.** New capabilities are additive layers. Legacy
  paths (`run_cycle`, `cost_aware_allocator`, `solve_allocation`, `MarketState`,
  `SettlementBook`, `ResearchQueue`, `PaperDaemon`) remain intact and unmodified.

---

## 2. Batch Summary

| Batch | Scope | Result |
|---|---|---|
| 0 | Execution repair: Alpaca cumulative-fill accounting, complete-or-None snapshots, broker-confirmed cancellation; survivor UTC filter; maturity fixture chronology | Landed |
| 1 | Adaptive meta-system: seen-observation dedup persistence, prediction-time regime persistence, functional `adaptive_blend`, matured-only learning | Landed |
| 2 | Causal market state + strategy registry + evidence framework | Landed |
| 3 | Hierarchical capital allocation: reserve buckets, PSD-safe stress covariance, Core/Tactical/Reserve, rotation, exits, execution-compatible composition | Landed |
| 4 | Phase 1 strategies T1–T4 registered (Category B), data-gated | Landed |
| 5 | Research intelligence: experience manual, advisory orchestration, night-shift workflow | Landed |
| 6 | Phase 2 infrastructure: bi-temporal events, dedup/staleness/conflict gates, disabled T5/T6 | Landed |
| 11 | Audit repairs: maturity ordering, atomic Alpaca snapshot, Tier-0 methodology | Landed |
| 12–13 | Measurement-only risk inputs + Stage-2 audit harness | Landed |
| 14 | Evidence integrity: fill-validity gate, strong maturity-ordering test | Landed |
| 15 | Diagnostic integrity: DSR withheld unless trials declared; PBO failures surfaced | Landed |
| 16 | FMP EOD adapter + A/B source-comparison audit | Landed |
| 17 | API payload cache + daily call-budget guard | Landed |
| 18 | Per-asset cost-model interface (uncalibrated) | Landed |
| 19 | Cost bridge to existing allocator (advisory, no allocator edit) | Landed |
| 20 | Euler risk attribution (volatility + scenario ES) | Landed |

---

## 3. Module Map (new/changed)

### Batch 0 — Execution repair
- `quant_m1/venue_adapters/alpaca_paper.py` — cumulative-notional deltas;
  complete-or-None snapshots; broker-confirmed cancel lifecycle; unknown
  statuses fail closed.
- `quant_m1/orchestrator/paper_loop.py` — real-venue path uses `poll_fills()`;
  reconciles connectivity even on zero-fill polls.
- `scripts/run_simulation.py` — `_survivors_before` normalizes both sides to UTC.
- `quant_m1/meta/maturity.py` — optional `prediction_regime`.

### Batch 1 — Adaptive meta-system
- `quant_m1/meta/adaptive.py` — `_seen_obs` persisted/restored; duplicate
  observation rejected across restart; corrupt/future-dated state rejected.

### Batch 2 — State, registry, evidence
- `quant_m1/data/capabilities.py` — DataTier 0–4; close-only non-PIT panel = Tier 0.
- `quant_m1/strategies/{contracts,registry}.py` — immutable versioned contracts;
  fail-closed availability.
- `quant_m1/research/evidence_state.py` — A/B/C/D classification; integrity
  failures force A.
- `quant_m1/meta/state.py` — original MarketState preserved verbatim; appended
  causal MarketStateVector.

### Batch 3 — Hierarchical allocation
- `quant_m1/portfolio/reserve.py` — four mutually exclusive integer-cent buckets;
  exact conservation; floor never spendable; bridge settled-only.
- `quant_m1/portfolio/stress.py` — PSD-safe stress covariance (constant-corr
  blend + eigenvalue floor).
- `quant_m1/portfolio/hierarchical.py` — Core/Tactical/Reserve; only C/D eligible;
  positive net utility required; wraps cost_aware_allocator.
- `quant_m1/portfolio/rotation.py` — settlement-aware trimming; retention-utility
  ranking; hysteresis; T+1 deferral.
- `quant_m1/portfolio/exits.py` — V_hold vs V_exit; close-only limitation flagged.
- `quant_m1/orchestrator/hierarchical_cycle.py` — AllocationResult-compatible.

### Batch 4–6
- `quant_m1/strategies/phase1/*` — causal T1–T4; T2/T3 require Tier 1.
- `quant_m1/research/{experience_manual,advisory_orchestration,night_workflow}.py`
  — advisory only; no eval/exec; provider failure safe.
- `quant_m1/research/events.py`, `quant_m1/strategies/phase2/registration.py`,
  `quant_m1/data/phase2_interfaces.py` — bi-temporal events; T5/T6 disabled.

### Batch 11 — Audit repairs
- `paper_loop.py` — matured outcomes applied AFTER the current step, so they
  influence only the NEXT decision.
- `alpaca_paper.py` — snapshot stages all reads, validates every order, then
  commits atomically; non-finite `filled_avg_price` rejected.
- `research/tier0_falsification.py` — Core-only counterfactual hurdle; conditional
  T1/T4 activation; ACTUAL turnover costs; PBO over genuine candidates.

### Batch 12–13 — Measurement-only risk inputs
- `quant_m1/data/risk_inputs.py` — ADV, Corwin-Schultz spread PROXY, data age.
  Session-close mapping via `exchange_calendars` (DST + early closes); raw vendor
  timestamp preserved; unclosed sessions excluded; backfill ingestion lag
  `NOT_OBSERVED`; `feed_scope` INFERRED from bar source with mismatch rejection;
  `n_sessions` naming. Order-size-relative adequacy requires CONSOLIDATED feed
  AND a separately supplied MEASURED quoted spread. No universal [0,1] score.
- `scripts/audit_risk_inputs.py` — Stage-2 provenance/validity report.

### Batch 14 — Evidence integrity
- `paper_loop.py` — a paired observation is recorded ONLY when at least one side
  produced a confirmed fill. Empty pairs create no observation.
- `tests/test_batch14_evidence_integrity.py` — asserts the current step's decision
  is IDENTICAL with and without maturation (the prior test only checked `n`).

### Batch 15 — Diagnostic integrity
- `tier0_falsification.py` — DSR withheld unless `n_trials` declared;
  `pbo_status`/`pbo_error` surfaced; `diagnostics_complete` flag.

### Batch 16–17 — Data sourcing and metering
- `quant_m1/data/adapters/fmp_eod.py` — FMP EOD adapter; derived session-midnight
  timestamps labelled as derived; default source label infers UNKNOWN scope.
- `scripts/audit_fmp_vs_iex.py` — A/B comparison. Never promotes feed scope.
- `quant_m1/data/adapters/api_cache.py` — content-addressed payload cache;
  append-only daily call ledger; REQUIRED `daily_cap`; cache hits free; failed
  calls still charged; credentials rejected in params; tamper detection.

### Batch 18–19 — Cost model
- `quant_m1/portfolio/cost_model.py` — per-asset, order-size-dependent expected
  cost. Components (spread/impact/fees/other) kept separate with MEASURED /
  PROXY / UNKNOWN labels and provenance. UNKNOWN never defaults to zero.
  Impact requires a frozen `calibration_version`. Unknown/proxy blocks
  ENTER/INCREASE but NEVER blocks REDUCE/EXIT (flags `unquantified_cost`).
  `worth_trading` implements a pre-registered net-edge floor.
- `quant_m1/allocate/cost_bridge.py` — converts estimates to a per-asset
  `cost_bps` vector for the EXISTING `cost_aware_allocator`. Fails closed before
  calling the allocator. `solve_allocation`, `cost_aware_allocator`, and
  `AllocationResult` are UNMODIFIED.

### Batch 20 — Risk attribution
- `quant_m1/portfolio/risk_attribution.py` — Euler volatility attribution
  (components sum to total, verified to 1e-10) and scenario-based VaR/ES with
  Euler ES components. Reuses `portfolio.stress` PSD helpers. Reports
  `n_scenarios`/`n_tail` and marks `tail_estimates_reliable=False` below a
  caller-declared floor. No scenarios are fabricated. Concentration reported by
  RISK share, not notional weight.

---

## 4. Verified Invariants (test-backed)

- No future data changes earlier decisions.
- No order bypasses the Risk Kernel.
- Long-only, gross ≤ 1, no leverage.
- Exact cash conservation; floor never spent; unsettled never spent same-day.
- No fill before broker confirmation; no duplicate fill accounting.
- No learning before maturity; matured data cannot affect the decision that
  matures it (strong ordering test).
- No observation without a confirmed fill.
- Unknown liquidity/IV/spread/event-veto fail closed.
- Feed-scope mislabeling (IEX declared CONSOLIDATED) invalidates measurement.
- Proxy spread can never authorize a risk-adding trade.
- Unknown cost blocks adding risk, never blocks reducing it.
- DSR not computed without a declared trial count; PBO failure surfaced.
- Tail estimates flagged unreliable below the declared tail-sample floor.
- API daily cap enforced; cache hits consume no budget; credentials never cached.
- AI advisory only; malicious model text never executed.
- Frozen evidence/protocols untouched.

---

## 5. Empirical Data Findings (measured, not assumed)

Recorded so they are reproducible rather than anecdotal.

| Finding | Evidence |
|---|---|
| Alpaca free feed is IEX-only | SPY ADV ≈ **$1.33 B/day** measured |
| FMP EOD volume is consolidated-scale | SPY ADV ≈ **$47.67 B/day**; ratio ≈ **35.8×** |
| FMP free tier is a per-symbol allowlist | SPY 200; QQQ/IWM/EFA/EEM/TLT/IEF/GLD/USO/UUP all **402** |
| FMP legacy v3 endpoint dead | **403** "legacy users only" |
| Corwin-Schultz remains a PROXY | SPY ≈ 24 bp vs real quoted spread ~1 bp |
| Vendor daily bars are session-START stamped | Alpaca midnight ET; DST shift 04:00Z→05:00Z observed |
| Early closes resolved correctly | 2026-11-27 close = **18:00Z** (NYSE half day) |

**Consequence:** consolidated volume for the full ETF universe requires a paid
entitlement (Alpaca SIP or a paid EOD plan). Verify ETF coverage with the vendor
BEFORE purchase. Even then, a MEASURED quoted spread is still required for
liquidity adequacy; volume alone does not satisfy it.

Audit artifacts should be committed under `evidence/` so these numbers are
reproducible; artifacts written only to an ephemeral notebook are lost on reclone.

---

## 6. Honest Limitations (NOT defects; activation is governance-gated)

1. **Data tier.** The frozen panel is close-only, non-PIT (Tier 0). T2/T3 (Tier 1)
   and T5/T6 (Tier 2/3) cannot activate on it.
2. **Two gates block trading, both downstream of missing measured liquidity.**
   - `R2_DATA_UNKNOWN`: `liquidity_score=None`, `data_age_secs=None` on the
     frozen panel. Confirmed by direct diagnostic.
   - Authority cold start: trackers `n=0`, `probation_obs=30`. Observations
     require trades; trades require permission.
   Three of four policy inputs (`data_age_secs`, `vol_ann`, `avg_corr`) ARE
   computable from closes. `liquidity_score` is NOT — it requires volume or
   spread. It must never be invented.
3. **Cost model is an INTERFACE, not calibrated.** No fitted impact coefficients.
   Calibration against paper fills is a separate versioned step.
4. **Tail risk poorly identified.** ~16 independent volatility regimes in ten
   years. ES estimates are flagged unreliable below the declared floor.
5. **Statistical power.** Detecting annualized Sharpe 0.5 at 80% power requires
   roughly 25–31 years of daily observations (one-sided vs two-sided α). A
   three-month window (~63 sessions) has negligible power for edge and must
   never be read as a profitability test.
6. **Components built and tested, not auto-wired.** Hierarchical allocation,
   exits, rotation, cost bridge, and risk attribution are additive and opt-in.
7. **Sleeve activation unsigned.** `docs/SLEEVE_ACTIVATION_DECISION.md` is DRAFT.
   Data preconditions unmet; owner authorization unsigned.
8. **Phase 2 promotion/probe infrastructure DISABLED** pending the frozen v4 3/6
   null-suite and owner activation.

---

## 7. Recommended Next Steps (owner-governed)

1. Commit audit artifacts to `evidence/` for reproducibility.
2. Decide the data entitlement (Alpaca SIP vs paid EOD); verify ETF coverage first.
3. To make a paper soak meaningful WITHOUT weakening any gate: run on live daily
   bars, compute `data_age_secs` from the actual session close, and derive
   liquidity from MEASURED volume labelled `IEX_ONLY`. This clears `R2` honestly.
   IEX understates ADV ~36×, which inflates participation ratios and therefore
   errs CONSERVATIVE — acceptable for an operational soak, not for profitability.
4. Sign the sleeve activation decision (paper-only, frozen Batch E caps) to
   resolve the authority cold start. Do NOT add a `research_mode` override that
   permits unknown risk inputs.
5. Run a durable, restart-safe operational soak. Pre-register success criteria:
   zero accounting-conservation violations, zero unresolved divergence latches,
   zero causality violations, restart/replay correctness, complete
   decision→order→fill→maturity audit trail. NOT P&L.
6. Calibrate the cost model against realized paper fills; freeze each version.
7. Keep `RESULTS.md` and `DEFECT_REGISTER.md` as historical records; update only
   with verified findings at a verified HEAD.

---

*Risk Disclosure: This repository contains no investment advice, no profitability
claims, and no live capital routing. All historical backtests are provisional,
gross of realistic market impact, and subject to unquantified sampling
uncertainty. The system is a research and measurement instrument, not a deployed
trading bot. Implementation completeness does not imply trading edge.*
