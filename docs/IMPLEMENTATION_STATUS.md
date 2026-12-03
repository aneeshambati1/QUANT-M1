# QUANT-M1 — Implementation Status (HOR-MSA Directive)

**Document type:** Additive implementation record. Does NOT supersede `RESULTS.md`
(frozen research memo pinned to commit `acd7fa4`, 2026-11-27) or
`docs/DEFECT_REGISTER.md`. Those remain the authoritative historical research
and defect records. This document records engineering implementation only.

**Status:** PAPER / RESEARCH ONLY. NO TRADEABLE EDGE DEMONSTRATED. NO LIVE CAPITAL.

**Authoritative test count:** the GitHub Actions `tests` workflow at the current
HEAD. Historical counts in earlier memos are superseded. Local clean-clone
full-suite runs progressed 709 → 965 → 1036 → 1067 → 1079 → 1102 → 1137 → 1155 →
1169 → 1192 → 1230 → **1246** passed / 0 failed. Verify CI in the Actions tab; the
commits/runs API exhibited caching lag during implementation, so local clean-clone
runs were used as interim evidence. Raw-file fetches also served stale content on
several occasions — always confirm against a fresh clone, not a cached view.

**Golden-test CI nuance (Batches 25–26).** `1246 passed / 0 failed` is the owner Colab
clean-clone run of 2026-12-03 (193.04s), in which `/content/stocks` was present and
`tests/test_hierarchical_off_golden.py::test_off_path_soak_matches_v1_every_operational_field`
therefore EXECUTED and matched `evidence/paper_soak_v1.json` on every operational
field. Under GitHub Actions that path is absent and the test **SKIPS**; there is no
committed fixture panel. The expected CI result with the same test set is
**1245 passed, 1 skipped, 0 failed**. The golden OFF-path match is consequently
**LOCALLY VERIFIED ONLY — not CI-proven**. See §6.1.

---

## 1. Scope and Constitution

Constitutional invariants preserved throughout and verified by the test suite:

- **Paper-only.** No live real-money execution, no margin, no leverage, no short
  positions. The Alpaca adapter remains structurally restricted to the paper
  endpoint (`paper=True` hardcoded).
- **Independent Risk Kernel.** The deterministic Risk Kernel remains final
  authority. No strategy, optimizer, adaptive system, meta-model, exploration
  sleeve, cost model, risk-attribution module, data adapter, liquidity-state
  derivation, or AI agent overrides a risk rejection, authorizes an order
  directly, modifies settlement state, bypasses broker reconciliation, or clears
  a divergence latch. Every new component reports `grants_authority=False`.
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
| 21 | Dolt US-equity adapter + panel audit (measurement grade) | Landed |
| 22 | Measured liquidity/age → MarketState derivation | Landed |
| 23 | Paper soak runner on measured Dolt data | Landed |
| 24 | Causal total-return construction from RAW closes + corporate actions; PIT investable universe | Landed (built, NOT wired; schema attested and parsers pinned in Batch 26) |
| 25 | Structural integrity audit; orphan hygiene (HMAC ledger signing, TSMOM); opt-in hierarchical session wiring via the existing `allocator=` injection point; driver fixes F1/F3/F5/F6/F7; additive solver bounds binding frozen caps on solved weights | Landed (1230/0 owner-local; golden match not CI-proven) |
| 26 | Local split/dividend schema attestation; `parse_split_rows` / `parse_dividend_rows` pinned to the single verified layout with unrecognized rows RAISING; three-layout guesser removed; 18 new rejection/canary tests | Landed (1246/0 owner-local; total returns still UNWIRED) |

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

### Batch 21 — Dolt US-equity adapter
- `quant_m1/data/adapters/dolt_equities.py` — measurement-grade adapter for
  `post-no-preference/stocks` on DoltHub. Prices verified RAW/unadjusted (AAPL
  2020-08-28 $499.23 → 2020-08-31 $129.04 across 4:1 split). Source label
  `dolt:post-no-preference` infers UNKNOWN feed scope; never promoted. Derived
  session-midnight timestamps; `known_at` self-stamped; `lag_basis=NOT_OBSERVED`.
  Thin SQL extraction layer (`load_dolt_rows`) shells out to `dolt sql -r json`;
  version-sensitive, NOT unit-tested. Parsing/measurement core is injected-data
  and offline-testable.
- `scripts/audit_dolt_equities.py` — measures all ten mandate ETFs against
  recorded baselines (Alpaca IEX $1.33B, FMP $47.67B). Records panel findings
  (22,029 symbols, 7,416 delisted, 5 NULL volumes, raw prices). Never promotes
  feed scope. Outputs JSON to `evidence/dolt_panel_audit.json`.
- Tests: `test_batch21_dolt_adapter.py`.

### Batch 22 — Measured liquidity/age derivation
- `quant_m1/data/liquidity_state.py` — maps measured `RiskInputMeasurement`
  objects into `MarketState.liquidity_score` and `data_age_secs`. Score is a
  DECLARED POLICY MAPPING: fraction of mandate symbols whose measured ADV
  supports a declared order notional at a declared participation cap. NOT a
  universal liquidity score; explicitly documented as a property of (panel,
  order size, cap). Requires explicit `tau_data_secs` declaration; provides
  `DAILY_TAU_SECS = 129_600` (36 hours) for daily-cadence systems. Fail-closed:
  no measurements → score=None (UNKNOWN); all unusable → score=0.0 (measured
  failure). Worst-case age used, never average. Grants no authority.
- Tests: `test_batch22_liquidity_state.py` — includes policy-integration tests
  proving measured inputs clear `R2_DATA_UNKNOWN` and unknown inputs still block.

### Batch 23 — Paper soak runner
- `scripts/run_paper_soak.py` — opt-in paper simulation on MEASURED Dolt data.
  Extracts each symbol ONCE from Dolt, slices in-memory per day (causal, no
  subprocess-per-day overhead). Measurement cutoff derived from last available
  bar's session close, not the panel date, preventing `no_bars_available_at_cutoff`
  when Dolt lags the panel. Builds `MarketState` with measured liquidity/age via
  `derive_liquidity_state`. Runs the EXISTING `run_paper_session` with the
  EXISTING `cost_aware_allocator` and the EXISTING Risk Kernel. No policy edit,
  no `research_mode` override, no feed-scope promotion. Pre-registers five
  operational success criteria (conservation, divergence, audit trail, restart
  safety, explicit rule IDs). NOT a profitability test.
- Output: `evidence/paper_soak_v1.json`.

### Batch 24 — Total returns and PIT universe (BACKFILL; record was missing)

These modules and tests were present at commit `a8e89db` (2026-12-03) but had no
status row. This section backfills the record. The work is BUILT and TESTED but
NOT WIRED into any decision path.

- `quant_m1/data/total_return.py` — causal day-by-day TOTAL returns constructed
  from RAW (unadjusted) closes plus `dividend` and `split` events. The split
  factor is applied ONLY on the split date. A dividend earned by a holder through
  the prior close enters on `ex_date`. Non-trading ex-dates roll FORWARD
  conservatively. Does NOT produce an adjusted price series.
- `quant_m1/data/pit_universe.py` — `investable_on(date)` using XNYS SESSION
  counts (not calendar days), `last_seen` cross-check, a staleness limit, and
  fail-closed behaviour on missing symbol metadata. Bug fixed during the batch:
  gap counting originally used the symbol's own dates and therefore always
  returned zero; it must use the exchange calendar.
- Tests: `tests/test_batch24_total_return_pit.py`.

**Batch 24 caveats (binding, as amended by Batch 26):**
- The `split` and `dividend` schemas were **ATTESTED against the local clone** on
  2026-12-03 and both parsers are now PINNED (Batch 26). The three-layout guesser
  is removed. See §3 "Batch 26".
- `total_return.py` and `pit_universe.py` remain reachable only from
  `scripts/run_survivor_pit.py` (a harness whose output is explicitly UNUSABLE for
  cross-sectional inference) and from tests. Neither is reachable from any live
  decision path.
- Pinning removes the misparse poison risk; it does **NOT** authorize integration.
  Wiring total returns into any decision path is a separate, pre-registered step.
- The soak remains PRICE-returns-only (§7.5 remains true).

### Batch 25 — Structural integrity audit, orphan hygiene, opt-in wiring

Recorded in full in `docs/STRUCTURAL_INTEGRITY_AUDIT.md` (Tasks A + B enumeration
and classification; interface-pinning findings F1–F7).

**Production changes (all additive; defaults preserve prior behaviour byte-for-byte):**
- `quant_m1/allocate/optimize.py` — `solve_cost_aware` gains optional
  `bounds=None` (keyword-only). When `None`, every code path is unchanged. When
  provided, per-asset upper bounds bind the SOLVED weights inside the solver's
  own validation; current holdings must remain feasible under the bounds or the
  solver fails closed. No post-hoc mutation of a validated allocation.
- `quant_m1/portfolio/hierarchical.py` — `allocate_hierarchical` gains optional
  `expected_returns=None`, `bounds=None`, `cost_bps_vector=None`.
  `expected_returns=None` reproduces the legacy target-tracking delegation
  exactly. When supplied, genuine forecasts drive `solve_cost_aware` and hard
  upper bounds apply (default bound = capped netted target, floored at current
  holdings so risk REDUCTION stays feasible). Every proposal target vector must
  be exactly length `n` or the call fails closed.
- `quant_m1/orchestrator/hierarchical_session.py` — **NEW**. Opt-in session
  allocator injected through the EXISTING `run_paper_session(allocator=...)`
  parameter. Composes reserve-aware Core, genuine expected returns, hard sleeve
  caps on solved weights, optional `cost_bridge` gating using the netted target
  as `target_hint`, and a full decision audit. Fails CLOSED to cash on
  misconfiguration; every refusal carries an explicit rule id; never falls back
  to the plain allocator; never mutates a validated allocation post-hoc;
  `grants_authority=False`.
- `scripts/run_paper_soak.py` — driver-side fixes:
  - **F1** binds `HierarchicalConfig.switching_cost_bps` explicitly (the
    `allocate_hierarchical` `cost_bps` parameter is dead; the effective cost is
    the config field).
  - **F3** explicit symbol-identity verification against `sorted(prices.keys())`,
    never length-only.
  - **F5** `cost_bps` bound into the injected allocator via `functools.partial`,
    so `--cost-bps` moves the optimizer assumption and the execution charge
    together.
  - **F6** every `StrategyProposal.target_weights` size validated `== n`; refuse
    on mismatch (a size-1 vector would otherwise broadcast silently).
  - **F7** `model_signals` passed as 1D arrays in sorted-symbol order instead of
    dicts, removing the latent dict → `TypeError` trap that would surface once
    model authority became positive.
  - Adds opt-in `--hierarchical`, `--core-weights`, `--reserve-floor-frac`.
    Default OFF reproduces `paper_soak_v1.json`.

**Tests added (4 files, 38 test items; 1192 → 1230):**
- `tests/test_ledger_sign.py` — HMAC signing; previously ZERO test references
  (security-relevant orphan). Pins the limitation that only
  `seq`/`kind`/`prev_hash`/`body` are signed; extra fields are unsigned.
- `tests/test_tsmom.py` — previously ZERO test references; includes a future-data
  perturbation causality test.
- `tests/test_hierarchical_session.py` — fail-closed rule ids, hard bounds, F6
  refusal, no post-hoc mutation, cost-bridge refusal path, reserve floor,
  tactical dormancy.
- `tests/test_hierarchical_off_golden.py` — always-run F5 binding-equivalence
  layer plus the Colab-gated soak-vs-v1 golden (see §6.1 for CI status).

**Files deliberately UNTOUCHED:** `quant_m1/orchestrator/cycle.py` and
`quant_m1/orchestrator/paper_loop.py` are BYTE-IDENTICAL.
`quant_m1/allocate/cost_aware.py`, `quant_m1/orchestrator/hierarchical_cycle.py`
and `quant_m1/orchestrator/execution.py` are unchanged. All frozen research
artefacts are unchanged.

**NOT wired in Batch 25 (blockers respected; nothing coded around):**
`portfolio/exits.py` and `portfolio/rotation.py` (hooks; exits additionally
DATA-blocked on measured `expected_remaining_return` and executable prices);
sleeve activation (GOVERNANCE, §9 unsigned); Phase 2 promotion/probe (GOVERNANCE,
frozen v4 3/6 null-suite); quoted spreads and the per-symbol characteristics
panel (DATA). The driver supplies no cost estimates, so the `cost_bridge` vector
path is exercised only when estimates are injected.

---

### Batch 26 — Corporate-action schema attestation and parser pinning

Local attestation run by the owner against `/content/stocks` on 2026-12-03:

    DESCRIBE split;
      act_symbol  varchar(64)   NO  PRI
      ex_date     date          NO  PRI
      to_factor   decimal(10,5) YES
      for_factor  decimal(10,5) YES
    SHOW CREATE TABLE split;   PRIMARY KEY (act_symbol, ex_date)
    SELECT * FROM split WHERE act_symbol='AAPL' ORDER BY 1 LIMIT 10;
      AAPL 2014-06-09 to=7.00000 for=1.00000
      AAPL 2020-08-31 to=4.00000 for=1.00000
    DESCRIBE dividend;
      act_symbol  varchar(64)   NO  PRI
      ex_date     date          NO  PRI
      amount      decimal(10,5) YES

The local result matches the earlier DoltHub REMOTE sighting exactly. The remote
sighting was corroborating only; the LOCAL attestation is what authorized pinning.

- `quant_m1/data/total_return.py` — `parse_split_rows` and `parse_dividend_rows`
  rewritten to accept EXACTLY the attested column sets (`SPLIT_COLUMNS`,
  `DIVIDEND_COLUMNS`). `ratio = to_factor / for_factor`. Both RAISE on: missing or
  unexpected columns, non-mapping rows, NULL values, empty symbol, malformed or
  out-of-range dates, non-numeric or non-finite numbers, negative dividend
  amounts, non-positive split factors, and duplicate `(act_symbol, ex_date)`
  primary keys. **No row is ever silently skipped and no alternative layout is
  ever guessed.** The previous three-layout guesser (`split_from`/`split_to`,
  `numerator`/`denominator`, bare `ratio`) is REMOVED.
- `build_total_returns`, `_roll_forward`, `cumulate_total_return`, `DividendEvent`
  and `SplitEvent` are **byte-identical** to Batch 24. Only the two parsers changed.
- `tests/test_batch24_total_return_pit.py` — the two legacy-layout acceptance tests
  were converted into rejection tests; 18 cases added covering decimal strings,
  reverse splits, both attested AAPL rows, NULL/zero/negative factors, extra
  columns, duplicate keys, row-count preservation, and an end-to-end canary proving
  the attested 4:1 row removes the −75% artefact. 23 → 39 tests in file; suite
  1230 → 1246.

**Residual silent-drop (disclosed, NOT fixed):** `_roll_forward` still drops an
event dated after the last available bar. That is correct for a trailing window
(a future split cannot apply to past returns) but it is a silent drop of the same
species eliminated in the parsers. It was left byte-identical because changing it
alters `build_total_returns` behaviour and requires its own pre-registered
decision. Recorded here so it is not mistaken for an oversight.

**Still stale elsewhere:** `scripts/run_survivor_pit.py` docstring and limitations
still say the split schema is UNVERIFIED and that `parse_split_rows` guesses three
layouts. That wording is now inaccurate. Its canary guard remains intact and is now
genuinely satisfiable. The harness output remains UNUSABLE for cross-sectional
inference regardless, because the survivor CSV is a time-series LS return, not
per-symbol exposures. Correcting that wording is a separate record edit.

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
- Measured liquidity/age inputs clear `R2_DATA_UNKNOWN`; unknown inputs still
  block (batch 22 policy-integration tests).
- Dolt raw-price basis verified empirically (AAPL split test).
- Liquidity score is a declared policy mapping, not a fabricated universal score.

**Batch 25 additions (test-backed):**
- `cycle.py` and `paper_loop.py` byte-identical; the hierarchical path enters only
  through the existing `allocator=` injection point.
- Default paths preserved: `solve_cost_aware(bounds=None)` and
  `allocate_hierarchical(expected_returns=None)` reproduce prior behaviour;
  pre-existing optimizer/hierarchical tests remain green.
- Frozen sleeve caps bind the SOLVED weights via hard upper bounds, not merely
  the target. A soft cap on a pre-registered risk bound was rejected as
  gate-loosening.
- Genuine expected returns are not discarded in the opt-in hierarchical path.
- Misconfigured hierarchical input fails CLOSED to cash with an explicit rule id;
  no silent fallback to the plain allocator; no bare-except swallowing.
- No validated allocation is replaced or clipped post-hoc outside its own
  validation.
- `allocation.weights` ↔ instrument alignment verified explicitly by symbol
  identity, never length-only.
- Every `StrategyProposal.target_weights` size validated `== n`.
- `--cost-bps` moves optimizer assumption and execution charge together.
- HMAC ledger-signing behaviour pinned, including its unsigned-extra-fields
  limitation; TSMOM causality pinned under future-data perturbation.

**Batch 26 additions (test-backed):**
- Corporate-action parsers accept only the locally attested column sets; any
  missing or unexpected column RAISES.
- NULL amounts/factors RAISE and are never coerced to zero.
- Non-positive split factors, negative dividends, malformed dates and duplicate
  primary keys RAISE.
- Row count is preserved: no silent skips.
- The attested AAPL 4:1 row removes the −75% split artefact end-to-end.
- Legacy guessed layouts now RAISE instead of being accepted.

---

## 5. Empirical Data Findings (measured, not assumed)

Recorded so they are reproducible rather than anecdotal.

### Source comparison

| Finding | Evidence |
|---|---|
| Alpaca free feed is IEX-only | SPY ADV ≈ **$1.33 B/day** measured |
| FMP EOD volume is consolidated-scale | SPY ADV ≈ **$47.67 B/day**; ratio ≈ **35.8×** |
| FMP free tier is a per-symbol allowlist | SPY 200; QQQ/IWM/EFA/EEM/TLT/IEF/GLD/USO/UUP all **402** |
| FMP legacy v3 endpoint dead | **403** "legacy users only" |
| Corwin-Schultz remains a PROXY | SPY ≈ 24 bp vs real quoted spread ~1 bp |
| Vendor daily bars are session-START stamped | Alpaca midnight ET; DST shift 04:00Z→05:00Z observed |
| Early closes resolved correctly | 2026-11-27 close = **18:00Z** (NYSE half day) |

### Dolt US-equity panel (`post-no-preference/stocks`)

| Finding | Evidence |
|---|---|
| Volume is consolidated-scale | SPY ADV ≈ **$46.61 B/day**; 0.978× FMP, 35.0× IEX |
| Breadth | **22,029** distinct symbols |
| ETF universe | **7,582** ETFs (`is_etf=1`) |
| Survivorship-safe | **7,416** symbols have `last_seen < 2026-01-01` |
| Prices are RAW/unadjusted | AAPL 2020-08-28 $499.23 → 2020-08-31 $129.04 (4:1 split) |
| Cleanliness | **5** NULL volume rows in ~26M |
| History | 2011-01-03 → 2026-12-02 (**16 years**) |
| All mandate ETFs present | SPY/QQQ/IWM/EFA/EEM/TLT/IEF/GLD/USO/UUP, ~4,010 sessions each |
| Corporate actions | Separate `dividend` (ex_date, amount) and `split` tables |
| Metadata | NASDAQ symbology schema (`cqs_symbol`, `nasdaq_symbol`, `listing_exchange`) |
| Upstream provenance | **UNDOCUMENTED**; metadata is exchange-sourced but OHLCV supplier unnamed |
| Feed scope | Stays **UNKNOWN**; agreement with FMP is evidence, not attestation |

### Mandate ETF liquidity (Dolt, 20-session ADV)

| ETF | ADV | Spread proxy |
|---|---|---|
| SPY | $46.6 B | 18.1 bp |
| QQQ | $40.3 B | 29.2 bp |
| IWM | $7.56 B | 26.2 bp |
| GLD | $3.76 B | 16.3 bp |
| TLT | $3.28 B | 14.1 bp |
| EEM | $2.04 B | 18.6 bp |
| EFA | $1.81 B | 17.8 bp |
| IEF | $1.02 B | 7.5 bp |
| USO | $580 M | 70.3 bp (PROXY — roll dynamics inflate high-low range) |
| UUP | $52 M | 4.8 bp |

Audit artifacts committed under `evidence/`: `dolt_panel_audit.json`,
`paper_soak_v1.json`, `risk_input_audit2.json`, `fmp_spy_only.json`.

---

## 6. Paper Soak Results (measured inputs, 40 days)

First run with genuinely measured liquidity and data age replacing the
historical `None` values.

| Metric | Value |
|---|---|
| Period | 2026-10-07 → 2026-12-02 (40 sessions) |
| `data_unknown_days` | **0/40** (was 40/40 on frozen panel) |
| `mean_liquidity_score` | **1.0** (was 0.0) |
| `policy_blocked_days` | **8/40** (was 40/40) |
| `data_stale_days` | 8/40 (warmup edge cases) |
| `accounting_conservation_violations` | **0** |
| `blocked_days_without_rule` | **0** |
| `intents_submitted_total` | 0 (authority cold start) |
| Tracker status | Both `probation`, `n=0` |

**Interpretation:** `R2_DATA_UNKNOWN` cleared on every day. The measured-input
gate that had blocked the entire project is now open honestly — no fabrication,
no feed-scope promotion, no `research_mode` override. **Strict liquidity adequacy
remains BLOCKED**: it requires a CONSOLIDATED feed AND a separately supplied
MEASURED quoted spread (§7.3), neither of which exists. Zero intents submitted
because trackers remain in probation (`n=0`, need 30 matured observations). That
is the authority cold start, which requires the signed sleeve activation decision
— a governance step, not an engineering one.

The 8 stale/blocked days are warmup edge cases where the covariance window or
data-age boundary triggers; not systemic. Worth investigating in `daily.csv`
but not blocking.

### 6.1 Batch 25 golden OFF-path verification — LOCALLY VERIFIED ONLY

`tests/test_hierarchical_off_golden.py::test_off_path_soak_matches_v1_every_operational_field`
re-runs the 40-day soak with the hierarchical path OFF and compares every
operational field to `evidence/paper_soak_v1.json` (`workdir` excluded as an
ephemeral temp path). It is guarded by:

    DB = os.environ.get("QUANT_SOAK_DB", "/content/stocks")
    @pytest.mark.skipif(not os.path.isdir(DB), ...)

- **Owner Colab run, 2026-12-03 (post-Batch 26):** clone present, test EXECUTED,
  **1246 passed / 0 failed in 193.04s**, golden match satisfied on every operational field
  (`data_unknown_days=0`, `accounting_conservation_violations=0`,
  `execution_divergence_days=0`, `blocked_days_without_rule=0`,
  `feed_scope_promoted=False`, `grants_authority=False`).
- **GitHub Actions:** `/content/stocks` absent → the test **SKIPS**. There is **no
  committed fixture panel**; the test shells out to `scripts/run_paper_soak.py`
  against a real Dolt clone, and no injected fixture reproduces `paper_soak_v1.json`.
  Expected CI result with the same test set: **1245 passed, 1 skipped, 0 failed**.
- Therefore the golden OFF-path match is **NOT CI-proven**. pytest reports a skip
  as a skip (not a pass), so the test does not silently pass; the residual risk is
  that an aggregate green badge invites the assumption that the golden ran. This
  section is the explicit mitigation.
- **UNKNOWN:** the `.github/workflows` configuration was not re-inspected when this
  section was written; whether a given workflow invokes `pytest` at all is not
  asserted. The SKIP conclusion follows from the test's own guard and the absence
  of the path in CI, independent of workflow details.
- **Invocation requirement:** the soak loads warmup history from `--start` (driver
  default 2024-01-01); `--days 40` selects the LAST 40 sessions. Setting `--start`
  to the evaluation-window start truncates warmup and the driver correctly raises
  `panel too short: 40 < 65`. The golden test and the verification protocol
  therefore OMIT `--start`.
- **Vintage assumption:** the comparison assumes the same Dolt clone vintage as
  v1. If the clone advances, `data_stale_days` / `policy_blocked_days` may
  legitimately differ and the vintage must be recorded rather than the assertion
  relaxed.
- **Possible future improvement (owner decision, NOT implemented):** commit a small
  fixture panel plus an always-run CI test proving OFF-path equivalence between the
  legacy allocator call and the new driver binding on INJECTED data. That would be
  CI-enforceable, but must never be described as reproducing v1's real-data field
  values.

**Batch 25 first-attempt failures (all in delivered tests/doc invocation, not in
the wiring, driver, or any frozen file):** 1227 passed / 3 failed in 97.56s —
(1) golden `--start` truncation (above); (2) invalid `CostComponent` labels
(`'UNCALIBRATED'`/`'DECLARED'`; `LABELS=('MEASURED','PROXY','UNKNOWN')`), corrected
by exercising the session cost-bridge refusal via missing estimates while the
component-level proxy gate remains covered by `test_batch18_cost_model.py` and
`test_batch19_cost_bridge.py`; (3) `int()` applied to a pandas Series in
`test_signal_matches_definition`, removed. No gate was removed, no proxy
relabelled, and no invariant weakened to obtain a pass.

---

## 7. Honest Limitations (NOT defects; activation is governance-gated)

1. **Authority cold start remains.** Trackers `n=0`, `probation_obs=30`. Even
   with R2 cleared, no allocation occurs until models earn observations through
   validated completed-horizon outcomes with confirmed fills. Requires signed
   sleeve activation (`docs/SLEEVE_ACTIVATION_DECISION.md`, currently DRAFT).
   The frozen authority gate in `cycle.py` precedes the `allocator=` injection
   point, so the opt-in hierarchical allocator is reachable in code but never
   invoked pre-signature. **Dormancy is the honest outcome, not a gap.**
2. **Dolt upstream provenance undocumented.** Metadata is NASDAQ-sourced but
   the OHLCV supplier is unnamed. `feed_scope` stays UNKNOWN. Agreement with
   FMP on volume scale is evidence, not a vendor attestation. Never relabel to
   make a gate pass.
3. **No quoted spreads.** Daily OHLCV cannot produce a bid-ask. Corwin-Schultz
   remains a PROXY. Strict liquidity adequacy stays blocked, and cost-bridge
   risk-adding vectors refuse on proxy-only costs.
4. **Cost model is an INTERFACE, not calibrated.** No fitted impact coefficients.
   Calibration against paper fills is a separate versioned step.
5. **PRICE returns only in soak.** Dividend/split adjustment NOT applied.
   Total-return construction is BUILT (`data/total_return.py`, Batch 24) and its
   corporate-action parsers are now PINNED to the locally attested schema
   (Batch 26). It remains UNWIRED. Pinning removes the misparse poison risk; it
   does not authorize integration. Wiring total returns into any decision path
   is a separate, pre-registered step.
6. **Tail risk poorly identified.** ~16 independent volatility regimes in ten
   years. ES estimates are flagged unreliable below the declared floor.
7. **Statistical power.** Detecting annualized Sharpe 0.5 at 80% power requires
   roughly 25–31 years of daily observations. A three-month window (~63 sessions)
   has negligible power for edge and must never be read as a profitability test.
8. **Components built and tested, not auto-wired.** As of Batch 25, hierarchical
   allocation, reserve sizing and the cost bridge became reachable through the
   opt-in session path (default OFF). Exits, rotation and risk attribution remain
   unwired. All remain additive and opt-in; reachability is not authority.
9. **Phase 2 promotion/probe infrastructure DISABLED** pending the frozen v4 3/6
   null-suite and owner activation.
10. **Colab disk is ephemeral.** The Dolt clone vanishes on session end. A
    multi-month soak requires a durable host with persistent storage.
11. **Golden OFF-path proof is owner-local only.** CI skips it (§6.1). No fixture
    panel exists. Do not read the §6 operational criteria as CI-enforced for the
    golden field.
12. **Core policy weights are an undeclared owner input.** The hierarchical path
    requires `--core-weights` aligned to
    `sorted(prices.keys()) = ['EEM','EFA','GLD','IEF','IWM','QQQ','SPY','TLT','USO','UUP']`.
    Absent it the session fails closed (`hierarchical:core_weights_missing`). No
    weights are invented; this is a policy decision, not a code task.
13. **Cross-sectional survivor evaluation remains BLOCKED.** It requires a
    per-symbol characteristics panel (CRSP/Compustat merge, or computed
    characteristics from the 22,029-symbol PIT total-return universe on a durable
    host). `scripts/run_survivor_pit.py` output is explicitly UNUSABLE for
    cross-sectional inference; no numbers from it are reported as results.

---

## 8. Recommended Next Steps (owner-governed)

1. Sign the sleeve activation decision (paper-only, frozen Batch E caps) to
   resolve the authority cold start. Do NOT add a `research_mode` override that
   permits unknown risk inputs.
2. Investigate the 8 stale/blocked days in `evidence/paper_soak_v1.json`'s
   `daily.csv` to confirm they are warmup edge cases.
3. DONE (Batch 26): local split/dividend schemas attested and both parsers pinned
   with unrecognized rows RAISING. NEXT: decide and pre-register whether total
   returns enter factor research, and separately whether they enter any decision
   path. Price-only momentum biases high-distribution assets (TLT, IEF, EEM).
   Also resolve the disclosed `_roll_forward` trailing-window silent drop and
   refresh the stale "schema UNVERIFIED" wording in `scripts/run_survivor_pit.py`.
4. Document Dolt upstream provenance if discoverable; otherwise record the
   limitation explicitly.
5. Set up a durable host for multi-month soak (Colab is ephemeral).
6. Calibrate the cost model against realized paper fills once trades occur;
   freeze each version.
7. Keep `RESULTS.md` and `DEFECT_REGISTER.md` as historical records; update only
   with verified findings at a verified HEAD.
8. Commit a durable `evidence/paper_soak_v2.json` from a standalone soak run; the
   golden test writes to a temp dir, so the audit trail otherwise vanishes with
   the Colab session.
9. Declare Core policy weights (owner policy decision) before expecting the
   hierarchical path to produce a Core/Reserve book post-signature.
10. Decide whether to add a committed fixture panel and an always-run CI test for
    OFF-path equivalence on injected data (§6.1). Until then, treat the golden
    match as an owner-run gate, not a CI guarantee.

---

*Risk Disclosure: This repository contains no investment advice, no profitability
claims, and no live capital routing. All historical backtests are provisional,
gross of realistic market impact, and subject to unquantified sampling
uncertainty. The system is a research and measurement instrument, not a deployed
trading bot. Implementation completeness does not imply trading edge.*
