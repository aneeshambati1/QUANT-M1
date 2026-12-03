# STRUCTURAL INTEGRITY AUDIT — QUANT-M1

Status: ACCEPTED by owner (Tasks A + B), 2026-12-03. F2 RESOLVED: Option 1 + additive bounds approved.
Pinned to commit: a8e89db946e597601de64ddfc6b923fe8fba48bc ("Add survivor factor evaluation script", 2026-12-03 11:51 UTC).
Scope: enumeration of built-but-unreached modules (A), classification of non-reachability (B),
interface-pinning findings (F1-F7), and the owner-approved wiring constraints.
DEFECT_REGISTER.md and RESULTS.md are FROZEN; findings are recorded here, not in the register.

## 0. Provenance and method

- Fresh clone at HEAD a8e89db; 294 files, 224 .py (99 substantive quant_m1 modules + 12 package shims; 96 test files).
- Static AST import-graph over the whole tree; 0 parse failures; 0 dynamic-import (importlib/__import__) sites.
- Call-site greps and direct reads of the decision path; interface signatures pinned verbatim from source.
- "Live path" = measured driver scripts/run_paper_soak.py -> system.build (MockVenue, offline) ->
  orchestrator/paper_loop.run_paper_session -> run_paper_step -> cycle.run_cycle -> injected
  allocate.cost_aware.cost_aware_allocator -> execution.generate_intents/dispatch_intents -> Risk Kernel -> core.Ledger.
  Legacy run_cycle / PaperDaemon included. scripts/run_simulation.py is a SEPARATE exploratory driver.

## 1. Verification status (honest UNKNOWNs)

- Verified by direct inspection at a8e89db: import graph, signatures, doc sections, committed evidence JSON.
- NOT re-executed in the audit environment: full pytest suite and the 40-day soak (requires the local Dolt clone
  at /content/stocks). Authoritative baseline: owner Colab run 2026-12-03, 1192 passed / 0 failed. After the
  orphan tests + wiring batch the owner measured 1227 passed / 3 failed; the 3 failures were test-invocation
  defects (see §8.1), corrected without touching the driver or any frozen file. New tests increase the count;
  0 failures is the invariant.
- Committed evidence/paper_soak_v1.json verified: days=40; period 2026-10-07..2026-12-02; data_unknown_days=0;
  mean_liquidity_score=1.0; policy_blocked_days=8; data_stale_days=8; intents_submitted_total=0;
  criteria_results={accounting_conservation_violations:0, blocked_days_without_rule:0, execution_divergence_days:0};
  feed_scope_promoted=False; grants_authority=False; policy_changed=False; tracker n=0 probation.
- docs/IMPLEMENTATION_STATUS.md at HEAD contains Batch 20-23 sections ONLY; the Batch 24 edit did NOT land.
  To be backfilled in a later consolidated complete-file replacement.
- Split schema: DoltHub REMOTE master API (NOT the local clone) returned split(act_symbol varchar(64) PRI,
  ex_date date PRI, to_factor decimal(10,5), for_factor decimal(10,5)); dividend(act_symbol, ex_date, amount
  decimal(10,5)); AAPL 2014-06-09 7:1 and 2020-08-31 4:1. This is corroborating EVIDENCE, not local attestation.
  parse_split_rows is NOT pinned until the owner runs the four dolt sql commands against /content/stocks.

## 2. Reachability headline

- 25/99 substantive modules reachable from the measured soak path.
- 30/99 including the exploratory run_simulation driver.
- 69 substantive modules never reached by any session driver (tests/scripts only).
- Codes: NO = not imported by any live module; DRIVER-ONLY = reached only by run_simulation;
  HOOK-ONLY = live code can consume it if fed, but the measured driver never feeds it; LEGACY = preserved intentionally.

## 3. Table A — enumeration

| Module | Question it answers | Reachable from live path? | Blocker class & specifics |
|---|---|---|---|
| orchestrator/hierarchical_cycle.py | Core/Tactical/Reserve composition into an execution-compatible target | NO (tests only) | WIRING (flagship). Drop-in: generate_intents reads only .solver_ok/.weights. Tactical governance-gated. F2/F4. |
| portfolio/hierarchical.py | Sleeve routing by net utility without forcing a tactical % | NO (via orphan hierarchical_cycle + tests) | WIRING. Fail-closed on uncertainty/tail None. Defaults NOT frozen Batch E caps. F1/F2/F6. |
| portfolio/reserve.py | Settled-spendable vs floor vs unsettled cash | NO (via orphans) | WIRING. Integer cents; no authority. |
| portfolio/rotation.py | Which Core holding to trim for a tactical request, settlement-aware, 4-leg toll | NO (tests only) | WIRING (hook) + GOVERNANCE (tactical demand). Needs declared retention_utility. |
| portfolio/exits.py | Hold vs exit vs trim per position after friction | NO (tests only) | WIRING (hook + PositionState persistence) + DATA (measured expected_remaining_return; executable prices). |
| allocate/cost_bridge.py | Measured per-asset one-way cost_bps into the existing allocator | NO (tests only) | WIRING (vector) + DATA (risk-adding gate refuses on proxy-only spreads). |
| portfolio/cost_model.py | Per-asset size-dependent expected trade cost (interface) | NO (via orphan bridge) | WIRING + DATA. INTERFACE ONLY; impact uncalibrated. |
| quant_m1/cost_model.py (top-level) | Corwin-Schultz / Roll / assumed / measured spread estimation | NO (tests only) | WIRING (estimator->component) + DATA. PROXY stays PROXY. Two cost models exist; neither live. |
| portfolio/risk_attribution.py | Euler marginal/component vol & tail attribution (DIAGNOSTIC) | NO (tests only) | WIRING. Post-decision reporting; zero authority. |
| portfolio/stress.py | PSD-safe stress covariance | NO (via orphan risk_attribution) | WIRING (diagnostic). Scenario-conditional; ES below floor flagged unreliable. |
| meta/sleeve.py | Bounded evidence-proportional paper exploration sizing | NO (tests + sleeve scripts) | GOVERNANCE. SLEEVE_ACTIVATION_DECISION.md DRAFT, §9 unsigned. Frozen caps 0.10/0.05/0.005/0.25 verified. |
| meta/probation.py | Bounded causal probation via paired marginal attribution | NO (tests only) | GOVERNANCE. probation_obs=30; retire 120 @ mean<-0.002. |
| meta/probe.py, integration/sleeve_probe.py | Phase 2 paired shadow probes; sleeve->ProbeJournal adapter | NO (tests only) | GOVERNANCE. Phase 2 disabled pending frozen v4 3/6 null-suite + owner activation. |
| strategies/phase2/* | Disabled T5/T6 contracts | NO (tests only) | GOVERNANCE. Keep disabled. |
| strategies/phase1/*, contracts.py, registry.py | Phase 1 strategy contracts + data-tier declarations | NO (tests only; never invoked by any driver) | GOVERNANCE (activation) + WIRING (registry->proposals). Entire contract layer orphaned. |
| data/capabilities.py | Does available data satisfy a strategy's declared minimum tier? | NO (via orphan strategies/free_ohlcv) | WIRING. Live cycle never consults tiers. Tighten-only. feed_scope UNKNOWN. |
| data/total_return.py | Causal day-by-day total returns from RAW closes + events | NO (unusable harness + tests) | DATA-verification first, then WIRING. Split schema pending local confirmation; parser guesses 3 layouts. |
| data/pit_universe.py | Who was investable on date t (XNYS sessions, last_seen, fail-closed) | NO (harness + tests) | WIRING. Code ready; does not attest price provenance. |
| meta/state.py::MarketStateVector | Richer causal macro/state vector | HOOK-ONLY/NO (zero call sites outside own module + tests) | WIRING + DATA. Macro fields need FRED ALFRED vintages; unmeasured stays None. |
| meta/adaptive.py | Regime-persisted adaptive family weights | DRIVER-ONLY; run_paper_session accepts adaptive= but soak never passes it | WIRING (driver-level). |
| meta/selector.py, integration/selector_executor.py, research/signals.py | Regime-based model selection/tilt | DRIVER-ONLY; cycle consumes optional forecasts["selector_weights"], never fed by soak | HOOK-ONLY / WIRING (driver-level). |
| research/survivor_factors.py | Academic LS survivor-factor regime signals | DRIVER-ONLY (run_simulation blends as regime signals; NOT cross-sectional IC) | DATA. Genuine cross-sectional evaluation needs a characteristics panel. Harness output UNUSABLE. |
| factors/model.py | Factor model, residual covariance, leverage-constrained breadth | NO (tests only) | DATA + WIRING. Needs PIT factor returns/exposures. |
| research/evidence_state.py | Category A/B/C/D + bounded shrinkage phi; authority envelope | NO (tests only) | GOVERNANCE support. Upstream of StrategyProposal.phi/category/activated. |
| research/night_workflow.py | Deterministic night-shift research runner | NO (tests only) | Research-side by design. Promotion hooks GOVERNANCE. |
| research/advisory_orchestration.py, research/ai_advisory.py | Provider-neutral advisory synthesis | NO (tests only) | Research-side by design. Advisory only; never a bypass. |
| research/experience_manual.py | Versioned curated research lessons | NO (tests only) | Knowledge base, by design. |
| research/events.py | Bi-temporal event store (Phase 2) | NO (tests only) | GOVERNANCE + DATA. Phase 2 disabled; Tier 3 feeds absent. |
| data/phase2_interfaces.py | Tier-2/Tier-3 capability stubs | NO (tests only) | GOVERNANCE/DATA. Stubs, fail-closed. Keep closed. |
| venue_adapters/alpaca_paper.py | Real paper-broker execution (drop-in MockVenue replacement) | NO (4 test files; system.build offline/mock, allow_live raises) | WIRING (opt-in venue), operationally gated. paper=True hardcoded (line 109). Keys via Colab Secrets; OUT of offline suite/soak. |
| quant_m1/settlement.py (SettlementBook, ExchangeCalendar) | T+1 settlement book | NO (tests only; live settlement accounting in core.py) | LEGACY — preserved intentionally. Do NOT rewire. |
| research/night_shift.py (ResearchQueue) | Research queue / night shift | NO (live); research scripts/tests | LEGACY — preserved. |
| quant_m1/reference.py | Independent test-only oracle mirroring risk.py | NO (tests only, by design) | Not a gap. Test oracle. |
| quant_m1/audit.py, quant_m1/metrics.py | Tamper-evident audit log; unambiguous metric schema | NO (tests only) | WIRING (additive hygiene). Zero authority. |
| data/adapters/{fmp_eod,free_ohlcv,api_cache}.py, data/{loader,freeze,evidence,multi_source}.py | Alternative feeds, caching/budgets, frozen archives, typed evidence boundary | NO (soak uses dolt_equities directly) | Research/acquisition infrastructure by design. FMP free tier per-symbol allowlist (9/10 mandate ETFs 402). |
| Research/governance tail: governor, acceptance, pfcs, dsr, pbo, cscv, tier0_falsification, trial_registry, protocol, baseline, control, data_audit, ic, carry, cost_accounting, alpha_feasibility, paired_decision, promotion_ledger, forecast, settlement(research) | Trial governance, validation statistics, paired measurement, promotion certificates | NO from live cycle; reached by run_null_suite*, run_cost_ablation, experiments | Research-side by design + GOVERNANCE. Promotion machinery never wired into live authority. |
| research/ledger_sign.py | HMAC signing of trial ledger entries | NO — ZERO test references (NOW TESTED: tests/test_ledger_sign.py) | UNTESTED ORPHAN -> tests landed first. Security limitation pinned: only seq/kind/prev_hash/body signed. |
| research/tsmom.py | Time-series momentum research | NO — ZERO test references (NOW TESTED: tests/test_tsmom.py) | UNTESTED ORPHAN -> tests landed first, incl. future-data perturbation causality. |

## 4. Classification B — opposite responses

WIRING (code ready, never called; additive integration only):
hierarchical_cycle + hierarchical + reserve; cost_bridge (vector mechanics); exits/rotation (hooks);
risk_attribution + stress (diagnostics); capabilities (tighten-only); pit_universe; audit/metrics;
driver-level hooks already present but unfed (adaptive=, forecasts["selector_weights"]); opt-in alpaca_paper venue.

DATA (cannot run honestly; acquire data; do NOT code around):
quoted spreads/NBBO (Tier 3); cost_bridge risk-adding gate blocked on proxy-only costs; calibrated impact coefficients;
split-table schema LOCAL verification before total_return touches decisions; per-symbol characteristics panel for genuine
cross-sectional survivor IC; feed_scope/provenance attestation (stays UNKNOWN); executable/intraday prices for exits;
FRED ALFRED vintages for MarketStateVector macro fields; PIT factor returns/exposures.

GOVERNANCE (signature required; must NOT be coded around):
sleeve activation (SLEEVE_ACTIVATION_DECISION.md §9 unsigned; frozen Batch E caps) — the true cause of the authority cold start;
Phase 2 promotion/probe (frozen v4 3/6 null-suite + owner activation). The rejected research_mode override stays rejected.

LEGACY / BY-DESIGN (not gaps): settlement.SettlementBook, ResearchQueue, reference.py, the research/script-reachable
governance tail, experience_manual.

## 5. Critical interaction (F4 accepted by owner)

Enabling the flagship wiring end-to-end today will NOT produce trades: the frozen authority gate in cycle.py
(lines 160/169/177-178) precedes the allocator injection point; with trackers n=0 and §9 unsigned the injected
allocator is reachable in code but never invoked. Tactical=0 until §9 is signed; risk-adding cost vectors fail closed
on proxy spreads; exits without measured expected_remaining_return fail closed to review. The honest outcome of
correct wiring is a reachable, fail-closed, DORMANT hierarchical path with every refusal carrying an explicit rule id.
Dormancy is SUCCESS, not a gap to engineer around.

## 6. Interface-pinning findings F1-F7

- F1 dead cost_bps parameter: allocate_hierarchical declares cost_bps=5.0 (hierarchical.py:195) but the body passes
  cfg.switching_cost_bps (255); decide_hierarchical exposes no cost parameter. FIX (driver-side): the session binds
  config.switching_cost_bps explicitly to the declared --cost-bps. The dead parameter is left unchanged to preserve
  byte-identical default behavior and existing tests.
- F2 hierarchical path discards genuine expected returns: target passed into the expected_returns slot (252-253).
  RESOLVED (owner decision): Option 1. Additive expected_returns=None to allocate_hierarchical (default None =
  byte-for-byte legacy). Additive bounds=None to optimize.solve_cost_aware so frozen sleeve caps bind SOLVED weights.
  Option 2's soft caps REJECTED as gate-loosening. Compatible Option-2 elements ADOPTED: reserve-aware Core,
  cost_bridge gating with netted target as target_hint, full decision audit. Hard bound default = capped netted
  target floored at current holdings so risk reduction stays feasible.
- F3 alignment: generate_intents uses sorted(prices.keys()) and checks only length (execution.py:82-84). FIX: driver
  verifies sorted(prices.keys()) == syms explicitly; session validates vector lengths and proposal sizes.
- F4 authority gate upstream of injection: cycle.py:160/169/177-178. Frozen. Core/Reserve cannot operate via run_cycle
  pre-signature. Accepted: honest outcome today is reachable-but-dormant; soak intents=0.
- F5 cost_bps divergence: cycle.py:220-226 passes no cost_bps (optimizer default 5); execution charges session cost_bps.
  FIX: driver binds cost_bps into the injected allocator via functools.partial; --cost-bps moves optimizer assumption
  and execution charge together. Test: tests/test_hierarchical_off_golden.py.
- F6 proposal broadcast hazard: tactical += a * p.target_weights (hierarchical.py:235) silently broadcasts size-1 vectors.
  FIX: session AND allocate_hierarchical new path validate every proposal target_weights.size == n; refuse on mismatch.
- F7 latent driver mismatch masked by cold start: soak model_signals were dicts (run_paper_soak.py:254); blend_signals
  does np.asarray(..., dtype=float) (mapping.py:51) which raises TypeError on a dict; cycle.py:242 catches -> fail closed.
  FIX: driver passes 1D arrays in sorted-symbol order. OFF-path output unchanged pre-signature (blending never reached).

## 7. Governing constraints for wiring (owner directive, 2026-12-03)

1. ZERO edits to cycle.py or paper_loop.py (byte-identical). Wiring enters through the EXISTING allocator= injection
   point of run_paper_session, in a NEW module orchestrator/hierarchical_session.py. Off-path behavior proven identical
   by a golden-output test against evidence/paper_soak_v1.json on every operational field.
2. Pin every caller to REAL interfaces. No guessed signatures, tuple arity, or positional alignment.
3. Fix, not reproduce, rejected-draft defects: (a) never discard expected returns; (b) misconfigured hierarchical input
   fails CLOSED to cash/None, never silently falls back to the plain allocator; (c) no bare-except swallowing — every
   refusal carries an explicit rule id; (d) never replace a validated allocation post-hoc to mutate weights outside its
   own validation; (e) verify allocation.weights <-> instruments alignment explicitly or refuse.
4. Untested orphans first: ledger_sign.py and tsmom.py tests land BEFORE any wiring touches them. DONE.
5. cost_bps divergence fixed at driver via partial; --cost-bps moves optimizer assumption and execution charge together.
6. Do NOT wire anything blocked by DATA (quoted spreads, characteristics panel, split schema) or GOVERNANCE (sleeve §9,
   Phase 2 v4 3/6 null-suite). Those stay refused. Dormancy is success.
7. Before data/total_return.py feeds any decision, run in Colab against /content/stocks and paste back: DESCRIBE split;
   SHOW CREATE TABLE split; SELECT * FROM split WHERE act_symbol='AAPL' ORDER BY 1 LIMIT 10; DESCRIBE dividend. Then pin
   parse_split_rows to the single verified layout (to_factor/for_factor) with unrecognized rows RAISING.
8. Survivor evaluation stays BLOCKED on the characteristics panel. scripts/run_survivor_pit.py output remains explicitly
   UNUSABLE for cross-sectional inference. Do not report its numbers as results.

DELIVERY FORMAT (hard requirement): COMPLETE FILE REPLACEMENTS ONLY. No %%writefile cells, no patches/diffs/hunks.
Every file output in full, labeled with its exact repo path, for manual paste into the GitHub web editor.

## 8. Verification protocol (after each change, owner runs in Colab)

%cd /content
!rm -rf QUANT-M1 && git clone -q https://github.com/aneeshambati1/QUANT-M1.git
%cd QUANT-M1
!pip install -q -r quant_m1/requirements.txt
!python -m pytest tests -q -p no:cacheprovider
!python scripts/run_paper_soak.py --db-path /content/stocks --end 2026-12-02 --days 40 --json-out evidence/paper_soak_v2.json

Pass criteria: full suite green (0 failures; count grows with new tests); data_unknown_days=0;
accounting_conservation_violations=0; execution_divergence_days=0; blocked_days_without_rule=0;
feed_scope_promoted=False; grants_authority=False; hierarchical-OFF soak matches v1 on every operational field.
Commit evidence JSONs — Colab disk is ephemeral.

### 8.1 Golden-test invocation correction (2026-12-03)

The soak loads warmup history from --start (driver default 2024-01-01); --days 40 selects the LAST 40 sessions
(2026-10-07..2026-12-02). Setting --start to the evaluation window start (2026-10-07) truncates warmup and the
driver correctly raises "panel too short: 40 < 65" (it requires cov_window+1=64 warmup rows). The golden test and
this protocol therefore OMIT --start and rely on the driver default, exactly as v1 was produced. The driver itself
is correct and unchanged. The golden comparison assumes the same Dolt clone vintage as v1; if the clone advances,
data_stale_days / policy_blocked_days may legitimately differ and the vintage must be recorded.

Three test-invocation defects from the first wiring batch were corrected without touching the driver or frozen files:
(1) golden soak --start truncation (above); (2) invalid CostComponent labels ('UNCALIBRATED'/'DECLARED' are not in
LABELS=('MEASURED','PROXY','UNKNOWN')) — the session cost_bridge refusal test now uses missing estimates, requiring no
unverified enum values, while the component-level proxy gate remains covered by tests/test_batch18_cost_model.py and
tests/test_batch19_cost_bridge.py; (3) int() on a pandas Series in test_signal_matches_definition — removed, the
explicit per-column loop is authoritative.

## 9. Secondary-task blockers

- Split schema: remote evidence gathered (to_factor/for_factor); LOCAL confirmation pending. parse_split_rows must be
  pinned to one verified layout; unrecognized rows RAISE (no silent skips). A silently-skipped 4:1 split is a -75% return.
- Genuine cross-sectional survivor IC requires a per-symbol characteristics panel (CRSP/Compustat merge, or computed
  characteristics from the 22,029-symbol PIT total-return universe on a durable host). Until then the harness output is
  UNUSABLE and is not reported as results.

## 10. Statistical reality and risk disclosure

Ten mandate ETFs at 60-90% correlation give roughly FIVE effective independent bets (Grinold: IR ~= IC x sqrt(BR)).
~16 independent volatility regimes in ten years; tail/ES below the declared floor stays flagged unreliable. Detecting
annualized Sharpe 0.5 at 80% power needs ~25-31 years of daily observations; the 40-session soak proves OPERATIONAL
RELIABILITY ONLY. 13 pre-registered trials produced 0 survivors — an honest result. The most defensible economic finding
remains that concentrated weekly chasing cost ~326bp/year with no Sharpe improvement; avoidance, not prediction.
UUP $52M ADV (890x thinner than SPY) is the binding participation constraint. Implementation completeness never implies
trading edge. Research/paper only; no live capital, no leverage, no shorts, no profitability claim. Missing information
remains UNKNOWN; nothing here relabels a proxy, removes a gate, or overrides the Risk Kernel.
