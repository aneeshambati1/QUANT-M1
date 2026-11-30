# Provisional Exploration Sleeve — Activation Decision Record

**Status: DRAFT / NOT ACTIVATED.** This document authorizes nothing until the
Owner signs §9. The sleeve remains DISABLED. No code path is enabled by writing
this file. Paper/research only; no live capital; Risk Kernel remains final.

**Purpose:** resolve the authority cold-start deadlock (a zero-weight model can
never earn the observations that would make it eligible) by defining the exact,
bounded, pre-registered conditions under which the EXISTING exploration sleeve
(`quant_m1/meta/sleeve.py`) may later feed paper observations. It invents no new
numbers: every cap below is a frozen Batch E constant already in the code.

---

## 1. Scope (non-negotiable)

- PAPER ONLY. No live real-money routing, no margin, no leverage, no shorts.
- The sleeve is a research overlay. It does not route orders, grant authority,
  bypass the Risk Kernel, or enable Phase 2 promotion/probe authority.
- Activating the sleeve changes ONLY whether provisional models receive small
  capped PAPER weights so they can accumulate matured observations. It does not
  change `R2_DATA_UNKNOWN`, the policy layer, or the Risk Kernel.
- Provisional performance is EXPLORATORY. It is never evidence of a tradeable
  edge and never a basis for live deployment.

## 2. Frozen parameters (referenced, not redefined)

From `quant_m1/meta/sleeve.py` (frozen Batch E — DO NOT MODIFY):

| Constant | Value | Meaning |
|---|---|---|
| `SLEEVE_CAP_FRAC` | 0.10 | max total sleeve weight |
| `MAX_MODEL_WEIGHT` | 0.05 | per-model cap within sleeve |
| `MIN_PROBE_WEIGHT` | 0.005 | exploration floor per provisional model |
| `KELLY_FRACTION` | 0.25 | fractional-Kelly multiplier on evidence |

From `quant_m1/meta/contribution.py` (frozen tracker defaults):

| Field | Value | Meaning |
|---|---|---|
| `probation_obs` | 30 | observations before ACTIVE eligibility possible |
| `retire_min_obs` | 120 | minimum observations before auto-retirement |
| `retire_band` | 0.002 | mean below −band after retire_min_obs → RETIRED |
| `kappa` | 1.0 | LCB = mean − kappa·std |
| `half_life_obs` | 60.0 | EWMA half-life |

These are the ONLY sizing/eligibility numbers in force. Any change requires a
new pre-registered protocol version, not an edit to this document.

## 3. Eligible participants

- Only models registered as provisional (status PROBATION, n < probation_obs)
  and NOT RETIRED. Already-ACTIVE models use the full-weight path, not the sleeve.
- T1–T4 remain Category B; T5/T6 remain disabled (Tier-2/3 data absent). The
  sleeve does not promote any strategy's evidence category.
- Horizon isolation preserved: a sleeve weight applies only to the tracker's
  fixed `horizon_days`; mixed horizons fail closed.

## 4. Definition of a completed, matured observation

An observation counts toward `n` ONLY when ALL hold (per the existing
`MaturityQueue` + paired-counterfactual lifecycle):

1. A decision was made at `decision_ts` using only information available then.
2. An order was filled at a broker-confirmed `fill_ts` strictly after decision.
3. The full holding horizon elapsed (`fill_trade_date + horizon_days`).
4. The paired with/without books were both recorded from the identical
   pre-decision state, same calendar, same cost convention.
5. Net realized marginal contribution = (with − without) − cost was computed at
   maturity, NOT from same-session or pre-fill NAV movement.
6. The observation id is unique (dedup survives restart); duplicates rejected.
7. Maturity is applied AFTER the current step's decision (next-session effect),
   never leaking into the decision whose execution uses the same close.

Same-session, pre-fill, unrealized-MTM, or immediate-callback PnL NEVER counts.

## 5. Data preconditions (currently UNMET — sleeve stays blocked)

The sleeve may not be activated until the risk-input measurement stage proves
honest inputs on the intended trading universe:

- `feed_scope = CONSOLIDATED` (IEX_ONLY and UNKNOWN fail liquidity adequacy).
- A MEASURED quoted spread or validated execution-cost model exists (the
  Corwin–Schultz high-low PROXY alone is insufficient for adequacy).
- `data_age_secs` measured from the actual exchange close (session-close mapping
  verified; DST/early-close handled).
- `R2_DATA_UNKNOWN` can pass on GENUINELY MEASURED inputs, not fabricated ones.

As of the latest audit, feed is IEX_ONLY → these preconditions are UNMET. The
sleeve therefore remains DISABLED regardless of signature until data qualifies.

## 6. Stop / kill conditions (automatic, fail-closed)

- Any model reaching `retire_min_obs` (120) with mean < −`retire_band` (−0.002)
  is RETIRED by the existing tracker logic; sleeve weight → 0.
- Any divergence latch, reconciliation failure, or causality violation HALTS the
  session; no learning, no new risk (existing PaperDaemon/paper_loop behavior).
- Any reserve-floor breach, unsettled-proceeds reuse, or non-finite broker price
  fails closed (existing reserve/venue guards).
- Owner may revoke activation at any time; revocation returns the sleeve to
  zero weight immediately.

## 7. What activation does NOT do

- Does NOT modify frozen Batch E constants or any frozen protocol.
- Does NOT enable Phase 2 promotion/probe authority (separate v4 3/6 null-suite
  + owner approval still required).
- Does NOT wire the hierarchical allocator into the live runner.
- Does NOT permit live capital, leverage, or shorts.
- Does NOT tune any threshold against backtest results.

## 8. Operational soak (only after activation + data qualification)

If activated, run a persistent, restart-safe PAPER soak measuring OPERATIONAL
reliability, not profitability: accounting/cash-conservation violations,
duplicate/unresolved orders, divergence/recovery, restart/replay correctness,
data-freshness handling, complete decision→order→fill→maturity audit trails.
A ~3-month window has negligible statistical power for edge and must not be
read as a profitability test.

## 9. Authorization (REQUIRED — currently UNSIGNED)

Activation requires ALL of the following, recorded explicitly:

- [ ] Data preconditions (§5) verified on the intended universe (CONSOLIDATED
      feed + measured quoted spread / validated cost model).
- [ ] Null-suite for the relevant protocol passed and independently reproduced.
- [ ] Owner confirms paper-only scope and understands provisional ≠ edge.
- [ ] Owner signature + date + commit SHA recorded below.
