# EXPERIMENTAL SLEEVE PROTOCOL — Category B, Virtual, Paper-Only
# STATUS: PRE-REGISTRATION DRAFT. Must be hashed/frozen via research/protocol.py +
# governor.TrialLedger BEFORE any out-of-sample run. Additive; modifies no frozen
# protocol (phase2_probe_protocol_v4, batchA, batchE) and no capital-allocation rule.

## 0. Scope
Test the owner's hypothesis — "condition-specific higher-turnover strategies have
persistent after-cost edge the core gate misses" — as a FALSIFICATION exercise.
The sleeve is a VIRTUAL research ledger. It does not change Core/Tactical/Reserve
capital. No leverage, no shorts, no live capital. Risk Kernel remains final authority.

## 1. Virtual budget & accounting
- VIRTUAL_SLEEVE ledger, labelled, never fungible with real paper capital.
- Total sleeve cap = sleeve.SLEEVE_CAP_FRAC (0.10, frozen Batch E). Per-model cap =
  sleeve.MAX_MODEL_WEIGHT (0.05, frozen). Ex-ante sleeve risk <= 15% of portfolio
  vol/drawdown budget.
- Protected Reserve_Floor never spendable. Reserve_Bridge separate, disabled by
  default, settled-cash-only, duration-limited (reserve.py). No dual-use 1% bucket.
- Portfolio-level netting of Core+sleeve targets before simulation (hierarchical.py);
  separate virtual attribution ledgers retained.

## 2. Pre-registration & search accounting
- Freeze hypothesis, activation region S_t in F_t, parameters, holding/exit rules,
  cost model, stopping rule; commit config hash BEFORE first OOS run.
- Log EVERY configuration tested (including discarded) in the hash-chained trial
  registry; DSR/PBO use the true cumulative search count M.
- Activation regions frozen before OOS; no post-hoc threshold tuning on 2015-2024.

## 3. Hypotheses (mapped to implemented registry)
| ID | Hypothesis | Min tier | Tier-0 testable? | Kill |
|----|-----------|----------|------------------|------|
| H1=T1 | Sector/cross-asset relative-strength rotation adds net marginal Sharpe in persistent low-vol uptrends | 0 explore / 1 confirm | Coarse falsification only | net Sharpe<=0 or friction>gross edge |
| H2=T2 | Volatility-normalized breakout continuation (3-5d) | 1 | NO (needs OHLCV/volume) | false-breakout stop rate>60% or net edge<0 at 2x spread |
| H3=T3 | Liquidity-shock short-term reversal (1-5d), spread<=max_spread_bps | 1 | NO (needs spread/liquidity + event veto) | gap slippage erases expectancy |
| H4=T4 | Defensive vol-state timing reduces drawdown at lower cost than chasing | 0 explore / 1 confirm | Coarse falsification only | lags simple vol-targeting or fails 2022 fold |
T5/T6 remain disabled (Tier-2/3 PIT required).

## 4. Validation
- Purged walk-forward, embargo >= holding period, >=3 folds, fold-by-fold reporting.
- Stationary block bootstrap (Politis-Romano) + HAC bandwidth >= holding period.
- COST UNITS (never mix): per ONE-WAY leg base 10bp => 20bp round-trip, 40bp 4-leg.
  Stress 2x-3x per-leg + 2-3x stop slippage + opening-gap model.
- HURDLE: net INCREMENTAL utility vs a matched Core-only counterfactual after the
  candidate's OWN costs + switching + idle-cash drag. NOT "beat 326bp/yr" (that is
  another policy's historical cost, not an alpha hurdle for every candidate).
- Tier-0 results labelled PROVISIONAL_EXPLORATORY; never confirmatory.

## 5. Learning
- outcome_queue + MaturityQueue ONLY. Deprecate legacy immediate-callback path for
  any learning use. No pre-fill, same-session, or unrealized-MTM PnL updates.

## 6. Graduation B->C (paper-only; ALL required)
- Tier-1 OHLCV minimum (Tier-2/3 for event sleeves).
- >=60 independent non-overlapping matured episodes across >=2 volatility regimes,
  AND a pre-declared minimum-detectable-effect / power calculation (60 is a policy
  floor, not proof of statistical power).
- Lower 90% stationary-bootstrap bound of net incremental Sharpe > 0; point-estimate
  net OOS Sharpe > 1.0; survives 2x cost stress.
- PBO < 0.20 and DSR >= 0.95 as PRE-REGISTERED thresholds (weak power on short
  samples acknowledged; not universal laws).
- Zero Risk-Kernel / causality / reserve violations.
- Tier-0 can NEVER produce a Category C certificate.

## 7. Kill criteria (immediate demotion to 0 weight)
- Virtual sleeve drawdown > 10% of sleeve budget or > 1.5% portfolio contribution.
- Net attribution <= 0 after >=30 matured episodes with upper-90% bootstrap CI < 0.
- Turnover > pre-registered cap * 1.25, or whipsaw rate above ceiling.
- Any lookahead, fill-before-decision, or reserve-floor breach.
- An underpowered insignificant sample is INCONCLUSIVE, not auto-dead, not promoted.

## 8. Owner's dynamics as RESEARCH VARIABLES (virtual only)
- 70/30->60/40->80/20 weighting simulated INSIDE the virtual ledger; never a capital rule.
- Exits pre-registered: time stop + volatility-normalized thesis-break (explicit
  vol_unit) + portfolio DD stop.
- Rotation via rotation.py: settled cash -> enabled bridge -> minimal-cost Core trims;
  explicit 4-leg toll + hysteresis (now implemented); no same-day unsettled reuse.

## 9. Do NOT
- Add strategies because they worked historically; vary real capital split by backtest;
  dual-use the floor; learn from immediate PnL; bypass Kernel/netting/settlement;
  graduate on Tier-0; claim 200% or any edge before OOS confirmation; search thousands
  of combos without adjusting M; add new architecture before data upgrade + falsification.

## 10. Tier-0 explicit limits
Cannot test intraday stops, early same-day exits, opening-gap slippage, stressed spread
widening, survivorship-free cross-section, or event-time causality. ~16 independent vol
regimes in 10yr; 10 ETFs span ~2-3 macro factors. Most candidates are expected to die;
that is a successful research outcome.

## 11. Risk disclosure
Paper/research only; not investment advice; no profitability claimed. The repo records
0 survivors / 13 trials and no demonstrated edge. High-turnover conditional strategies
carry material tail, cost, and regime risk. Live capital out of scope.
