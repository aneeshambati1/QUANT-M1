#!/usr/bin/env python3
"""Freeze the experimental-sleeve protocol BEFORE any out-of-sample run.

Registers H1-H4 (mapped to T1-T4) as pre-registered trials in the existing
hash-chained governor.TrialLedger, using research.protocol.fingerprint and
panel_key for dedup / content-drift identity. This script ONLY freezes; it does
not run experiments, record results, or grant authority.

Per the protocol: activation regions, parameters, holding/exit rules, cost model
and stopping rule are frozen here; every later configuration change must be
registered as a NEW trial (incrementing the search count M).

RESEARCH / PAPER ONLY. No live capital. Risk Kernel remains final authority.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quant_m1.data.loader import load_csv, panel_from_frame
from quant_m1.research.governor import TrialLedger, LedgerError
from quant_m1.research.protocol import fingerprint, panel_key, ProtocolError


# Frozen hypothesis specifications. Activation regions are causal (F_t-measurable)
# and frozen here; thresholds are policy placeholders, NOT calibrated on OOS.
FROZEN_HYPOTHESES = [
    {
        "trial_id": "sleeve_H1_T1",
        "family": "momentum",
        "hypothesis": ("Cross-asset relative-strength rotation (21-session return / "
                       "trailing realized vol, top 20%) adds net marginal Sharpe in "
                       "persistent low-vol uptrends; 5-session max hold."),
        "config": {
            "strategy": "T1", "lookback": 21, "top_frac": 0.2,
            "horizon_max": 5, "activation": "low_vol_uptrend_frozen",
            "cost_bps_per_leg": 10, "stress_multiplier": 2,
            "exit": "time_stop_or_thesis_break", "vol_unit": "per_session",
            "tier_min": 0, "tier0_scope": "coarse_falsification_only",
        },
    },
    {
        "trial_id": "sleeve_H2_T2",
        "family": "momentum",
        "hypothesis": ("Volatility-normalized breakout continuation: ATR_short/ATR_long "
                       "< 0.7, close > prior 20-session high, volume >= 1.5x 20-session "
                       "average, close in upper 40% of range; 5-session max hold."),
        "config": {
            "strategy": "T2", "atr_window": 14, "range_window": 20,
            "compression_ratio": 0.7, "volume_multiple": 1.5,
            "horizon_max": 5, "cost_bps_per_leg": 10, "stress_multiplier": 2,
            "exit": "time_stop_or_thesis_break", "vol_unit": "per_session",
            "tier_min": 1, "tier0_scope": "not_testable",
        },
    },
    {
        "trial_id": "sleeve_H3_T3",
        "family": "reversal",
        "hypothesis": ("Liquidity-shock short-term reversal: 5-session downside "
                       "dislocation z <= -2, verified liquidity stress, spread <= "
                       "max_spread_bps, no adverse-event veto; 3-session max hold."),
        "config": {
            "strategy": "T3", "dislocation_window": 5, "z_threshold": 2.0,
            "max_spread_bps": 50.0, "horizon_max": 3,
            "cost_bps_per_leg": 10, "stress_multiplier": 2,
            "exit": "time_stop_or_thesis_break", "vol_unit": "per_session",
            "tier_min": 1, "tier0_scope": "not_testable",
        },
    },
    {
        "trial_id": "sleeve_H4_T4",
        "family": "carry",
        "hypothesis": ("Defensive correlation/vol-state timing: trailing avg cross-asset "
                       "correlation >= frozen 0.75 risk-off threshold rotates into "
                       "predeclared defensive ETFs; reduces drawdown at lower cost than "
                       "chasing; 10-session max hold."),
        "config": {
            "strategy": "T4", "corr_window": 63, "risk_off_threshold": 0.75,
            "defensive_symbols": ["TLT", "GLD", "IEF"], "horizon_max": 10,
            "cost_bps_per_leg": 10, "stress_multiplier": 2,
            "exit": "time_stop_or_regime_normalization", "vol_unit": "per_session",
            "tier_min": 0, "tier0_scope": "coarse_falsification_only",
        },
    },
]


def freeze(ledger_path: str, panel, commit: str, seed: int = 0) -> dict:
    """Register all frozen hypotheses. Idempotent per fingerprint; refuses drift.

    Returns a manifest of registered trial_ids + config hashes. Does NOT run
    experiments or record results.
    """
    if not commit or not commit.strip():
        raise ProtocolError("commit SHA required")
    led = TrialLedger(ledger_path)
    pk = panel_key(panel)
    registered = []
    for spec in FROZEN_HYPOTHESES:
        cfg = dict(spec["config"])
        fp = fingerprint(spec["family"], cfg, panel)
        # Dedup: identical fingerprint already registered -> skip (idempotent).
        if any(t.get("config", {}).get("fingerprint") == fp for t in led.trials()):
            registered.append({"trial_id": spec["trial_id"], "fingerprint": fp,
                               "status": "already_frozen"})
            continue
        cfg["fingerprint"] = fp
        led.register_trial(
            trial_id=spec["trial_id"], commit=commit, family=spec["family"],
            hypothesis=spec["hypothesis"], config=cfg, seed=int(seed),
            data_vintage=panel.vintage, note="experimental-sleeve pre-registration (freeze only)",
            panel_key=pk, content_hash=panel.content_hash,
        )
        registered.append({"trial_id": spec["trial_id"], "fingerprint": fp,
                           "status": "frozen"})
    return {"ledger": ledger_path, "n_trials_total": led.n_trials(),
            "registered": registered, "grants_authority": False}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="evidence/panel_real_v1.csv")
    ap.add_argument("--ledger", default="evidence/sleeve_trial_ledger.jsonl")
    ap.add_argument("--commit", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    panel = load_csv(args.panel, vintage="frozen_v1", label="experimental-sleeve freeze")
    manifest = freeze(args.ledger, panel, args.commit, args.seed)
    import json
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
