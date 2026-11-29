"""Survivor timestamp normalization (naive + mixed-offset aware) and strict PIT.

Canonical home: quant_m1.research.survivor_factors (research layer). The old
scripts.run_simulation helpers were removed with the experimental runner path.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_m1.research.survivor_factors import load_survivors_safe, survivors_before

def _write(tmp_path, idx):
    df = pd.DataFrame({"XFIN": np.arange(len(idx), dtype=float)}, index=idx)
    p = tmp_path / "s.csv"
    df.to_csv(p)
    return str(p)

def test_naive_localized_to_utc(tmp_path):
    df = load_survivors_safe(_write(tmp_path, pd.date_range("2019-01-31", periods=6, freq="ME")))
    assert df is not None and str(df.index.tz) == "UTC" and df.index.is_monotonic_increasing

def test_aware_mixed_offsets_converted(tmp_path):
    idx = pd.date_range("2019-01-31", periods=6, freq="ME", tz="US/Eastern")
    df = load_survivors_safe(_write(tmp_path, idx))
    assert df is not None and str(df.index.tz) == "UTC"

def test_duplicate_timestamps_fail_closed(tmp_path):
    idx = pd.DatetimeIndex(["2019-01-31", "2019-01-31", "2019-02-28"])
    assert load_survivors_safe(_write(tmp_path, idx)) is None

def test_missing_and_none(tmp_path):
    assert load_survivors_safe(None) is None
    assert load_survivors_safe(str(tmp_path / "nope.csv")) is None

def test_strict_no_lookahead():
    idx = pd.date_range("2019-01-31", periods=6, freq="ME", tz="UTC")
    df = pd.DataFrame({"XFIN": np.arange(6.0)}, index=idx)
    t = pd.Timestamp("2019-03-31", tz="UTC")
    hist = survivors_before(df, t)
    assert (hist.index < t).all() and t not in hist.index and len(hist) == 2

def test_naive_survivors_vs_aware_date(tmp_path):
    df = load_survivors_safe(_write(tmp_path, pd.date_range("2019-01-31", periods=6, freq="ME")))
    t = pd.Timestamp("2019-04-30", tz="UTC")
    hist = survivors_before(df, t)
    assert (hist.index < t).all()
