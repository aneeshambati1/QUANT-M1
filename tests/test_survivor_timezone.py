"""Survivor timestamp normalization and strict point-in-time filtering."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.run_simulation import _load_survivors_safe, _survivors_before

def _write(tmp_path, idx, cols=("XFIN", "ShareIss1Y")):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(0.005, 0.03, (len(idx), len(cols))),
                      index=idx, columns=list(cols))
    p = tmp_path / "survivors.csv"
    df.to_csv(p)
    return str(p)

def test_naive_index_localized_to_utc(tmp_path):
    idx = pd.date_range("2019-01-31", periods=6, freq="ME")  # tz-naive
    path = _write(tmp_path, idx)
    df = _load_survivors_safe(path)
    assert df is not None
    assert str(df.index.tz) == "UTC"
    assert df.index.is_monotonic_increasing

def test_aware_index_converted_to_utc(tmp_path):
    idx = pd.date_range("2019-01-31", periods=6, freq="ME", tz="US/Eastern")
    path = _write(tmp_path, idx)
    df = _load_survivors_safe(path)
    assert df is not None
    assert str(df.index.tz) == "UTC"

def test_duplicate_timestamps_fail_closed(tmp_path):
    idx = pd.DatetimeIndex(["2019-01-31", "2019-01-31", "2019-02-28"])
    path = _write(tmp_path, idx)
    assert _load_survivors_safe(path) is None

def test_missing_and_none_return_none(tmp_path):
    assert _load_survivors_safe(None) is None
    assert _load_survivors_safe(str(tmp_path / "nope.csv")) is None

def test_strict_no_lookahead_filter():
    idx = pd.date_range("2019-01-31", periods=6, freq="ME", tz="UTC")
    df = pd.DataFrame({"XFIN": np.arange(6.0)}, index=idx)
    t = pd.Timestamp("2019-03-31", tz="UTC")
    hist = _survivors_before(df, t)
    assert (hist.index < t).all()
    assert t not in hist.index  # same-day excluded (strict <)
    assert len(hist) == 2  # Jan, Feb only

def test_naive_survivors_compare_with_aware_date(tmp_path):
    idx = pd.date_range("2019-01-31", periods=6, freq="ME")  # naive
    path = _write(tmp_path, idx)
    df = _load_survivors_safe(path)
    t = pd.Timestamp("2019-04-30", tz="UTC")  # aware simulation date
    hist = _survivors_before(df, t)  # must not raise TypeError
    assert (hist.index < t).all()
