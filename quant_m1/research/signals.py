"""Price-based signal families with an explicit information cutoff.

``as_of`` is the last row index whose close is available to the decision.
When omitted, the legacy convention ``as_of=i`` is preserved. A decision
executed at session i using information through i-1 must pass ``as_of=i-1``.

This module validates the supplied panel structure and cutoff. It does not
claim that a back-adjusted or otherwise non-point-in-time panel is PIT data.

RESEARCH ONLY. No order routing and no alpha claim.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _validated_cutoff(
    close: pd.DataFrame,
    i: int,
    as_of: int | None,
) -> int:
    if not isinstance(close, pd.DataFrame):
        raise TypeError("close must be a pandas DataFrame")
    if close.empty or len(close.columns) == 0:
        raise ValueError("close panel must contain rows and symbols")
    if close.columns.has_duplicates:
        raise ValueError("close panel contains duplicate symbols")

    for name, value in (("i", i), ("as_of", as_of)):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int)
        ):
            raise ValueError(f"{name} must be an integer row index")

    if i < 0 or i >= len(close):
        raise ValueError("i is outside the close panel")

    cutoff = i if as_of is None else as_of
    if cutoff < 0 or cutoff >= len(close):
        raise ValueError("as_of is outside the close panel")
    if cutoff > i:
        raise ValueError("as_of cannot follow the referenced session")

    try:
        index = pd.DatetimeIndex(close.index)
        index = (
            index.tz_localize("UTC")
            if index.tz is None
            else index.tz_convert("UTC")
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("close panel requires valid timestamps") from exc

    if index.hasnans or index.has_duplicates:
        raise ValueError("close panel contains invalid or duplicate timestamps")
    if not index.is_monotonic_increasing:
        raise ValueError("close panel timestamps must be increasing")

    return cutoff


def rank_signal(
    close: pd.DataFrame,
    i: int,
    lookback: int,
    contrarian: bool,
    *,
    as_of: int | None = None,
) -> np.ndarray:
    """Return the existing cross-sectional rank signal at an explicit cutoff.

    Missing or nonpositive prices anywhere in the two required observations
    produce a zero vector. The signal never substitutes a future observation.
    """
    cutoff = _validated_cutoff(close, i, as_of)

    if (
        isinstance(lookback, bool)
        or not isinstance(lookback, int)
        or lookback < 1
    ):
        raise ValueError("lookback must be an integer >= 1")
    if not isinstance(contrarian, bool):
        raise ValueError("contrarian must be bool")

    n = len(close.columns)

    # Preserve the legacy warm-up boundary:
    # a signal is not available until cutoff is strictly greater than lookback.
    if cutoff <= lookback:
        return np.zeros(n, dtype=float)

    current = close.iloc[cutoff]
    previous = close.iloc[cutoff - lookback]

    current_values = pd.to_numeric(
        current, errors="coerce"
    ).to_numpy(dtype=float)
    previous_values = pd.to_numeric(
        previous, errors="coerce"
    ).to_numpy(dtype=float)

    if (
        not np.all(np.isfinite(current_values))
        or not np.all(np.isfinite(previous_values))
        or np.any(current_values <= 0.0)
        or np.any(previous_values <= 0.0)
    ):
        return np.zeros(n, dtype=float)

    returns = pd.Series(
        current_values / previous_values - 1.0,
        index=close.columns,
    )
    if not np.all(np.isfinite(returns.to_numpy(dtype=float))):
        return np.zeros(n, dtype=float)

    ranks = returns.rank(method="average")
    k = max(1, n // 5)

    if contrarian:
        return np.where(
            ranks <= k,
            0.001,
            np.where(ranks > n - k, -0.001, 0.0),
        ).astype(float)

    return np.where(
        ranks > n - k,
        0.001,
        np.where(ranks <= k, -0.001, 0.0),
    ).astype(float)


def momentum_signal(
    close: pd.DataFrame,
    i: int,
    lookback: int = 21,
    *,
    as_of: int | None = None,
) -> np.ndarray:
    return rank_signal(
        close, i, lookback, False, as_of=as_of
    )


def reversal_signal(
    close: pd.DataFrame,
    i: int,
    lookback: int = 5,
    *,
    as_of: int | None = None,
) -> np.ndarray:
    return rank_signal(
        close, i, lookback, True, as_of=as_of
    )
