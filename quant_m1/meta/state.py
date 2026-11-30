"""Market state classification. Seed of Organ 1 (Unified Market World Model).

Every field is Optional because UNKNOWN must be representable. A missing
observation is not zero; treating it as zero is failure mode D7.

Batch 2 (E1): a causal MarketStateVector is appended below. It computes macro
and opportunity features using ONLY prior information, preserves UNKNOWN, and
never lets future data affect past classifications. The original MarketState
and its interface are preserved unchanged for existing callers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

class Regime(Enum):
    UNKNOWN = "unknown"
    CALM = "calm"
    ELEVATED = "elevated"
    RISK_OFF = "risk_off"
    CRISIS = "crisis"

# POLICY assumptions, not empirically calibrated thresholds.
CORR_ELEVATED = 0.60
CORR_RISK_OFF = 0.75
CORR_CRISIS = 0.85

LIQUIDITY_SHOCK = 0.35
DISAGREEMENT_HIGH = 0.60

def _finite_number(value: object) -> bool:
    """True only for finite real numeric values; bool is not a number here."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )

def _nonnegative_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0

def _parse_utc(value: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("as_of must be a non-empty ISO-8601 timestamp")

    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("as_of must be a valid ISO-8601 timestamp") from exc

    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("as_of must be timezone-aware UTC")

    if dt.utcoffset().total_seconds() != 0:
        raise ValueError("as_of must be expressed in UTC")

    return dt.astimezone(timezone.utc)

def classify_regime(avg_corr: Optional[float]) -> Regime:
    """Correlation-driven regime. UNKNOWN is never silently mapped to CALM."""
    if avg_corr is None:
        return Regime.UNKNOWN

    if not _finite_number(avg_corr) or not -1.0 <= avg_corr <= 1.0:
        return Regime.UNKNOWN

    if avg_corr >= CORR_CRISIS:
        return Regime.CRISIS
    if avg_corr >= CORR_RISK_OFF:
        return Regime.RISK_OFF
    if avg_corr >= CORR_ELEVATED:
        return Regime.ELEVATED
    return Regime.CALM

def effective_breadth_var(n_assets: int, avg_corr: float) -> float:
    """Variance-based effective breadth.

    N_eff = N / (1 + (N-1) rho).

    Returns 0.0 for invalid input rather than fabricating usable breadth.
    """
    if not isinstance(n_assets, int) or isinstance(n_assets, bool):
        return 0.0
    if n_assets < 1:
        return 0.0
    if not _finite_number(avg_corr):
        return 0.0
    if not -1.0 <= avg_corr <= 1.0:
        return 0.0

    lo = -1.0 / max(n_assets - 1, 1)
    if not lo < avg_corr <= 1.0:
        return 0.0

    denom = 1.0 + (n_assets - 1) * avg_corr
    if not math.isfinite(denom) or denom <= 0.0:
        return 0.0

    result = n_assets / denom
    if not math.isfinite(result):
        return 0.0

    return float(min(result, n_assets))

@dataclass(frozen=True)
class MarketState:
    """Immutable observation bundle. One instance per decision cycle.

    as_of must be a timezone-aware UTC ISO-8601 timestamp.
    The caller remains responsible for point-in-time data correctness.
    """
    as_of: str
    avg_corr: Optional[float] = None
    vol_ann: Optional[float] = None
    liquidity_score: Optional[float] = None
    data_age_secs: Optional[int] = None
    model_disagreement: Optional[float] = None
    execution_divergent: bool = False
    drawdown_bps: int = 0
    drawdown_trigger_bps: int = 1_000
    tau_data_secs: int = 120
    cost_exceeds_edge: bool = False
    n_assets: int = 0

    def __post_init__(self) -> None:
        _parse_utc(self.as_of)

        if self.avg_corr is not None:
            if not _finite_number(self.avg_corr):
                raise ValueError("avg_corr must be finite")
            if not -1.0 <= self.avg_corr <= 1.0:
                raise ValueError("avg_corr must be in [-1, 1]")

        if self.vol_ann is not None:
            if not _finite_number(self.vol_ann) or self.vol_ann < 0.0:
                raise ValueError("vol_ann must be finite and >= 0")

        if self.liquidity_score is not None:
            if not _finite_number(self.liquidity_score):
                raise ValueError("liquidity_score must be finite")
            if not 0.0 <= self.liquidity_score <= 1.0:
                raise ValueError("liquidity_score must be in [0, 1]")

        if self.model_disagreement is not None:
            if not _finite_number(self.model_disagreement):
                raise ValueError("model_disagreement must be finite")
            if not 0.0 <= self.model_disagreement <= 1.0:
                raise ValueError("model_disagreement must be in [0, 1]")

        if self.data_age_secs is not None:
            if not _nonnegative_int(self.data_age_secs):
                raise ValueError("data_age_secs must be a nonnegative integer")

        if not isinstance(self.tau_data_secs, int) or isinstance(
            self.tau_data_secs, bool
        ):
            raise ValueError("tau_data_secs must be an integer")
        if self.tau_data_secs < 1:
            raise ValueError("tau_data_secs must be >= 1")

        if not isinstance(self.drawdown_bps, int) or isinstance(
            self.drawdown_bps, bool
        ):
            raise ValueError("drawdown_bps must be an integer")

        if not isinstance(self.drawdown_trigger_bps, int) or isinstance(
            self.drawdown_trigger_bps, bool
        ):
            raise ValueError("drawdown_trigger_bps must be an integer")
        if self.drawdown_trigger_bps < 1:
            raise ValueError("drawdown_trigger_bps must be >= 1")

        if not isinstance(self.n_assets, int) or isinstance(self.n_assets, bool):
            raise ValueError("n_assets must be an integer")
        if self.n_assets < 0:
            raise ValueError("n_assets must be >= 0")

        if not isinstance(self.execution_divergent, bool):
            raise ValueError("execution_divergent must be bool")

        if not isinstance(self.cost_exceeds_edge, bool):
            raise ValueError("cost_exceeds_edge must be bool")

    @property
    def regime(self) -> Regime:
        return classify_regime(self.avg_corr)

    @property
    def data_unknown(self) -> bool:
        """Volatility and liquidity are required for allocation decisions."""
        return self.vol_ann is None or self.liquidity_score is None

    @property
    def data_stale(self) -> bool:
        if self.data_age_secs is None:
            return True
        return self.data_age_secs > self.tau_data_secs

    @property
    def liquidity_shock(self) -> bool:
        if self.liquidity_score is None:
            return False
        return self.liquidity_score < LIQUIDITY_SHOCK

    @property
    def high_disagreement(self) -> bool:
        if self.model_disagreement is None:
            return False
        return self.model_disagreement >= DISAGREEMENT_HIGH

    @property
    def drawdown_breached(self) -> bool:
        return self.drawdown_bps >= self.drawdown_trigger_bps

    @property
    def breadth(self) -> float:
        if self.avg_corr is None or self.n_assets < 1:
            return 0.0
        return effective_breadth_var(self.n_assets, self.avg_corr)


# ===========================================================================
# Batch 2 (E1): Causal market-state vector. ADDITIVE. Original MarketState
# above is unchanged. All features use only information available at as_of.
# Missing inputs remain None (UNKNOWN); they are never fabricated as zero.
# No retrospective HMM fitting; rolling/expanding windows only.
# ===========================================================================

def _opt_finite(value: object) -> Optional[float]:
    """Return float if finite real number, else None (UNKNOWN)."""
    if _finite_number(value):
        return float(value)
    return None


def realized_volatility(returns: list, window: int) -> Optional[float]:
    """Std of the LAST `window` returns ending at the cutoff. Causal.

    Returns None if fewer than 2 usable observations. Never uses future rows.
    """
    if isinstance(window, bool) or not isinstance(window, int) or window < 2:
        return None
    if not isinstance(returns, (list, tuple)):
        return None
    usable = [float(r) for r in returns if _finite_number(r)]
    if len(usable) < 2:
        return None
    tail = usable[-window:]
    if len(tail) < 2:
        return None
    mean = sum(tail) / len(tail)
    var = sum((x - mean) ** 2 for x in tail) / (len(tail) - 1)
    return math.sqrt(var) if var >= 0 else None


def trend_persistence(returns: list, window: int) -> Optional[float]:
    """Fraction of same-sign consecutive steps in the trailing window. Causal.

    Range [0,1]. None if insufficient data. Higher = more persistent direction.
    """
    if isinstance(window, bool) or not isinstance(window, int) or window < 2:
        return None
    if not isinstance(returns, (list, tuple)):
        return None
    usable = [float(r) for r in returns if _finite_number(r)]
    tail = usable[-window:]
    if len(tail) < 2:
        return None
    signs = [1 if x > 0 else (-1 if x < 0 else 0) for x in tail]
    pairs = list(zip(signs[:-1], signs[1:]))
    nonzero = [(a, b) for a, b in pairs if a != 0 and b != 0]
    if not nonzero:
        return None
    same = sum(1 for a, b in nonzero if a == b)
    return same / len(nonzero)


def directional_efficiency(prices: list, window: int) -> Optional[float]:
    """Kaufman efficiency ratio over trailing window: |net| / sum|steps|.

    Range [0,1]. None if insufficient data or zero path. Causal (uses prices
    up to and including the cutoff only).
    """
    if isinstance(window, bool) or not isinstance(window, int) or window < 2:
        return None
    if not isinstance(prices, (list, tuple)):
        return None
    usable = [float(p) for p in prices if _finite_number(p) and p > 0]
    tail = usable[-(window + 1):]
    if len(tail) < 2:
        return None
    net = abs(tail[-1] - tail[0])
    path = sum(abs(tail[i] - tail[i - 1]) for i in range(1, len(tail)))
    if path <= 0:
        return None
    return min(1.0, net / path)


def cross_sectional_dispersion(asset_returns: list) -> Optional[float]:
    """Std of asset returns at a single cross-section (one session). Causal.

    asset_returns is the list of per-asset returns observed AT the cutoff.
    None if fewer than 2 finite values.
    """
    if not isinstance(asset_returns, (list, tuple)):
        return None
    usable = [float(r) for r in asset_returns if _finite_number(r)]
    if len(usable) < 2:
        return None
    mean = sum(usable) / len(usable)
    var = sum((x - mean) ** 2 for x in usable) / (len(usable) - 1)
    return math.sqrt(var) if var >= 0 else None


def leadership_concentration(weights: list) -> Optional[float]:
    """Herfindahl of leading weights (e.g., sector leadership shares).

    Range (0,1]. None if empty/invalid. Higher = more concentrated leadership.
    Inputs must be nonnegative and sum > 0; they are normalized internally.
    """
    if not isinstance(weights, (list, tuple)):
        return None
    usable = [float(w) for w in weights if _finite_number(w) and w >= 0]
    total = sum(usable)
    if not usable or total <= 0:
        return None
    shares = [w / total for w in usable]
    return sum(s * s for s in shares)


def volatility_percentile(vol_history: list, current_vol: Optional[float]) -> Optional[float]:
    """Percentile rank of current_vol within PRIOR vol_history. Causal.

    vol_history must contain only vols known strictly before the cutoff.
    Range [0,1]. None if history empty or current unknown.
    """
    cur = _opt_finite(current_vol)
    if cur is None:
        return None
    if not isinstance(vol_history, (list, tuple)):
        return None
    hist = [float(v) for v in vol_history if _finite_number(v)]
    if not hist:
        return None
    below = sum(1 for v in hist if v <= cur)
    return below / len(hist)


def atr_compression_ratio(atr_short: Optional[float], atr_long: Optional[float]) -> Optional[float]:
    """ATR_short / ATR_long. <1 compression, >1 expansion. Causal inputs only.

    None if either unknown or long <= 0.
    """
    s = _opt_finite(atr_short)
    l = _opt_finite(atr_long)
    if s is None or l is None or l <= 0 or s < 0:
        return None
    return s / l


def abnormal_volume(volume: Optional[float], avg_volume: Optional[float]) -> Optional[float]:
    """volume / avg_volume. Causal (avg uses prior sessions only).

    None if either unknown or avg <= 0.
    """
    v = _opt_finite(volume)
    a = _opt_finite(avg_volume)
    if v is None or a is None or a <= 0 or v < 0:
        return None
    return v / a


@dataclass(frozen=True)
class MarketStateVector:
    """Causal macro + opportunity feature bundle for strategy routing (E1).

    Every feature is Optional; None means UNKNOWN/unavailable, never zero.
    as_of is the information cutoff. feature_timestamps records when each
    feature's underlying data was observed; callers must ensure all are <= as_of.
    This dataclass performs no fitting and grants no authority.
    """
    as_of: str
    # Macro features
    trend_persistence: Optional[float] = None
    directional_efficiency: Optional[float] = None
    sector_breadth: Optional[float] = None
    leadership_concentration: Optional[float] = None
    realized_vol: Optional[float] = None
    realized_vol_percentile: Optional[float] = None
    vol_of_vol: Optional[float] = None
    iv_term_structure: Optional[float] = None
    cross_sectional_dispersion: Optional[float] = None
    avg_pairwise_corr: Optional[float] = None
    liquidity_stress: Optional[float] = None
    spread_deterioration: Optional[float] = None
    # Opportunity features (instrument-level aggregates or per-target)
    atr_compression: Optional[float] = None
    vol_adjusted_dislocation: Optional[float] = None
    abnormal_volume: Optional[float] = None
    breakout_confirmation: Optional[bool] = None
    reversal_eligibility: Optional[bool] = None
    event_catalyst_flag: Optional[bool] = None
    thesis_invalidation_flag: Optional[bool] = None
    feature_timestamps: Optional[dict] = None

    def __post_init__(self) -> None:
        cutoff = _parse_utc(self.as_of)
        bounded = {
            "trend_persistence": (0.0, 1.0),
            "directional_efficiency": (0.0, 1.0),
            "realized_vol_percentile": (0.0, 1.0),
            "leadership_concentration": (0.0, 1.0),
        }
        nonneg = {
            "sector_breadth", "realized_vol", "vol_of_vol",
            "cross_sectional_dispersion", "liquidity_stress",
            "spread_deterioration", "atr_compression", "abnormal_volume",
        }
        for name, (lo, hi) in bounded.items():
            v = getattr(self, name)
            if v is not None:
                if not _finite_number(v) or not lo <= v <= hi:
                    raise ValueError(f"{name} must be finite in [{lo}, {hi}]")
        for name in nonneg:
            v = getattr(self, name)
            if v is not None:
                if not _finite_number(v) or v < 0:
                    raise ValueError(f"{name} must be finite and >= 0")
        if self.iv_term_structure is not None and not _finite_number(self.iv_term_structure):
            raise ValueError("iv_term_structure must be finite")
        if self.vol_adjusted_dislocation is not None and not _finite_number(self.vol_adjusted_dislocation):
            raise ValueError("vol_adjusted_dislocation must be finite")
        if self.avg_pairwise_corr is not None:
            if not _finite_number(self.avg_pairwise_corr) or not -1.0 <= self.avg_pairwise_corr <= 1.0:
                raise ValueError("avg_pairwise_corr must be in [-1, 1]")
        for name in ("breakout_confirmation", "reversal_eligibility",
                     "event_catalyst_flag", "thesis_invalidation_flag"):
            v = getattr(self, name)
            if v is not None and not isinstance(v, bool):
                raise ValueError(f"{name} must be bool or None")
        if self.feature_timestamps is not None:
            if not isinstance(self.feature_timestamps, dict):
                raise ValueError("feature_timestamps must be a dict")
            for key, ts in self.feature_timestamps.items():
                ft = _parse_utc(ts)
                if ft > cutoff:
                    raise ValueError(
                        f"feature {key} timestamp follows as_of (look-ahead)"
                    )

    @property
    def regime(self) -> Regime:
        """Reuse the existing correlation-driven classifier. UNKNOWN preserved."""
        return classify_regime(self.avg_pairwise_corr)

    def known_features(self) -> dict:
        out = {}
        for name in (
            "trend_persistence", "directional_efficiency", "sector_breadth",
            "leadership_concentration", "realized_vol", "realized_vol_percentile",
            "vol_of_vol", "iv_term_structure", "cross_sectional_dispersion",
            "avg_pairwise_corr", "liquidity_stress", "spread_deterioration",
            "atr_compression", "vol_adjusted_dislocation", "abnormal_volume",
            "breakout_confirmation", "reversal_eligibility",
            "event_catalyst_flag", "thesis_invalidation_flag",
        ):
            v = getattr(self, name)
            if v is not None:
                out[name] = v
        return out

    def unknown_features(self) -> tuple:
        known = set(self.known_features())
        all_names = {
            "trend_persistence", "directional_efficiency", "sector_breadth",
            "leadership_concentration", "realized_vol", "realized_vol_percentile",
            "vol_of_vol", "iv_term_structure", "cross_sectional_dispersion",
            "avg_pairwise_corr", "liquidity_stress", "spread_deterioration",
            "atr_compression", "vol_adjusted_dislocation", "abnormal_volume",
            "breakout_confirmation", "reversal_eligibility",
            "event_catalyst_flag", "thesis_invalidation_flag",
        }
        return tuple(sorted(all_names - known))

    def snapshot(self) -> dict:
        return {
            "as_of": self.as_of,
            "regime": self.regime.value,
            "known": self.known_features(),
            "unknown": list(self.unknown_features()),
            "grants_authority": False,
        }
