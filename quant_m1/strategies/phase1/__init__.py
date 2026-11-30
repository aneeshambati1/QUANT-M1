"""Phase 1 strategy implementations (Mission 4, E6).

T1 sector/thematic rotation, T2 volatility-normalized breakout, T3 liquidity-
shock reversal, T4 volatility-regime/defensive timing. Each strategy declares
required fields, verifies data availability, computes a causal signal, and
exposes activation/veto/horizon/expected-return/exit-invalidation/diagnostics.

No strategy authorizes capital. The Risk Kernel remains final. On the current
close-only non-PIT Tier-0 panel, strategies requiring OHLCV/volume/spread are
unavailable. Synthetic structural tests are NOT market validation.
"""

from .base import StrategySignal, Phase1Strategy
from .t1_rotation import SectorRotationStrategy
from .t4_defensive import DefensiveTimingStrategy

__all__ = [
    "StrategySignal",
    "Phase1Strategy",
    "SectorRotationStrategy",
    "DefensiveTimingStrategy",
]
