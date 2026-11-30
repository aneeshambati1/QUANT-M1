"""Phase 2 strategy contracts (Mission 7, E6/J4). DISABLED until data exists.

T5 post-earnings-announcement drift (Tier 2: PIT equity + fundamentals +
earnings/consensus timestamps). T6 timestamped news continuation (Tier 3:
publication/availability timestamps + intraday bars + spread/NBBO).

Both are registered DISABLED and unavailable on the current close-only Tier-0
panel. They must never run on ETF-only closes or fabricated event replay.
"""

from .registration import build_phase2_contracts, register_phase2

__all__ = ["build_phase2_contracts", "register_phase2"]
