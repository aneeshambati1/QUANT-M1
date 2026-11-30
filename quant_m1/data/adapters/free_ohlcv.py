"""Provider-neutral free-feed OHLCV adapter (exploratory grade).

Reuses the EXISTING multi_source.MultiSourceArchive (append-only, drift
detection, delisted retention) and loader.panel_from_frame. Fetchers are
injected callables so the tested core needs no network/keys.

HONEST SCOPE: free feeds are typically active-only and non-PIT. This adapter
sets capability flags CONSERVATIVELY: ohlcv/corporate_actions only when actually
verified; delisted_coverage and pit_timestamps remain False unless the caller
explicitly verifies them. The returned panel is labelled PROVISIONAL and can
never pass as Tier-1 confirmatory. See PIT_DATA_ACCEPTANCE_SPEC.md.

RESEARCH / PAPER ONLY. Grants no authority. Routes no orders.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd

from ..capabilities import DataCapabilities
from ..loader import PricePanel, panel_from_frame
from ..multi_source import MultiSourceArchive

# An OHLCV fetcher returns list of dicts with keys:
#   date (YYYY-MM-DD), open, high, low, close, volume  (all finite, positive prices)
OHLCVFetcher = Callable[[str], List[dict]]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class FreeFeedResult:
    panel: PricePanel
    capabilities: DataCapabilities
    archive_counts: Dict[str, int]
    label: str
    grants_authority: bool = False

    def as_dict(self) -> dict:
        return {
            "panel": self.panel.as_dict(),
            "capabilities": self.capabilities.report(),
            "archive_counts": self.archive_counts,
            "label": self.label,
            "grants_authority": False,
        }


def ingest_ohlcv(
    archive: MultiSourceArchive,
    symbols: List[str],
    provider: str,
    fetcher: OHLCVFetcher,
    *,
    received_at: Optional[str] = None,
) -> Tuple[Dict[str, int], pd.DataFrame]:
    """Fetch OHLCV per symbol, archive closes (drift-safe), build a close frame.

    Returns (aggregate archive counts, close DataFrame indexed by UTC date).
    Never overwrites a frozen bar; drift is recorded by the archive.
    """
    stamp = received_at or _now()
    totals = {"NEW": 0, "UNCHANGED": 0, "DRIFT": 0}
    series: Dict[str, Dict[str, float]] = {}
    for sym in symbols:
        rows = fetcher(sym)
        clean: Dict[str, float] = {}
        for r in rows:
            d = r["date"]
            c = float(r["close"])
            if c != c or c <= 0:
                continue
            # Validate OHLC integrity before archiving.
            o, h, l = float(r["open"]), float(r["high"]), float(r["low"])
            if not (h >= max(o, c) and l <= min(o, c) and h >= l):
                raise ValueError(f"invalid OHLC for {sym} {d}")
            status = archive.ingest(sym, d, provider, c, stamp)
            totals[status] += 1
            clean[d] = c
        series[sym] = clean
    if not series:
        raise ValueError("no symbols fetched")
    df = pd.DataFrame(series)
    df.index = pd.to_datetime(df.index, utc=True)
    df = df.sort_index()
    df = df.dropna(how="any")  # require complete cross-section per session
    return totals, df


def build_free_panel(
    archive_path: str,
    symbols: List[str],
    provider: str,
    fetcher: OHLCVFetcher,
    *,
    vintage: str,
    corporate_actions_verified: bool = False,
    delisted_verified: bool = False,
    pit_verified: bool = False,
) -> FreeFeedResult:
    """Ingest + build a PROVISIONAL panel + conservative capability flags.

    delisted_verified / pit_verified default False and must only be set True
    after genuine vendor verification against PIT_DATA_ACCEPTANCE_SPEC.md.
    """
    archive = MultiSourceArchive(archive_path)
    counts, df = ingest_ohlcv(archive, symbols, provider, fetcher)
    if df.shape[0] < 40 or df.shape[1] < 2:
        raise ValueError("free feed produced insufficient panel (<40 rows or <2 symbols)")

    flags = {
        "close_prices": True,
        "ohlcv": True,                      # we fetched OHLCV
        "corporate_actions": bool(corporate_actions_verified),
        "delisted_coverage": bool(delisted_verified),
        "pit_timestamps": bool(pit_verified),
        "volatility_data": True,            # derivable from OHLCV
    }
    caps = DataCapabilities(flags=flags, source_label=f"free_feed:{provider}")
    label = ("PROVISIONAL - free feed, active-only, NON-PIT unless verified; "
             "exploratory only, not Tier-1 confirmatory")
    panel = panel_from_frame(df, source=f"free:{provider}", vintage=vintage,
                             pit=bool(pit_verified), label=label)
    return FreeFeedResult(panel=panel, capabilities=caps,
                          archive_counts=counts, label=label)


# ---- Real provider adapters (require network + keys; NOT unit-tested) ------

def alphavantage_ohlcv_fetcher(api_key_env: str = "ALPHAVANTAGE_API_KEY",
                               outputsize: str = "full") -> OHLCVFetcher:
    """Alpha Vantage TIME_SERIES_DAILY_ADJUSTED. Free tier ~25 calls/day.

    Version-sensitive; verify against current API. Active-only, non-PIT.
    """
    def _fetch(sym: str) -> List[dict]:
        import requests
        key = os.environ[api_key_env]
        url = ("https://www.alphavantage.co/query?function=TIME_SERIES_DAILY_ADJUSTED"
               f"&symbol={sym}&outputsize={outputsize}&apikey={key}")
        js = requests.get(url, timeout=30).json()
        ts = js.get("Time Series (Daily)", {})
        out = []
        for d, v in ts.items():
            out.append({
                "date": d,
                "open": float(v["1. open"]), "high": float(v["2. high"]),
                "low": float(v["3. low"]), "close": float(v["4. close"]),
                "volume": float(v.get("6. volume", v.get("5. volume", 0))),
            })
        return out
    return _fetch
