"""Price-based signal families with an EXPLICIT decision cutoff.

as_of is the last session index whose close is available at decision time.
Default as_of=None preserves the legacy convention (as_of=i, i.e. the signal
is known after close[i]). For a decision made BEFORE close[i] and executed at
close[i], callers MUST pass as_of=i-1. Execution must occur at a session
strictly after as_of. RESEARCH ONLY; non-PIT panel; no alpha claim.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

def rank_signal(close, i, lookback, contrarian, *, as_of=None):
    n=len(close.columns)
    a=i if as_of is None else as_of
    if a < lookback+1:
        return np.zeros(n)
    ret=close.iloc[a]/close.iloc[a-lookback]-1.0
    ranks=ret.rank(); k=max(1,n//5)
    if contrarian:
        return np.where(ranks<=k,0.001,np.where(ranks>n-k,-0.001,0.0))
    return np.where(ranks>n-k,0.001,np.where(ranks<=k,-0.001,0.0))

def momentum_signal(close,i,lookback=21,*,as_of=None):
    return rank_signal(close,i,lookback,False,as_of=as_of)

def reversal_signal(close,i,lookback=5,*,as_of=None):
    return rank_signal(close,i,lookback,True,as_of=as_of)
