"""Bounded, causal probation evaluation via PAIRED marginal attribution.

Cost uses INCREMENTAL TURNOVER from identical starting holdings w0, not the
difference in gross exposure. Two books with equal gross but different
holdings have different turnover and therefore different incremental cost:

    turn(w) = ||w - w0||_1 + ||w||_1            (entry rebalance + exit to flat)
    dR = sum_i (w_cand_i - w_base_i) * R_i
         - cost_bps * (turn(w_cand) - turn(w_base)) / 10_000

This is the same estimand as the active leave-one-out path (rebalance then
mark to horizon), so probation and active evidence are comparable. With
w0=0 it reduces EXACTLY to legacy 2*cost_bps*(gross_cand-gross_base)/1e4.

One-shot keys, exact-horizon scoring with expiry, lossless aggregation, and
prediction-time regime are preserved. No orders, no authority, no Risk Kernel.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Mapping
import numpy as np
_TOL=1e-9

@dataclass
class _Pending:
    model_id:str; session:int; horizon_days:int; regime:str; symbols:tuple
    entry_marks:dict; w_base:np.ndarray; w_cand:np.ndarray; w0:np.ndarray; cost_bps:int

def marginal_observation(w_base,w_cand,entry_marks,exit_marks,symbols,cost_bps,start_weights=None):
    wb=np.asarray(w_base,float); wc=np.asarray(w_cand,float)
    w0=np.zeros_like(wb) if start_weights is None else np.asarray(start_weights,float)
    gross_diff=0.0
    for i,s in enumerate(symbols):
        gross_diff+=(wc[i]-wb[i])*(exit_marks[s]/entry_marks[s]-1.0)
    turn_base=float(np.abs(wb-w0).sum()+np.abs(wb).sum())
    turn_cand=float(np.abs(wc-w0).sum()+np.abs(wc).sum())
    cost_diff=cost_bps*(turn_cand-turn_base)/10_000.0
    return gross_diff-cost_diff

def paired_virtual_books(mu_base,prob_signal,cov,*,pi,allocator,risk_aversion=2.0,
                         current_weights=None,band_frac=0.0):
    if isinstance(pi,bool) or not isinstance(pi,(int,float)) or not (0.0<=pi<=1.0) or pi<=0.0:
        return None
    mb=np.asarray(mu_base,float); ps=np.asarray(prob_signal,float); C=np.asarray(cov,float)
    if mb.ndim!=1 or mb.size<1 or ps.shape!=mb.shape: return None
    if not (np.all(np.isfinite(mb)) and np.all(np.isfinite(ps)) and np.all(np.isfinite(C))): return None
    if C.shape!=(mb.size,mb.size): return None
    mu_cand=(1.0-pi)*mb+pi*ps
    try:
        base=allocator(mb,C,risk_aversion=risk_aversion,current_weights=current_weights,band_frac=band_frac)
        cand=allocator(mu_cand,C,risk_aversion=risk_aversion,current_weights=current_weights,band_frac=band_frac)
    except Exception:
        return None
    if not getattr(base,"solver_ok",False) or not getattr(cand,"solver_ok",False): return None
    wb=np.clip(np.asarray(base.weights,float),0,None); wc=np.clip(np.asarray(cand.weights,float),0,None)
    if wb.sum()>1: wb=wb/wb.sum()
    if wc.sum()>1: wc=wc/wc.sum()
    return wb,wc

@dataclass
class ProbationEvaluator:
    pending:dict=field(default_factory=dict); _seen:set=field(default_factory=set)
    last_completed:list=field(default_factory=list); expired:list=field(default_factory=list)

    def record(self,*,model_id,session,horizon_days,regime,baseline_weights,candidate_weights,
               symbols,entry_marks,cost_bps,start_weights=None):
        if not isinstance(model_id,str) or not model_id: raise ValueError("model_id")
        if not isinstance(regime,str) or not regime: raise ValueError("regime")
        if isinstance(session,bool) or not isinstance(session,int) or session<0: raise ValueError("session")
        if isinstance(horizon_days,bool) or not isinstance(horizon_days,int) or horizon_days<1: raise ValueError("horizon")
        if isinstance(cost_bps,bool) or not isinstance(cost_bps,int) or cost_bps<0: raise ValueError("cost")
        key=(model_id,session,horizon_days)
        if key in self.pending or key in self._seen: return False
        symbols=tuple(symbols)
        wb=np.asarray(baseline_weights,float); wc=np.asarray(candidate_weights,float)
        w0=np.zeros(len(symbols)) if start_weights is None else np.asarray(start_weights,float)
        if wb.shape!=(len(symbols),) or wc.shape!=(len(symbols),) or w0.shape!=(len(symbols),): return False
        if not (np.all(np.isfinite(wb)) and np.all(np.isfinite(wc)) and np.all(np.isfinite(w0))): return False
        if np.any(wb<-_TOL) or np.any(wc<-_TOL): return False
        if wb.sum()>1+_TOL or wc.sum()>1+_TOL: return False
        if any(not isinstance(entry_marks.get(s),int) or entry_marks[s]<=0 for s in symbols): return False
        self.pending[key]=_Pending(model_id,session,horizon_days,regime,symbols,dict(entry_marks),
                                   np.clip(wb,0,None),np.clip(wc,0,None),w0,cost_bps)
        return True

    def evaluate(self,session,marks):
        if isinstance(session,bool) or not isinstance(session,int): raise ValueError("session")
        completed=[]; drop=[]
        for key,p in self.pending.items():
            due=p.session+p.horizon_days
            if session<due: continue
            if session>due:
                self.expired.append({"model":p.model_id,"reason":"overdue"}); drop.append(key); continue
            if any(s not in marks or not isinstance(marks[s],int) or marks[s]<=0 for s in p.symbols):
                self.expired.append({"model":p.model_id,"reason":"missing_exit_marks"}); drop.append(key); continue
            val=marginal_observation(p.w_base,p.w_cand,p.entry_marks,marks,p.symbols,p.cost_bps,p.w0)
            if math.isfinite(val): completed.append({"model":p.model_id,"regime":p.regime,"value":val})
            drop.append(key)
        for key in drop: self._seen.add(key); del self.pending[key]
        self.last_completed=list(completed); return completed
