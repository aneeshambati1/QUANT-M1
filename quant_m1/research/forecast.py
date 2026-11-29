"""Walk-forward ridge forecast calibration (research-only, opt-in).

mu_hat = ybar + Z beta ; beta=(Z'Z+lam I)^-1 Z'(y-ybar) ; Z standardized.
Two DISTINCT uncertainty measures:
  sigma            = in-sample training residual std (fit dispersion)
  predictive_sigma = walk-forward OUT-OF-SAMPLE error std, available only
                     after >= min_oos completed prediction outcomes.
Chronology enforced by implementation: observe cutoffs non-decreasing;
predict requires as_of >= last training cutoff and data_cutoff <= as_of;
outcomes recorded only strictly after the decision (outcome_cutoff > as_of).
Horizon is fixed per forecaster; mismatched label horizons are rejected.
Below min_samples: UNCALIBRATED (zeros, calibrated=False). No orders/authority.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
import numpy as np

@dataclass
class Forecast:
    mu: np.ndarray
    sigma: float
    predictive_sigma: float | None
    horizon_days: int
    as_of: str
    data_cutoff: str
    model_id: str
    calibrated: bool
    n_train: int

@dataclass
class WalkForwardRidge:
    lam: float=50.0
    min_samples: int=250
    min_oos: int=30
    horizon_days: int=1
    model_id: str="ridge_wf_v3"
    _k:int=0; _cnt:int=0
    _sm:np.ndarray=field(default_factory=lambda:np.zeros(0))
    _sq:np.ndarray=field(default_factory=lambda:np.zeros(0))
    _XtX:np.ndarray=field(default_factory=lambda:np.zeros((0,0)))
    _Xty:np.ndarray=field(default_factory=lambda:np.zeros(0))
    _ys:float=0.0; _yq:float=0.0; _last_cutoff:str=""
    _pending:dict=field(default_factory=dict)
    _oos_sq:float=0.0; _oos_n:int=0

    def _init(self,k):
        self._k=k; self._sm=np.zeros(k); self._sq=np.zeros(k)
        self._XtX=np.zeros((k,k)); self._Xty=np.zeros(k)

    def observe(self,X,y,cutoff,*,horizon=None):
        if horizon is not None and horizon!=self.horizon_days:
            raise ValueError("HORIZON_MISMATCH")
        X=np.asarray(X,float); y=np.asarray(y,float)
        if X.ndim!=2 or y.shape!=(X.shape[0],): raise ValueError("shape")
        if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))): raise ValueError("finite")
        if cutoff<self._last_cutoff: raise ValueError("CHRONOLOGY_REGRESSION")
        if self._k==0: self._init(X.shape[1])
        if X.shape[1]!=self._k: raise ValueError("feature dim")
        self._XtX+=X.T@X; self._Xty+=X.T@y; self._cnt+=len(y)
        self._sm+=X.sum(0); self._sq+=(X*X).sum(0)
        self._ys+=float(y.sum()); self._yq+=float((y*y).sum()); self._last_cutoff=cutoff

    def _predictive_sigma(self):
        if self._oos_n<self.min_oos: return None
        return math.sqrt(max(self._oos_sq/self._oos_n,1e-12))

    def predict(self,X,as_of,data_cutoff):
        X=np.asarray(X,float)
        if self._k==0: self._init(X.shape[1])
        if data_cutoff>as_of: raise ValueError("DATA_CUTOFF_AFTER_DECISION")
        if self._last_cutoff and as_of<self._last_cutoff: raise ValueError("PREDICTION_USES_FUTURE_LABELS")
        if self._cnt<self.min_samples:
            return Forecast(np.zeros(X.shape[0]),0.0,None,self.horizon_days,as_of,
                            data_cutoff,self.model_id,False,self._cnt)
        n=self._cnt; mu=self._sm/n
        var=np.maximum(self._sq/n-mu*mu,1e-12); sd=np.sqrt(var); D=np.diag(1.0/sd)
        ZtZ=D@self._XtX@D-n*np.outer(mu/sd,mu/sd); Zty=D@self._Xty-(mu/sd)*self._ys
        beta=np.linalg.solve(ZtZ+self.lam*np.eye(self._k),Zty)
        ybar=self._ys/n; mu_hat=ybar+((X-mu)/sd)@beta
        rss=(self._yq-self._ys*self._ys/n)-2.0*float(beta@Zty)+float(beta@ZtZ@beta)
        sig=math.sqrt(max(rss/n,1e-12))
        self._pending[as_of]=mu_hat.copy()
        return Forecast(mu_hat,sig,self._predictive_sigma(),self.horizon_days,as_of,
                        data_cutoff,self.model_id,True,self._cnt)

    def record_outcome(self,as_of,realized,outcome_cutoff):
        if outcome_cutoff<=as_of: raise ValueError("OUTCOME_BEFORE_COMPLETION")
        if as_of not in self._pending: raise ValueError("NO_PENDING_PREDICTION")
        mu=self._pending.pop(as_of); r=np.asarray(realized,float)
        if r.shape!=mu.shape: raise ValueError("shape")
        err=r-mu; self._oos_sq+=float((err*err).sum()); self._oos_n+=len(err)
