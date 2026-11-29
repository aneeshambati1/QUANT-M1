"""Walk-forward ridge forecast calibration (research-only, opt-in).

Calibrated conditional expectation with intercept and residual uncertainty:
    mu_hat = ybar + Z beta,   Z = (X - feature_mean)/feature_sd
    beta   = (Z'Z + lam I)^-1 Z'(y - ybar)   [Z centered => Z'y == Z'(y-ybar)]
    sigma  = sqrt(RSS/n)  (in-sample residual std, NOT unconditional std of y)

Strict chronology enforced by the implementation (not caller discipline):
  * observe() cutoffs must be non-decreasing;
  * predict() requires as_of >= last training cutoff (no future labels) and
    data_cutoff <= as_of (features cannot be newer than the decision).
Below min_samples the forecaster is UNCALIBRATED (zeros, calibrated=False).

Places no orders, grants no authority, touches no Risk Kernel.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
import numpy as np

@dataclass
class Forecast:
    mu: np.ndarray
    sigma: float
    horizon_days: int
    as_of: str
    data_cutoff: str
    model_id: str
    calibrated: bool
    n_train: int

@dataclass
class WalkForwardRidge:
    lam: float = 50.0
    min_samples: int = 250
    horizon_days: int = 1
    model_id: str = "ridge_wf_v2"
    _k: int = 0
    _cnt: int = 0
    _sm: np.ndarray = field(default_factory=lambda: np.zeros(0))
    _sq: np.ndarray = field(default_factory=lambda: np.zeros(0))
    _XtX: np.ndarray = field(default_factory=lambda: np.zeros((0,0)))
    _Xty: np.ndarray = field(default_factory=lambda: np.zeros(0))
    _ys: float = 0.0
    _yq: float = 0.0
    _last_cutoff: str = ""

    def _init(self, k):
        self._k=k; self._sm=np.zeros(k); self._sq=np.zeros(k)
        self._XtX=np.zeros((k,k)); self._Xty=np.zeros(k)

    def observe(self, X, y, cutoff: str) -> None:
        X=np.asarray(X,float); y=np.asarray(y,float)
        if X.ndim!=2 or y.shape!=(X.shape[0],): raise ValueError("shape")
        if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))): raise ValueError("finite")
        if cutoff < self._last_cutoff: raise ValueError("CHRONOLOGY_REGRESSION")
        if self._k==0: self._init(X.shape[1])
        if X.shape[1]!=self._k: raise ValueError("feature dim")
        self._XtX+=X.T@X; self._Xty+=X.T@y; self._cnt+=len(y)
        self._sm+=X.sum(0); self._sq+=(X*X).sum(0)
        self._ys+=float(y.sum()); self._yq+=float((y*y).sum())
        self._last_cutoff=cutoff

    def predict(self, X, as_of: str, data_cutoff: str) -> Forecast:
        X=np.asarray(X,float)
        if self._k==0: self._init(X.shape[1])
        if data_cutoff > as_of:
            raise ValueError("DATA_CUTOFF_AFTER_DECISION")
        if self._last_cutoff and as_of < self._last_cutoff:
            raise ValueError("PREDICTION_USES_FUTURE_LABELS")
        if self._cnt < self.min_samples:
            return Forecast(np.zeros(X.shape[0]),0.0,self.horizon_days,as_of,
                            data_cutoff,self.model_id,False,self._cnt)
        n=self._cnt
        mu=self._sm/n
        var=np.maximum(self._sq/n-mu*mu,1e-12); sd=np.sqrt(var)
        D=np.diag(1.0/sd)
        ZtZ=D@self._XtX@D - n*np.outer(mu/sd,mu/sd)
        Zty=D@self._Xty - (mu/sd)*self._ys
        A=ZtZ+self.lam*np.eye(self._k)
        beta=np.linalg.solve(A,Zty)
        ybar=self._ys/n
        mu_hat=ybar + ((X-mu)/sd)@beta          # INTERCEPT restored
        rss=(self._yq - self._ys*self._ys/n) - 2.0*float(beta@Zty) + float(beta@ZtZ@beta)
        sig=math.sqrt(max(rss/n,1e-12))         # RESIDUAL std, not std(y)
        return Forecast(mu_hat,sig,self.horizon_days,as_of,data_cutoff,
                        self.model_id,True,self._cnt)
