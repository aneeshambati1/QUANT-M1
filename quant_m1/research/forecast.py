"""Walk-forward ridge forecast calibration (research-only, opt-in).

Produces calibrated expected returns + uncertainty from lagged features, with
strict chronological training: a prediction at decision time t uses ONLY
(feature_s, realized_{s+1}) pairs whose outcome completed at or before t.
Standardization and ridge coefficients are estimated from the training window
only. Below min_samples the forecaster is UNCALIBRATED and returns zeros with
calibrated=False (fail-closed), so the frozen baseline is never silently replaced.

This module does not place orders, grant authority, or touch the Risk Kernel.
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
    model_id: str = "ridge_wf_v1"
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

    def observe(self, X: np.ndarray, y: np.ndarray, cutoff: str) -> None:
        """Add completed pairs (features at s, realized s->s+1). cutoff is the
        timestamp at which the outcome became known. Monotonic non-decreasing."""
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

    def predict(self, X: np.ndarray, as_of: str, data_cutoff: str) -> Forecast:
        X=np.asarray(X,float)
        if self._k==0: self._init(X.shape[1])
        if self._cnt < self.min_samples:
            return Forecast(np.zeros(X.shape[0]), 0.0, self.horizon_days, as_of,
                            data_cutoff, self.model_id, False, self._cnt)
        mu=self._sm/self._cnt
        var=np.maximum(self._sq/self._cnt-mu*mu,1e-12); sd=np.sqrt(var)
        D=np.diag(1.0/sd)
        A=D@self._XtX@D - self._cnt*np.outer(mu/sd,mu/sd) + self.lam*np.eye(self._k)
        bvec=D@self._Xty - (mu/sd)*self._ys
        beta=np.linalg.solve(A,bvec)
        mu_hat=((X-mu)/sd)@beta
        sig=math.sqrt(max(self._yq/self._cnt-(self._ys/self._cnt)**2,1e-12))
        return Forecast(mu_hat, sig, self.horizon_days, as_of, data_cutoff,
                        self.model_id, True, self._cnt)
