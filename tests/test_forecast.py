import numpy as np, pandas as pd, pytest
from quant_m1.research.forecast import WalkForwardRidge

def _feat(px,t):
    m21=px[t]/px[t-21]-1; m63=px[t]/px[t-63]-1; rv=px[t]/px[t-5]-1
    vol=np.std(np.diff(px[t-21:t+1],axis=0)/px[t-21:t],axis=0)+1e-9
    return np.column_stack([m21-m21.mean(),m63-m63.mean(),-(rv-rv.mean()),(m21-m21.mean())/vol,-vol/vol.mean()])

def _panel(n=600,seed=1,strength=0.0):
    rng=np.random.default_rng(seed); N=6; r=np.zeros((n,N))
    for t in range(1,n):
        past=r[max(0,t-21):t].sum(0)
        r[t]=strength*(past-past.mean())/(past.std()+1e-9)+rng.normal(0,0.01,N)
    return 100*np.cumprod(1+r,axis=0), r

def test_uncalibrated_below_min_samples():
    f=WalkForwardRidge(min_samples=250)
    X=np.random.default_rng(0).normal(size=(6,5))
    out=f.predict(X,"2020-01-01","2019-12-31")
    assert out.calibrated is False and np.all(out.mu==0)

def test_chronology_regression_rejected():
    f=WalkForwardRidge()
    X=np.zeros((6,5)); y=np.zeros(6)
    f.observe(X,y,"2020-01-02")
    with pytest.raises(ValueError): f.observe(X,y,"2020-01-01")

def test_future_prices_do_not_change_past_forecast():
    px,r=_panel(400,3,0.05)
    f=WalkForwardRidge(min_samples=100)
    for s in range(64,200): f.observe(_feat(px,s),r[s+1],f"{s+1:06d}")
    X=_feat(px,200); a=f.predict(X,"000200","000199").mu.copy()
    px2=px.copy(); px2[201:]*=1.3
    b=f.predict(_feat(px2,200),"000200","000199").mu
    assert np.allclose(a,b)

def test_noise_yields_no_positive_edge():
    px,r=_panel(700,7,0.0)
    f=WalkForwardRidge(min_samples=200,lam=50.0); ics=[]
    for t in range(252,699):
        f.observe(_feat(px,t-1),r[t],f"{t:06d}")
        out=f.predict(_feat(px,t),f"{t:06d}",f"{t-1:06d}")
        if out.calibrated: ics.append(np.corrcoef(out.mu,r[t+1])[0,1])
    assert abs(np.nanmean(ics))<0.05

def test_deterministic_replay():
    px,r=_panel(500,2,0.05)
    def run():
        f=WalkForwardRidge(min_samples=100)
        for s in range(64,300): f.observe(_feat(px,s),r[s+1],f"{s+1:06d}")
        return f.predict(_feat(px,300),"000300","000299").mu
    assert np.allclose(run(),run())
