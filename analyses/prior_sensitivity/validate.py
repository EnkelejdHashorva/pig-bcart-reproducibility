"""Cross-checks for the leaf likelihood, posterior integration and portfolio panels."""
import argparse
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import gammaln,kve
from scipy.stats import nbinom
from sensitivity import native_likelihood


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('coarse',type=Path); ap.add_argument('fine',type=Path)
    args=ap.parse_args()
    # Direct PIG Bessel-function mass, and SciPy's independent NB implementation.
    y=np.arange(5)[None,:]
    v=np.array([.02,.05,.11,.42,.76,1.])
    freq=np.random.default_rng(28).integers(0,4,(len(v),5))
    grouped=np.ascontiguousarray(np.c_[freq.sum(axis=1),freq],dtype=float)
    lam=np.array([.02,.1,.9])
    t=np.array([.003,.01,.1,1.,4.,120.,1200.])
    with tempfile.TemporaryDirectory() as temp:
        fn,_=native_likelihood(temp)
        for model in ['PIG','NB']:
            observed=np.empty((len(t),len(lam)))
            fn(int(model=='NB'),len(v),len(lam),len(t),v,grouped,lam,t,observed)
            error=[]
            for i,tau in enumerate(t):
                for j,f in enumerate(lam):
                    mu=f*v[:,None]
                    if model=='PIG':
                        omega=np.sqrt(tau*(tau+2*mu))
                        logp=(.5*np.log(2*tau/np.pi)-2*mu/(1+np.sqrt(1+2*mu/tau))+
                              y*np.log(mu)-gammaln(y+1)-(2*y-1)*.25*np.log1p(2*mu/tau)+
                              np.log(kve(y-.5,omega)))
                    else:
                        logp=nbinom.logpmf(y,tau,tau/(tau+mu))
                    error.append(abs((logp*freq).sum()-observed[i,j]))
            assert max(error)<1e-8
            print(model,'max grouped log-likelihood discrepancy vs independent formula',max(error))
    coarse=pd.read_csv(args.coarse); fine=pd.read_csv(args.fine)
    keys=['split','leaf','model','a','b','lower']
    coarse=coarse.sort_values(keys).reset_index(drop=True); fine=fine.sort_values(keys).reset_index(drop=True)
    assert coarse[keys].equals(fine[keys])
    for k in ('shape_med','shape_q10','shape_q90','new_rate','factor_2','rate2_q10','rate2_q90'):
        err=(coarse[k]/fine[k]-1).abs().max()
        print('max abs relative quadrature difference', k, err)
        if k in ('new_rate','factor_2','shape_med'): assert err<.002
    nll=lambda frame: frame.groupby(['split','model','a','b','lower']).apply(
        lambda f:f.test_nll_sum.sum()/f.test_n.sum(),include_groups=False)
    score_error=(nll(coarse)-nll(fine)).abs().max()
    print('max abs quadrature difference, mean held-out NLL:', score_error)
    assert score_error<1e-7
if __name__=='__main__': main()
