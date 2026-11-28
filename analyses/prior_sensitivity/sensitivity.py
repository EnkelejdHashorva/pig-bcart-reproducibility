"""Observed-likelihood quadrature on the archived common Poisson partitions."""
import argparse
import csv
import ctypes
import gzip
import subprocess
import tempfile
from pathlib import Path
import numpy as np


def read_grouped(path, split):
    buckets={'train':[], 'test':[]}
    mapping={}
    with gzip.open(path,'rt',newline='') as handle:
        for row in csv.DictReader(handle):
            if int(row['split']) != split: continue
            leaf, node = int(row['leaf']), int(row['tree_node'])
            mapping[leaf]=node
            for r in range(5):
                n=int(row[f'n{r}'])
                if n: buckets[row['sample']].append((leaf,float(row['exposure']),r,n))
    def expand(bucket):
        a=np.array(bucket)
        k=a[:,3].astype(int)
        return np.repeat(a[:,2].astype(int),k),np.repeat(a[:,1],k),np.repeat(a[:,0].astype(int),k)
    return expand(buckets['train']),expand(buckets['test']),[mapping[i] for i in range(len(mapping))]


def native_likelihood(temp):
    path = Path(__file__).with_name('likelihood.cpp')
    out = Path(temp)/'likelihood.so'
    subprocess.run(['c++','-O3','-std=c++17','-fPIC','-shared',str(path),'-o',str(out)],check=True)
    lib=ctypes.CDLL(str(out))
    wrapper=lib.leaf_likelihood
    array=np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
    wrapper.argtypes=[ctypes.c_int]+[ctypes.c_size_t]*3+[array]*5
    wrapper.restype=None
    test=lib.test_probabilities
    test.argtypes=[ctypes.c_int]+[ctypes.c_size_t]*3+[array]*5
    test.restype=None
    return wrapper,test


def grids(freq, nclaims, fine):
    # Central panels scale with the Poisson frequency standard error. Extra panels
    # cover from e^-14 to e^4 in frequency, also for very small dispersion values.
    sd=1/np.sqrt(max(nclaims,1.))
    u=np.log(freq)+np.array([-64,-32,-16,-8,-4,0,4,8,16,32,64])*sd
    edges=np.unique(np.r_[np.arange(-14.,4.1,.75),4.,u[(u>-14)&(u<4)]])
    x,w=np.polynomial.legendre.leggauss(7 if not fine else 12)
    dx=np.diff(edges)/2
    loglam=(edges[:-1,None]+dx[:,None]*(1+x)).ravel()
    wl=(dx[:,None]*w).ravel()
    intervals=20 if not fine else 40  # per decade in log shape
    logt=np.arange(-4*intervals,4*intervals+1)*np.log(10)/intervals
    return np.exp(loglam),wl,logt,intervals


def cdf_quantiles(x,w,quantiles):
    """Continuous interpolation through midpoints of the ordered probability masses."""
    keep=w>0
    order=np.argsort(x[keep])
    xx,ww=x[keep][order],w[keep][order]
    return np.interp(quantiles,(np.cumsum(ww)-ww/2)/ww.sum(),xx)


def point_pmf(model, mu, t):
    """Probabilities through three claims, including the factor p0."""
    if model=='PIG':
        c=1+2*mu/t
        p0=np.exp(-2*mu/(1+np.sqrt(c)))
        p1=mu*p0/np.sqrt(c)
        p=[p0,p1]
        for r in (2,3):
            p.append(2*mu/(t*c)*(1-1.5/r)*p[-1]+mu**2/(c*r*(r-1))*p[-2])
    else:
        p=[np.exp(-t*np.log1p(mu/t))]
        for r in (1,2,3): p.append(p[-1]*(mu/(mu+t))*(t+r-1)/r)
    return p


def evaluate(y,v,yt,vt,model,wrappers,fine):
    native,predict=wrappers
    test_v,test_ix=np.unique(vt,return_inverse=True)
    test_hist=np.bincount(test_ix*5+yt,minlength=5*len(test_v)).reshape(-1,5)
    unique,ix=np.unique(v,return_inverse=True)
    freq=y.sum()/v.sum()
    hist=np.bincount(ix*5+y,minlength=5*len(unique)).reshape(-1,5)
    grouped=np.ascontiguousarray(np.column_stack([hist.sum(axis=1),hist]),dtype=float)
    lam,wl,logt,steps=grids(freq,y.sum(),fine)
    t=np.exp(logt)
    ll=np.empty((len(t),len(lam)))
    native(int(model=='NB'),len(unique),len(lam),len(t),unique,grouped,lam,t,ll)
    # Integrate with respect to log lambda and log shape, with Gamma(1,1) on lambda.
    logbase=ll+(np.log(lam)-lam+np.log(wl))[None,:]
    pmf=point_pmf(model,lam[None,:],t[:,None])
    rows=[]
    for a,b,lower in [(2,1,.01),(2,1,.0001),(2,1,.001),(2,1,.1),
                      (2,2,.01),(4,2,.01),(1.5,.5,.01),(6,2,.01)]:
        start=round((np.log10(lower)+4)*steps)
        lpost=logbase[start:]+(a*logt[start:]-b*t[start:])[:,None]
        w=np.exp(lpost-lpost.max())
        w[[0,-1]]/=2  # equal log-shape interval, trapezoidal endpoints
        w/=w.sum()
        wt=w.sum(axis=1)
        # Integrate the shape marginal by trapezoids and interpolate on log shape.
        densities=wt.copy(); densities[[0,-1]]*=2
        cdf=np.r_[0.,np.cumsum((densities[:-1]+densities[1:])/2)]
        tau_quant=np.exp(np.interp([.1,.5,.9],cdf/cdf[-1],logt[start:]))
        base=float((w@lam).sum())
        record=dict(model=model,a=a,b=b,lower=lower,n=len(y),claims=int(y.sum()),
                    exposure=float(v.sum()),shape_q10=tau_quant[0],shape_med=tau_quant[1],
                    shape_q90=tau_quant[2],new_rate=base)
        for r in (0,1,2):
            # Conditional mean given r claims during one full year and persistent frailty.
            # E(lambda Z | r,D)=(r+1) E_D(p_{r+1})/E_D(p_r).
            p=pmf[r][start:]; pnext=pmf[r+1][start:]
            tilted=w*p; rate=(r+1)*pnext/p
            renewal=(tilted*rate).sum()/tilted.sum()
            record[f'renewal_{r}']=renewal
            record[f'factor_{r}']=renewal/base
            if r==2:
                low,high=cdf_quantiles(rate.ravel(),tilted.ravel(),[.1,.9])
                record['rate2_q10']=low; record['rate2_q90']=high
        test_p=np.zeros((len(test_v),5))
        predict(int(model=='NB'),len(test_v),len(lam),len(t)-start,test_v,lam,t[start:],w,test_p)
        record['test_n']=len(yt)
        record['test_nll_sum']=-(test_hist*np.log(test_p)).sum()
        rows.append(record)
    return rows


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--grouped',type=Path,default=Path(__file__).with_name('counts_by_leaf.csv.gz'))
    args.add_argument('--out',type=Path,required=True)
    args.add_argument('--splits',type=int,nargs='+',default=[1,2,3])
    args.add_argument('--leaves',type=int,nargs='+')
    args.add_argument('--models',nargs='+',choices=['PIG','NB'],default=['PIG','NB'])
    args.add_argument('--fine',action='store_true')
    args=args.parse_args()
    with tempfile.TemporaryDirectory() as temp, args.out.open('w',newline='') as handle:
        native=native_likelihood(temp)
        writer=None
        for split in args.splits:
            train,test,nodes=read_grouped(args.grouped,split)
            (y,v,index),(yt,vt,index_t)=train,test
            for leaf in (args.leaves or range(len(nodes))):
                mask=index==leaf
                mask_t=index_t==leaf
                for model in args.models:
                    for result in evaluate(y[mask],v[mask],yt[mask_t],vt[mask_t],model,native,args.fine):
                        result=dict(split=split,leaf=leaf,tree_node=int(nodes[leaf]),**result)
                        if writer is None:
                            writer=csv.DictWriter(handle,fieldnames=list(result))
                            writer.writeheader()
                        writer.writerow(result)
                handle.flush()
            print(f'Completed split {split}',flush=True)

if __name__=='__main__': main()
