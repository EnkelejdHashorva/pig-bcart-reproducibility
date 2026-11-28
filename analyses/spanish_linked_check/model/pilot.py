"""Spanish motor full-year experience-rating audit (requires pandas and numpy).
Run: python pilot.py /path/to/years.csv /output/directory [--refine]
The data extract uses unmodified source columns. No 2024 outcomes enter parameter fitting.
"""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import numpy as np
import pandas as pd

def policy_fold(identifier):
    return int.from_bytes(hashlib.sha256(f'spanish-liability:{identifier}'.encode()).digest()[:8], 'big')%5

def pmf_generator(law, freq, tau, kmax):
    if law=='PIG':
        c=1+2*freq/tau
        p0=np.exp(-2*freq/(1+np.sqrt(c)))
        yield p0
        p1=p0*freq/np.sqrt(c)
        yield p1
        for k in range(2,kmax+1):
            p=2*freq/(tau*c)*(1-1.5/k)*p1+freq**2/(c*k*(k-1))*p0
            yield p
            p0,p1=p1,p
    else:
        p=np.exp(-tau*np.log1p(freq/tau))
        yield p
        for k in range(1,kmax+1):
            p=p*(freq/(tau+freq))*((tau+k-1)/k)
            yield p

def quadrature(law, counts, kmax, refine):
    hist=np.bincount(counts)
    freq=counts.mean()
    sd=1/np.sqrt(np.sum(counts))
    # The high resolution panels contain the concentration of the frequency posterior.
    extra=np.log(freq)+np.array([-64,-32,-16,-8,-4,-2,-1,0,1,2,4,8,16,32,64])*sd
    edges=np.unique(np.r_[np.arange(-15.,4.,.5),4.,extra[(extra>-15)&(extra<4)]])
    x,w=np.polynomial.legendre.leggauss(11 if refine else 7)
    dx=np.diff(edges)/2
    loglam=(edges[:-1,None]+dx[:,None]*(1+x)).ravel()
    lam=np.exp(loglam)[None,:]
    logl_weights=np.log((dx[:,None]*w).ravel())
    # Uniform trapezoidal quadrature in log shape on the exact publication support.
    logt=np.linspace(np.log(.01),np.log(1e4),1201 if refine else 601)
    t=np.exp(logt)[:,None]
    ll=np.zeros((len(t),len(loglam)))
    for k,p in enumerate(pmf_generator(law,lam,t,len(hist)-1)):
        if k<len(hist):
            ll+=hist[k]*np.log(np.maximum(p,1e-300))
    # Includes Jacobians for Gamma(1,1) frequency, Gamma(2,1) shape.
    logpost=ll+loglam-lam+logl_weights+2*np.log(t)-t
    logpost[[0,-1]]-=np.log(2)
    weights=np.exp(logpost-logpost.max())
    weights/=weights.sum()
    marginal=weights.sum(axis=1)
    shape_median=np.exp(np.interp(.5,np.cumsum(marginal)-marginal/2,logt))
    keep=weights>weights.max()*1e-17
    omitted=weights[~keep].sum()
    assert omitted<2e-13
    row,col=np.where(keep)
    ww=weights[keep]; ww=ww/ww.sum()
    f=lam[0,col]; tt=t[row,0]
    px=[np.array([np.sum(ww*z) for z in pmf_generator(law,v*f,tt,kmax)]) for v in (1.,2.)]
    return px, float(np.sum(ww*f)), float(shape_median), np.stack([f,tt,ww])

def poisson_baseline(counts,r,s):
    # Gamma posterior on a common frequency, with no latent policy-specific effect.
    a=1.+counts.sum(); b=1.+len(counts)
    # Exact prior predictive before history; full Poisson forecast after its tiny parameter update.
    ar=a+r; br=b+1
    future=np.unique(s)
    # Integer-product version keeps the NB log-pmf stable at large shape.
    logs=np.repeat(-ar*np.log1p(1/br),1)
    for j in range(1,int(future.max())+1):
        ids=s>=j
        logs[ids]+=np.log((ar[ids]+j-1)/(j*(br+1)))
    return ar/br,logs,1-np.exp(-ar*np.log1p(1/br))

def load(path, history_year, endpoint):
    kwargs=dict(sep=';',compression='zip') if path.suffix=='.zip' else {}
    df=pd.read_csv(path,usecols=['insured_id','year','policy_type',endpoint,'liability_exposure'],**kwargs)
    df=df.rename(columns={endpoint:'liability_claims'})
    assert not df.duplicated(['insured_id','year']).any()
    df=df[np.abs(df.liability_exposure-1.)<1e-8].copy()
    train=df[df.year==history_year].copy()
    train['group']=train.policy_type.replace({'TP':'TP/TPG','TPG':'TP/TPG'})
    assert sorted(train.group.unique())==['CC','COMP_E','COMP_N','TP/TPG']
    train['fold']=[policy_fold(int(i)) for i in train.insured_id]
    train=train.rename(columns={'liability_claims':'r'})
    valid=train.merge(df[df.year==history_year+1][['insured_id','liability_claims']],on='insured_id',validate='one_to_one')
    return train,valid.rename(columns={'liability_claims':'s'})

def fit(train,valid,out,refine):
    parts=[]; fits=[]
    for (group,fold),v in valid.groupby(['group','fold']):
        training=train[(train.group==group)&(train.fold!=fold)]
        y=training.r.to_numpy(dtype=int)
        r=v.r.to_numpy(dtype=int); s=v.s.to_numpy(dtype=int)
        kmax=max(65,(r+s).max()+2)
        assert y.shape[0]>1000
        d=v[['insured_id','group','fold','r','s']].copy()
        d['poisson_mean'],d['poisson_log'],d['poisson_prob']=poisson_baseline(y,r,s)
        for law in ['PIG','NB']:
            (p1,p2),mean0,tmed,posterior=quadrature(law,y,kmax,refine)
            hist=r.astype(int)
            logchoose=np.array([math.log(math.comb(int(a+b),int(a))) for a,b in zip(r,s)])
            d[law+'_log']=np.log(p2[r+s])+logchoose-(r+s)*np.log(2)-np.log(p1[r])
            d[law+'_mean']=(r+1)*p1[r+1]/p1[r]
            d[law+'_prob']=1-2.**(-r)*p2[r]/p1[r]
            d[law+'0_log']=np.log(p1[s])
            d[law+'0_mean']=mean0
            d[law+'0_prob']=1-p1[0]
            log0=np.log(p1[0])
            assert np.isfinite(d[law+'_log']).all()
            assert np.max(np.abs(np.sum(p1)-1))<1e-7
            assert np.max(np.abs(np.sum(p2)-1))<1e-6
            rr=np.arange(4)
            means=(rr+1)*p1[rr+1]/p1[rr]
            sum_check=np.array([sum(math.comb(int(i+j),int(i))*p2[i+j]/(2.**(i+j)*p1[i]) for j in range(kmax-i+1)) for i in np.unique(r)])
            assert np.min(sum_check)>0.999999
            fits.append(dict(group=group,fold=fold,model=law,train_n=len(y),train_claims=y.sum(),new_rate=mean0,shape_median=tmed,pred0=means[0],pred1=means[1],pred2=means[2],pred3=means[3]))
        parts.append(d)
    complete=pd.concat(parts,ignore_index=True)
    pd.DataFrame(fits).to_csv(out/'fits.csv',index=False)
    complete.to_csv(out/'individual.csv.gz',index=False)
    return complete

def summarize(d,out):
    models=['poisson','PIG0','NB0','PIG','NB']
    pairs=[('PIG','NB'),('PIG','PIG0'),('NB','NB0'),('PIG','poisson'),('NB','poisson')]
    summaries=[]; comparisons=[]
    for h,sub in [('all',d),('0',d[d.r==0]),('1',d[d.r==1]),('2',d[d.r==2]),('3+',d[d.r>=3])]:
        y=sub.s.to_numpy(); any_obs=y>0
        summary=dict(history=h,n=len(y),obs=y.sum(),pol_claim=int(sum(any_obs)),obsmean=y.mean(),sample_sd=y.std(ddof=1))
        for name in models:
            summary[name+'_mean']=sub[name+'_mean'].mean()
            summary[name+'_expected']=sub[name+'_mean'].sum()
            summary[name+'_annualprob']=sub[name+'_prob'].mean()
            summary[name+'_nll']=-sub[name+'_log'].mean()
            summary[name+'_cal_resid_se']=(y-sub[name+'_mean']).std(ddof=1)/np.sqrt(len(y))
        summaries.append(summary)
        for a,b in pairs:
            gain=sub[a+'_log']-sub[b+'_log']; gain_se=gain.std(ddof=1)/np.sqrt(len(gain))
            comparisons.append(dict(history=h,first=a,second=b,n=len(y),gain=gain.mean(),se=gain_se,low=gain.mean()-1.96*gain_se,high=gain.mean()+1.96*gain_se))
    pd.DataFrame(summaries).to_csv(out/'summary.csv',index=False)
    pd.DataFrame(comparisons).to_csv(out/'paired.csv',index=False)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path);p.add_argument('out',type=Path);p.add_argument('--refine',action='store_true');p.add_argument('--history-year',type=int,default=2023);p.add_argument('--endpoint',default='liability_claims')
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    train,valid=load(args.input,args.history_year,args.endpoint)
    d=fit(train,valid,args.out,args.refine)
    summarize(d,args.out)
    print(f'fit and scored {len(d)} policies; parameter fit used cross-fitted subsets of {len(train)} full-year observations.')
if __name__=='__main__':main()
