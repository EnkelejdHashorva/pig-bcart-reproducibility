"""Summaries for a Spanish liability follow-up cohort, using the coverage-specific fields."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

def table_join(panel,t):
    left=panel[(panel.year==t)&panel.full].set_index("insured_id")
    right=panel[panel.year==t+1].set_index("insured_id")
    x=left.join(right,how="left",rsuffix="_future")
    x["history"]=np.minimum(x.liability_claims,3)
    x["linked"]=x.year_future.notna()
    x["any_cover"]=x.liability_exposure_future.fillna(0).gt(0)
    x["full_cover"]=x.full_future.eq(True)
    return x

def main(source, destination):
    x=pd.read_csv(source)
    x["full"]=np.isclose(x.liability_exposure,1,atol=1e-8,rtol=0)
    x['incidence']=x.liability_claims.gt(0)
    assert x[['insured_id','year','liability_claims','liability_exposure']].notna().all().all()
    assert x.duplicated(['insured_id','year']).sum()==0
    assert x.liability_exposure.between(0,1.00000001).all()
    assert ((x.liability_claims%1==0)&(x.liability_claims>=0)).all()
    cols=['insured_id','year','liability_claims','liability_exposure','full','incidence']
    print('missing, all fields',x.isna().sum().to_dict())
    print('nunique',x.nunique().to_dict())
    print('categorical', {k:x[k].value_counts().to_dict() for k in ['policy_type','policy_status','business_type','bonus_score','municipality_type','circulation_area']})
    g=x.groupby(['year','full'],as_index=False).agg(records=('insured_id','size'),claims=('liability_claims','sum'),claimed=('incidence','sum'),exposure=('liability_exposure','sum'))
    print('yearly',g.to_string(index=False))
    print('zero exposures',(x.liability_exposure==0).sum(), 'positive claims',(x.liability_exposure.eq(0)&x.incidence).sum())
    g.to_csv(destination/'annual_summary.csv',index=False)
    a=[]; follow=[]
    for t in [2022,2023]:
        j=table_join(x,t)
        for n,df in j.groupby('history'):
            nprior=len(df)
            for v,sel in [('any_follow',df.any_cover),('full_follow',df.full_cover)]:
                s=df[sel]
                a.append(dict(year=t,history=int(n),sample=v,nprior=nprior,nfollow=len(s),coverage_rate=len(s)/nprior,total_exposure=s.liability_exposure_future.sum(),claims=s.liability_claims_future.sum(),claimants=s.liability_claims_future.gt(0).sum(),count_rate=s.liability_claims_future.sum()/s.liability_exposure_future.sum(),any_rate=s.liability_claims_future.gt(0).mean()))
        jf=j[j.full_cover]
        c=pd.crosstab(jf.history,np.minimum(jf.liability_claims_future,3),dropna=False)
        c.index.name='previous_0_1_2_3plus'; c.columns.name='next_0_1_2_3plus'
        c.to_csv(destination/f'counts_{t}_{t+1}.csv')
        print(t,'full/full transitions\n',c)
        if t==2023:
            prev=x[x.year==2022].set_index('insured_id')[['liability_claims','liability_exposure','full']].add_suffix('_earlier')
            js=jf.join(prev,how='left')
            print('2023-24 additional 2022 record count',js.full_earlier.notna().sum(),'full',js.full_earlier.eq(True).sum())
            print('2023-24 prior 2 with 2022 record',js[js.history.eq(2)].full_earlier.notna().sum(),'full',js[js.history.eq(2)].full_earlier.eq(True).sum())
            for k in ['bonus_score','policy_type','circulation_area','driver_age','policy_status','business_type']:
                if k=='driver_age': continue
                print(k, 'changes', (jf[k]!=jf[k+'_future']).sum(),'of',len(jf))
    df=pd.DataFrame(a)
    df.to_csv(destination/'cohort_summary.csv',index=False)
    print(df.to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('outdir',type=Path)
    args=p.parse_args(); main(args.source,args.outdir)
