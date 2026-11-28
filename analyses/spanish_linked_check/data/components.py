"""Check liability-claim component counts in the source microdata."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

def main(path, dest):
    cols = "insured_id year liability_claims liability_property_claims liability_injury_claims liability_exposure".split()
    df=pd.read_csv(path, compression="zip", sep=";",usecols=cols)
    p="liability_property_claims"; i="liability_injury_claims"; c="liability_claims"
    d=df[c]-df[p]-df[i]
    print("diff all rows",d.value_counts(dropna=False).to_dict())
    print("verbatim measures unique nonzero", df[[p,i,c]].value_counts().head(25))
    sf=df[np.isclose(df.liability_exposure,1,rtol=0,atol=1e-8)]
    contrasts=[]
    for t in [2022,2023]:
        linked=sf[sf.year==t].set_index("insured_id").join(sf[sf.year==t+1].set_index("insured_id"),lsuffix="_prev",rsuffix="_future",how="inner")
        for v in [p,i,c]:
            g=linked.groupby(v+"_prev")[v+"_future"].agg(["mean","size","var"]).loc[[0,1,2]]
            m=g["mean"]; svar=g["var"]/g["size"]
            curvature=m[2]-2*m[1]+m[0]
            se=np.sqrt(svar[2]+4*svar[1]+svar[0])
            contrasts.append(dict(origin=t,endpoint=v,n0=g["size"][0],n1=g["size"][1],n2=g["size"][2],m0=m[0],m1=m[1],m2=m[2],D=curvature,se=se,low=curvature-1.96*se,high=curvature+1.96*se))
    pd.DataFrame(contrasts).to_csv(dest/'curvature_by_endpoint.csv',index=False)
    a=sf[sf.year==2023].set_index('insured_id')
    b=sf[sf.year==2024].set_index('insured_id')
    x=a.join(b,lsuffix='_prev',rsuffix='_future',how='inner')
    for r in [0,1,2]:
        xr=x.loc[x[c+'_prev']==r]
        g=xr.groupby([p+'_prev',i+'_prev']).agg(n=(c+'_future','size'),future_total=(c+'_future','sum'),future_material=(p+'_future','sum'),future_bodily=(i+'_future','sum'), future_claimants=(c+'_future',lambda v:v.gt(0).sum()))
        print(r,g)
        g.to_csv(dest/f'components_history_{r}_2023.csv')
    g=x.groupby([p+'_prev',i+'_prev']).agg(n=(c+'_future','size'),future_total=(c+'_future','sum'),future_material=(p+'_future','sum'),future_bodily=(i+'_future','sum')).reset_index()
    g.to_csv(dest/'components_all_2023.csv',index=False)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path);p.add_argument("dest",type=Path)
    a=p.parse_args(); main(a.source,a.dest)
