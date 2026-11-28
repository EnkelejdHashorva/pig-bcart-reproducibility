"""Create the split-level PIG and NB sensitivity tables from posterior_leaves.csv."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('input',type=Path,nargs='?',default=Path(__file__).with_name('posterior_leaves.csv'))
    ap.add_argument('--out',type=Path,default=Path(__file__).parent)
    args=ap.parse_args()
    fits=pd.read_csv(args.input)
    summary=[]; by_prior=[]
    for (split,model),df in fits.groupby(['split','model']):
        default=df[(df.a==2)&(df.b==1)&(df.lower==.01)].set_index('leaf')
        same_cut=df[df.lower==.01]
        spans={}
        for col in ['factor_2','shape_med']:
            p=same_cut.pivot(index='leaf',columns=['a','b'],values=col)
            spans[col]=p.max(axis=1)/p.min(axis=1)-1
        med=default.shape_med.median()
        group_nll=same_cut.groupby(['a','b']).apply(lambda x:x.test_nll_sum.sum()/x.test_n.sum(),include_groups=False)
        cut_effect={}
        for lower in [.0001,.001,.1]:
            c=df[(df.a==2)&(df.b==1)&(df.lower==lower)].set_index('leaf')
            cut_effect[lower]=np.max(abs(c.factor_2/default.factor_2-1))
        ratios=fits[(fits.split==split)&(fits.a==2)&(fits.b==1)&(fits.lower==.01)].pivot(index='leaf',columns='model',values='factor_2')
        summary.append(dict(split_seed=100+split,model=model,leaves=len(default),
                            default_median_shape=med,min_median_shape=same_cut.groupby(['a','b']).shape_med.median().min(),
                            max_median_shape=same_cut.groupby(['a','b']).shape_med.median().max(),
                            median_prior_span_shape_pct=100*spans['shape_med'].median(),
                            median_prior_span_f2_pct=100*spans['factor_2'].median(),
                            max_prior_span_f2_pct=100*spans['factor_2'].max(),
                            nll_range=group_nll.max()-group_nll.min(),
                            default_nll=group_nll[2,1],
                            median_default_PIG_over_NB_f2=(ratios.PIG/ratios.NB).median(),
                            max_cut01_to_0001_f2_pct=100*cut_effect[.0001],
                            max_cut01_to_001_f2_pct=100*cut_effect[.001],
                            max_cut01_to_1_f2_pct=100*cut_effect[.1]))
        for (a,b,lower),h in df.groupby(['a','b','lower']):
            by_prior.append(dict(split_seed=100+split,model=model,a=a,b=b,lower=lower,
                                 n_test=h.test_n.sum(),mean_test_nll=h.test_nll_sum.sum()/h.test_n.sum(),
                                 median_leaf_shape=h.shape_med.median(),median_leaf_f2=h.factor_2.median()))
    pd.DataFrame(summary).to_csv(args.out/'split_summary.csv',index=False)
    pd.DataFrame(by_prior).to_csv(args.out/'scores_by_prior.csv',index=False)
if __name__=='__main__': main()
