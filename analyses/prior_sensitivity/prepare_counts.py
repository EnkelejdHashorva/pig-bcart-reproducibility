"""Rebuild grouped input from the public portfolio, archived split rows, and JSON trees."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd


def classify(matrix, tree):
    node=np.zeros(len(matrix),dtype=int)
    for i,left in enumerate(tree['left']):
        if left >= 0:
            mask=np.flatnonzero(node==i)
            node[mask]=np.where(matrix[mask,tree['feature'][i]]<tree['cut'][i],
                                left,tree['right'][i])
    terminals=np.flatnonzero(np.array(tree['left'])==-1)
    return np.searchsorted(terminals,node),terminals


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('csv',type=Path)
    cli.add_argument('splits',type=Path,help='Published archive directory containing split_r1_test_rows.csv.gz etc.')
    cli.add_argument('out',type=Path)
    args=cli.parse_args()
    trees=json.loads(Path(__file__).with_name('common_trees.json').read_text())
    frame=pd.read_csv(args.csv)
    frame=frame[frame.Exposure>0].reset_index(drop=True).copy()
    if len(frame)!=677991: raise ValueError('unexpected source portfolio')
    frame['ClaimNb']=frame.ClaimNb.fillna(0).clip(upper=4).astype(int)
    frame['Exposure']=frame.Exposure.clip(upper=1.)
    for key, cap in [('VehAge',20),('DrivAge',90),('BonusMalus',150)]:
        frame[key]=frame[key].clip(upper=cap)
    frame['Area']=frame.Area.map(dict(zip('ABCDEF',range(1,7))))
    frame['VehGas']=(frame.VehGas.str.strip().str.lower()=='diesel').astype(float)
    frame['logDensity']=np.log(frame.Density)
    count=frame.ClaimNb.to_numpy(); exposure=frame.Exposure.to_numpy()
    with gzip.open(args.out,'wt',newline='') as out:
        writer=csv.writer(out)
        writer.writerow(['split','sample','leaf','tree_node','exposure','n0','n1','n2','n3','n4'])
        for split in (1,2,3):
            tree=trees['splits'][str(split)]
            te=pd.read_csv(args.splits/f'split_r{split}_test_rows.csv.gz').test_row.to_numpy()-1
            train=np.ones(len(frame),dtype=bool); train[te]=False
            x=frame[trees['features']].copy()
            for key in ('Region','VehBrand'):
                sums=frame.loc[train].groupby(key)[['Exposure','ClaimNb']].sum()
                order=(sums.ClaimNb/sums.Exposure).sort_values().index
                x[key]=x[key].map(dict(zip(order,range(1,len(order)+1))))
            if x.isna().any().any(): raise ValueError('unexpected unmapped factor')
            label,nodes=classify(x.to_numpy(dtype=float),tree)
            for sample,selection in [('train',train),('test',~train)]:
                for leaf,node in enumerate(nodes):
                    mask=selection & (label==leaf)
                    u,ix=np.unique(exposure[mask],return_inverse=True)
                    hist=np.bincount(5*ix+count[mask],minlength=5*len(u)).reshape(-1,5)
                    for v,cs in zip(u,hist):
                        writer.writerow([split,sample,leaf,node,repr(float(v)),*cs])
if __name__=='__main__': main()
