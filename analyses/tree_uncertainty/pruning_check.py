"""Posterior-predictive sensitivity to prunings of the selected PIG1-conj tree."""
import argparse
import csv
import ctypes
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PTR = np.ctypeslib.ndpointer(dtype=np.float64, flags=('C_CONTIGUOUS',))
FP = ctypes.CDLL(str(HERE / 'quadrature.so')).integrate
FP.argtypes = [ctypes.c_int,PTR,PTR,ctypes.c_double,ctypes.c_int,PTR,PTR,ctypes.c_int,
               PTR,PTR,ctypes.c_double,PTR]
FP.restype = ctypes.c_int
SIZE_RHO = {3:1.525,4:1.029,5:.831,6:.712,7:.644,8:.587}
HASHES = ['e58b6bb81e3a96aca971326bf81c0e47de9d3a2056b337aced5aeaa0b9e4ed7d',
 'bbdccb16081a8dca74e8f24d668dd6f5e3ec0b00432f07c1d3b65f3cdd34752e',
 'd6b23872f97e7297e51bc63ef58319e6a187bf1986b727ae06068d23408ada4a']

@dataclass
class Node:
    depth: int
    ids: np.ndarray
    test: np.ndarray
    j: int = -1
    cut: float = np.nan
    children: tuple = ()
    summary: np.ndarray = None
    keep: float = 0.

def read_rows(path):
    with path.open() as f: return list(csv.DictReader(f))

def prepare(folder, split, export=False):
    original = folder / 'code' / 'results' / f'data_mtpl_r{split}.npz'
    assert hashlib.sha256(original.read_bytes()).hexdigest() == HASHES[split-1]
    d = np.load(original)
    x,xt,n,v = (d[k] for k in ('Xtr','Xte','Ntr','vtr'))
    nt,vt=d['Nte'],d['vte']; features=list(d['features']); nv=len(v)
    res=folder/'code_v5'/'results'; tag=f'v5_r{split}'
    regs=[q for q in read_rows(res/f'results_data_{tag}.csv') if q['model']=='PIG1-conj'][0]
    scores={int(s.split(':')[0]):float(s.split(':')[1]) for s in regs['search_score_by_size'].split(';')}
    w=min(scores,key=scores.get)
    assert abs(scores[w]-float(regs['search_score'])) < .051
    grids=[np.unique(np.quantile(x[:,j],np.linspace(0.,1.,102)[1:-1])) for j in range(x.shape[1])]
    part=(res/f'trees_data_{tag}.txt').read_text().split('== PIG1-conj ==\n')[1].split('\n\n')[0]
    stream=iter(part.splitlines()); nodes=[]; terminals=[]
    def walk(depth,itr,ite):
        line=next(stream)
        assert len(line)-len(line.lstrip())==depth*2
        a=Node(depth,itr,ite); nodes.append(a)
        if line.strip()=='leaf':
            terminals.append(a)
            return a
        name,cut=str(line.strip()).split(' < ')
        a.j=features.index(name)
        c=[g for g in grids[a.j] if format(g,'g')==cut]
        assert len(c)==1, (a.j,cut)
        a.cut = c[0]
        ml=x[itr,a.j]<a.cut; mt=xt[ite,a.j]<a.cut
        a.children=(walk(depth+1,itr[ml],ite[mt]),walk(depth+1,itr[~ml],ite[~mt]))
        return a
    root=walk(0,np.arange(nv),np.arange(len(nt)))
    assert next(stream,None) is None
    leafrows=[q for q in read_rows(res/f'leafwise_data_{tag}.csv') if q['model']=='PIG1-conj']
    # Full counts, exposure, held-out count bins verify that rounded displayed cuts
    # were recovered correctly from the archived training grid.
    keys=sorted((len(a.ids),int(n[a.ids].sum()),round(v[a.ids].sum(),6),
                 len(a.test),int((nt[a.test]==0).sum()),int((nt[a.test]==1).sum()),int((nt[a.test]==2).sum())) for a in terminals)
    filed=sorted((int(float(q['n'])),int(float(q['claims'])),round(float(q['exposure']),6),
                 int(float(q['te_n'])),int(float(q['te_obs0'])),int(float(q['te_obs1'])),int(float(q['te_obs2']))) for q in leafrows)
    assert keys==filed
    values=np.unique(np.r_[v,vt])
    ind=np.searchsorted(values,v)*5+n
    testind=np.searchsorted(values,vt)*5+nt
    archive=np.load(res/f'logpred_data_{tag}.npz')
    scores=archive['logpred'][list(archive['names']).index('PIG1-conj')]
    assert abs(-scores.mean()-float(regs['nll_pp']))<1e-12
    if export:
        out=HERE/'pruning_inputs'; out.mkdir(exist_ok=True)
        station=np.stack([np.bincount(ind[a.ids],minlength=5*len(values)) for a in terminals])
        held=np.stack([np.bincount(testind[a.test],minlength=5*len(values)) for a in terminals])
        name=f'split_{split}'
        np.savez_compressed(out/f'{name}.npz',exposures=values,training=station,held_out=held)
        def record(a):
            if not a.children: return {'leaf':next(i for i,t in enumerate(terminals) if a is t)}
            return {'j':int(a.j),'covariate':str(features[a.j]),'cut':float(a.cut),
                    'cut_hex':float(a.cut).hex(),'left':record(a.children[0]),'right':record(a.children[1])}
        (out/f'{name}.json').write_text(json.dumps({'target_size':w,'grid_sizes':[len(g) for g in grids],
                 'feature_names':[str(f) for f in features],'tree':record(root),
                 'data_sha256':HASHES[split-1],'archived_fixed_nll':float(regs['nll_pp']),
                 'counts_sha256':hashlib.sha256((out/f'{name}.npz').read_bytes()).hexdigest()},indent=2)+'\n')
    return root,nodes,terminals,values,ind,testind,grids,w,scores

def from_counts(split):
    base=HERE/'pruning_inputs'/f'split_{split}'
    meta=json.loads(base.with_suffix('.json').read_text())
    obj=base.with_suffix('.npz')
    assert hashlib.sha256(obj.read_bytes()).hexdigest()==meta['counts_sha256']
    cf=np.load(obj); vs=cf['exposures']; t=cf['training']; h=cf['held_out']
    # Give every identical test case its multiplicity for the paired SE and
    # per-policy variance averages; no original policy ordering is needed.
    def pseudo_records(arr):
        cell=np.arange(arr.shape[1])
        parts=[np.repeat(cell,row) for row in arr]
        ends=np.cumsum([0]+[len(a) for a in parts])
        return np.concatenate(parts),[np.arange(lo,hi) for lo,hi in zip(ends[:-1],ends[1:])]
    ind,ids=pseudo_records(t); ti,tests=pseudo_records(h)
    nodes=[]; terminals=[]
    def build(r,depth):
        if 'leaf' in r:
            i=r['leaf']; a=Node(depth,ids[i],tests[i]); terminals.append(a)
        else:
            left=build(r['left'],depth+1); right=build(r['right'],depth+1)
            a=Node(depth,np.r_[left.ids,right.ids],np.r_[left.test,right.test],
                   j=r['j'],cut=float.fromhex(r['cut_hex']),children=(left,right))
        nodes.append(a)
        return a
    root=build(meta['tree'],0)
    assert len(ind)==610192 and len(ti)==67799
    return root,nodes,terminals,vs,ind,ti,[range(k) for k in meta['grid_sizes']],meta['target_size'],np.array([-meta['archived_fixed_nll']])

def nodes_weights(nl, nh):
    g,gw=np.polynomial.legendre.leggauss(nl)
    z,zw=np.polynomial.hermite.hermgauss(nh)
    bounds=np.linspace(np.log(.01), np.log(1e4),29)
    lt=((bounds[:-1,None]+bounds[1:,None])/2+np.diff(bounds)[:,None]/2*g).ravel()
    lw=np.log((np.diff(bounds)[:,None]/2*gw).ravel())
    return (lt,lw,z,np.log(zw))

def run(folder,split,export=False):
    data=from_counts(split) if folder is None else prepare(folder,split,export)
    root,nodes,terminals,vs,ind,ti,grids,w,arch=data
    nf=len(vs); nt=len(ti)
    versions=[]
    for nl,nh in ((5,12),(9,22),(15,32)):
        lt,lw,z,zw=nodes_weights(nl,nh)
        base=np.log(1.01)-.01 # upper survival at 10^4 is below double precision
        for node in nodes:
            count=np.bincount(ind[node.ids],minlength=5*nf).astype(float)
            h=count.reshape(-1,5)
            rate=(1+(h*np.arange(5)).sum())/(1+(h*vs[:,None]).sum())
            out=np.zeros(4+5*nf)
            rc=FP(nf,vs,count,rate,len(lt),lt,lw,len(z),z,zw,base,out)
            assert rc==0, rc
            node.summary=out
        def visit(a):
            ps=.99*(1+a.depth)**(-SIZE_RHO[w])
            leaf = a.summary[0]+np.log1p(-ps)
            if not a.children: return leaf,1,1.,0.
            c1,c2=(visit(c) for c in a.children)
            # Conditional original tree prior including rule probability.
            branch=np.log(ps/(len(grids)*len(grids[a.j])))+c1[0]+c2[0]
            tot=np.logaddexp(leaf,branch)
            a.keep=np.exp(branch-tot)
            return tot,1+c1[1]*c2[1],1+a.keep*(c1[2]+c2[2]-1),branch-tot+c1[3]+c2[3]
        norm,candidates,expected,logfull=visit(root)
        # Independently enumerate complete candidate weights (no recursive
        # normalization), then compare expected leaf count and full-tree mass.
        def enumerate_trees(a):
            ps=.99*(1+a.depth)**(-SIZE_RHO[w])
            stop=a.summary[0]+np.log1p(-ps)
            if not a.children: return np.array([stop]),np.array([1])
            (l,ls),(r,rs)=map(enumerate_trees,a.children)
            branch=np.log(ps/(len(grids)*len(grids[a.j])))
            return (np.r_[stop,(l[:,None]+r[None,:]+branch).ravel()],
                    np.r_[1,(ls[:,None]+rs[None,:]).ravel()])
        weights,sizes=enumerate_trees(root)
        prob=np.exp(weights-norm)
        assert len(prob)==candidates and abs(prob.sum()-1.)<1e-8
        assert abs(prob@sizes-expected)<1e-6
        assert np.isclose(prob[sizes==len(terminals)].sum(),np.exp(logfull),rtol=1e-7,atol=1e-16)
        mix=np.zeros((4,nt)); fixed=np.zeros_like(mix)
        def propagate(a,path):
            q=a.keep if a.children else 0.
            summ=a.summary; ix=a.test
            pm=summ[4:][ti[ix]]
            val=np.vstack([pm,np.full(len(ix),summ[1]),np.full(len(ix),summ[2]),np.full(len(ix),summ[1]**2)])
            mix[:,ix]+=path*(1-q)*val
            for c in a.children: propagate(c,path*q)
            if not a.children: fixed[:,ix]=val
        propagate(root,1.)
        assert (mix[0]>0).all() and (fixed[0]>0).all()
        logp=np.log(mix[0]); orig=np.log(fixed[0]); delta=logp-orig
        varmix=np.maximum(mix[2]-mix[1]**2,0)
        varfix=np.maximum(fixed[2]-fixed[1]**2,0)
        between=np.maximum(mix[3]-mix[1]**2,0)
        versions.append(dict(split=split,size_prior=w,selected_leaves=len(terminals),
                             candidate_trees=candidates,posterior_mean_leaves=expected,
                             selected_tree_posterior=np.exp(logfull),nll_fixed=-orig.mean(),nll_pruning=-logp.mean(),
                             gain_per_policy=(delta.mean()),paired_se=delta.std(ddof=1)/np.sqrt(nt),
                             average_sd_annual_rate_fixed=np.sqrt(varfix).mean(),
                             average_sd_annual_rate_pruning=np.sqrt(varmix).mean(),
                             exposure_unweighted_between_tree_var_share=between.mean()/varmix.mean(),
                             original_archived_nll=-arch.mean(),
                             quadrature_order=f'{nl}/{nh}'))
    return versions
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--maria',type=Path,help='Original project for verification/extraction');p.add_argument('--export-counts',action='store_true');p.add_argument('splits',type=int,nargs='*',default=[1,2,3]); args=p.parse_args()
    for split in args.splits:
        rows=run(args.maria,split,args.export_counts)
        with (HERE/f'pruning_split_{split}.csv').open('w') as f:
            csvw=csv.DictWriter(f,rows[0].keys());csvw.writeheader();csvw.writerows(rows)
        print(rows,flush=True)
