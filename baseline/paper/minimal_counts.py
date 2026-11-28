"""Deterministic PIG/NB illustration. Python standard library only; no fitting or simulation.
Run: python3 minimal_counts.py
Output: minimal_counts.csv in the script's folder.
"""
from pathlib import Path
import csv, math

def compare(mu,tau,cutoff=1000):
    # PIG: p0 is the IG Laplace transform; adjacent masses use posterior frailty means.
    omega=math.sqrt(tau*tau+2*mu*tau)
    a=tau/omega
    e=a
    p=math.exp(-2*mu*tau/(tau+omega))
    # NB is the Poisson mixture with Gamma(tau,tau) frailty.
    q=math.exp(-tau*math.log1p(mu/tau))
    tv_terms=[]; h_terms=[]; ps=[]; qs=[]
    ep=[e]
    for r in range(cutoff+1):
        ps.append(p); qs.append(q)
        tv_terms.append(abs(p-q)/2)
        h_terms.append((math.sqrt(p)-math.sqrt(q))**2/2)
        p*=mu*e/(r+1)
        q*=mu*(tau+r)/((tau+mu)*(r+1))
        e=(2*r+1)/(tau+2*mu)+a*a/e
        if r<2: ep.append(e)
    # Chernoff bound: Pr(N > cutoff) <= G(2)/2**(cutoff+1).
    # At all supplied settings, both probability generating functions exist at 2.
    assert tau>2*mu
    gp=math.exp(tau-math.sqrt(tau*tau-2*tau*mu))
    gq=math.exp(-tau*math.log1p(-mu/tau))
    tail=(gp+gq)*math.ldexp(1.,-cutoff-1)
    assert abs(math.fsum(ps)-1)<2e-14
    assert abs(math.fsum(qs)-1)<2e-14
    return math.fsum(tv_terms),math.fsum(h_terms),ep[2]/((tau+2)/(tau+mu)),tail

rows=[]
for tau in (.5,1.,2.):
    for mu in (.01,.05,.1):
        tv,h,ratio,tail=compare(mu,tau)
        rows.append(dict(tau=tau,mu=mu,TV=tv,H2=h,e2_ratio=ratio,tail_bound=tail))
with Path(__file__).with_name('minimal_counts.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
for row in rows: print(row)
