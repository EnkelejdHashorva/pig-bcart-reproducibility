"""The portfolio numbers quoted in Section 4, each on a named population.

    MTPL_CSV=... PYTHONPATH=<code> python3 portfolio_numbers.py

Prints, for the whole prepared file (677,991 policies) and for the learning set
of replication 1 (610,192): the records by exposure band with their recorded
frequency, the root moment estimator and its denominator, the three terms of
Remark limit evaluated with the frequency taken constant within forty exposure
quantile bins (tau = 1.5 for the frailty term), and the same estimator on the
full-year policies.  Everything the text says about exposure comes from here.
"""
from __future__ import annotations

import numpy as np

import prepare_data
from pigbcart.leaves import moment_dispersion

DAY = 1.0 / 365.0


def root(N, v):
    n = len(N)
    lam = N.sum() / v.sum()
    V2 = np.sum(v * (N / v - lam) ** 2) / (n - 1)
    c = (v.sum() - np.sum(v * v) / v.sum()) / (n - 1)
    D = V2 - lam
    tau = lam ** 2 * c / D if D > 0 else np.inf
    return lam, V2, c, D, tau


def decomposition(N, v, tau=1.5, bins=40):
    """The three terms of Remark limit with lambda(v) the empirical frequency in
    exposure quantile bins: -Cov(lambda, v)/E v, E[v (lambda - lambar)^2], E[lambda^2 v]/tau."""
    q = np.quantile(v, np.linspace(0, 1, bins + 1))
    b = np.clip(np.searchsorted(q, v, side="right") - 1, 0, bins - 1)
    lam_b = np.bincount(b, weights=N, minlength=bins) / np.bincount(b, weights=v, minlength=bins)
    lam_j = lam_b[b]
    Ev = v.mean()
    lambar = np.sum(lam_j * v) / v.sum()
    cov = np.mean(lam_j * v) - lam_j.mean() * Ev
    t1 = -cov / Ev
    t2 = np.mean(v * (lam_j - lambar) ** 2)
    t3 = np.mean(lam_j ** 2 * v) / tau
    return t1, t2, t3, lambar


def report(label, N, v):
    N = N.astype(float); v = v.astype(float)
    n = len(N)
    print(f"\n== {label}: {n:,} policies, {int(N.sum()):,} claims, "
          f"frequency {N.sum() / v.sum():.4f}/year, mean exposure {v.mean():.3f}, "
          f"share with a claim {np.mean(N > 0):.4f}")
    bands = [("under 4 days", v < 4 * DAY - 1e-9), ("4 to 11 days", (v >= 4 * DAY - 1e-9) & (v < 11 * DAY - 1e-9)),
             ("under a tenth of a year", v < 0.1), ("a tenth to a half", (v >= 0.1) & (v < 0.5)),
             ("half to under a year", (v >= 0.5) & (v < 0.999)), ("full year", v >= 0.999)]
    for name, m in bands:
        print(f"   {name:26s} {m.sum():8,} records  {100 * m.mean():5.1f}% of policies  "
              f"{100 * v[m].sum() / v.sum():5.1f}% of exposure  {N[m].sum() / v[m].sum():.3f} claims/year")
    lam, V2, c, D, tau = root(N, v)
    print(f"   root: lambda-hat {lam:.4f}, V-hat^2 {V2:.4f}, c_v {c:.4f}, D_n {D:.4f}, tau-hat {tau:.4f}")
    t1, t2, t3, lambar = decomposition(N, v)
    print(f"   Remark limit terms (40 bins, tau = 1.5): covariance {t1:.4f}, heterogeneity {t2:.4f}, "
          f"frailty {t3:.4f}, sum {t1 + t2 + t3:.4f}")
    short = v < 0.1
    resid = (N - lam * v) ** 2 / v
    print(f"   records under a tenth of a year: {100 * short.mean():.0f}% of policies, "
          f"{100 * v[short].sum() / v.sum():.0f}% of exposure, {100 * resid[short].sum() / resid.sum():.0f}% of sum (N - lam v)^2 / v")
    fy = v >= 0.999
    lam_f, V2_f, c_f, D_f, tau_f = root(N[fy], v[fy])
    print(f"   full-year policies only: {fy.sum():,}, lambda-hat {lam_f:.4f}, D_n {D_f:.4f}, tau-hat {tau_f:.3f}")


def main():
    df = prepare_data.load()
    N = df["ClaimNb"].values.astype(float)
    v = df["Exposure"].values.astype(float)
    report("whole prepared file", N, v)
    rng = np.random.default_rng(101)
    perm = rng.permutation(len(df))
    n_te = int(round(0.10 * len(df)))
    tr = perm[n_te:]
    report("learning set of replication 1 (seed 101)", N[tr], v[tr])
    # the moment estimator on the learning set of the full-year replication 1
    prepare_data.SUBSET = "fullyear"
    dff = prepare_data.load()
    Nf = dff["ClaimNb"].values.astype(float); vf = dff["Exposure"].values.astype(float)
    rng = np.random.default_rng(101)
    perm = rng.permutation(len(dff)); n_te = int(round(0.10 * len(dff))); trf = perm[n_te:]
    lam_f, V2_f, c_f, D_f, tau_f = root(Nf[trf], vf[trf])
    print(f"\n== full-year learning set of replication fy1: {len(trf):,} policies, lambda-hat {lam_f:.4f}, "
          f"D_n {D_f:.4f}, tau-hat {tau_f:.3f}")


if __name__ == "__main__":
    main()
