"""Prepare freMTPL2freq for Section 6, and report the quantities Section 6.1
predicts from before the data are fitted.

    MTPL_CSV=/path/to/freMTPL2freq.csv python3 prepare_data.py

Writes ``data_mtpl.npz`` with the learning and test matrices, and prints the
portfolio totals -- including sum v^3, which decides whether this portfolio can
separate the two mixing laws at all (Proposition 2.3(iii)).

Conventions, all of them from the literature on this file and all of them stated
in the paper because they are choices, not facts:

* ``ClaimNb`` capped at 4 and ``Exposure`` at 1, following Noll, Salzmann and
  Wuthrich (2020).  Both matter more here than in a Poisson analysis: a policy
  recorded with 16 claims, or 2.01 years of exposure in a one-year file, enters
  the within-leaf variance quadratically and so lands directly on the dispersion
  parameter this paper is about.
* ``VehAge`` capped at 20, ``DrivAge`` at 90, ``BonusMalus`` at 150, same source.
* The two unordered factors, ``VehBrand`` (11 levels) and ``Region`` (21), are
  encoded by the rank of their empirical claim frequency *in the learning set*.
  For a single categorical covariate this ordering contains the optimal binary
  split (Breiman et al. 1984, Thm 4.5 for the regression case), so a tree that
  splits on the ranks loses nothing relative to one that searches all 2^(K-1)-1
  subsets, and the candidate-split space stays the size the tree prior assumes.
  The ordering is computed on the learning set only, so the test set is untouched.
* ``Area`` is already ordered (A to F, increasing density) and becomes 1 to 6.
* ``MTPL_SUBSET=fullyear`` keeps only the policies exposed for the whole year
  (a quarter of the file), before the split.
* A random 90/10 learning/test split at seed 100.  This follows the protocol of
  Noll et al.; it is not their exact partition, which their code fixes through
  R's generator, so our scores are comparable to theirs in scale but not to the
  last digit.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

CSV = os.path.expanduser(os.environ.get("MTPL_CSV", "freMTPL2freq.csv"))
OUT = os.environ.get("MTPL_NPZ", "data_mtpl.npz")
SEED = int(os.environ.get("MTPL_SEED", 100))
TEST_FRAC = float(os.environ.get("MTPL_TEST", 0.10))
# "all", or "fullyear": only the policies exposed for the whole year, on which
# exposure is constant and Remark limit's covariance term is zero by construction
SUBSET = os.environ.get("MTPL_SUBSET", "all")

FEATURES = ["Area", "VehPower", "VehAge", "DrivAge", "BonusMalus",
            "VehBrand", "VehGas", "logDensity", "Region"]


def load():
    df = pd.read_csv(CSV)
    df.columns = [c.strip() for c in df.columns]
    n0 = len(df)

    df["ClaimNb"] = pd.to_numeric(df["ClaimNb"], errors="coerce").fillna(0.0)
    df["Exposure"] = pd.to_numeric(df["Exposure"], errors="coerce")
    n_claim_capped = int((df["ClaimNb"] > 4).sum())
    n_exp_capped = int((df["Exposure"] > 1).sum())
    df["ClaimNb"] = df["ClaimNb"].clip(upper=4.0)
    df["Exposure"] = df["Exposure"].clip(upper=1.0)
    df = df[df["Exposure"] > 0].copy()
    if SUBSET == "fullyear":
        n_all = len(df)
        df = df[df["Exposure"] >= 0.999].copy()
        print(f"  full-year subset: {len(df)} of {n_all} policies kept")
    elif SUBSET != "all":  # pragma: no cover
        raise ValueError(SUBSET)

    df["VehAge"] = df["VehAge"].clip(upper=20)
    df["DrivAge"] = df["DrivAge"].clip(upper=90)
    df["BonusMalus"] = df["BonusMalus"].clip(upper=150)

    area = df["Area"].astype(str).str.strip().str.upper()
    df["Area"] = area.map({c: i + 1 for i, c in enumerate("ABCDEF")}).astype(float)
    gas = df["VehGas"].astype(str).str.strip().str.strip('"').str.lower()
    df["VehGas"] = (gas == "diesel").astype(float)
    df["logDensity"] = np.log(df["Density"].astype(float))

    print(f"read {n0} rows from {CSV}")
    print(f"  ClaimNb capped at 4 for {n_claim_capped} policies, "
          f"Exposure capped at 1 for {n_exp_capped}, "
          f"{n0 - len(df)} dropped with no exposure")
    return df


def encode_and_split(df):
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(df))
    n_te = int(round(TEST_FRAC * len(df)))
    te_idx, tr_idx = perm[:n_te], perm[n_te:]
    tr, te = df.iloc[tr_idx].copy(), df.iloc[te_idx].copy()

    orders = {}
    for col in ("VehBrand", "Region"):
        g = tr.groupby(col, observed=True).apply(
            lambda d: d["ClaimNb"].sum() / d["Exposure"].sum(), include_groups=False)
        rank = {lev: i + 1.0 for i, lev in enumerate(g.sort_values().index)}
        orders[col] = rank
        for part in (tr, te):
            part[col] = part[col].map(rank).astype(float)
        # a level seen only in the test set gets the middle rank
        te[col] = te[col].fillna(np.median(list(rank.values())))
    return tr, te, orders


def matrices(part):
    X = part[FEATURES].to_numpy(dtype=float)
    N = part["ClaimNb"].to_numpy(dtype=np.int64)   # integer: the pmf recursion indexes with it
    v = part["Exposure"].to_numpy(dtype=float)
    return X, N, v


def report(N, v, label):
    S_v, S_N, S_v3 = v.sum(), N.sum(), (v ** 3).sum()
    lam = S_N / S_v
    print(f"\n{label}: {len(N)} policies")
    print(f"  claims {S_N:.0f}   exposure {S_v:.0f} policy-years")
    print(f"  frequency lambda = {lam:.4f} per year, mean exposure {v.mean():.3f}")
    print(f"  share with a claim {np.mean(N > 0):.4f}, max claims {N.max():.0f}")
    print(f"  sum v^3 = {S_v3:.4g}")
    # Proposition 2.3(iii): the portfolio separates the two mixing laws only if
    # sum v^3 exceeds D(tau)/lambda^3.
    print("  required sum v^3 = D(tau)/lambda^3 at tau =")
    for tau in (0.5, 1.0, 2.0):
        D = 12 * tau ** 2 * (np.sqrt(tau ** 2 + 3 * tau + 3)
                             + np.sqrt(tau ** 2 + 3 * tau + 2)) ** 2
        need = D / lam ** 3
        print(f"    tau={tau:<4} {need:10.4g}   "
              f"{'RESOLVED' if S_v3 > need else 'not resolved'} (ratio {S_v3/need:.2f})")
    return S_v3


def main():
    df = load()
    tr, te, orders = encode_and_split(df)
    Xtr, Ntr, vtr = matrices(tr)
    Xte, Nte, vte = matrices(te)

    report(Ntr, vtr, "learning set")
    report(Nte, vte, "test set")
    print("\nfactor orderings (rank 1 = lowest learning-set frequency):")
    for col, rank in orders.items():
        print(f"  {col}: " + ", ".join(f"{k}={int(r)}" for k, r in
                                       sorted(rank.items(), key=lambda kv: kv[1])))

    np.savez_compressed(OUT, Xtr=Xtr, Ntr=Ntr, vtr=vtr, Xte=Xte, Nte=Nte, vte=vte,
                        features=np.array(FEATURES))
    print(f"\nwrote {OUT}: learning {Xtr.shape}, test {Xte.shape}")


if __name__ == "__main__":
    main()
