"""Compare two frozen NB shapes on the three archived common Poisson trees.

python factorial_comparison.py --project PATH_TO_MARIA --out RESULTS
python factorial_comparison.py --groups RESULTS/factorial_groups.csv.gz --out REPLAY

The grouped input contains train/test multiplicities, exposure, capped count and,
for testing only, archived common-tree NB1 and NB1-leaf log predictive masses.
"""
import argparse
import csv
import gzip
import hashlib
import math
import pickle
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq
from scipy.special import logsumexp


class ArchivedTree:
    pass


class TreeReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("pigbcart.tree", "Tree"):
            return ArchivedTree
        raise ValueError(f"Unexpected tree checkpoint type {module}.{name}")


def export_groups(project, filename, family="NB"):
    models = ("NB1", "NB1-leaf") if family == "NB" else ("PIG1-frozen", "PIG1-conj")
    header = ["sample", "split", "leaf", "exposure", "claims", "n_train",
              "n_test", "archived_pearson_logp", "archived_learned_logp"]
    with gzip.open(filename, "wt", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(header)
        for sample in ("r", "fy"):
            for split in (1, 2, 3):
                tag = f"{sample}{split}"
                base = project / "code_v5" / "results"
                checkpoint = base / f"checkpoint_v5_v5_{tag}"
                data_path = project / "code" / "results" / f"data_mtpl_{tag}.npz"
                trees_path = checkpoint / "seeds.pkl"
                provenance = (checkpoint / "PROVENANCE.txt").read_text()
                for path in (data_path, trees_path):
                    if hashlib.sha256(path.read_bytes()).hexdigest() not in provenance:
                        raise ValueError(f"Checksum mismatch: {path}")
                with trees_path.open("rb") as stream:
                    _, tree = TreeReader(stream).load()
                with np.load(base / f"logpred_data_v5_{tag}.npz") as archived:
                    names = list(archived["names"])
                    logp = archived["logpred_common"][[names.index(models[0]), names.index(models[1])]]
                with np.load(data_path) as data:
                    grouped = {}
                    for suffix in ("tr", "te"):
                        x, v, y = (data[k + suffix] for k in ("X", "v", "N"))
                        if np.min(y) < 0 or np.max(y) > 4:
                            raise ValueError("This study uses capped counts in 0,...,4")
                        node = np.zeros(len(y), dtype=int)
                        for i, left in enumerate(tree.left):
                            if left >= 0:
                                ix = np.flatnonzero(node == i)
                                node[ix] = np.where(x[ix, tree.var[i]] < tree.cut[i], left, tree.right[i])
                        if min(np.asarray(tree.left)[node]) != -1 or max(np.asarray(tree.left)[node]) != -1:
                            raise ValueError("Invalid leaf assignment")
                        unique_v, vid = np.unique(v, return_inverse=True)
                        key = ((node * len(unique_v) + vid) * 5 + y.astype(int))
                        keys, first, inv, freq = np.unique(key, return_index=True, return_inverse=True, return_counts=True)
                        if suffix == "te" and np.max(np.abs(logp - logp[:, first][:, inv])) > 2e-10:
                            raise ValueError("Archived test scores disagree within a common leaf/exposure/count group")
                        for start, count in zip(first, freq):
                            k = (int(node[start]), float(v[start]), int(y[start]))
                            row = grouped.setdefault(k, [0, 0, 0., 0.])
                            if suffix == "tr":
                                row[0] += int(count)
                            else:
                                row[1] += int(count)
                                row[2:] = logp[:, start].tolist()
                    for key, vals in sorted(grouped.items()):
                        writer.writerow([sample, split, *key, *vals])


def clipped_shapes(v, y, n):
    policies = n.sum()
    exposure = n @ v
    exposure2 = n @ (v * v)
    frequency = (n @ y) / exposure
    denominator = n @ (((y - frequency * v) ** 2) / v) / (policies - 1) - frequency
    correction = (exposure - exposure2 / exposure) / (policies - 1)
    factorial_sum = n @ (y * (y - 1))
    factorial_denominator = factorial_sum - frequency**2 * exposure2
    out = []
    for numerator, den in ((frequency**2 * correction, denominator),
                           (frequency**2 * exposure2, factorial_denominator)):
        undefined = bool(den <= 0 or frequency == 0 or policies < 2)
        shape = 1e4 if undefined else np.clip(numerator / den, 1e-2, 1e4)
        out.append((float(shape), undefined))
    return out


def posterior(v, y, n, v_test, y_test, shape, nodes):
    # In u=log(lambda), the Gamma(1,1) prior contributes u-exp(u).
    # Summation by exposure removes constants which do not depend on lambda.
    vu, idx = np.unique(v, return_inverse=True)
    weights = np.bincount(idx, weights=n * (shape + y))
    log_lambda_coeff = 1. + n @ y

    def objective(u):
        lam = math.exp(u)
        return log_lambda_coeff * u - lam - weights @ np.log1p(lam * vu / shape)

    def derivative(u):
        lam = math.exp(u)
        return log_lambda_coeff - lam - weights @ (lam * vu / (shape + lam * vu))

    mode = brentq(derivative, -40., 12.)
    maximum = objective(mode)
    lo = brentq(lambda u: objective(u) - maximum + 60., min(-150., mode - 100.), mode)
    hi = brentq(lambda u: objective(u) - maximum + 60., mode, 13.)
    # Log density is strictly concave. At the interval endpoints it has fallen
    # 60 natural log units; check each exponential tangent tail bound below.
    xx, ww = nodes
    u = .5 * ((hi-lo)*xx + (hi+lo))
    lam = np.exp(u)
    logweights = np.array([objective(t) - maximum for t in u]) + np.log(ww * .5 * (hi-lo))
    log_normalizer = logsumexp(logweights)
    omitted = math.exp(-60. - log_normalizer) * (1/derivative(lo) - 1/derivative(hi))
    if omitted > 1e-19:
        raise ValueError(f"Posterior tail check failed: {omitted}")
    logweights -= log_normalizer
    mu = lam[:,None] * v_test[None,:]
    # Form rising factorial via log1p(j/shape); avoids loss when shape=10^4.
    coefficient = [sum(math.log1p(j/shape) for j in range(r)) - math.lgamma(r+1) for r in range(5)]
    logmass = (np.array(coefficient)[y_test] + y_test * np.log(mu)
               - (shape + y_test) * np.log1p(mu / shape))
    return logsumexp(logweights[:,None] + logmass, axis=0), np.exp(logweights) @ lam


def save(path, rows):
    with path.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--project", type=Path)
    source.add_argument("--groups", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--family", choices=("NB", "PIG"), default="NB")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.family == "PIG":
        from pig_posterior import posterior as integrate_frequency
    else:
        integrate_frequency = posterior
    prefix = "factorial" if args.family == "NB" else "pig_factorial"
    groups = args.groups
    if args.project:
        groups = args.out / f"{prefix}_groups.csv.gz"
        export_groups(args.project, groups, args.family)
    data = {}
    with gzip.open(groups, "rt", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["sample"], int(row["split"]), int(row["leaf"]))
            cols = ["exposure","claims","n_train","n_test","archived_pearson_logp","archived_learned_logp"]
            data.setdefault(key, []).append([float(row[c]) for c in cols])
    leaf_results, score_results = [], []
    coarse, fine = leggauss(48), leggauss(80)
    comparisons = [(1,0,"factorial_minus_pearson"),(1,3,"factorial_minus_learned"),
                   (2,0,"archived_pearson_minus_quadrature_pearson"),
                   (3,2,"archived_learned_minus_archived_pearson")]
    for sample, split in sorted({(a,b) for a,b,_ in data}):
        compare = []
        for _, _, leaf in sorted(k for k in data if k[:2] == (sample,split)):
            v,y,n_train,n_test,arch_pearson,arch_learned = np.asarray(data[(sample,split,leaf)]).T
            y = y.astype(int)
            train, test = n_train > 0, n_test > 0
            vt,yt,nt = v[train],y[train],n_train[train]
            archived = [arch_pearson[test], arch_learned[test]]
            estimates = clipped_shapes(vt,yt,nt)
            scores = []
            row = dict(sample=sample,split=split,leaf=leaf,n_train=int(nt.sum()),n_test=int(n_test[test].sum()))
            for name,(shape,undefined) in zip(("pearson","factorial"),estimates):
                lp,mean = integrate_frequency(vt,yt,nt,v[test],y[test],shape,fine)
                lp_check,check_mean = integrate_frequency(vt,yt,nt,v[test],y[test],shape,coarse)
                delta = max(np.max(np.abs(lp-lp_check)),abs(mean-check_mean))
                if delta > 2e-8:
                    raise ValueError(f"Quadrature discrepancy: {delta}")
                row.update({name+"_shape":shape,name+"_undefined":undefined,name+"_mean_lambda":mean,
                            name+"_max_quadrature_change":delta})
                scores.append(lp)
            leaf_results.append(row)
            compare.append(np.column_stack([*scores,*archived,n_test[test]]))
        total = np.vstack(compare)
        w = total[:,-1]
        n = w.sum()
        for first,second,name in comparisons:
            d = total[:,first] - total[:,second]
            avg = np.average(d,weights=w)
            stderr = np.sqrt(w @ (d-avg)**2 / ((n-1)*n))
            score_results.append(dict(sample=sample,split=split,comparison=name,n_test=int(n),
                                      mean_gain_x1e4=avg*1e4,paired_se_x1e4=stderr*1e4,z=avg/stderr,
                                      first_mean_nll=-np.average(total[:,first],weights=w),
                                      second_mean_nll=-np.average(total[:,second],weights=w)))
    save(args.out / f"{prefix}_leaves.csv", leaf_results)
    save(args.out / f"{prefix}_scores.csv", score_results)
    for r in score_results:
        print(r["sample"],r["split"],r["comparison"],round(r["mean_gain_x1e4"],4),round(r["paired_se_x1e4"],4))


if __name__ == "__main__":
    main()
