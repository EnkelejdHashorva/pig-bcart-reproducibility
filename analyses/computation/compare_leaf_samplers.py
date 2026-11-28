"""Time the archived PIG1-conj and NB1-leaf updates on two fixed split-1 leaves."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import json
import platform
import sys
import time

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.stats import rankdata, norm
import scipy


def split_chains(x):
    half = x.shape[1] // 2
    return np.concatenate((x[:, :half], x[:, -half:]), axis=0)


def rhat(x):
    w = np.mean(np.var(x, axis=1, ddof=1))
    n = x.shape[1]
    return np.sqrt((n - 1) / n + np.var(x.mean(axis=1), ddof=1) / w)


def rank_normal(x):
    ranks = rankdata(x.ravel(), method="average")
    return norm.ppf((ranks - 3 / 8) / (x.size + 1 / 4)).reshape(x.shape)


def split_rank_rhat(x):
    split = split_chains(x)
    return max(rhat(rank_normal(split)), rhat(rank_normal(np.abs(split - np.median(split)))))


def ess_mean(x):
    # Geyer's initial positive, monotone paired autocorrelation sums.
    # FFT gives the biased within-chain autocovariances.
    x = split_chains(x)
    m, n = x.shape
    z = x - x.mean(axis=1, keepdims=True)
    f = np.fft.rfft(z, n=2*n, axis=1)
    acov = np.fft.irfft(f * f.conj(), n=2*n, axis=1)[:, :n].mean(axis=0) / n
    w = np.mean(x.var(axis=1, ddof=1))
    vp = (n-1)*w/n + np.var(x.mean(axis=1), ddof=1)
    rho = 1 - (w - acov) / vp
    rho[0] = 1.0
    pairs = rho[:2*(n//2)].reshape(-1, 2).sum(axis=1)
    negative = np.flatnonzero(pairs <= 0)
    kept = pairs[:negative[0]] if negative.size else pairs
    tau = max(1., -1 + 2 * np.minimum.accumulate(kept).sum())
    return m*n/tau


def checksum(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def write_rows(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parameters(state, model):
    lam = state["lam"][0]
    shape = state["tau" if model == "PIG1-conj" else "kappa"][0]
    if model == "PIG1-conj":
        q = np.sqrt(shape * (shape + 2 * lam))
        e2 = np.sqrt(shape/(shape+2*lam)) * (q*q+3*q+3)/(q*q+q)
    else:
        e2 = (shape+2)/(shape+lam)
    return (lam, np.log(shape), lam*e2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--code", type=Path, required=True, help="v5 code directory containing pigbcart/")
    p.add_argument("--npz", type=Path, required=True, help="archived split 1 data_mtpl_r1.npz")
    p.add_argument("--tree", type=Path, default=Path(__file__).with_name("split1_common_tree.json"))
    p.add_argument("--out", type=Path, default=Path("."))
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--draws", type=int, default=800)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(a.code.resolve()))
    from pigbcart.leaves import NB1Leaf, PIGLeaf
    from pigbcart.rng import rinvgauss

    if checksum(a.npz) != "e58b6bb81e3a96aca971326bf81c0e47de9d3a2056b337aced5aeaa0b9e4ed7d":
        raise ValueError("Expected the archived split 1 NPZ file.")
    from pigbcart.tree import Tree
    fields = json.loads(a.tree.read_text())["tree"]
    fields["cut"] = [np.nan if v is None else v for v in fields["cut"]]
    tree = Tree(**fields)
    with np.load(a.npz) as d:
        assigned, nodes = tree.assign(d["Xtr"])
        counts, exposures = d["Ntr"].astype(np.int64), d["vtr"]
    rank = np.argsort(np.bincount(assigned), kind="stable")
    pilots = [("smallest", rank[0]), ("lower_median", rank[(len(rank) - 1) // 2])]
    chain_rows, summary, saved_draws = [], [], {}
    for label, idx in pilots:
        take = assigned == idx
        n, v = counts[take], exposures[take]
        group = np.zeros(len(n), dtype=int)
        samples = {}
        for ch, (start, scale) in enumerate(zip((0.1, 0.5, 2., 8.), (0.7, 1.3, 0.85, 1.15))):
            models = [("PIG1-conj", PIGLeaf(tau_mode="conjugate", prior_mean_from_root=False)),
                      ("NB1-leaf", NB1Leaf(kappa_mode="leaf"))]
            if ch % 2:
                models.reverse()
            for name, model in models:
                seed = 20261119 + 1000*int(idx) + 17*ch + int(name == "NB1-leaf")
                rng = np.random.default_rng(seed)
                state = {"tree_changed": False}
                if name == "PIG1-conj":
                    state.update(tau=np.array([start]), z=scale*rinvgauss(np.ones(len(n)), start, rng))
                else:
                    state.update(kappa=np.array([start]), xi=scale*rng.gamma(start, 1/start, len(n)))
                draws = np.empty((a.draws, 3))
                acc = np.zeros(3)
                t0, cp0 = time.perf_counter(), time.process_time()
                for i in range(a.warmup + a.draws):
                    state = model.gibbs(group, 1, n, v, state, rng)
                    state["tree_changed"] = False
                    if i >= a.warmup:
                        draws[i - a.warmup] = parameters(state, name)
                        acc += state["shape_mh"]
                elapsed, cpu = time.perf_counter() - t0, time.process_time() - cp0
                samples.setdefault(name, []).append(draws)
                chain_rows.append(dict(leaf=label, node=int(nodes[idx]), n=len(n), claims=int(n.sum()),
                                       exposure=v.sum(), model=name, chain=ch+1, initial_shape=start,
                                       seed=seed, warmup=a.warmup, retained=a.draws,
                                       wall_sec=elapsed, cpu_sec=cpu, mh_accept=acc[1]/acc[0]))
                print(label, name, ch+1, "seconds", round(elapsed, 2), flush=True)
        for name, chains in samples.items():
            block = np.stack(chains)
            saved_draws[f"{label}_{name}"] = block
            subset = [r for r in chain_rows if r["leaf"] == label and r["model"] == name]
            secs = sum(r["wall_sec"] for r in subset)
            for j, quantity in enumerate(("lambda", "log_shape", "two_claim_conditional_rate")):
                x = block[:, :, j]
                ess = ess_mean(x)
                summary.append(dict(leaf=label, node=int(nodes[idx]), n=len(n), model=name,
                                    quantity=quantity, mean=x.mean(), posterior_sd=x.std(ddof=1),
                                    mcse=x.std(ddof=1)/np.sqrt(ess), ess_mean=ess,
                                    ess_per_wall_sec=ess/secs, split_rank_rhat=split_rank_rhat(x),
                                    total_wall_sec=secs, total_cpu_sec=sum(r["cpu_sec"] for r in subset),
                                    mh_accept=np.mean([r["mh_accept"] for r in subset])))
    write_rows(a.out/"chain_timings.csv", chain_rows)
    write_rows(a.out/"sampler_summary.csv", summary)
    np.savez_compressed(a.out/"retained_draws.npz", **saved_draws)
    with (a.out/"environment.txt").open("w") as f:
        print(platform.platform(), platform.machine(), file=f)
        print("Python", platform.python_version(), "NumPy", np.__version__, "SciPy", scipy.__version__, file=f)
        for filename in ("leaves.py", "tree.py", "rng.py"):
            print(checksum(a.code/"pigbcart"/filename), filename, file=f)

if __name__ == "__main__":
    main()
