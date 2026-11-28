"""The motor third-party liability analysis of Section 6.

    PYTHONPATH=. WORKERS=2 python3 run_data.py

Reads ``data_mtpl.npz`` from ``prepare_data.py`` and fits the seven leaves of the
protocol, each with a tree chosen by DIC from a ladder of six priors targeting 3
to 8 terminal nodes.  Writes

    results_data.csv    one row per leaf model: selected size, scores, timings
    leafwise_data.csv   one row per (model, leaf): lambda_t, tau_t posterior,
                        the moment estimate, whether it was defined, and balance
    pairwise_data.csv   every pairwise difference in test score with a paired
                        bootstrap standard error -- (D1) and (D5) are two rows
    trees_data.txt      the selected partitions in readable form
    logpred_data.npz    the per-policy test log predictive of each model

The predictions this is built to settle are (D1) to (D5) of Section 6.1.  Note
what each needs: (D1) and (D5) are pairwise score comparisons, so they need the
bootstrap; (D2) is the selected size; (D3) needs leaves small enough for the
moment estimator to fail, which is why ``MIN_NODE`` is 1000 and not 10 000; (D4)
is whether the leaf-wise posterior intervals of tau_t overlap.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from pigbcart.leaves import PoissonLeaf, NB1Leaf, PIGLeaf, moment_dispersion
from pigbcart.mcmc import fit
from pigbcart.tree import build_grids
from pigbcart.metrics import marginal_dic, marginal_dic_fixed_tree

import hashlib as _hashlib
import pigbcart as _pkg

CODE_VERSION = "v5"
# What the two DIC-like columns of the output mean.  See DEFECT_REPORT_v5.md 2.4.
SEARCH_SCORE_DEFINITION = ("per-state conditional score: marginal deviance at the "
                           "conditional posterior means + 2 * analytic conditional p_D, "
                           "minimised over sampled sweeps; shape counted once per tree "
                           "when shared, once per leaf when leaf-specific or frozen")
DIC_DEFINITION = ("marginal DIC of the selected tree from retained fixed-tree draws: "
                  "2 Dbar - D(theta-bar); frozen shapes enter as plug-ins (0 counted), "
                  "n_plugin_shape reported")


def _check_package_location():
    """Refuse to run with a ``pigbcart`` that is not the one beside this file.
    ``run_reps.sh`` (v4) exports PYTHONPATH=code/; a v5 launcher that forgot to
    change it would silently run the archived sampler under the v5 name."""
    here = os.path.dirname(os.path.abspath(__file__))
    got = os.path.dirname(os.path.abspath(_pkg.__file__))
    want = os.path.join(here, "pigbcart")
    if os.path.realpath(got) != os.path.realpath(want):
        raise SystemExit(f"run_data.py ({CODE_VERSION}) is at {here} but the imported "
                         f"pigbcart is {got}; expected {want}.  Fix PYTHONPATH.")
    return got


def seeds_path(tag=None):
    """Where the Poisson seed trees for ``tag`` live: SEEDS_PKL if set, else the
    v5 checkpoint directory, else the legacy one (read-only use by the audit
    scripts; ``main`` writes only into the v5 directory)."""
    tag = TAG if tag is None else tag
    env = os.environ.get("SEEDS_PKL")
    if env:
        return env
    for d in (f"checkpoint_{CODE_VERSION}{tag or '_main'}", f"checkpoint{tag or '_main'}"):
        p = os.path.join(d, "seeds.pkl")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no seeds.pkl for tag {tag!r}; set SEEDS_PKL or run run_data.py")


def _sha256(path):
    h = _hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

NPZ = os.environ.get("MTPL_NPZ", "data_mtpl.npz")
SWEEPS = int(os.environ.get("SWEEPS", 800))
RESTARTS = int(os.environ.get("RESTARTS", 2))
PP_SWEEPS = int(os.environ.get("PP_SWEEPS", 800))
LADDER_DIC_SWEEPS = int(os.environ.get("LADDER_DIC_SWEEPS", 300))   # marginal DIC of ladder candidates
MIN_NODE = int(os.environ.get("MIN_NODE", 1000))
MAX_DEPTH = int(os.environ.get("MAX_DEPTH", 8))
N_GRID = int(os.environ.get("N_GRID", 100))
WORKERS = int(os.environ.get("WORKERS", 2))
BOOT = int(os.environ.get("BOOT", 2000))
SEED = int(os.environ.get("SEED", 20260908))

# Six tree priors p_split(d) = gamma (1+d)^(-rho), calibrated by simulation of the
# branching process at max_depth = 8 so that the prior mean number of terminal
# nodes is 3, 4, ..., 8.  The three-size ladder of the thesis is kept in
# mcmc.SIZE_PRIORS for the simulation; this one is wider because the portfolio is
# two orders of magnitude larger and can support a finer partition.
SIZE_PRIORS_DATA = {3: (0.99, 1.525), 4: (0.99, 1.029), 5: (0.99, 0.831),
                    6: (0.99, 0.712), 7: (0.99, 0.644), 8: (0.99, 0.587)}

# Every model starts its search from a common tree, found once by the Poisson leaf,
# which is twenty times cheaper per sweep than a conjugate PIG leaf and can
# therefore be given a much longer search.  Starting from the stump instead makes
# the *search* a confounder: a chain has to propose one of a handful of good cuts
# out of n_grid x p candidates, and on 610 000 policies two models that differ only
# in the leaf law end at 2 and 6 leaves for that reason alone -- a difference of
# 3 300 DIC units, which is luck, not evidence.
SEED_SWEEPS = int(os.environ.get("SEED_SWEEPS", 2000))
SEED_RESTARTS = int(os.environ.get("SEED_RESTARTS", 2))


# Prior on the shape.  The first portfolio run centred the Gamma(a, b) prior at the
# root moment estimate (Remark 3.4), on the argument that with n mu^2 ~ 10^4 that
# estimate is reliable.  It is not: with exposures down to three days a handful of
# short-exposure claims dominate the weighted variance and the root estimate came
# out near 0.04 where the leaf posteriors sit at 0.3-1.0.  The default is now the
# same fixed prior as the simulation, a = 2, b = 1 (mean 2, finite predictive
# variance); PRIOR_MEAN_FROM_ROOT=1 reproduces the first run as a sensitivity check.
PRIOR_MEAN_FROM_ROOT = bool(int(os.environ.get("PRIOR_MEAN_FROM_ROOT", 0)))
TAG = os.environ.get("OUT_TAG", "")          # suffix for every output file, e.g. "_r2"


def leaf_models():
    """The 2x2 of mixing law against dispersion treatment, plus the Poisson
    baseline and the PIG2 exposure convention."""
    pm = PRIOR_MEAN_FROM_ROOT
    return [
        PoissonLeaf(),
        NB1Leaf(moment_form="corrected"),                              # Gamma x frozen
        NB1Leaf(kappa_mode="common", name="NB1-common"),               # Gamma x common (Murray 2021)
        PIGLeaf(tau_mode="frozen", moment_form="corrected", name="PIG1-frozen"),
        PIGLeaf(tau_mode="conjugate", prior_mean_from_root=pm, name="PIG1-conj"),
        PIGLeaf(tau_mode="common", prior_mean_from_root=pm, name="PIG1-common"),
        PIGLeaf(tau_mode="conjugate", exposure="shape", prior_mean_from_root=pm,
                name="PIG2-conj"),
        # last, so that the seeds (SEED + 1000 k) of the seven models above are the
        # ones of the runs already archived and this model can be added to them
        # from their checkpoints
        NB1Leaf(kappa_mode="leaf", name="NB1-leaf"),                   # Gamma x leaf-specific, integrated numerically
    ]


def load():
    d = np.load(NPZ, allow_pickle=True)
    return (d["Xtr"], d["Ntr"].astype(np.int64), d["vtr"],
            d["Xte"], d["Nte"].astype(np.int64), d["vte"],
            [str(s) for s in d["features"]])


def render(tree, features):
    """The selected partition as indented text."""
    lines = []

    def walk(i, prefix):
        if tree.left[i] == -1:
            lines.append(f"{prefix}leaf")
            return
        lines.append(f"{prefix}{features[tree.var[i]]} < {tree.cut[i]:g}")
        walk(tree.left[i], prefix + "  ")
        walk(tree.right[i], prefix + "  ")

    walk(0, "")
    return "\n".join(lines)


# --- how far are the data from the model?  (an indication, not a test) ----------
# The theory is asymptotic and assumes the leaf law holds within each cell.  Neither
# is guaranteed on a real portfolio, so every fit reports three things alongside its
# score.  (a) Posterior predictive checks, Gelman et al. (1996): replicate test sets
# are drawn from the fitted model at each retained sweep, and the tail statistics of
# the observed test set -- share of zeros, of policies with 2+ and 3+ claims, the
# largest count, the variance-to-mean ratio -- are placed in the replicate
# distribution.  A posterior predictive p-value near 0 or 1 says the model does not
# reproduce that feature; the ones that matter here are the tail shares, because the
# tail is where the mixing laws differ.  (b) Per leaf, the expected and observed
# numbers of test policies with 0, 1, 2, 3+ claims.  (c) Per leaf, the leading-
# order information about log tau, sum_j mu_j^2 / {2 tau_t (tau_t + 1)} with
# mu_j = lambda_t v_j (Theorem scales(iii)): where it is below about 10 the shape
# posterior is the prior, and "asymptotic" is not a description of that leaf.
PP_STATS = ("frac0", "frac_ge2", "frac_ge3", "max_count", "var_over_mean", "total")


def _stats(N, v):
    N = np.asarray(N, dtype=float)
    mu = N.mean()
    return np.array([np.mean(N == 0), np.mean(N >= 2), np.mean(N >= 3), N.max(),
                     N.var() / mu if mu > 0 else np.nan, N.sum()])


def _replicate(lm, state, v, leaf, rng):
    """One replicate count vector from the fitted leaf law at the current state."""
    from pigbcart.rng import rinvgauss
    lam = np.asarray(state["lam"], dtype=float)[leaf]
    mu = lam * v
    if isinstance(lm, PIGLeaf):
        tau = np.asarray(state["tau"], dtype=float)[leaf]
        shape = tau * v if lm.exposure == "shape" else tau
        z = rinvgauss(np.ones(len(v)), shape, rng)
        return rng.poisson(mu * z)
    if isinstance(lm, NB1Leaf):
        kap = np.asarray(state["kappa"], dtype=float)[leaf]
        return rng.poisson(mu * rng.gamma(kap, 1.0 / kap))
    return rng.poisson(mu)


def fixed_tree_chain(lm, tree, Xtr, Ntr, vtr, Xte, Nte, vte, rng):
    """One chain with the tree held at the selected partition.  Returns the
    per-policy test log *posterior predictive* (Section 4.5, averaged over draws,
    not a plug-in), the posterior draws of the leaf frequency and dispersion, how
    often the moment estimator was undefined, and the model-adequacy indications
    described above."""
    leaf_tr, terms = tree.assign(Xtr)
    leaf_te, _ = tree.assign(Xte)
    L = len(terms)
    state = lm.init_state(Ntr, vtr, rng)
    state["tree_changed"] = True          # a stored dispersion is not for this tree
    n_burn = min(max(100, PP_SWEEPS // 5), max(1, PP_SWEEPS // 2))
    acc = np.full(len(Nte), -np.inf)
    M = 0
    lams, disps = [], []
    undef = np.zeros(L)
    obs = _stats(Nte, vte)
    ge = np.zeros(len(PP_STATS))          # count of replicates with T_rep >= T_obs
    eq = np.zeros(len(PP_STATS))
    exp_counts = np.zeros((L, 4))         # expected test policies with 0,1,2,3+ claims
    mh = np.zeros(3, dtype=np.int64)      # shape Metropolis: proposals, accepted, outside the range
    for s in range(PP_SWEEPS):
        state = lm.gibbs(leaf_tr, L, Ntr, vtr, state, rng)
        state["tree_changed"] = False
        if state.get("shape_mh") is not None:
            mh += np.asarray(state["shape_mh"], dtype=np.int64)
        if s >= n_burn:
            acc = np.logaddexp(acc, lm.log_pmf(Nte, vte, state, leaf_te))
            M += 1
            lams.append(np.asarray(state["lam"], dtype=float).copy())
            d = state.get("tau", state.get("kappa"))
            if d is not None:
                disps.append(np.asarray(d, dtype=float).copy())
            u = state.get("tau_undefined", state.get("kappa_undefined"))
            if u is not None:
                undef += np.asarray(u, dtype=float)
            rep = _stats(_replicate(lm, state, vte, leaf_te, rng), vte)
            ge += rep > obs
            eq += rep == obs
            for m in range(3):
                pm = np.exp(lm.log_pmf(np.full(len(Nte), m), vte, state, leaf_te))
                exp_counts[:, m] += np.bincount(leaf_te, weights=pm, minlength=L)
    exp_counts /= M
    n_te = np.bincount(leaf_te, minlength=L).astype(float)
    exp_counts[:, 3] = n_te - exp_counts[:, :3].sum(axis=1)
    obs_counts = np.column_stack([np.bincount(leaf_te, weights=(Nte == m).astype(float), minlength=L)
                                  for m in range(3)] + [np.bincount(leaf_te, weights=(Nte >= 3).astype(float), minlength=L)])
    ppp = (ge + 0.5 * eq) / M             # posterior predictive p-values, mid-p for ties
    return (acc - np.log(M), np.asarray(lams),
            np.asarray(disps) if disps else None, undef / max(M, 1), leaf_tr, L,
            dict(zip(PP_STATS, ppp)), exp_counts, obs_counts, leaf_te, mh)


def seed_trees():
    """One tree per target size, from a long Poisson search.  Cheap: the Poisson
    leaf has no latents, so a sweep costs 0.02 s against 0.42 s for a conjugate PIG
    leaf on this portfolio."""
    Xtr, Ntr, vtr, *_ = load()
    grids = build_grids(Xtr, n_grid=N_GRID)
    out, common = {}, None
    for size, (gamma, rho) in SIZE_PRIORS_DATA.items():
        f = fit(PoissonLeaf(), Xtr, Ntr, vtr, gamma=gamma, rho=rho,
                rng=np.random.default_rng(SEED + size), grids=grids,
                n_sweep=SEED_SWEEPS, n_burn=SEED_SWEEPS // 4, restarts=SEED_RESTARTS,
                min_node=MIN_NODE, max_depth=MAX_DEPTH, keep_trace=False)
        out[size] = f.tree
        if common is None or f.dic < common[0]:
            common = (f.dic, f.tree, size, f.n_leaves)
        print(f"  seed size {size}: {f.n_leaves} leaves, dic {f.dic:.0f}", flush=True)
    print(f"  common tree: size target {common[2]}, {common[3]} leaves", flush=True)
    return out, common[1]


def one_model(args):
    k, seeds, common_tree = args
    Xtr, Ntr, vtr, Xte, Nte, vte, features = load()
    lm = leaf_models()[k]
    rng = np.random.default_rng(SEED + 1000 * k)
    grids = build_grids(Xtr, n_grid=N_GRID)

    t0 = time.time()
    by_size, best = {}, None
    mh_search = np.zeros(3, dtype=np.int64)
    ladder = {}
    for size, (gamma, rho) in SIZE_PRIORS_DATA.items():
        f = fit(lm, Xtr, Ntr, vtr, gamma=gamma, rho=rho, rng=rng, grids=grids,
                n_sweep=SWEEPS, n_burn=SWEEPS // 4, restarts=RESTARTS,
                min_node=MIN_NODE, max_depth=MAX_DEPTH, keep_trace=False,
                init_tree=seeds.get(size))
        by_size[size] = f.dic
        ladder[size] = f
        d = f.diagnostics.get("shape_mh", {})
        mh_search += np.array([d.get("proposals", 0), d.get("accepted", 0), d.get("outside", 0)])
        if best is None or f.dic < best.dic:
            best = f
    secs_search = time.time() - t0

    t1 = time.time()
    lp, lams, disps, undef, leaf_tr, L, ppp, exp_counts, obs_counts, leaf_te, mh_own = fixed_tree_chain(
        lm, best.tree, Xtr, Ntr, vtr, Xte, Nte, vte, np.random.default_rng(SEED + 7 + k))
    # the same score with the partition held fixed at the common tree: this is the
    # comparison (D1) and (D5) are about, with the search removed from it
    lp_c, *rest = fixed_tree_chain(lm, common_tree, Xtr, Ntr, vtr, Xte, Nte, vte,
                                   np.random.default_rng(SEED + 17 + k))
    mh_all = mh_search + mh_own + rest[-1]
    secs_chain = time.time() - t1

    # v5, option C: the DIC that is REPORTED is the marginal DIC of the selected
    # tree from the retained draws (D and p_D on the same likelihood).  ``best.dic``
    # is the per-state conditional score the SEARCH minimised, kept as
    # ``dic_search``; see DEFECT_REPORT_v5.md section 2.4.
    from pigbcart.metrics import marginal_dic
    mdic_own = marginal_dic(lm, Ntr, vtr, leaf_tr, L, lams, disps)
    lams_c, disps_c, leaf_c, L_c = rest[0], rest[1], rest[3], rest[4]
    mdic_common = marginal_dic(lm, Ntr, vtr, leaf_c, L_c, lams_c, disps_c)
    # the marginal DIC of every ladder candidate (the best tree at each size prior),
    # from a shorter fixed-tree chain, so that ladder variation can be described in
    # the reported quantity and not only in the search score
    mdic_ladder = {}
    for size, f in ladder.items():
        mdic_ladder[size] = marginal_dic_fixed_tree(
            lm, f.tree, Xtr, Ntr, vtr, np.random.default_rng(SEED + 27 + k + 100 * size),
            n_sweep=LADDER_DIC_SWEEPS)

    # balance: posterior-mean frequency against observed claims, leaf by leaf
    lam_bar = lams.mean(axis=0)
    n_t = np.bincount(leaf_tr, minlength=L).astype(float)
    S_v = np.bincount(leaf_tr, weights=vtr, minlength=L)
    S_v2 = np.bincount(leaf_tr, weights=vtr * vtr, minlength=L)
    S_N = np.bincount(leaf_tr, weights=Ntr, minlength=L)
    pred = lam_bar * S_v

    # the frozen moment estimate at the selected partition, for comparison
    mom, mom_undef = moment_dispersion(leaf_tr, L, Ntr, vtr, form="corrected")

    # residual heterogeneity inside each leaf: for every covariate, split the leaf
    # at its median and compare the two half-frequencies; report the largest |z|.
    # A homogeneous leaf has none; a large value says the tree stopped before the
    # structure did (min_node, prior), and the leaf law is then fitted to a mixture.
    het = np.zeros(L)
    for t in range(L):
        idx = np.flatnonzero(leaf_tr == t)
        best_z = 0.0
        for j in range(Xtr.shape[1]):
            x = Xtr[idx, j]
            med = np.median(x)
            lo, hi = idx[x <= med], idx[x > med]
            if len(lo) < 50 or len(hi) < 50:
                continue
            c1, e1 = Ntr[lo].sum(), vtr[lo].sum()
            c2, e2 = Ntr[hi].sum(), vtr[hi].sum()
            if c1 == 0 or c2 == 0:
                continue
            # log rate ratio with Poisson standard error
            z = np.log((c1 / e1) / (c2 / e2)) / np.sqrt(1.0 / c1 + 1.0 / c2)
            best_z = max(best_z, abs(z))
        het[t] = best_z

    rows = []
    for t in range(L):
        mu_t = S_N[t] / max(n_t[t], 1.0)             # mean claims per policy in the leaf
        r = dict(model=lm.name, leaf=t, n=n_t[t], exposure=S_v[t], claims=S_N[t],
                 lam_mean=lam_bar[t], lam_q10=np.quantile(lams[:, t], 0.10),
                 lam_q90=np.quantile(lams[:, t], 0.90),
                 pred_claims=pred[t], balance=pred[t] / max(S_N[t], 1e-12),
                 moment_est=mom[t], moment_undefined=bool(mom_undef[t]),
                 frac_undefined=undef[t], resid_het_z=het[t],
                 te_n=obs_counts[t].sum(),
                 te_obs0=obs_counts[t, 0], te_exp0=exp_counts[t, 0],
                 te_obs1=obs_counts[t, 1], te_exp1=exp_counts[t, 1],
                 te_obs2=obs_counts[t, 2], te_exp2=exp_counts[t, 2],
                 te_obs3p=obs_counts[t, 3], te_exp3p=exp_counts[t, 3])
        if disps is not None:
            tau_t = disps[:, t].mean()
            r.update(disp_mean=tau_t,
                     disp_q10=np.quantile(disps[:, t], 0.10),
                     disp_q90=np.quantile(disps[:, t], 0.90),
                     # the leading-order information about log tau in the leaf,
                     # Theorem scales(iii) summed over its policies: sum_j mu_j^2
                     # / (2 tau (tau+1)) with mu_j = lambda v_j
                     info_logtau=lam_bar[t] ** 2 * S_v2[t] / (2.0 * tau_t * (tau_t + 1.0)))
        rows.append(r)

    summary = dict(
        model=lm.name, code_version=CODE_VERSION, n_leaves=L,
        # --- the REPORTED quantity: marginal DIC of the selected tree ---------
        dic=mdic_own["dic"], dic_se=mdic_own["dic_se"],
        dic_pD=mdic_own["p_D"], dic_Dbar=mdic_own["Dbar"], dic_Dhat=mdic_own["D_hat"],
        dic_shape_sampled=mdic_own["shape_sampled"],
        dic_n_plugin_shape=mdic_own["n_plugin_shape"],          # L for frozen leaves, else 0
        dic_plus_plugin=mdic_own["dic_plus_plugin"],            # dic + 2 * n_plugin_shape
        dic_common=mdic_common["dic"], dic_common_se=mdic_common["dic_se"],
        dic_common_pD=mdic_common["p_D"],
        dic_by_size=";".join(f"{s}:{m['dic']:.1f}" for s, m in mdic_ladder.items()),
        dic_by_size_pD=";".join(f"{s}:{m['p_D']:.2f}" for s, m in mdic_ladder.items()),
        dic_by_size_leaves=";".join(f"{s}:{m['n_leaves']}" for s, m in mdic_ladder.items()),
        dic_by_size_sweeps=LADDER_DIC_SWEEPS,
        # --- the SEARCH quantity: what the ladder was selected on --------------
        search_score=best.dic,
        search_score_by_size=";".join(f"{s}:{d:.1f}" for s, d in by_size.items()),
        nll_pp=float(-lp.mean()), nll_pp_common=float(-lp_c.mean()),
        n_moment_undefined=int(mom_undef.sum()),
        min_leaf=int(n_t.min()), max_leaf=int(n_t.max()),
        balance_portfolio=float(pred.sum() / S_N.sum()),
        **{f"ppp_{k}": float(vv) for k, vv in ppp.items()},
        secs_search=secs_search, secs_chain=secs_chain,
        acc_grow=best.accept_rate.get("grow", np.nan),
        # Metropolis moves on the shape over every chain of this model: proposals,
        # acceptance rate, and proposals outside the truncation range (rejected)
        shape_mh_proposals=int(mh_all[0]),
        shape_mh_accept=float(mh_all[1] / mh_all[0]) if mh_all[0] else np.nan,
        shape_mh_outside=int(mh_all[2]),
    )
    return summary, rows, lp, lp_c, render(best.tree, features)


def main():
    print(f"{len(leaf_models())} leaves, sizes {list(SIZE_PRIORS_DATA)}, "
          f"{SWEEPS} sweeps x {RESTARTS} restarts, min_node {MIN_NODE}, "
          f"prior mean {'from root' if PRIOR_MEAN_FROM_ROOT else 'fixed a/b = 2'}, "
          f"data {NPZ}, seed {SEED}, tag {TAG!r}", flush=True)
    # Resume support.  A run of this script takes hours and a laptop battery does not:
    # the seed trees and every finished model are written to a checkpoint directory
    # as they complete, and a restart with the same tag picks them up.  The seeds are
    # deterministic given SEED anyway; caching them saves the ten minutes.
    import pickle, shutil, time as _time
    pkg_dir = _check_package_location()
    print(f"code {CODE_VERSION}: pigbcart from {pkg_dir}", flush=True)
    # Checkpoints are versioned: checkpoint_<CODE_VERSION><TAG>/.  A v4 checkpoint
    # directory is never read, because its model pickles hold v4 results and the
    # old meaning of ``dic``.
    ck = f"checkpoint_{CODE_VERSION}{TAG or '_main'}"
    os.makedirs(ck, exist_ok=True)
    seed_file = os.path.join(ck, "seeds.pkl")
    # The Poisson seed trees MAY be reused from an earlier run, deliberately: the
    # Poisson evidence does not read the latent state, so defect 1 cannot touch
    # them, and they are deterministic given SEED.  Reuse is explicit
    # (SEED_TREES_FROM=<path>), copied in, and its sha256 is logged.
    src = os.environ.get("SEED_TREES_FROM")
    if not os.path.exists(seed_file) and src and os.path.exists(src):
        shutil.copyfile(src, seed_file)
        print(f"seed trees copied from {src}  sha256 {_sha256(src)}", flush=True)
    if os.path.exists(seed_file):
        with open(seed_file, "rb") as fh:
            seeds, common_tree = pickle.load(fh)
        print(f"seed trees from {seed_file}  sha256 {_sha256(seed_file)}", flush=True)
    else:
        print("seeding the search with a long Poisson run:", flush=True)
        seeds, common_tree = seed_trees()
        with open(seed_file, "wb") as fh:
            pickle.dump((seeds, common_tree), fh)
        print(f"seed trees written to {seed_file}  sha256 {_sha256(seed_file)}", flush=True)
    with open(os.path.join(ck, "PROVENANCE.txt"), "a") as fh:
        fh.write(f"{_time.strftime('%Y-%m-%d %H:%M:%S')}  code {CODE_VERSION}  pigbcart {pkg_dir}\n"
                 f"  data {NPZ} sha256 {_sha256(NPZ)}\n"
                 f"  seeds {seed_file} sha256 {_sha256(seed_file)}"
                 f"{'  (copied from ' + src + ')' if src else ''}\n"
                 f"  SEED {SEED} SWEEPS {SWEEPS} RESTARTS {RESTARTS} PP_SWEEPS {PP_SWEEPS} "
                 f"LADDER_DIC_SWEEPS {LADDER_DIC_SWEEPS} MIN_NODE {MIN_NODE} MAX_DEPTH {MAX_DEPTH}\n")

    summaries, leafrows, lps, lpcs, trees = [], [], {}, {}, {}
    todo = []
    for k, lm in enumerate(leaf_models()):
        f = os.path.join(ck, f"{lm.name}.pkl")
        if os.path.exists(f):
            with open(f, "rb") as fh:
                obj = pickle.load(fh)
            ok = (isinstance(obj, dict) and obj.get("code_version") == CODE_VERSION
                  and obj.get("dic_definition") == DIC_DEFINITION)
            if not ok:
                stale = f + f".stale-{_time.strftime('%Y%m%d%H%M%S')}"
                os.replace(f, stale)
                print(f"  {lm.name:<16} checkpoint is not {CODE_VERSION} -> moved to "
                      f"{os.path.basename(stale)}, refitting", flush=True)
                todo.append(k)
                continue
            s, rows, lp, lp_c, txt = obj["payload"]
            summaries.append(s); leafrows.extend(rows)
            lps[s["model"]] = lp; lpcs[s["model"]] = lp_c; trees[s["model"]] = txt
            print(f"  {s['model']:<16} from {CODE_VERSION} checkpoint", flush=True)
        else:
            todo.append(k)
    tasks = [(k, seeds, common_tree) for k in todo]
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        for s, rows, lp, lp_c, txt in ex.map(one_model, tasks):
            with open(os.path.join(ck, f"{s['model']}.pkl"), "wb") as fh:
                pickle.dump(dict(code_version=CODE_VERSION, dic_definition=DIC_DEFINITION,
                                 search_score_definition=SEARCH_SCORE_DEFINITION,
                                 payload=(s, rows, lp, lp_c, txt)), fh)
            summaries.append(s)
            leafrows.extend(rows)
            lps[s["model"]] = lp
            lpcs[s["model"]] = lp_c
            trees[s["model"]] = txt
            print(f"  {s['model']:<16} {s['n_leaves']} leaves  "
                  f"nll_pp {s['nll_pp']:.6f}  common {s['nll_pp_common']:.6f}  "
                  f"{s['secs_search']/60:.0f}+{s['secs_chain']/60:.0f} min", flush=True)
    # keep the model order of leaf_models() in the outputs
    order = {lm.name: i for i, lm in enumerate(leaf_models())}
    summaries.sort(key=lambda s: order[s["model"]])

    res = pd.DataFrame(summaries).sort_values("nll_pp")
    res.to_csv(f"results_data{TAG}.csv", index=False)
    pd.DataFrame(leafrows).to_csv(f"leafwise_data{TAG}.csv", index=False)
    with open(f"trees_data{TAG}.txt", "w") as fh:
        for m, txt in trees.items():
            fh.write(f"== {m} ==\n{txt}\n\n")

    # paired bootstrap over the test policies: one resample serves every pair, so
    # the differences share their randomness, which is the point of pairing
    names = list(lps)
    L = np.vstack([lps[m] for m in names])           # models x test policies
    Lc = np.vstack([lpcs[m] for m in names])
    np.savez_compressed(f"logpred_data{TAG}.npz", names=np.array(names),
                        logpred=L, logpred_common=Lc)
    rng = np.random.default_rng(SEED + 99)
    n = L.shape[1]
    pairs = []
    for tag, M in (("own", L), ("common", Lc)):
        boot = np.empty((BOOT, len(names)))
        for b in range(BOOT):
            idx = rng.integers(0, n, n)
            boot[b] = M[:, idx].mean(axis=1)
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                if i >= j:
                    continue
                d = M[i].mean() - M[j].mean()        # positive: a scores better
                se = float((boot[:, i] - boot[:, j]).std(ddof=1))
                pairs.append(dict(tree=tag, model_a=a, model_b=b,
                                  delta_logscore=float(d), se=se,
                                  z=float(d / se) if se > 0 else np.nan))
    pd.DataFrame(pairs).to_csv(f"pairwise_data{TAG}.csv", index=False)

    print("\n", res[["model", "n_leaves", "nll_pp", "nll_pp_common",
                     "n_moment_undefined", "balance_portfolio"]].to_string(index=False))
    print("\nposterior predictive p-values on the test set (near 0 or 1: the model "
          "does not reproduce that feature):")
    print(res[["model"] + [f"ppp_{k}" for k in PP_STATS]].round(3).to_string(index=False))
    key = [p for p in pairs
           if {p["model_a"], p["model_b"]} in ({"NB1-common", "PIG1-common"},
                                               {"PIG1-conj", "PIG2-conj"})]
    print("\nthe two comparisons Section 6.1 predicts "
          "(on each model's own tree, and on the common tree):")
    for p in key:
        print(f"  [{p['tree']:>6}] {p['model_a']} vs {p['model_b']}: "
              f"{p['delta_logscore']:+.6f} +/- {p['se']:.6f}  (z = {p['z']:+.1f})")
    print(f"\ndone -> results_data{TAG}.csv, leafwise_data{TAG}.csv, pairwise_data{TAG}.csv")


if __name__ == "__main__":
    main()
