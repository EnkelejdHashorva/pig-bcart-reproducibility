"""Out-of-sample scores and tree-recovery measures."""
from __future__ import annotations

import numpy as np

__all__ = ["test_scores", "adjusted_rand_index", "recovery"]


def posterior_predictive_nll(fit, Xtr, Ntr, vtr, Xte, Nte, vte, *, n_sweep=500,
                             n_burn=100, rng=None):
    """Test negative log-likelihood per policy under the posterior predictive
    distribution given the selected tree,

        f(m | x, v) = E[ f(m | theta_t, v) | N ]  ~  (1/M) sum_r f(m | theta_t^(r), v),

    the average running over M retained draws of the leaf parameters from a chain
    with the tree held fixed at ``fit.tree`` (Section 4.5).  This is the quantity
    the log-score should use; ``test_scores`` below is the plug-in at posterior
    means of one state, kept for comparability with the thesis.  For the frozen
    leaves the dispersion is deterministic and only the frequency is averaged."""
    rng = np.random.default_rng() if rng is None else rng
    lm = fit.leaf_model
    leaf_tr, terms = fit.tree.assign(Xtr)
    leaf_te, _ = fit.tree.assign(Xte)
    L = len(terms)
    state = lm.init_state(Ntr, vtr, rng)
    state["tree_changed"] = True          # the stored tau, if any, is not for this tree
    acc = np.full(len(Nte), -np.inf)
    M = 0
    for s in range(n_sweep):
        state = lm.gibbs(leaf_tr, L, Ntr, vtr, state, rng)
        state["tree_changed"] = False
        if s >= n_burn:
            lp = lm.log_pmf(Nte, vte, state, leaf_te)
            acc = np.logaddexp(acc, lp)
            M += 1
    return float(-np.mean(acc - np.log(M)))


def test_scores(fit, X, N, v):
    """Test negative log-likelihood and residual sum of squares per policy, both
    evaluated at the selected tree and the posterior-mean leaf parameters
    (the plug-in convention of Zhang et al. and the thesis; see
    ``posterior_predictive_nll`` for the posterior predictive proper)."""
    leaf, terms = fit.tree.assign(X)
    lm = fit.leaf_model
    lp = lm.log_pmf(N, v, fit.params, leaf)
    nll = float(-np.mean(lp))
    mu_hat = fit.params["lam"][leaf] * v
    rss = float(np.mean((N - mu_hat) ** 2))
    return nll, rss


def adjusted_rand_index(a, b):
    """Hubert and Arabie (1985) adjusted Rand index between two partitions."""
    a = np.asarray(a)
    b = np.asarray(b)
    n = a.size
    ca = np.unique(a, return_inverse=True)[1]
    cb = np.unique(b, return_inverse=True)[1]
    tab = np.zeros((ca.max() + 1, cb.max() + 1), dtype=np.int64)
    np.add.at(tab, (ca, cb), 1)

    def comb2(x):
        return x * (x - 1) / 2.0

    sum_ij = comb2(tab.astype(float)).sum()
    sum_i = comb2(tab.sum(axis=1).astype(float)).sum()
    sum_j = comb2(tab.sum(axis=0).astype(float)).sum()
    total = comb2(float(n))
    exp = sum_i * sum_j / total
    mx = 0.5 * (sum_i + sum_j)
    return float((sum_ij - exp) / (mx - exp)) if mx > exp else 1.0


def recovery(fit, X, region_true):
    """Structural recovery of the true partition."""
    leaf, terms = fit.tree.assign(X)
    ari = adjusted_rand_index(region_true, leaf)
    n_leaves = len(terms)
    split_vars = sorted({fit.tree.var[i] for i in fit.tree.internals()})
    return dict(
        ari=ari,
        n_leaves=n_leaves,
        correct_size=int(n_leaves == 3),
        signal_only=int(set(split_vars) <= {0, 1}),
        found_both=int({0, 1} <= set(split_vars)),
        exact_vars=int(set(split_vars) == {0, 1}),
    )


# --------------------------------------------------------------------------
# marginal DIC of a fixed tree from retained draws (option C of the v5 audit)
# --------------------------------------------------------------------------
def _shape_key(lm):
    return "tau" if hasattr(lm, "tau_mode") else "kappa"


def marginal_dic(lm, N, v, leaf, L, lams, disps=None, n_batch=20):
    """Spiegelhalter et al.'s DIC of the MARGINAL leaf likelihood, for one fixed
    tree, from retained posterior draws of the leaf parameters:

        D(theta)  = -2 sum_j log f_marg(N_j | lam_{t(j)} v_j, shape_{t(j)})
        Dbar      = mean over draws of D(theta^(r))
        D_hat     = D(theta-bar),  theta-bar = posterior mean of each leaf parameter
        p_D       = Dbar - D_hat
        DIC       = Dbar + p_D = 2 Dbar - D_hat

    Both D and p_D are on the same (marginal) likelihood, which the analytic
    per-state score used inside the tree search (``leaf.dic``) is not: there D is
    marginal and p_D comes from the augmented conditional.  This is the quantity
    to REPORT for a selected tree; the search keeps its own cheap score.  It is a
    DIC *conditional on the selected tree*: it does not account for the search
    that chose the tree (Spiegelhalter et al. 2002, section 8).

    FROZEN SHAPES.  For a leaf whose dispersion is a per-leaf moment plug-in
    (``NB1`` frozen, ``PIG1-frozen``, ``NB2``) the shape is identical in every
    retained draw at a fixed tree, so it contributes NOTHING to p_D here: this DIC
    is conditional on the plug-in, as if the shape were known.  That is a
    different convention from the search score, which counts the plug-in as one
    fitted parameter per leaf (``shape_dic="empirical_bayes"``).  The number of
    such plug-in parameters is returned as ``n_plugin_shape`` so a reader can add
    2 * n_plugin_shape to the DIC if the empirical-Bayes convention is wanted; the
    two are reported side by side, never silently merged.

    MONTE CARLO ERROR.  ``Dbar`` is a chain average; its standard error is
    estimated by batch means over ``n_batch`` consecutive blocks of the retained
    draws (valid for a stationary, geometrically mixing chain; a rough guide, not
    a guarantee).  ``D_hat`` moves with the posterior means as well, so
    ``dic_se`` is reported as sqrt(4) * se(Dbar) -- the leading term, since
    DIC = 2 Dbar - D_hat and D_hat is a smooth function of a mean.

    ``lams`` is (M, L); ``disps`` is (M, L) or None for a leaf without a shape
    (Poisson).  Returns a dict."""
    lams = np.asarray(lams, dtype=float)
    M = lams.shape[0]
    key = _shape_key(lm)
    has_shape = disps is not None and np.size(disps) > 0
    if has_shape:
        disps = np.asarray(disps, dtype=float)
        assert disps.shape == lams.shape, (disps.shape, lams.shape)
        shape_varies = bool(np.any(np.ptp(disps, axis=0) > 0))
    else:
        shape_varies = False
    D = np.empty(M)
    for r in range(M):
        par = {"lam": lams[r]}
        if has_shape:
            par[key] = disps[r]
        D[r] = -2.0 * float(np.sum(lm.log_pmf(N, v, par, leaf)))
    Dbar = float(D.mean())
    par = {"lam": lams.mean(axis=0)}
    if has_shape:
        par[key] = disps.mean(axis=0)
    D_hat = -2.0 * float(np.sum(lm.log_pmf(N, v, par, leaf)))
    p_D = Dbar - D_hat
    # batch-means standard error of Dbar
    nb = max(2, min(n_batch, M // 5))
    edges = np.linspace(0, M, nb + 1).astype(int)
    bm = np.array([D[a:b].mean() for a, b in zip(edges[:-1], edges[1:])])
    se_Dbar = float(bm.std(ddof=1) / np.sqrt(nb)) if nb > 1 else float("nan")
    n_plugin = 0 if (shape_varies or not has_shape) else int(L)
    return dict(dic=Dbar + p_D, p_D=p_D, Dbar=Dbar, D_hat=D_hat, M=int(M),
                se_Dbar=se_Dbar, dic_se=2.0 * se_Dbar,
                shape_sampled=bool(shape_varies), n_plugin_shape=n_plugin,
                dic_plus_plugin=Dbar + p_D + 2.0 * n_plugin)


def marginal_dic_fixed_tree(lm, tree, X, N, v, rng, n_sweep=300, n_burn=None):
    """Run the Gibbs sampler with the tree held fixed, retain the leaf parameter
    draws, and return ``marginal_dic`` of that tree.  Used for the ladder
    candidates (one per size prior), where ``run_data.fixed_tree_chain`` -- which
    also scores the test set and the posterior-predictive checks -- would be
    needlessly expensive."""
    leaf, terms = tree.assign(X)
    L = len(terms)
    n_burn = min(max(50, n_sweep // 5), n_sweep // 2) if n_burn is None else n_burn
    state = lm.init_state(N, v, rng)
    state["tree_changed"] = True
    lams, disps = [], []
    for s in range(n_sweep):
        state = lm.gibbs(leaf, L, N, v, state, rng)
        state["tree_changed"] = False
        if s >= n_burn:
            lams.append(np.asarray(state["lam"], dtype=float).copy())
            d = state.get("tau", state.get("kappa"))
            if d is not None:
                disps.append(np.asarray(d, dtype=float).copy())
    out = marginal_dic(lm, N, v, leaf, L, np.asarray(lams),
                       np.asarray(disps) if disps else None)
    out["n_leaves"] = int(L)
    out["n_sweep"] = int(n_sweep)
    return out
