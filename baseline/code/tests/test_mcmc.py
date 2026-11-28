"""Sampler correctness.

Two independent checks:

* ``test_tree_posterior_matches_exact_enumeration`` enumerates every valid tree
  in a deliberately tiny tree space, computes the exact posterior from the
  closed-form Poisson evidence and the tree prior, and compares it with the
  visit frequencies of the chain.  This validates the Metropolis-Hastings ratios
  (proposal and prior) of every move.

* ``test_getting_it_right_*`` are marginal-conditional simulator tests in the
  sense of Geweke (2004): the joint law of (parameters, latents, data) under the
  prior must be invariant under the Gibbs kernel.  This validates the full
  conditionals of the leaf models.
"""
import numpy as np
import pytest
from scipy import stats

from pigbcart.leaves import PoissonLeaf, PIGLeaf, NB1Leaf
from pigbcart.mcmc import Chain
from pigbcart.rng import rinvgauss
from pigbcart.tree import Tree, MOVES, log_rule_probs


# ------------------------------------------------------------------ exact tree posterior
def tree_key(tree, node=0):
    """Canonical, index-free description of a tree: nested (var, cut, left, right).

    Growing the left child before the right one, or the other way round, yields
    the same tree with different internal node numbering; the sampler's moves
    depend only on this canonical structure, so the induced chain on canonical
    trees is the one whose stationary law we are testing.
    """
    if tree.left[node] == -1:
        return "leaf"
    return (tree.var[node], round(tree.cut[node], 12),
            tree_key(tree, tree.left[node]), tree_key(tree, tree.right[node]))


def _shapes(depth, max_depth, rules):
    yield "leaf"
    if depth < max_depth:
        for (j, c) in rules:
            for l in _shapes(depth + 1, max_depth, rules):
                for r in _shapes(depth + 1, max_depth, rules):
                    yield (j, round(c, 12), l, r)


def _to_tree(shape):
    box = [Tree.stump()]

    def build(node, sh):
        if sh == "leaf":
            return
        j, c, l, r = sh
        box[0] = box[0].grow(node, j, c)
        left_child = box[0].left[node]
        right_child = box[0].right[node]
        build(left_child, l)
        build(right_child, r)

    build(0, shape)
    return box[0]


def enumerate_trees(grids, X, min_node, max_depth):
    """Every valid canonical tree of depth at most ``max_depth``."""
    rules = [(j, float(c)) for j in range(len(grids)) for c in grids[j]]
    out, seen = [], set()
    for sh in _shapes(0, max_depth, rules):
        if sh in seen:
            continue
        seen.add(sh)
        t = _to_tree(sh)
        if t.is_valid(X, min_node):
            out.append(t)
    return out


def test_tree_posterior_matches_exact_enumeration():
    rng = np.random.default_rng(0)
    n = 200
    X = rng.random((n, 2))
    v = rng.uniform(0.5, 1.0, n)
    lam_true = np.where(X[:, 0] < 0.33, 0.6, np.where(X[:, 1] < 0.67, 1.4, 3.0))
    N = rng.poisson(lam_true * v)

    grids = [np.array([0.33, 0.67]), np.array([0.33, 0.67])]
    min_node, max_depth = 8, 2
    gamma, rho = 0.8, 1.0
    lm = PoissonLeaf(alpha=1.0, beta=1.0)

    trees = enumerate_trees(grids, X, min_node, max_depth)
    assert 40 <= len(trees) <= 60, len(trees)

    lpr = log_rule_probs(grids)
    logp = []
    for t in trees:
        leaf, terms = t.assign(X)
        ev = lm.node_log_evidence(leaf, len(terms), N, v, {}).sum()
        logp.append(ev + t.log_prior(gamma, rho, log_prule=lpr))
    logp = np.array(logp)
    post = np.exp(logp - logp.max())
    post /= post.sum()
    exact = {tree_key(t): p for t, p in zip(trees, post)}

    ch = Chain(lm, X, N, v, grids, gamma, rho, np.random.default_rng(1),
               min_node=min_node, max_depth=max_depth)
    counts = {}
    n_sweep, burn = 120_000, 2_000
    for s in range(n_sweep):
        ch.step()
        if s >= burn:
            k = tree_key(ch.tree)
            counts[k] = counts.get(k, 0) + 1
    tot = sum(counts.values())

    # every visited tree must be in the enumeration
    assert set(counts).issubset(set(exact)), "chain visited a tree outside the enumeration"

    # compare the trees that carry essentially all the mass
    items = sorted(exact.items(), key=lambda kv: -kv[1])
    keep = [k for k, p in items if p > 5e-3]
    assert sum(exact[k] for k in keep) > 0.9
    emp = np.array([counts.get(k, 0) / tot for k in keep])
    ref = np.array([exact[k] for k in keep])
    se = np.sqrt(ref * (1 - ref) / tot)
    z = np.abs(emp - ref) / np.maximum(se, 1e-12)
    # allow for autocorrelation in the chain: generous but far from vacuous
    assert z.max() < 12, (z.max(), list(zip(np.round(emp, 4), np.round(ref, 4))))
    assert np.abs(emp - ref).max() < 0.02, np.abs(emp - ref).max()


# ------------------------------------------------------------------ getting it right
def _forward_draws(lm, v, M, rng, kind):
    """Draws of (lambda, tau, z, N) from the joint prior-predictive."""
    n = len(v)
    lam = rng.gamma(lm.alpha, 1.0 / lm.beta, M)
    if kind in ("pig", "nb"):
        tau = rng.gamma(lm.a, 1.0 / lm.b, M)
    else:
        tau = np.full(M, np.nan)
    shape_exposure = kind == "pig" and getattr(lm, "exposure", "rate") == "shape"
    stats_out = np.empty((M, 4))
    for i in range(M):
        if kind == "pig":
            z = rinvgauss(np.ones(n), tau[i] * v if shape_exposure else np.full(n, tau[i]), rng)
        elif kind == "nb":
            z = rng.gamma(tau[i], 1.0 / tau[i], n)
        else:
            z = np.ones(n)
        N = rng.poisson(lam[i] * v * z)
        stats_out[i] = (lam[i], tau[i], z.mean(), N.sum())
    return stats_out


def _successive_conditional(lm, v, M, rng, kind, thin=1, tree_changed=None):
    """Run the Gibbs kernel with the data resampled from its conditional each
    sweep; the stationary law is the same joint prior-predictive.  ``tree_changed``
    set to False exercises the branch that starts the marginal shape moves from
    the previous sweep's value instead of the fresh conditional draw."""
    n = len(v)
    idx = np.zeros(n, dtype=np.int64)
    lam = rng.gamma(lm.alpha, 1.0 / lm.beta)
    tau = rng.gamma(lm.a, 1.0 / lm.b) if kind in ("pig", "nb") else np.nan
    shape_exposure = kind == "pig" and getattr(lm, "exposure", "rate") == "shape"
    if kind == "pig":
        z = rinvgauss(np.ones(n), tau * v if shape_exposure else np.full(n, tau), rng)
        state = {"z": z}
    elif kind == "nb":
        z = rng.gamma(tau, 1.0 / tau, n); state = {"xi": z, "kappa": np.array([tau])}
    else:
        z = np.ones(n); state = {}
    N = rng.poisson(lam * v * z)
    key = {"pig": "z", "nb": "xi"}.get(kind)
    out = np.empty((M, 4))
    for i in range(M):
        for _ in range(thin):
            # data step: N | lambda, tau, z
            lat = state[key] if key else np.ones(n)
            N = rng.poisson(lam * v * lat)
            # parameter and latent step
            if tree_changed is not None:
                state["tree_changed"] = tree_changed
            state = lm.gibbs(idx, 1, N, v, state, rng)
            lam = float(state["lam"][0])
            if kind == "pig":
                tau = float(state["tau"][0])
            elif kind == "nb":
                tau = float(state["kappa"][0])
        lat = state[key] if key else np.ones(n)
        out[i] = (lam, tau, lat.mean(), N.sum())
    return out


@pytest.mark.parametrize("exposure", ["rate", "shape"])
@pytest.mark.parametrize("tau_mode", ["conjugate", "common"])
@pytest.mark.parametrize("tau_update", ["gibbs", "marginal"])
def test_getting_it_right_pig(tau_mode, tau_update, exposure):
    """With tau_update="marginal" this validates the partially collapsed kernel
    of Remark 4.1: tau moved under the marginal PIG likelihood, then z redrawn.
    exposure="shape" is PIG2-conj, the second exposure convention of Section 5 --
    a distinct kernel (the frailty is IG(1, tau v_j)), and one the paper reports
    throughout, so it needs its own simulator check and not only the rate one."""
    rng = np.random.default_rng(2)
    v = np.array([0.4, 0.7, 1.0, 0.9, 0.5])
    lm = PIGLeaf(alpha=2.0, beta=2.0, a=3.0, b=1.5, tau_mode=tau_mode,
                 tau_update=tau_update, exposure=exposure)
    M = 30_000
    fwd = _forward_draws(lm, v, M, rng, "pig")
    suc = _successive_conditional(lm, v, M, rng, "pig", thin=3)
    names = ["lambda", "tau", "mean z", "sum N"]
    for j, nm in enumerate(names):
        d = stats.ks_2samp(fwd[:, j], suc[:, j]).statistic
        assert d < 0.035, (tau_mode, tau_update, exposure, nm, d)
        # and the means, with a Monte Carlo tolerance
        se = np.sqrt(fwd[:, j].var() / M + suc[:, j].var() / M)
        assert abs(fwd[:, j].mean() - suc[:, j].mean()) < 6 * se, (tau_mode, tau_update, exposure, nm)


def test_getting_it_right_nb_common():
    """The common-dispersion negative binomial leaf: kappa moved under the marginal
    NB likelihood (with the Hastings correction for the state-dependent scale),
    then the Gamma frailties redrawn."""
    rng = np.random.default_rng(5)
    v = np.array([0.4, 0.7, 1.0, 0.9, 0.5])
    lm = NB1Leaf(alpha=2.0, beta=2.0, a=3.0, b=1.5, kappa_mode="common")
    M = 30_000
    fwd = _forward_draws(lm, v, M, rng, "nb")
    suc = _successive_conditional(lm, v, M, rng, "nb", thin=3)
    for j, nm in enumerate(["lambda", "kappa", "mean xi", "sum N"]):
        d = stats.ks_2samp(fwd[:, j], suc[:, j]).statistic
        assert d < 0.035, (nm, d)
        se = np.sqrt(fwd[:, j].var() / M + suc[:, j].var() / M)
        assert abs(fwd[:, j].mean() - suc[:, j].mean()) < 6 * se, nm


@pytest.mark.parametrize("tree_changed", [True, False])
def test_getting_it_right_nb_leaf(tree_changed):
    """The leaf-specific learned negative binomial leaf: kappa_A | xi drawn exactly
    from its log-concave conditional by the tangent-envelope sampler, moved under
    the marginal NB likelihood, then the Gamma frailties redrawn.  With
    tree_changed=False the marginal moves start from the previous kappa."""
    rng = np.random.default_rng(7)
    v = np.array([0.4, 0.7, 1.0, 0.9, 0.5])
    lm = NB1Leaf(alpha=2.0, beta=2.0, a=3.0, b=1.5, kappa_mode="leaf")
    M = 30_000
    fwd = _forward_draws(lm, v, M, rng, "nb")
    suc = _successive_conditional(lm, v, M, rng, "nb", thin=3, tree_changed=tree_changed)
    for j, nm in enumerate(["lambda", "kappa", "mean xi", "sum N"]):
        d = stats.ks_2samp(fwd[:, j], suc[:, j]).statistic
        assert d < 0.035, (nm, d)
        se = np.sqrt(fwd[:, j].var() / M + suc[:, j].var() / M)
        assert abs(fwd[:, j].mean() - suc[:, j].mean()) < 6 * se, nm


def test_getting_it_right_poisson():
    rng = np.random.default_rng(3)
    v = np.array([0.4, 0.7, 1.0])
    lm = PoissonLeaf(alpha=2.0, beta=2.0)
    M = 30_000
    fwd = _forward_draws(lm, v, M, rng, "poisson")
    suc = _successive_conditional(lm, v, M, rng, "poisson", thin=2)
    for j, nm in [(0, "lambda"), (3, "sum N")]:
        d = stats.ks_2samp(fwd[:, j], suc[:, j]).statistic
        assert d < 0.035, (nm, d)


# ------------------------------------------------------------------ smoke / recovery
def test_chain_recovers_a_known_two_leaf_split():
    rng = np.random.default_rng(4)
    n = 3000
    X = rng.standard_normal((n, 3))
    v = rng.uniform(0.2, 1.0, n)
    lam = np.where(X[:, 0] < 0.0, 0.5, 3.0)
    N = rng.poisson(lam * v)
    lm = PoissonLeaf()
    ch = Chain(lm, X, N, v, [np.quantile(X[:, j], np.linspace(0.05, 0.95, 40)) for j in range(3)],
               gamma=0.6, rho=2.0, rng=np.random.default_rng(5), min_node=50, max_depth=4)
    for _ in range(1500):
        ch.step()
    assert len(ch.tree.terminals()) >= 2
    assert ch.tree.var[0] == 0, ch.tree.var[0]
    assert abs(ch.tree.cut[0]) < 0.15, ch.tree.cut[0]
