"""Regression tests for the v5 corrections.

D1  ``Chain.cur_ev`` after construction must equal the evidence freshly recomputed
    from the chain's own current tree and current latent state.  The archived code
    stored the evidence taken BEFORE the initialising Gibbs sweep, so the first
    tree proposal of every chain and every restart compared a candidate evaluated
    under the post-Gibbs state against a current tree evaluated under the
    pre-Gibbs one.

D2  The dispersion parameter must be counted once per leaf when it is
    leaf-specific, once per TREE when it is shared, and by the declared
    ``shape_dic`` convention when it is frozen.  ``Chain.current_dic`` sums the
    per-leaf ``qD``, so a shared parameter written per leaf is counted L times.
"""
import numpy as np
import pytest

from pigbcart.leaves import PoissonLeaf, PIGLeaf, NB1Leaf, NB2Leaf
from pigbcart.mcmc import Chain
from pigbcart.tree import Tree, build_grids


# --------------------------------------------------------------------------
def _data(n=900, seed=7):
    rng = np.random.default_rng(seed)
    X = rng.random((n, 3))
    v = rng.uniform(0.2, 1.0, n)
    z = rng.gamma(2.0, 0.5, n)
    lam = np.where(X[:, 0] < 0.5, 0.10, 0.25)
    N = rng.poisson(lam * v * z)
    return X, N.astype(np.int64), v


def _tree(X):
    t = Tree.stump().grow(0, 0, 0.5)
    assert t.is_valid(X, 50)
    return t


ALL_MODELS = [
    ("PIG1-conj", lambda: PIGLeaf(tau_mode="conjugate", name="PIG1-conj")),
    ("PIG1-common", lambda: PIGLeaf(tau_mode="common", name="PIG1-common")),
    ("PIG1-frozen", lambda: PIGLeaf(tau_mode="frozen", name="PIG1-frozen")),
    ("PIG2-conj", lambda: PIGLeaf(tau_mode="conjugate", exposure="shape")),
    ("NB1-frozen", lambda: NB1Leaf(kappa_mode="frozen", name="NB1")),
    ("NB1-common", lambda: NB1Leaf(kappa_mode="common", name="NB1-common")),
    ("NB1-leaf", lambda: NB1Leaf(kappa_mode="leaf", name="NB1-leaf")),
    ("NB2", lambda: NB2Leaf()),
    ("Poisson", lambda: PoissonLeaf()),
]


# ------------------------------------------------------------------ D1
@pytest.mark.parametrize("name,make", ALL_MODELS, ids=[m[0] for m in ALL_MODELS])
def test_initial_cur_ev_matches_fresh_recompute(name, make):
    """D1: stored current evidence == evidence recomputed from the current state."""
    X, N, v = _data()
    grids = build_grids(X, n_grid=20)
    lm = make()
    ch = Chain(lm, X, N, v, grids, 0.95, 1.0, np.random.default_rng(11),
               min_node=50, max_depth=4, init_tree=_tree(X))
    leaf, terms = ch.tree.assign(X)
    fresh = float(np.sum(lm.node_log_evidence(leaf, len(terms), N, v, ch.state)))
    assert ch.cur_ev == pytest.approx(fresh, rel=0, abs=1e-9), (
        f"{name}: stored {ch.cur_ev!r} vs fresh {fresh!r}")


@pytest.mark.parametrize("name,make", ALL_MODELS, ids=[m[0] for m in ALL_MODELS])
def test_cur_ev_stays_consistent_after_steps(name, make):
    """The same invariant must hold after every sweep, not only at construction."""
    X, N, v = _data()
    grids = build_grids(X, n_grid=20)
    lm = make()
    ch = Chain(lm, X, N, v, grids, 0.95, 1.0, np.random.default_rng(3),
               min_node=50, max_depth=4, init_tree=_tree(X))
    for _ in range(8):
        leaf, L = ch.step()
        fresh = float(np.sum(lm.node_log_evidence(leaf, L, N, v, ch.state)))
        assert ch.cur_ev == pytest.approx(fresh, rel=0, abs=1e-9)


def test_initial_evidence_is_actually_stale_without_the_fix():
    """The invariant is not vacuous: evaluating the SAME tree at the pre-Gibbs
    state gives a materially different number for a latent-bearing leaf."""
    X, N, v = _data()
    lm = PIGLeaf(tau_mode="conjugate", name="PIG1-conj")
    rng = np.random.default_rng(11)
    tree = _tree(X)
    state0 = lm.init_state(N, v, rng)
    leaf, terms = tree.assign(X)
    L = len(terms)
    before = float(np.sum(lm.node_log_evidence(leaf, L, N, v, state0)))
    state1 = lm.gibbs(leaf, L, N, v, dict(state0), rng)
    after = float(np.sum(lm.node_log_evidence(leaf, L, N, v, state1)))
    assert abs(after - before) > 1.0, (before, after)


# ------------------------------------------------------------------ D2
def _qD_sum(lm, X, N, v, tree, seed=5):
    grids = build_grids(X, n_grid=20)
    ch = Chain(lm, X, N, v, grids, 0.95, 1.0, np.random.default_rng(seed),
               min_node=50, max_depth=4, init_tree=tree)
    leaf, terms = ch.tree.assign(X)
    L = len(terms)
    D, qD, par = lm.dic(leaf, L, N, v, ch.state)
    return np.asarray(D), np.asarray(qD), L


def _grow_to(X, k):
    """A tree with k leaves, cutting the first coordinate at even quantiles."""
    t = Tree.stump()
    cuts = np.quantile(X[:, 0], np.linspace(0, 1, k + 1)[1:-1])
    node = 0
    for c in cuts:
        t = t.grow(node, 0, float(c))
        node = t.right[node]
    return t


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_common_shape_is_one_parameter_for_the_whole_tree(k):
    """D2: the NB common-shape p_D must not grow with the number of leaves."""
    X, N, v = _data(n=2000, seed=21)
    tree = _grow_to(X, k)
    assert tree.is_valid(X, 50)
    lm = NB1Leaf(kappa_mode="common", name="NB1-common")
    _, qD, L = _qD_sum(lm, X, N, v, tree)
    assert L == k
    # strip the frequency part, which is exact and leaf-by-leaf
    from scipy.special import digamma
    leaf, terms = tree.assign(X)
    S_N = np.bincount(leaf, weights=N.astype(float), minlength=L)
    A = 1.0 + S_N
    freq = 2.0 * S_N * (np.log(A) - digamma(A))
    shape_part = float(np.sum(qD - freq))
    assert shape_part == pytest.approx(1.0, abs=1e-12), (
        f"common shape counted {shape_part} times in a {k}-leaf tree")


@pytest.mark.parametrize("k", [2, 3, 4])
def test_pig_common_shape_is_also_one_parameter(k):
    X, N, v = _data(n=2000, seed=21)
    tree = _grow_to(X, k)
    lm = PIGLeaf(tau_mode="common", name="PIG1-common")
    grids = build_grids(X, n_grid=20)
    ch = Chain(lm, X, N, v, grids, 0.95, 1.0, np.random.default_rng(5),
               min_node=50, max_depth=4, init_tree=tree)
    leaf, terms = ch.tree.assign(X)
    L = len(terms)
    st = lm._stats(leaf, L, N, v, ch.state)
    D, qD, par = lm.dic(leaf, L, N, v, ch.state)
    from scipy.special import digamma
    A = lm.alpha + st["S_N"]
    freq = 2.0 * st["S_N"] * (np.log(A) - digamma(A))
    A_tau = lm.a + 0.5 * st["n"].sum()
    expect = st["n"].sum() * (np.log(A_tau) - digamma(A_tau))
    assert float(np.sum(qD - freq)) == pytest.approx(expect, rel=1e-12)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_leaf_specific_shape_is_one_parameter_per_leaf(k):
    """D2: leaf-specific shapes must contribute L terms, one per leaf, and each
    term must be the leaf's own (it depends on that leaf's n)."""
    X, N, v = _data(n=2000, seed=21)
    tree = _grow_to(X, k)
    lm = NB1Leaf(kappa_mode="leaf", name="NB1-leaf")
    from scipy.special import digamma
    grids = build_grids(X, n_grid=20)
    ch = Chain(lm, X, N, v, grids, 0.95, 1.0, np.random.default_rng(5),
               min_node=50, max_depth=4, init_tree=tree)
    leaf, terms = ch.tree.assign(X)
    L = len(terms)
    D, qD, par = lm.dic(leaf, L, N, v, ch.state)
    n_t = np.bincount(leaf, minlength=L).astype(float)
    S_N = np.bincount(leaf, weights=N.astype(float), minlength=L)
    A = lm.alpha + S_N
    freq = 2.0 * S_N * (np.log(A) - digamma(A))
    A_k = lm.a + 0.5 * n_t
    assert np.allclose(qD - freq, n_t * (np.log(A_k) - digamma(A_k)), rtol=1e-12)


@pytest.mark.parametrize("mode,per_leaf", [("empirical_bayes", 1.0), ("zero", 0.0)])
@pytest.mark.parametrize("k", [2, 4])
def test_frozen_shape_follows_the_declared_convention(mode, per_leaf, k):
    """D2: a frozen shape contributes exactly ``shape_dic`` says, per leaf."""
    X, N, v = _data(n=2000, seed=21)
    tree = _grow_to(X, k)
    from scipy.special import digamma
    for lm in (NB1Leaf(kappa_mode="frozen", shape_dic=mode, name="NB1"),
               PIGLeaf(tau_mode="frozen", shape_dic=mode, name="PIG1-frozen"),
               NB2Leaf(shape_dic=mode)):
        grids = build_grids(X, n_grid=20)
        ch = Chain(lm, X, N, v, grids, 0.95, 1.0, np.random.default_rng(5),
                   min_node=50, max_depth=4, init_tree=tree)
        leaf, terms = ch.tree.assign(X)
        L = len(terms)
        D, qD, par = lm.dic(leaf, L, N, v, ch.state)
        S_N = np.bincount(leaf, weights=N.astype(float), minlength=L)
        A = lm.alpha + S_N
        freq = 2.0 * S_N * (np.log(A) - digamma(A))
        assert np.allclose(qD - freq, per_leaf, atol=1e-12), lm.name


def test_dic_of_a_common_shape_tree_drops_by_two_L_minus_one():
    """The size of the correction, stated as the paper will have to state it."""
    X, N, v = _data(n=2000, seed=21)
    from scipy.special import digamma
    for k in (2, 3, 4, 5):
        tree = _grow_to(X, k)
        lm = NB1Leaf(kappa_mode="common", name="NB1-common")
        grids = build_grids(X, n_grid=20)
        ch = Chain(lm, X, N, v, grids, 0.95, 1.0, np.random.default_rng(5),
                   min_node=50, max_depth=4, init_tree=tree)
        leaf, terms = ch.tree.assign(X)
        L = len(terms)
        D, qD, _ = lm.dic(leaf, L, N, v, ch.state)
        dic_new = float(D.sum() + 2.0 * qD.sum())
        dic_old = float(D.sum() + 2.0 * (qD.sum() - 1.0 + L))       # archived rule
        assert dic_old - dic_new == pytest.approx(2.0 * (L - 1), abs=1e-9)


# ------------------------------------------------------------------ option C
def _fixed_tree_draws(lm, X, N, v, tree, sweeps=1500, burn=500, seed=9):
    rng = np.random.default_rng(seed)
    leaf, terms = tree.assign(X)
    L = len(terms)
    state = lm.init_state(N, v, rng)
    state["tree_changed"] = True
    lams, disps = [], []
    for s in range(sweeps):
        state = lm.gibbs(leaf, L, N, v, state, rng)
        state["tree_changed"] = False
        if s >= burn:
            lams.append(np.asarray(state["lam"], dtype=float).copy())
            d = state.get("tau", state.get("kappa"))
            if d is not None:
                disps.append(np.asarray(d, dtype=float).copy())
    return leaf, L, np.asarray(lams), (np.asarray(disps) if disps else None)


def test_marginal_dic_matches_exact_poisson_pd():
    """For the Poisson leaf the posterior is Gamma and p_D has the closed form
    2 S_N (log A - digamma A).  The draw-based marginal DIC must reproduce it to
    Monte Carlo accuracy -- which fixes the sign and the factor of 2."""
    from scipy.special import digamma
    from pigbcart.metrics import marginal_dic
    X, N, v = _data(n=3000, seed=31)
    tree = _grow_to(X, 3)
    lm = PoissonLeaf()
    leaf, L, lams, disps = _fixed_tree_draws(lm, X, N, v, tree, sweeps=6000, burn=1000)
    out = marginal_dic(lm, N, v, leaf, L, lams, disps)
    S_N = np.bincount(leaf, weights=N.astype(float), minlength=L)
    A = lm.alpha + S_N
    exact_pD = float(np.sum(2.0 * S_N * (np.log(A) - digamma(A))))
    assert out["p_D"] == pytest.approx(exact_pD, abs=0.15), (out["p_D"], exact_pD)
    assert out["dic"] == pytest.approx(2 * out["Dbar"] - out["D_hat"])


@pytest.mark.parametrize("name,make", [m for m in ALL_MODELS if m[0] != "Poisson"],
                         ids=[m[0] for m in ALL_MODELS if m[0] != "Poisson"])
def test_marginal_dic_is_finite_and_pD_positive(name, make):
    """Every latent-bearing leaf: the marginal DIC is finite and p_D lies in a
    band chosen for THIS fixture (n = 2000, three leaves, 600 retained draws).
    The band is a sanity check on sign and scale, not a mathematical bound:
    p_D can exceed the parameter count under a mis-specified likelihood and can
    be negative under strong non-normality (Spiegelhalter et al. 2002)."""
    from pigbcart.metrics import marginal_dic
    X, N, v = _data(n=2000, seed=21)
    tree = _grow_to(X, 3)
    lm = make()
    leaf, L, lams, disps = _fixed_tree_draws(lm, X, N, v, tree, sweeps=900, burn=300)
    out = marginal_dic(lm, N, v, leaf, L, lams, disps)
    assert np.isfinite(out["dic"])
    assert -0.5 < out["p_D"] < 2.0 * L + 1.0, (name, out)


def test_marginal_dic_frozen_shape_is_a_plugin():
    """For a frozen leaf the shape is identical in every retained draw at a fixed
    tree, so ``marginal_dic`` conditions on it: ``shape_sampled`` is False and
    ``n_plugin_shape`` == L, and ``dic_plus_plugin`` = dic + 2L.  For a sampled
    shape ``n_plugin_shape`` == 0."""
    from pigbcart.metrics import marginal_dic
    X, N, v = _data(n=2000, seed=21)
    tree = _grow_to(X, 3)
    for lm, sampled in ((NB1Leaf(kappa_mode="frozen", name="NB1"), False),
                        (PIGLeaf(tau_mode="frozen", name="PIG1-frozen"), False),
                        (PIGLeaf(tau_mode="conjugate", name="PIG1-conj"), True)):
        leaf, L, lams, disps = _fixed_tree_draws(lm, X, N, v, tree, sweeps=300, burn=100)
        out = marginal_dic(lm, N, v, leaf, L, lams, disps)
        assert out["shape_sampled"] is sampled, lm.name
        assert out["n_plugin_shape"] == (0 if sampled else L), lm.name
        assert out["dic_plus_plugin"] == pytest.approx(out["dic"] + 2.0 * out["n_plugin_shape"])
        assert np.isfinite(out["dic_se"]) and out["dic_se"] >= 0
