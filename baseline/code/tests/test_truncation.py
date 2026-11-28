"""Evidence, draws, Metropolis steps AND posterior summaries must target the same
prior, truncated to [1e-2, 1e4] -- including where the shape posterior lies far
outside that range.

A Gamma density is strictly positive on (0, inf), so its mass in the range is
positive however small; a probability that underflows in double precision is a
representation failure, not a zero of the target.  The reference values below were
computed with mpmath at 30-40 significant digits (log-space quadrature of the
bounded integrals), independently of every routine under test.
"""
import numpy as np
import pytest
from scipy.special import gammaln
from pigbcart import leaves as L


# ---------------------------------------------------------------- PIG shape block
# log int_I tau^{a+n/2-1} e^{-(b+Q/2) tau} dtau  +  a log b - lnGamma(a)  -  log P{Gamma(a,b) in I}
PIG_REF = {
    # (n, Q): (log block, bounded posterior mean E[tau | I])
    (40.0, 20.0):   (-7.3735074339404045, 2.0),            # interior, tau ~ 2
    (4.0e4, 2.0):   (None, None),                          # on the upper bound: checked for finiteness/range only
    (2.0e5, 2.0):   (901041.168117993, 9999.87500547),     # mode ~ 5e4, far above the bound (reviewer's example)
}


@pytest.mark.parametrize("n,Q", list(PIG_REF))
def test_pig_tau_block_is_finite_and_matches_reference(n, Q):
    leaf = L.PIGLeaf(a=2.0, b=1.0)
    got = float(leaf._tau_block_conj(np.array([n]), np.array([Q]))[0])
    assert np.isfinite(got), (n, Q, got)
    want, _ = PIG_REF[(n, Q)]
    if want is not None:
        assert abs(got - want) < 1e-6 * max(1.0, abs(want)), (n, Q, got, want)


@pytest.mark.parametrize("n,Q", list(PIG_REF))
def test_pig_bounded_posterior_mean_lies_in_the_support(n, Q):
    got = float(L._trunc_gamma_mean(np.array([2.0 + 0.5 * n]), np.array([1.0 + 0.5 * Q]))[0])
    assert L.TAU_MIN <= got <= L.TAU_MAX, (n, Q, got)
    _, want = PIG_REF[(n, Q)]
    if want is not None:
        assert abs(got - want) < 1e-7 * want, (n, Q, got, want)


def test_pig_posterior_means_use_the_truncated_law():
    """_means_from_stats must not return the untruncated s/r (50001 in the
    reviewer's example, which cannot be the mean of a law on [1e-2, 1e4])."""
    leaf = L.PIGLeaf(alpha=1.5, beta=1.0, a=2.0, b=1.0, tau_mode="conjugate")
    st = {"S_N": np.array([3.0]), "S_zv": np.array([2.0]), "n": np.array([2.0e5]), "Q": np.array([2.0])}
    par = leaf._means_from_stats(st, np.zeros(1, dtype=int), 1, np.zeros(1), np.ones(1))
    assert L.TAU_MIN <= par["tau"][0] <= L.TAU_MAX
    assert abs(par["tau"][0] - 9999.87500547) < 1e-6 * 1e4


def test_pig_tau_block_correction_is_not_a_constant():
    """If the truncation factor were a constant it could be dropped from a tree move."""
    leaf = L.PIGLeaf(a=2.0, b=1.0)
    n = np.array([40.0, 4.0e4, 40.0]); Q = np.array([20.0, 2.0, 4.0e4])
    raw = (2.0 * np.log(1.0) - gammaln(2.0) + gammaln(2.0 + 0.5 * n)
           - (2.0 + 0.5 * n) * np.log(1.0 + 0.5 * Q))
    corr = leaf._tau_block_conj(n, Q) - raw
    assert np.all(np.isfinite(corr))
    assert corr.max() - corr.min() > 1.0, corr


# ---------------------------------------------------------------- NB shape block
NB_REF = {
    # (n, Delta): (log evidence, bounded posterior mean E[kappa | I])
    (50.0, 25.0):       (-76.44918396151, 1.17059389333),     # interior
    (5000.0, 2500.0):   (-7478.644610308, 1.13806634597),     # interior, sharp
    (50.0, 5.0e3):      (-293.7814676722, 0.0111505335172),   # mode far BELOW KAPPA_MIN
    (5.0e4, 1.0e-3):    (174309.9713586, 9999.33309999),      # mode far ABOVE KAPPA_MAX
}


@pytest.mark.parametrize("n,Delta", list(NB_REF))
def test_nb_shape_evidence_and_mean_match_reference(n, Delta):
    ev, mu = L.nb_shape_log_evidence(np.array([n]), np.array([Delta]), 2.0, 1.0, want_mean=True)
    want_ev, want_mu = NB_REF[(n, Delta)]
    assert np.isfinite(ev[0]) and np.isfinite(mu[0])
    assert abs(float(ev[0]) - want_ev) < 1e-6 * max(1.0, abs(want_ev)), (n, Delta, ev[0], want_ev)
    assert L.KAPPA_MIN <= mu[0] <= L.KAPPA_MAX, (n, Delta, mu[0])
    assert abs(float(mu[0]) - want_mu) < 1e-6 * want_mu, (n, Delta, mu[0], want_mu)


# ---------------------------------------------------------------- draws
def test_gamma_in_range_raises_rather_than_clipping():
    """An inexact DRAW would corrupt the chain: the routine must fail loudly."""
    rng = np.random.default_rng(0)
    with pytest.raises(RuntimeError):
        L._gamma_in_range(np.array([2.0]), np.array([1e-6]), rng, tries=20)


def test_gamma_in_range_is_exact_when_it_returns():
    rng = np.random.default_rng(1)
    x = L._gamma_in_range(np.full(20000, 3.0), np.full(20000, 1.0), rng)
    assert np.all((x >= L.TAU_MIN) & (x <= L.TAU_MAX))
    assert abs(x.mean() - 3.0) < 0.05
