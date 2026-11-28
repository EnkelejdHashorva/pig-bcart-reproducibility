"""Correctness of the leaf models: pmfs, integrated evidence, full conditionals."""
import numpy as np
import pytest
from scipy import integrate, stats
from scipy.special import gammaln

from pigbcart.leaves import (
    PoissonLeaf, NB1Leaf, PIGLeaf,
    pig_log_pmf, pig_log_pmf_bessel, nb1_log_pmf, poisson_log_pmf,
    moment_dispersion,
)


# ---------------------------------------------------------------- pmfs
def _pmf_range(mu, tau, eps=1e-13):
    """Number of terms needed for the geometric tail (rate mu/(mu+tau/2)) to drop
    below ``eps``."""
    r = mu / (mu + tau / 2.0)
    return int(np.ceil(np.log(eps) / np.log(r))) + 50


def test_pig_pmf_matches_bessel_and_sums_to_one():
    for mu, tau in [(0.05, 0.5), (0.5, 2.0), (5.0, 1.0), (9.0, 0.5), (2.0, 50.0)]:
        m = np.arange(0, _pmf_range(mu, tau))
        lp = pig_log_pmf(m, np.full_like(m, mu, dtype=float), np.full_like(m, tau, dtype=float))
        lb = pig_log_pmf_bessel(m[:60], mu, tau)
        assert np.allclose(lp[:60], lb, atol=1e-9), (mu, tau)
        assert abs(np.exp(lp).sum() - 1.0) < 1e-9, (mu, tau, np.exp(lp).sum())


def test_pig_pmf_moments():
    for mu, tau in [(0.5, 2.0), (5.0, 1.0), (1.0, 0.5)]:
        m = np.arange(0, 3000)
        p = np.exp(pig_log_pmf(m, np.full_like(m, mu, dtype=float), np.full_like(m, tau, dtype=float)))
        assert abs((m * p).sum() - mu) < 1e-6
        var = ((m - mu) ** 2 * p).sum()
        assert abs(var - mu * (1 + mu / tau)) < 1e-5


def test_pig_tends_to_poisson():
    m = np.arange(0, 40)
    lp = pig_log_pmf(m, np.full_like(m, 2.0, dtype=float), np.full_like(m, 1e7, dtype=float))
    assert np.allclose(lp, poisson_log_pmf(m, 2.0), atol=1e-5)


def test_pig_sampled_counts_match_pmf():
    """Simulate N | z ~ Poisson(mu z), z ~ IG(1, tau) and compare with the pmf."""
    from pigbcart.rng import rinvgauss

    rng = np.random.default_rng(0)
    mu, tau, n = 2.0, 1.5, 400_000
    z = rinvgauss(np.ones(n), np.full(n, tau), rng)
    N = rng.poisson(mu * z)
    m = np.arange(0, 30)
    emp = np.bincount(N, minlength=30)[:30] / n
    the = np.exp(pig_log_pmf(m, np.full_like(m, mu, dtype=float), np.full_like(m, tau, dtype=float)))
    se = np.sqrt(the * (1 - the) / n)
    assert np.all(np.abs(emp - the) < 5 * se + 1e-6)


# ---------------------------------------------------------------- evidence
def _brute_force_log_evidence_pig(N, v, alpha, beta, a, b, exposure="rate"):
    """log int int prod_j f(N_j, z_j | lam, tau) p(lam) p(tau) dlam dtau, with the
    latents integrated too, i.e. the marginal evidence of the node."""
    def inner(lam, tau):
        mu = lam * v
        t = tau if exposure == "rate" else tau * v
        return np.exp(np.sum(pig_log_pmf(N, mu, t)))

    # The SHAPE prior is truncated to [TAU_MIN, TAU_MAX] -- the range the draws and
    # the Metropolis steps target -- so integrate tau over that range and divide by
    # the prior mass it keeps.  The frequency prior is not truncated.
    #
    # Computed on a log-log grid with the maximum subtracted rather than by
    # ``dblquad`` on (1e-9, 60) x (TAU_MIN, 200).  Adaptive quadrature on that
    # rectangle warns "the integral is probably divergent, or slowly convergent":
    # the mass sits in a narrow ridge near lam ~ 0.1 inside a range six decades
    # wide, and the outer rule cannot see it from its first subdivision.  The
    # substitution lam = e^x, tau = e^y makes the integrand smooth and unimodal on
    # a bounded box, and subtracting the maximum keeps it in range.  The value is
    # asserted below against a Richardson-style grid refinement, so the reference
    # is checked, not merely quieter.
    from pigbcart.leaves import TAU_MIN, TAU_MAX

    def log_val(nx, ny):
        x = np.linspace(np.log(1e-9), np.log(60.0), nx)
        y = np.linspace(np.log(TAU_MIN), np.log(200.0), ny)
        Lam = np.exp(x)[:, None]
        Tau = np.exp(y)[None, :]
        lp = np.zeros((nx, ny))
        for j in range(len(N)):            # one policy at a time, grid-vectorised
            t = Tau if exposure == "rate" else Tau * float(v[j])
            lp = lp + pig_log_pmf(np.full((nx, ny), int(N[j])),
                                  np.broadcast_to(Lam * float(v[j]), (nx, ny)),
                                  np.broadcast_to(t, (nx, ny)))
        lp = (lp
              + stats.gamma.logpdf(Lam, alpha, scale=1 / beta)
              + stats.gamma.logpdf(Tau, a, scale=1 / b)
              + np.log(Lam) + np.log(Tau))            # Jacobian of the substitution
        mx = lp.max()
        w = np.exp(lp - mx)
        return mx + np.log(np.trapezoid(np.trapezoid(w, y, axis=1), x))

    coarse = log_val(601, 481)
    fine = log_val(1201, 961)
    # the grid is converged well inside the 1e-6 the caller asserts against
    assert abs(fine - coarse) < 1e-8, (coarse, fine)
    tau_mass = (stats.gamma.cdf(TAU_MAX, a, scale=1 / b)
                - stats.gamma.cdf(TAU_MIN, a, scale=1 / b))
    return fine - np.log(tau_mass)


def _augmented_log_evidence_pig(N, v, z, alpha, beta, a, b, exposure="rate"):
    """Same but with the latents held fixed: the quantity the tree search uses."""
    def joint(tau, lam):
        mu = lam * v
        t = tau if exposure == "rate" else tau * v
        lp = (N * np.log(mu * z) - mu * z - gammaln(N + 1.0)
              + 0.5 * np.log(t / (2 * np.pi * z**3)) - t * (z - 1) ** 2 / (2 * z))
        return np.exp(np.sum(lp)) * stats.gamma.pdf(lam, alpha, scale=1 / beta) * \
            stats.gamma.pdf(tau, a, scale=1 / b)

    # The SHAPE prior is truncated to [TAU_MIN, TAU_MAX] -- the range the draws and
    # the Metropolis steps target -- so integrate tau over that range and divide by
    # the prior mass it keeps.  The frequency prior is not truncated.
    from pigbcart.leaves import TAU_MIN, TAU_MAX
    val, _ = integrate.dblquad(joint, 1e-9, 60, TAU_MIN, 200.0,
                               epsabs=1e-13, epsrel=1e-11)
    tau_mass = (stats.gamma.cdf(TAU_MAX, a, scale=1 / b)
                - stats.gamma.cdf(TAU_MIN, a, scale=1 / b))
    return np.log(val) - np.log(tau_mass)


@pytest.mark.parametrize("exposure", ["rate", "shape"])
def test_pig_conjugate_evidence_matches_numerical_integration(exposure):
    rng = np.random.default_rng(1)
    n = 7
    v = rng.uniform(0.3, 1.0, n)
    N = np.array([0, 1, 0, 2, 0, 1, 0])
    z = rng.uniform(0.4, 2.0, n)
    leaf = PIGLeaf(alpha=1.5, beta=1.0, a=2.0, b=1.0, tau_mode="conjugate", exposure=exposure)
    state = {"z": z}
    idx = np.zeros(n, dtype=int)
    got = leaf.node_log_evidence(idx, 1, N, v, state)[0] + leaf.const_log_evidence(N, v, state)
    want = _augmented_log_evidence_pig(N, v, z, 1.5, 1.0, 2.0, 1.0, exposure)
    assert abs(got - want) < 1e-7, (got, want)


@pytest.mark.parametrize("N,v", [
    (np.array([0]), np.array([0.7])),
    (np.array([2]), np.array([0.9])),
    (np.array([0, 1]), np.array([0.6, 1.0])),
])
def test_pig_augmentation_integrates_to_the_marginal(N, v):
    """int m(N, z | v) dz  must equal  m(N | v): the augmentation is exact.

    The left side uses the closed form of Theorem 4.2 integrated over the
    latents by quadrature; the right side integrates the marginal PIG likelihood
    over the priors of (lambda, tau).
    """
    alpha, beta, a, b = 1.5, 1.0, 2.0, 1.0
    leaf = PIGLeaf(alpha=alpha, beta=beta, a=a, b=b, tau_mode="conjugate")
    n = len(N)
    idx = np.zeros(n, dtype=int)

    def augmented(*zs):
        state = {"z": np.array(zs, dtype=float)}
        lg = leaf.node_log_evidence(idx, 1, N, v, state)[0] + leaf.const_log_evidence(N, v, state)
        return np.exp(lg)

    if n == 1:
        val, _ = integrate.quad(augmented, 0, np.inf, epsabs=1e-14, epsrel=1e-11, limit=400)
    else:
        val, _ = integrate.dblquad(lambda z2, z1: augmented(z1, z2),
                                   0, 60, 0, 60, epsabs=1e-14, epsrel=1e-10)
    want = _brute_force_log_evidence_pig(N, v, alpha, beta, a, b)
    assert abs(np.log(val) - want) < 1e-6, (np.log(val), want)


def test_poisson_evidence_matches_numerical_integration():
    rng = np.random.default_rng(3)
    n = 6
    v = rng.uniform(0.3, 1.0, n)
    N = np.array([0, 1, 0, 2, 1, 0])
    alpha, beta = 1.3, 0.9
    leaf = PoissonLeaf(alpha=alpha, beta=beta)
    idx = np.zeros(n, dtype=int)
    got = leaf.node_log_evidence(idx, 1, N, v, {})[0] + leaf.const_log_evidence(N, v, {})

    def f(lam):
        return np.exp(np.sum(poisson_log_pmf(N, lam * v))) * stats.gamma.pdf(lam, alpha, scale=1 / beta)

    val, _ = integrate.quad(f, 0, 80, epsabs=1e-14, epsrel=1e-12)
    assert abs(got - np.log(val)) < 1e-9


def test_nb1_evidence_matches_numerical_integration():
    """With xi fixed, integrating lam must reproduce the class's evidence."""
    rng = np.random.default_rng(4)
    n = 6
    v = rng.uniform(0.3, 1.0, n)
    N = np.array([0, 1, 0, 2, 1, 0])
    xi = rng.uniform(0.5, 1.8, n)
    alpha, beta = 1.2, 1.1
    leaf = NB1Leaf(alpha=alpha, beta=beta)
    idx = np.zeros(n, dtype=int)
    state = {"xi": xi}
    kap, _ = moment_dispersion(idx, 1, N, v, form="corrected")
    got = leaf.node_log_evidence(idx, 1, N, v, state)[0] + leaf.const_log_evidence(N, v, state)

    def f(lam):
        lp = (N * np.log(lam * v * xi) - xi * lam * v - gammaln(N + 1.0)
              + kap[0] * np.log(kap[0]) + (kap[0] - 1.0) * np.log(xi) - xi * kap[0]
              - gammaln(kap[0]))
        return np.exp(np.sum(lp)) * stats.gamma.pdf(lam, alpha, scale=1 / beta)

    val, _ = integrate.quad(f, 0, 80, epsabs=1e-14, epsrel=1e-12)
    assert abs(got - np.log(val)) < 1e-8, (got, np.log(val))


def test_common_tau_evidence_is_partition_invariant():
    """The tau factor under tau_mode='common' must not depend on the partition."""
    rng = np.random.default_rng(5)
    n = 200
    v = rng.uniform(0.2, 1.0, n)
    N = rng.poisson(0.5 * v)
    z = rng.uniform(0.3, 3.0, n)
    leaf = PIGLeaf(tau_mode="common")
    state = {"z": z}
    g = []
    for L, idx in [(1, np.zeros(n, int)),
                   (2, (rng.random(n) < 0.5).astype(int)),
                   (4, rng.integers(0, 4, n))]:
        g.append(leaf.global_log_evidence(idx, L, N, v, state))
    assert max(g) - min(g) < 1e-10, g


# ---------------------------------------------------------------- moment estimator
def test_moment_dispersion_recovers_kappa_corrected_form():
    rng = np.random.default_rng(6)
    for lam, kappa in [(1.0, 2.0), (4.0, 0.5), (2.0, 10.0)]:
        est = []
        for _ in range(400):
            n = 800
            v = rng.uniform(0.2, 1.0, n)
            N = rng.negative_binomial(kappa, kappa / (kappa + lam * v))
            k, undef = moment_dispersion(np.zeros(n, int), 1, N, v, form="corrected")
            if not undef[0]:
                est.append(k[0])
        assert abs(np.median(est) / kappa - 1.0) < 0.15, (lam, kappa, np.median(est))


def test_moment_dispersion_thesis_form_is_biased_under_unequal_exposure():
    rng = np.random.default_rng(7)
    lam, kappa, n = 1.0, 2.0, 800
    a, b = [], []
    for _ in range(400):
        v = rng.uniform(0.2, 1.0, n)
        N = rng.negative_binomial(kappa, kappa / (kappa + lam * v))
        ka, ua = moment_dispersion(np.zeros(n, int), 1, N, v, form="corrected")
        kb, ub = moment_dispersion(np.zeros(n, int), 1, N, v, form="thesis")
        if not ua[0]:
            a.append(ka[0])
        if not ub[0]:
            b.append(kb[0])
    assert abs(np.median(a) / kappa - 1) < 0.15
    assert np.median(b) < 0.8 * kappa  # materially biased downwards


def test_moment_forms_agree_at_unit_exposure():
    rng = np.random.default_rng(8)
    n = 500
    v = np.ones(n)
    N = rng.negative_binomial(2.0, 2.0 / (2.0 + 1.0), n)
    ka, _ = moment_dispersion(np.zeros(n, int), 1, N, v, form="corrected")
    kb, _ = moment_dispersion(np.zeros(n, int), 1, N, v, form="thesis")
    assert np.allclose(ka, kb)


# ---------------------------------------------------------------- NB2
def test_nb2_pmf_moments_and_sum():
    from pigbcart.leaves import nb2_log_pmf
    for lam, kap, v in [(1.0, 2.0, 0.6), (0.2, 5.0, 1.0), (4.0, 0.5, 0.3)]:
        m = np.arange(0, 4000)
        p = np.exp(nb2_log_pmf(m, lam, kap, v))
        assert abs(p.sum() - 1.0) < 1e-9, (lam, kap, v, p.sum())
        mean = (m * p).sum()
        var = ((m - mean) ** 2 * p).sum()
        assert abs(mean - lam * v) < 1e-7
        assert abs(var - lam * v * (1 + lam / kap)) < 1e-5


def test_nb2_evidence_matches_numerical_integration():
    from pigbcart.leaves import NB2Leaf
    rng = np.random.default_rng(11)
    n = 6
    v = rng.uniform(0.3, 1.0, n)
    N = np.array([0, 1, 0, 2, 1, 0])
    xi = rng.uniform(0.5, 1.8, n)
    alpha, beta = 1.2, 1.1
    leaf = NB2Leaf(alpha=alpha, beta=beta)
    idx = np.zeros(n, dtype=int)
    state = {"xi": xi}
    kap, _ = moment_dispersion(idx, 1, N, v, form="nb2")
    got = leaf.node_log_evidence(idx, 1, N, v, state)[0] + leaf.const_log_evidence(N, v, state)
    kv = kap[0] * v

    def f(lam):
        lp = (N * np.log(lam * v * xi) - xi * lam * v - gammaln(N + 1.0)
              + kv * np.log(kv) + (kv - 1.0) * np.log(xi) - xi * kv - gammaln(kv))
        return np.exp(np.sum(lp)) * stats.gamma.pdf(lam, alpha, scale=1 / beta)

    val, _ = integrate.quad(f, 0, 80, epsabs=1e-14, epsrel=1e-12)
    assert abs(got - np.log(val)) < 1e-8, (got, np.log(val))


def test_nb2_moment_estimator_recovers_kappa():
    rng = np.random.default_rng(12)
    for lam, kappa in [(1.0, 2.0), (2.0, 5.0)]:
        est = []
        for _ in range(400):
            n = 800
            v = rng.uniform(0.2, 1.0, n)
            size = kappa * v
            N = rng.negative_binomial(size, size / (size + lam * v))
            k, undef = moment_dispersion(np.zeros(n, int), 1, N, v, form="nb2")
            if not undef[0]:
                est.append(k[0])
        assert abs(np.median(est) / kappa - 1.0) < 0.15, (lam, kappa, np.median(est))


# ------------------------------------------------------------------ NB shape block
def test_nb_shape_evidence_matches_adaptive_quadrature():
    from scipy.integrate import quad
    from scipy.special import gammaln
    from pigbcart.leaves import nb_shape_log_evidence, _nb_h, _nb_mode
    a, b = 2.0, 1.0
    for n in [3, 5, 20, 200, 5000]:
        for frac in [0.0, 0.1, 0.5, 2.0, 20.0]:
            D = frac * n / 2.0
            u0, s = _nb_mode(np.array([n]), np.array([D]), a, b)
            u0, s = float(u0[0]), float(s[0])
            from pigbcart.leaves import KAPPA_MIN, KAPPA_MAX
            f = lambda u: np.exp(_nb_h(u, n, D, a, b) - _nb_h(u0, n, D, a, b))
            qlo = max(u0 - 12 * max(s, 0.5), np.log(KAPPA_MIN))
            qhi = min(u0 + 12 * max(s, 0.5), np.log(KAPPA_MAX))
            val = quad(f, qlo, qhi, points=[float(np.clip(u0, qlo, qhi))], limit=400)[0]
            from scipy import stats as _st
            pri = (_st.gamma.cdf(KAPPA_MAX, a, scale=1 / b)
                   - _st.gamma.cdf(KAPPA_MIN, a, scale=1 / b))
            ref = (_nb_h(u0, n, D, a, b) + np.log(val) + a * np.log(b) - gammaln(a)
                   - np.log(pri))
            got = float(nb_shape_log_evidence(n, D, a, b)[0])
            assert abs(got - ref) < 1e-7, (n, D, got, ref)


def test_nb_shape_draw_matches_quadrature_moments():
    from scipy.integrate import quad
    from pigbcart.leaves import nb_shape_draw, _nb_h, _nb_mode
    a, b = 2.0, 1.0
    rng = np.random.default_rng(11)
    for n, D in [(20, 5.0), (200, 60.0), (5000, 1000.0), (50, 0.0)]:
        M = 8000
        lu = np.log([nb_shape_draw(np.array([n]), np.array([D]), a, b, rng)[0] for _ in range(M)])
        u0, s = _nb_mode(np.array([n]), np.array([D]), a, b)
        u0, s = float(u0[0]), float(s[0])
        lim = (u0 - 12 * max(s, 0.5), u0 + 12 * max(s, 0.5))
        f = lambda u, p=0: (u ** p) * np.exp(_nb_h(u, n, D, a, b) - _nb_h(u0, n, D, a, b))
        Z = quad(f, *lim, points=[u0], limit=400)[0]
        m1 = quad(lambda u: f(u, 1), *lim, points=[u0], limit=400)[0] / Z
        m2 = quad(lambda u: f(u, 2), *lim, points=[u0], limit=400)[0] / Z
        sd = np.sqrt(m2 - m1 * m1)
        assert abs(lu.mean() - m1) < 4 * sd / np.sqrt(M) + 1e-9, (n, D, lu.mean(), m1)
        assert abs(lu.std() / sd - 1.0) < 0.05, (n, D, lu.std(), sd)
