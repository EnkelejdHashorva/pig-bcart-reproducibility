"""Distributional checks for the IG and GIG samplers."""
import numpy as np
from scipy import integrate, stats

from pigbcart.rng import rinvgauss, rgig, gig_logpdf_kernel


def ks_against_density(sample, logkernel, lo=1e-8, hi=None):
    """Kolmogorov-Smirnov statistic of ``sample`` against the density
    proportional to exp(logkernel(x)) on (0, inf), by numerical quadrature."""
    if hi is None:
        hi = max(sample.max() * 3.0, 10.0)
    grid = np.geomspace(lo, hi, 4000)
    dens = np.exp(logkernel(grid))
    cdf = integrate.cumulative_trapezoid(dens, grid, initial=0.0)
    cdf /= cdf[-1]
    return stats.kstest(sample, lambda x: np.interp(x, grid, cdf)).statistic


def test_invgauss_moments_and_cdf():
    rng = np.random.default_rng(0)
    for m, tau in [(1.0, 0.5), (1.0, 3.0), (0.4, 2.0), (2.5, 10.0)]:
        n = 200_000
        x = rinvgauss(np.full(n, m), np.full(n, tau), rng)
        var = m**3 / tau
        se_mean = np.sqrt(var / n)
        assert abs(x.mean() - m) < 4 * se_mean, (m, tau, x.mean(), se_mean)
        # Var(s^2) = (mu_4 - var^2)/n; for IG mu_4 = 3 var^2 + 15 m^7/tau^3
        mu4 = 3 * var**2 + 15 * m**7 / tau**3
        se_var = np.sqrt(max(mu4 - var**2, 0.0) / n)
        assert abs(x.var() - var) < 5 * se_var, (m, tau, x.var(), var, se_var)
        d = ks_against_density(x[:20_000], lambda z: -1.5 * np.log(z) - tau * (z - m) ** 2 / (2 * m**2 * z))
        assert d < 0.02, (m, tau, d)


def test_invgauss_matches_scipy():
    rng = np.random.default_rng(1)
    m, tau = 0.7, 2.0
    x = rinvgauss(np.full(50_000, m), np.full(50_000, tau), rng)
    # scipy parameterisation: invgauss(mu=m/tau, scale=tau)
    ref = stats.invgauss(mu=m / tau, scale=tau)
    assert stats.kstest(x, ref.cdf).statistic < 0.01


def test_gig_matches_kernel():
    rng = np.random.default_rng(2)
    cases = [(-0.5, 2.0, 3.0), (0.5, 1.0, 1.0), (1.5, 4.0, 2.0), (2.5, 0.5, 0.5),
             (9.5, 3.0, 1.0), (0.5, 20.0, 20.0)]
    for p, a, b in cases:
        x = rgig(np.full(60_000, p), np.full(60_000, a), np.full(60_000, b), rng)
        d = ks_against_density(x[:20_000], lambda z: gig_logpdf_kernel(z, p, a, b))
        assert d < 0.02, (p, a, b, d)


def test_gig_moments():
    """E X^r = (b/a)^{r/2} K_{p+r}(sqrt(ab)) / K_p(sqrt(ab))."""
    from scipy.special import kv

    rng = np.random.default_rng(3)
    for p, a, b in [(0.5, 2.0, 3.0), (1.5, 1.0, 4.0), (3.5, 2.0, 2.0)]:
        x = rgig(np.full(400_000, p), np.full(400_000, a), np.full(400_000, b), rng)
        w = np.sqrt(a * b)
        for r in (1, 2, -1):
            want = (b / a) ** (r / 2) * kv(p + r, w) / kv(p, w)
            got = (x**r).mean()
            assert abs(got - want) < 0.02 * abs(want), (p, a, b, r, got, want)


def test_gig_reciprocal_identity():
    """X ~ GIG(p, a, b)  =>  1/X ~ GIG(-p, b, a)."""
    rng = np.random.default_rng(4)
    p, a, b = 1.5, 2.0, 3.0
    x = rgig(np.full(60_000, p), np.full(60_000, a), np.full(60_000, b), rng)
    y = rgig(np.full(60_000, -p), np.full(60_000, b), np.full(60_000, a), rng)
    assert stats.ks_2samp(1.0 / x, y).statistic < 0.02


def test_broadcasting_and_positivity():
    rng = np.random.default_rng(5)
    p = np.array([-0.5, 0.5, 1.5, 2.5])
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = 2.0
    x = rgig(p, a, b, rng)
    assert x.shape == (4,) and np.all(x > 0)
    z = rinvgauss(np.array([0.5, 1.0]), np.array([1.0, 5.0]), rng)
    assert z.shape == (2,) and np.all(z > 0)
