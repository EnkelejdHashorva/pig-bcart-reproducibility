"""Vectorised random variate generators for the inverse Gaussian and generalised
inverse Gaussian laws.

Conventions follow the paper:

    IG(m, tau)      density  sqrt(tau/(2 pi x^3)) exp{-tau (x-m)^2 / (2 m^2 x)},
                    mean m, variance m^3/tau.  IG(1, tau) is the mixing law of
                    the PIG leaf.

    GIG(p, a, b)    density  proportional to  x^(p-1) exp{-(a x + b/x)/2},  x > 0.

Note GIG(-1/2, a, b) is IG(sqrt(b/a), b), which is the case N = 0 of the latent
full conditional and by far the most common one in an insurance portfolio.
"""
from __future__ import annotations

import zlib

import numpy as np

__all__ = ["rinvgauss", "rgig", "gig_logpdf_kernel"]


def rinvgauss(mean, shape, rng, size=None):
    """Inverse Gaussian variates by the transformation method of Michael,
    Schucany and Haas (1976).  ``mean`` and ``shape`` broadcast."""
    mean = np.asarray(mean, dtype=float)
    shape = np.asarray(shape, dtype=float)
    if size is None:
        size = np.broadcast(mean, shape).shape
    mu = np.broadcast_to(mean, size).astype(float)
    lam = np.broadcast_to(shape, size).astype(float)

    nu = rng.standard_normal(size)
    y = nu * nu
    # smaller root of the quadratic
    x = mu + (mu * mu * y) / (2.0 * lam) - (mu / (2.0 * lam)) * np.sqrt(
        4.0 * mu * lam * y + mu * mu * y * y
    )
    # guard against negative values from cancellation
    x = np.where(x > 0.0, x, mu * mu / np.maximum(x, 1e-300))
    u = rng.random(size)
    out = np.where(u <= mu / (mu + x), x, mu * mu / x)
    return np.maximum(out, 1e-300)


def gig_logpdf_kernel(x, p, a, b):
    """log of x^(p-1) exp{-(a x + b/x)/2}, the unnormalised GIG density."""
    return (p - 1.0) * np.log(x) - 0.5 * (a * x + b / x)


def _rgig_standard(p, omega, rng):
    """Draw from the standardised GIG with density proportional to
    y^(p-1) exp{-omega (y + 1/y)/2}, elementwise for arrays ``p``, ``omega``.

    Ratio of uniforms on the region {(u, v): 0 < u <= sqrt(g(v/u))} with the
    bounding rectangle obtained from the modes of g and of x^2 g(x); see
    Hoermann and Leydold (2014).  Rejection is looped over the not yet accepted
    subset, so the whole call stays vectorised.
    """
    p = np.asarray(p, dtype=float)
    omega = np.asarray(omega, dtype=float)
    shape = np.broadcast(p, omega).shape
    p = np.broadcast_to(p, shape).astype(float)
    omega = np.broadcast_to(omega, shape).astype(float)

    def logg(y, pp, ww):
        return (pp - 1.0) * np.log(y) - 0.5 * ww * (y + 1.0 / y)

    # mode of g and mode of y^2 g(y)
    m = (p - 1.0 + np.sqrt((p - 1.0) ** 2 + omega**2)) / omega
    mplus = (p + 1.0 + np.sqrt((p + 1.0) ** 2 + omega**2)) / omega

    log_gm = logg(m, p, omega)
    # v+ = sup_y y sqrt(g(y)) attained at mplus, normalised by sqrt(g(m))
    log_vplus = np.log(mplus) + 0.5 * (logg(mplus, p, omega) - log_gm)
    vplus = np.exp(log_vplus)

    out = np.empty(shape, dtype=float)
    idx = np.arange(out.size)
    p_f, w_f, vp_f, lgm_f = (a.ravel() for a in (p, omega, vplus, log_gm))
    todo = idx
    n_iter = 0
    while todo.size:
        n_iter += 1
        if n_iter > 10_000:  # pragma: no cover - safety valve
            raise RuntimeError("rgig: rejection loop failed to terminate")
        u = rng.random(todo.size)
        v = rng.random(todo.size) * vp_f[todo]
        x = v / u
        accept = 2.0 * np.log(u) <= logg(x, p_f[todo], w_f[todo]) - lgm_f[todo]
        out.ravel()[todo[accept]] = x[accept]
        todo = todo[~accept]
    return out


def rgig(p, a, b, rng):
    """GIG(p, a, b) variates, density proportional to x^(p-1) exp{-(a x + b/x)/2}.

    Uses the exact identity GIG(-1/2, a, b) = IG(sqrt(b/a), b) where applicable
    and the ratio-of-uniforms sampler otherwise.  Arrays broadcast.
    """
    p = np.asarray(p, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    shape = np.broadcast(p, a, b).shape
    p = np.broadcast_to(p, shape).astype(float)
    a = np.broadcast_to(a, shape).astype(float)
    b = np.broadcast_to(b, shape).astype(float)

    out = np.empty(shape, dtype=float)
    half = np.isclose(p, -0.5)
    if half.any():
        out[half] = rinvgauss(np.sqrt(b[half] / a[half]), b[half], rng)
    rest = ~half
    if rest.any():
        omega = np.sqrt(a[rest] * b[rest])
        scale = np.sqrt(b[rest] / a[rest])
        out[rest] = scale * _rgig_standard(p[rest], omega, rng)
    return np.maximum(out, 1e-300)


def stable_seed(*parts):
    """A seed that is the same in every process and every run: Python's hash()
    of a string is randomised per interpreter (PYTHONHASHSEED), so a seed built
    from hash((regime, ...)) differs between workers of a process pool."""
    return zlib.crc32(repr(parts).encode()) % (2**31)
