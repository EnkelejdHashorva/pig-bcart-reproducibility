"""Data-generating processes for the simulation study (Section 3).

A fixed three-region tree is overlaid on standard normal covariates, of which
only the first two carry signal:

    A1 = {x1 <= 0},  A2 = {x1 > 0, x2 <= 0},  A3 = {x1 > 0, x2 > 0}.

Counts are drawn from one of several mechanisms, each of which is matched by
exactly one fitted leaf.  Two features of a real portfolio can be switched on:

``exposure="portfolio"``
    nominal exposures drawn from the empirical exposure distribution of the
    motor portfolio of Section 4 (1001 quantiles shipped in exposure_mtpl.npy:
    a quarter of the policies at exactly one year, one percent under three
    days), instead of Uniform(0.2, 1).  Frequency stays independent of exposure;
    this exercises the Jensen term of Lemma var-D and nothing else.

``terminate=pi``
    with probability pi a policy that has a claim has its record closed at the
    first claim: the recorded exposure becomes the first claim time, rounded
    up to one day, and the recorded count one (Remark stop).  Given N = k claims in the nominal
    exposure the first claim time is v0 * Beta(1, k), for any mixed Poisson
    mechanism, since given the frailty the claim times are uniform.  This
    creates a recorded frequency that decreases in recorded exposure and
    exercises the covariance term of Remark limit.
"""
from __future__ import annotations

import os

import numpy as np

from .rng import rinvgauss

__all__ = ["simulate", "true_regions", "MECHANISMS", "portfolio_exposures"]

MECHANISMS = ("poisson", "nb1", "nb2", "pig1", "pig2")
MIN_EXPOSURE = 1.0 / 365.0

_EXPOSURE_POOL = None


def portfolio_exposures():
    """The 1001 empirical exposure quantiles of the motor portfolio."""
    global _EXPOSURE_POOL
    if _EXPOSURE_POOL is None:
        _EXPOSURE_POOL = np.load(os.path.join(os.path.dirname(__file__), "exposure_mtpl.npy"))
    return _EXPOSURE_POOL


def true_regions(X):
    return np.where(X[:, 0] <= 0, 0, np.where(X[:, 1] <= 0, 1, 2))


def simulate(n, lam, mechanism, rng, p_noise=4, disp=2.0, disp_by_region=None,
             v_lo=0.2, v_hi=1.0, n_binary=2, exposure="uniform", terminate=0.0):
    """Draw one sample.

    ``lam`` is the vector of three region frequencies per unit exposure; a scalar
    (or three equal values) gives the null regime with no frequency structure.
    ``disp`` is kappa (negative binomial) or tau (PIG); ``disp_by_region`` gives
    a per-region value instead, used for the dispersion-only regime R4.
    ``n_binary`` of the noise covariates are Bernoulli(1/2) rather than normal,
    so that the candidate-split space mixes continuous and binary rating factors
    as it does in a real portfolio.  ``exposure`` and ``terminate`` are described
    in the module docstring.
    """
    p = 2 + p_noise
    X = rng.standard_normal((n, p))
    if n_binary:
        k = min(int(n_binary), p_noise)
        X[:, p - k:] = rng.integers(0, 2, size=(n, k)).astype(float)
    if exposure == "uniform":
        v = rng.uniform(v_lo, v_hi, n)
    elif exposure == "portfolio":
        v = rng.choice(portfolio_exposures(), n)
    else:  # pragma: no cover
        raise ValueError(exposure)
    reg = true_regions(X)
    lam_arr = np.atleast_1d(np.asarray(lam, dtype=float))
    lam_i = np.full(n, lam_arr[0]) if lam_arr.size == 1 else lam_arr[reg]
    mu = lam_i * v

    d = np.full(n, float(disp)) if disp_by_region is None else np.asarray(disp_by_region, float)[reg]

    if mechanism == "poisson":
        N = rng.poisson(mu)
    elif mechanism == "nb1":
        # mean mu, variance mu(1 + mu/kappa)
        N = rng.negative_binomial(d, d / (d + mu))
    elif mechanism == "nb2":
        # size scaled by exposure: variance mu(1 + lam/kappa)
        size = d * v
        N = rng.negative_binomial(size, size / (size + mu))
    elif mechanism == "pig1":
        z = rinvgauss(np.ones(n), d, rng)
        N = rng.poisson(mu * z)
    elif mechanism == "pig2":
        z = rinvgauss(np.ones(n), d * v, rng)
        N = rng.poisson(mu * z)
    else:  # pragma: no cover
        raise ValueError(mechanism)
    N = np.asarray(N, dtype=np.int64)

    v_nominal = v
    if terminate > 0:
        close = (N >= 1) & (rng.random(n) < terminate)
        if close.any():
            v = v.copy()
            # exposure is recorded in days: a record closed at a claim in its
            # first day is one day long.  Without the floor E[N^2 / v] is
            # infinite (the first claim time has a positive density at zero).
            v[close] = np.maximum(v[close] * rng.beta(1.0, N[close].astype(float)), MIN_EXPOSURE)
            N = N.copy()
            N[close] = 1

    return dict(X=X, v=v, N=N, region=reg, lam_true=lam_i, mu_true=lam_i * v,
                v_nominal=v_nominal)
