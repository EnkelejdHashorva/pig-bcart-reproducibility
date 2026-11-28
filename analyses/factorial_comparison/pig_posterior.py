"""Observed-data log-frequency quadrature for the PIG1 fixed-shape model."""
import math

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp


def logmass(lam, exposure, shape):
    """Log probabilities for counts 0 through 4, indexed by [r,frequency,exposure]."""
    mean = np.outer(lam, exposure)
    c = 1. + 2. * mean / shape
    log_mu = np.log(mean)
    log_c = np.log(c)
    # The rationalized expression is stable for a near-Poisson shape.
    p0 = -2. * mean / (1. + np.sqrt(c))
    masses = [p0, p0 + log_mu - .5*log_c]
    for r in (2, 3, 4):
        first = log_mu - log_c + math.log((2.-3./r)/shape) + masses[-1]
        second = 2.*log_mu - log_c - math.log(r*(r-1)) + masses[-2]
        masses.append(np.logaddexp(first, second))
    return np.stack(masses)


def posterior(v, y, n, v_test, y_test, shape, nodes):
    exposure, idx = np.unique(v, return_inverse=True)
    frequencies = np.bincount(idx*5 + y, weights=n, minlength=5*len(exposure)).reshape(-1,5).T
    def logdensity(u):
        # Gamma(1,1) prior, including the log-frequency Jacobian.
        lam = np.exp(u)
        logp = logmass(lam,exposure,shape)
        return u - lam + np.einsum("rgu,ru->g", logp, frequencies)
    def objective(u):
        return -logdensity(np.array([u]))[0]
    fit = minimize_scalar(objective, bounds=(-18.,4.), method="bounded", options={"xatol":1e-10})
    if not fit.success:
        raise RuntimeError("PIG frequency optimization failed")
    center = fit.x
    # Composite quadrature on a broad fixed interval with additional local panels
    # proportional to the inverse square root of the observed claim total.
    scale = 1./math.sqrt(max(n @ y, 1.))
    xx,ww = nodes
    edges = np.unique(np.r_[np.arange(-36.,9.,2.),center + scale*np.array([-16.,-6.,0.,6.,16.])])
    midpoint = (edges[1:]+edges[:-1])/2
    half = np.diff(edges)/2
    u = (midpoint[:,None]+half[:,None]*xx).ravel()
    w = (half[:,None]*ww).ravel()
    lam = np.exp(u)
    density = logdensity(u)
    if np.max(logdensity(np.array([edges[0],edges[-1]]))) > density.max() - 100:
        raise ValueError("PIG quadrature domain needs to be expanded")
    weights = density + np.log(w)
    weights -= logsumexp(weights)
    logp = logmass(lam, v_test,shape)[y_test,:,np.arange(len(y_test))].T
    return logsumexp(weights[:,None]+logp,axis=0), np.exp(weights) @ lam
