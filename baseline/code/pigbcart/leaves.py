"""Terminal-node (leaf) models for Bayesian CART claims frequency.

Every leaf provides, for a given partition of the data into terminal nodes:

  * ``node_log_evidence``  the part of the integrated (augmented) node likelihood
    that depends on the partition.  Factors that are products over all
    observations, and therefore identical for every tree, are dropped: they
    cancel in the Metropolis-Hastings ratio.  ``const_log_evidence`` returns
    them when an absolute value is wanted.
  * ``gibbs``  one draw of the leaf parameters and, where present, the latent
    variables.
  * ``dic``  the node deviance at the posterior means and the effective number
    of parameters.
  * ``log_pmf``  the marginal log probability mass function, used for the test
    log-score and for the deviance.

All quantities are computed for every leaf at once with ``np.bincount``.

Priors are Gamma in the shape-rate parameterisation:  lambda ~ Gamma(alpha, beta)
for the frequency and, for the conjugate PIG leaves, tau ~ Gamma(a, b) for the
inverse Gaussian shape.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import gammaln, digamma, kv, polygamma, gammainc, gammaincc

from .rng import rgig, rinvgauss

__all__ = [
    "PoissonLeaf",
    "NB1Leaf",
    "NB2Leaf",
    "PIGLeaf",
    "pig_log_pmf",
    "nb1_log_pmf",
    "moment_dispersion",
]

KAPPA_MIN, KAPPA_MAX = 1e-2, 1e4
TAU_MIN, TAU_MAX = 1e-2, 1e4


def _log_int_logconcave(h, h1, h2, u_mode, ulo, uhi, npts=4001):
    """log int_{ulo}^{uhi} exp{h(u)} du for a log-concave h, elementwise over leaves,
    computed on a window about the maximum of h on [ulo, uhi] with that maximum
    subtracted.  This is finite whenever the integral is, however far the mode
    lies outside the range: the value is then set by the nearer endpoint and the
    decay scale there, min(1/|h'|, 1/sqrt(-h'')), which the window is forty of.
    Simpson's rule on ``npts`` points, about a hundred per decay scale."""
    u_mode = np.atleast_1d(np.asarray(u_mode, dtype=float))
    out = np.empty(len(u_mode))
    for t in range(len(u_mode)):
        um = min(max(u_mode[t], ulo), uhi)
        g = abs(float(h1(um, t))); c = max(-float(h2(um, t)), 1e-300)
        scale = 1.0 / np.sqrt(c) if g == 0.0 else min(1.0 / g, 1.0 / np.sqrt(c))
        a_ = max(ulo, um - 40.0 * scale); b_ = min(uhi, um + 40.0 * scale)
        if not b_ > a_:
            a_, b_ = ulo, uhi
        u = np.linspace(a_, b_, npts)
        hv = h(u, t)
        M = hv.max()
        w = np.exp(hv - M)
        d = (b_ - a_) / (npts - 1)
        simpson = d / 3.0 * (w[0] + w[-1] + 4.0 * w[1:-1:2].sum() + 2.0 * w[2:-1:2].sum())
        out[t] = M + np.log(simpson)
    return out


def _log_int_gamma_kernel(shape, rate, lo=TAU_MIN, hi=TAU_MAX):
    """log int_lo^hi tau^{shape-1} e^{-rate tau} dtau, elementwise, finite always.

    Fast path: log Gamma(shape) - shape log rate + log P{Gamma(shape, rate) in
    [lo, hi]}, with the incomplete-gamma difference taken on whichever side of
    the mean avoids cancellation.  When that probability is not representable in
    double precision -- the distribution sits far outside the range -- the value is
    still finite (a Gamma density is positive everywhere on (0, inf)) and is
    computed directly on the range in u = log tau, where the integrand
    exp{shape u - rate e^u} is log-concave."""
    shape = np.atleast_1d(np.asarray(shape, dtype=float))
    rate = np.atleast_1d(np.asarray(rate, dtype=float))
    mean = shape / rate
    right = gammaincc(shape, rate * lo) - gammaincc(shape, rate * hi)
    left = gammainc(shape, rate * hi) - gammainc(shape, rate * lo)
    m = np.where(lo > mean, right, left)
    out = np.empty(len(shape))
    ok = m > 1e-280
    with np.errstate(divide="ignore"):
        out[ok] = gammaln(shape[ok]) - shape[ok] * np.log(rate[ok]) + np.log(m[ok])
    if not np.all(ok):
        idx = np.flatnonzero(~ok)
        sh, rt = shape[idx], rate[idx]
        h = lambda u, t: sh[t] * u - rt[t] * np.exp(u)
        h1 = lambda u, t: sh[t] - rt[t] * np.exp(u)
        h2 = lambda u, t: -rt[t] * np.exp(u)
        out[idx] = _log_int_logconcave(h, h1, h2, np.log(sh / rt), np.log(lo), np.log(hi))
    return out


def _log_gamma_mass(shape, rate, lo=TAU_MIN, hi=TAU_MAX):
    """log P{Gamma(shape, rate) in [lo, hi]}, elementwise and finite always."""
    shape = np.atleast_1d(np.asarray(shape, dtype=float))
    rate = np.atleast_1d(np.asarray(rate, dtype=float))
    return _log_int_gamma_kernel(shape, rate, lo, hi) - (gammaln(shape) - shape * np.log(rate))


def _trunc_gamma_mean(shape, rate, lo=TAU_MIN, hi=TAU_MAX):
    """E[X | X in [lo, hi]] for X ~ Gamma(shape, rate): (shape/rate) times the
    ratio of the masses of Gamma(shape+1, rate) and Gamma(shape, rate) inside the
    range, formed in logs so that it is finite and inside [lo, hi] always."""
    shape = np.atleast_1d(np.asarray(shape, dtype=float))
    rate = np.atleast_1d(np.asarray(rate, dtype=float))
    return np.exp(_log_int_gamma_kernel(shape + 1.0, rate, lo, hi)
                  - _log_int_gamma_kernel(shape, rate, lo, hi))


def _gamma_in_range(shape, rate, rng, lo=TAU_MIN, hi=TAU_MAX, tries=200):
    """Gamma(shape, rate) draws restricted to [lo, hi] by redrawing: the exact
    conditional under the prior truncated to that range.  With shape >= a + n/2
    and a leaf of at least twenty policies the draw lands outside the range with
    probability far below 1e-6, so this consumes one draw per call in practice
    and leaves the random stream as it was.

    Rejection is the only mechanism: if the budget is exhausted the draw would
    not be from the target, so we raise rather than return an approximation."""
    x = rng.gamma(shape, 1.0 / rate)
    out = (x < lo) | (x > hi)
    for _ in range(tries):
        if not np.any(out):
            return x
        x = np.where(out, rng.gamma(shape, 1.0 / rate), x)
        out = (x < lo) | (x > hi)
    if np.any(out):
        raise RuntimeError(
            f"_gamma_in_range: {int(np.sum(out))} of {np.size(x)} draws still outside "
            f"[{lo:g},{hi:g}] after {tries} rejections; the leaf posterior has drifted "
            f"onto the truncation boundary and the draw would not be exact.")
    return x


# --------------------------------------------------------------------------
# marginal probability mass functions
# --------------------------------------------------------------------------
def pig_log_pmf(N, mu, tau):
    """log PIG(mu, tau) pmf, by the three-term recursion of Proposition 3.3.

    Elementary: no Bessel function is evaluated.  ``N`` integer array, ``mu``
    and ``tau`` broadcast to its shape.
    """
    N = np.asarray(N)
    mu = np.broadcast_to(np.asarray(mu, dtype=float), N.shape)
    tau = np.broadcast_to(np.asarray(tau, dtype=float), N.shape)
    c = 1.0 + 2.0 * mu / tau
    sc = np.sqrt(c)

    M = int(N.max())
    logp = np.empty((M + 1,) + N.shape)
    logp[0] = tau * (1.0 - sc)
    if M >= 1:
        logp[1] = logp[0] + np.log(mu) - 0.5 * np.log(c)
    # p_m = A_m p_{m-1} + B_m p_{m-2}, computed in logs for stability
    for m in range(2, M + 1):
        logA = np.log(2.0 * mu / (tau * c) * (1.0 - 1.5 / m))
        logB = 2.0 * np.log(mu) - np.log(c) - np.log(m * (m - 1.0))
        t1 = logA + logp[m - 1]
        t2 = logB + logp[m - 2]
        hi = np.maximum(t1, t2)
        logp[m] = hi + np.log(np.exp(t1 - hi) + np.exp(t2 - hi))
    return np.take_along_axis(logp, N[None, ...], axis=0)[0]


def pig_log_pmf_bessel(N, mu, tau):
    """Reference implementation of the PIG pmf via the Bessel form (4.63)."""
    N = np.asarray(N, dtype=float)
    x = np.sqrt(tau * (tau + 2.0 * mu))
    return (
        0.5 * np.log(2.0 * tau / np.pi)
        + tau
        + N * np.log(mu)
        - gammaln(N + 1.0)
        + (2.0 * N - 1.0) / 4.0 * (np.log(tau) - np.log(tau + 2.0 * mu))
        + np.log(kv(N - 0.5, x))
    )


def nb1_log_pmf(N, mu, kappa):
    """log NB pmf with mean ``mu`` and dispersion ``kappa`` (variance mu(1+mu/kappa))."""
    N = np.asarray(N, dtype=float)
    return (
        gammaln(N + kappa)
        - gammaln(kappa)
        - gammaln(N + 1.0)
        + kappa * (np.log(kappa) - np.log(kappa + mu))
        + N * (np.log(mu) - np.log(kappa + mu))
    )


def poisson_log_pmf(N, mu):
    N = np.asarray(N, dtype=float)
    return N * np.log(mu) - mu - gammaln(N + 1.0)


# --------------------------------------------------------------------------
# the negative binomial shape block, integrated numerically
# --------------------------------------------------------------------------
# Given the Gamma frailties xi of a leaf, the kappa-dependent part of the
# augmented likelihood is exp{h0(kappa)} with
#
#     h0(kappa) = n (kappa log kappa - lnGamma(kappa) - kappa) - kappa Delta,
#     Delta     = sum_j (xi_j - 1 - log xi_j)  >=  0,
#
# and the Gamma(a, b) prior adds (a - 1) log kappa - b kappa + a log b - lnGamma(a).
# In u = log kappa the log target h(u) = h0(e^u) + a u - b e^u is strictly concave
# (log k - psi(k) + 1 - k psi'(k) < 0 for every k > 0), so p(kappa | xi) is
# log-concave in log kappa: the evidence is a one-dimensional integral of a
# unimodal function, computed by Gauss-Hermite quadrature about its mode with
# the Laplace scale, and the conditional draw of kappa is exact, by rejection
# from a tangent envelope (Gilks and Wild 1992).  By Stirling, h0(kappa) =
# (n/2) log kappa - kappa Delta - (n/2) log(2 pi) - n/(12 kappa) + ..., so for
# large kappa the block is a Gamma(n/2 + 1, Delta) kernel and the Gamma frailty
# misses conjugacy by O(n / kappa): Proposition gig says this exactly, the
# functions below say it numerically.
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(48)
_GH_LOGW = np.log(_GH_W) + _GH_X ** 2          # weights for int e^{f(x)} dx, f smooth


def _nb_h(u, n, Delta, a, b):
    """log target in u = log kappa, up to the constant a log b - lnGamma(a)."""
    k = np.exp(u)
    return n * (k * u - gammaln(k) - k) - k * Delta + a * u - b * k


def _nb_h1(u, n, Delta, a, b):
    k = np.exp(u)
    return k * (n * (u - digamma(k)) - Delta - b) + a


def _nb_h2(u, n, Delta, a, b):
    k = np.exp(u)
    return n * k * (u - digamma(k) + 1.0 - k * polygamma(1, k)) - k * (Delta + b)


def _nb_mode(n, Delta, a, b, iters=40):
    """Mode and Laplace scale of h in u = log kappa, vectorised over leaves.
    Newton from the Stirling approximation kappa = (n/2 + a) / (Delta + b), damped
    to steps of at most one in u; h is concave in u, so the iteration converges."""
    n = np.asarray(n, dtype=float); Delta = np.asarray(Delta, dtype=float)
    u = np.log((0.5 * n + a) / (Delta + b))
    for _ in range(iters):
        g = _nb_h1(u, n, Delta, a, b)
        c = _nb_h2(u, n, Delta, a, b)
        step = -g / np.minimum(c, -1e-300)
        step = np.clip(step, -1.0, 1.0)
        u = u + step
        if np.all(np.abs(step) < 1e-10):
            break
    s = 1.0 / np.sqrt(-np.minimum(_nb_h2(u, n, Delta, a, b), -1e-300))
    return u, s


def nb_shape_log_evidence(n, Delta, a, b, want_mean=False):
    """log int_I exp{h0(kappa)} Gamma(kappa; a, b) dkappa for every leaf, with the
    Gamma prior truncated to I = [KAPPA_MIN, KAPPA_MAX] -- the range the draws and
    the Metropolis steps target -- by 48-point Gauss-Hermite quadrature in log
    kappa about the mode, times the fraction of the mass inside I and divided by
    the prior mass inside I.  The unrestricted quadrature is exact to machine
    precision for n >= 20 and to 1e-6 relative for n >= 5 (tests).
    With ``want_mean`` also returns the posterior mean E[kappa | xi]."""
    n = np.atleast_1d(np.asarray(n, dtype=float)); Delta = np.atleast_1d(np.asarray(Delta, dtype=float))
    u0, s = _nb_mode(n, Delta, a, b)
    U = u0[:, None] + np.sqrt(2.0) * s[:, None] * _GH_X[None, :]
    H = _nb_h(U, n[:, None], Delta[:, None], a, b) - _nb_h(u0, n, Delta, a, b)[:, None]
    lw = _GH_LOGW[None, :] + H
    m = lw.max(axis=1, keepdims=True)
    tot = np.exp(lw - m).sum(axis=1)
    log_ev = (_nb_h(u0, n, Delta, a, b) + np.log(np.sqrt(2.0) * s) + m[:, 0] + np.log(tot)
              + a * np.log(b) - gammaln(a))
    mean = (np.exp(lw - m) * np.exp(U)).sum(axis=1) / tot if want_mean else None
    # Leaves whose mode is within twelve standard deviations of a bound: the
    # unrestricted quadrature is not the bounded integral there.  Both the
    # evidence and the mean are then computed directly on [log lo, log hi], with
    # the maximum subtracted, which is finite however far outside the mode lies.
    near = (u0 - 12.0 * s < np.log(KAPPA_MIN)) | (u0 + 12.0 * s > np.log(KAPPA_MAX))
    if np.any(near):
        idx = np.flatnonzero(near)
        nn, DD, uu = n[idx], Delta[idx], u0[idx]
        ulo, uhi = np.log(KAPPA_MIN), np.log(KAPPA_MAX)
        h = lambda u, t: _nb_h(u, nn[t], DD[t], a, b)
        h1 = lambda u, t: _nb_h1(u, nn[t], DD[t], a, b)
        h2 = lambda u, t: _nb_h2(u, nn[t], DD[t], a, b)
        direct = _log_int_logconcave(h, h1, h2, uu, ulo, uhi)
        log_ev = log_ev.copy()
        log_ev[idx] = direct + a * np.log(b) - gammaln(a)
        if want_mean:
            # E[kappa | I] = int e^{h+u} / int e^{h};  h + u is still log-concave
            hm = lambda u, t: _nb_h(u, nn[t], DD[t], a, b) + u
            h1m = lambda u, t: _nb_h1(u, nn[t], DD[t], a, b) + 1.0
            mean = mean.copy()
            mean[idx] = np.exp(_log_int_logconcave(hm, h1m, h2, uu, ulo, uhi) - direct)
    log_ev = log_ev - _log_gamma_mass(np.array([a]), np.array([b]), KAPPA_MIN, KAPPA_MAX)[0]
    if not want_mean:
        return log_ev
    return log_ev, mean


def nb_shape_draw(n, Delta, a, b, rng, lo=KAPPA_MIN, hi=KAPPA_MAX):
    """One exact draw of kappa | xi for every leaf, from the log-concave density
    exp{h(u)} on [log lo, log hi], by adaptive rejection sampling from the upper
    hull of tangents (Gilks and Wild 1992), starting from five tangent points about
    the mode.  A few iterations per leaf; the loop is over leaves."""
    n = np.atleast_1d(np.asarray(n, dtype=float)); Delta = np.atleast_1d(np.asarray(Delta, dtype=float))
    u0, s = _nb_mode(n, Delta, a, b)
    ulo, uhi = np.log(lo), np.log(hi)
    out = np.empty(len(n))
    for t in range(len(n)):
        nt, Dt = float(n[t]), float(Delta[t])
        h = lambda u: _nb_h(u, nt, Dt, a, b)
        h1 = lambda u: _nb_h1(u, nt, Dt, a, b)
        pts = np.unique(np.clip(u0[t] + s[t] * np.array([-2.5, -1.0, 0.0, 1.0, 2.5]), ulo, uhi))
        hv, dv = h(pts), h1(pts)
        for _ in range(200):
            # breakpoints between consecutive tangents; concavity makes dv decreasing
            k = len(pts)
            if k > 1:
                dd = dv[:-1] - dv[1:]                     # > 0 by concavity, up to rounding
                with np.errstate(divide="ignore", invalid="ignore"):
                    z = (hv[1:] - hv[:-1] - dv[1:] * pts[1:] + dv[:-1] * pts[:-1]) / dd
                z = np.where(dd > 1e-12, z, 0.5 * (pts[1:] + pts[:-1]))
                z = np.clip(np.maximum.accumulate(z), ulo, uhi)
            else:
                z = np.empty(0)
            edges = np.concatenate([[ulo], z, [uhi]])
            ua, ub = edges[:-1], edges[1:]
            # log mass of exp(tangent_i) on [ua_i, ub_i]
            ta = hv + dv * (ua - pts)
            tb = hv + dv * (ub - pts)
            with np.errstate(divide="ignore", invalid="ignore"):
                small = np.abs(dv) < 1e-8
                lm = np.where(small, ta + np.log(np.maximum(ub - ua, 1e-300)),
                              np.maximum(ta, tb) - np.log(np.abs(dv)) + np.log(-np.expm1(-np.abs(dv * (ub - ua)))))
            lm = np.where(ub > ua, lm, -np.inf)
            mmax = lm.max()
            p = np.exp(lm - mmax); p /= p.sum()
            i = int(rng.choice(k, p=p))
            # inverse-cdf draw within segment i
            w = rng.random()
            if small[i]:
                u = ua[i] + w * (ub[i] - ua[i])
            else:
                d = dv[i]
                # the exponential segment, measured from the end where it is largest
                # so that expm1 takes a negative argument and cannot overflow
                if d < 0:
                    u = ua[i] + np.log1p(w * np.expm1(d * (ub[i] - ua[i]))) / d
                else:
                    u = ub[i] + np.log1p(w * np.expm1(-d * (ub[i] - ua[i]))) / d
            u = float(np.clip(u, ulo, uhi))
            hu = h(u)
            if np.log(rng.random()) < hu - (hv[i] + dv[i] * (u - pts[i])):
                out[t] = np.exp(u)
                break
            # reject: refine the hull at u
            j = np.searchsorted(pts, u)
            pts = np.insert(pts, j, u); hv = np.insert(hv, j, hu); dv = np.insert(dv, j, h1(u))
        else:  # pragma: no cover
            raise RuntimeError(
                f"nb_shape_draw: adaptive rejection did not accept for leaf {t} "
                f"(n={nt:g}, Delta={Dt:g}); returning the mode would not be a draw "
                f"from the target.")
    return out


# --------------------------------------------------------------------------
# moment estimator of the dispersion parameter
# --------------------------------------------------------------------------
def root_dispersion(N, v, form="corrected", lo=KAPPA_MIN, hi=KAPPA_MAX):
    """The moment estimate of the dispersion on the whole sample.

    Used only to start the latent chain.  Starting the latents at ``z = 1``
    exactly, as the degenerate point suggests, is a trap: the augmented
    conditional then returns ``Q = sum (z-1)^2/z`` near zero, which draws a
    dispersion of order ``n``, which pins the latents at ``1`` again.  The chain
    escapes, but only after O(1000) sweeps, which is longer than a usual burn-in.
    Drawing the latents from their prior at the root moment estimate starts the
    chain in the right neighbourhood instead.
    """
    return float(moment_dispersion(np.zeros(len(N), dtype=np.intp), 1, N, v,
                                   form=form, lo=lo, hi=hi)[0][0])


def moment_dispersion(leaf, L, N, v, form="corrected", lo=KAPPA_MIN, hi=KAPPA_MAX):
    """Node moment estimator of the dispersion parameter of an NB or PIG leaf.

    With ``Vhat2 = sum_j v_j (N_j/v_j - lamhat)^2 / (n-1)`` one has, for both the
    negative binomial and the PIG leaf (their variances agree),

        E[Vhat2] = lam + (lam^2 / kappa) * c,
        c = ( sum v - sum v^2 / sum v ) / (n - 1),

    so the moment estimator is ``kappa = lam^2 c / (Vhat2 - lam)`` (``form=
    "corrected"``).  ``form="thesis"`` uses ``lam^2 / (Vhat2 - lam c)`` as in
    Murillo Hernandez (2026, eq. 4.14); the two coincide only at unit exposure,
    where c = 1.

    Returns the estimate clipped to [lo, hi] and a boolean array flagging nodes
    where the estimator was not defined (non-positive denominator), for which
    ``hi`` (essentially the Poisson limit) is returned.
    """
    n = np.bincount(leaf, minlength=L).astype(float)
    S_N = np.bincount(leaf, weights=N.astype(float), minlength=L)
    S_v = np.bincount(leaf, weights=v, minlength=L)
    S_v2 = np.bincount(leaf, weights=v * v, minlength=L)

    with np.errstate(divide="ignore", invalid="ignore"):
        lam = np.where(S_v > 0, S_N / np.where(S_v > 0, S_v, 1.0), 0.0)
        resid = v * (N / v - lam[leaf]) ** 2
        SS = np.bincount(leaf, weights=resid, minlength=L)
        denom_n = np.maximum(n - 1.0, 1.0)
        V2 = SS / denom_n
        c = (S_v - np.where(S_v > 0, S_v2 / np.where(S_v > 0, S_v, 1.0), 0.0)) / denom_n

        if form == "corrected":
            d = V2 - lam
            est = np.where(d > 0, lam**2 * c / np.where(d > 0, d, 1.0), np.inf)
        elif form == "thesis":
            d = V2 - lam * c
            est = np.where(d > 0, lam**2 / np.where(d > 0, d, 1.0), np.inf)
        elif form == "nb2":
            # exposure in the mixing shape: E[Vhat2] = lam + lam^2/kappa, no c
            d = V2 - lam
            est = np.where(d > 0, lam**2 / np.where(d > 0, d, 1.0), np.inf)
        else:  # pragma: no cover
            raise ValueError(form)

    undefined = ~(d > 0) | (n < 2) | (lam <= 0)
    est = np.where(undefined, hi, est)
    return np.clip(est, lo, hi), undefined


# --------------------------------------------------------------------------
# leaf models
# --------------------------------------------------------------------------
@dataclass
class PoissonLeaf:
    alpha: float = 1.0
    beta: float = 1.0
    name: str = "Poisson"
    needs_latents: bool = False

    def init_state(self, N, v, rng):
        return {}

    # -- evidence -----------------------------------------------------------
    def _lam_block(self, S_N, S_w):
        a, b = self.alpha, self.beta
        return (
            a * np.log(b) - gammaln(a) + gammaln(a + S_N) - (a + S_N) * np.log(b + S_w)
        )

    def node_log_evidence(self, leaf, L, N, v, state):
        S_N = np.bincount(leaf, weights=N.astype(float), minlength=L)
        S_v = np.bincount(leaf, weights=v, minlength=L)
        return self._lam_block(S_N, S_v)

    def const_log_evidence(self, N, v, state):
        return float(np.sum(N * np.log(v) - gammaln(N + 1.0)))

    # -- Gibbs --------------------------------------------------------------
    def gibbs(self, leaf, L, N, v, state, rng):
        S_N = np.bincount(leaf, weights=N.astype(float), minlength=L)
        S_v = np.bincount(leaf, weights=v, minlength=L)
        state["lam"] = rng.gamma(self.alpha + S_N, 1.0 / (self.beta + S_v))
        return state

    def posterior_means(self, leaf, L, N, v, state):
        S_N = np.bincount(leaf, weights=N.astype(float), minlength=L)
        S_v = np.bincount(leaf, weights=v, minlength=L)
        return {"lam": (self.alpha + S_N) / (self.beta + S_v)}

    def log_pmf(self, N, v, par, idx):
        return poisson_log_pmf(N, par["lam"][idx] * v)

    def dic(self, leaf, L, N, v, state):
        par = self.posterior_means(leaf, L, N, v, state)
        lp = self.log_pmf(N, v, par, leaf)
        D = -2.0 * np.bincount(leaf, weights=lp, minlength=L)
        S_N = np.bincount(leaf, weights=N.astype(float), minlength=L)
        A = self.alpha + S_N
        qD = 2.0 * S_N * (np.log(A) - digamma(A))
        return D, qD, par


@dataclass
class NB1Leaf:
    """Negative binomial leaf, exposure in the rate.

    ``kappa_mode="frozen"``  dispersion fixed at the node moment estimate (the leaf
                             of Zhang et al. 2024 / the thesis);
    ``kappa_mode="common"``  one dispersion for the whole tree, Gamma(a, b) prior,
                             updated by Metropolis steps on log kappa under the
                             marginal NB likelihood, as in Murray (2021).  Given
                             kappa and the Gamma frailties the tree updates are the
                             Poisson-Gamma ones with effective exposures xi_j v_j, and
                             the kappa factor is partition invariant, so it drops out
                             of every tree move exactly as the common PIG shape does.
                             This is the fully Bayesian negative binomial that the
                             closed-form tree search accommodates as it stands;
    ``kappa_mode="leaf"``    a leaf-specific kappa_A ~ Gamma(a, b), the negative
                             binomial counterpart of the conjugate PIG leaf.  The
                             shape block is not a Gamma kernel (Proposition gig), so
                             its integral for a tree move is computed by quadrature
                             (``nb_shape_log_evidence``) and the conditional draw
                             kappa_A | xi by rejection from a tangent envelope
                             (``nb_shape_draw``); both are exact to numerical
                             precision, so the sampler is the same partially
                             collapsed Gibbs sampler as the PIG leaf's, with a
                             one-dimensional integral where the PIG leaf has a Gamma
                             function.  This is the comparator that separates the
                             mixing law from the treatment of the shape."""

    alpha: float = 1.0
    beta: float = 1.0
    a: float = 2.0
    b: float = 1.0
    moment_form: str = "corrected"
    kappa_mode: str = "frozen"
    mh_steps: int = 3
    # DIC convention for a shape that is NOT sampled (``kappa_mode="frozen"``).
    # "empirical_bayes": the frozen shape is a per-leaf plug-in recomputed from
    #   each leaf's own data at every sweep, so it is counted as one fitted
    #   parameter per leaf.  This is the convention of every run to date.
    # "zero": the shape is treated as known and contributes nothing.
    # It has no effect when the shape is sampled ("common" or "leaf").
    shape_dic: str = "empirical_bayes"
    # p_D contribution of a SAMPLED shape.  "analytic" is the Gamma/Stirling
    # expression documented in ``dic``; "empirical" expects the caller to supply
    # retained draws through ``state["kappa_draws"]`` and forms the posterior
    # deviance directly.  See ``dic``.
    shape_pd: str = "analytic"
    name: str = "NB1"
    needs_latents: bool = True

    def _mh_kappa_leaf(self, leaf, L, N, v, lam, kap0, rng):
        """Metropolis steps on log kappa_A, leaf by leaf, targeting p(kappa_A | N, lam_A)
        = prior x marginal NB likelihood; the counterpart of PIGLeaf._mh_tau."""
        a, b = self.a, self.b
        n_t = np.bincount(leaf, minlength=L).astype(float)
        mubar = np.bincount(leaf, weights=lam[leaf] * v, minlength=L) / np.maximum(n_t, 1.0)
        mu = lam[leaf] * v
        kap = np.asarray(kap0, dtype=float).copy()

        def scale(k):
            curv = n_t * mubar**2 / (2.0 * k * (k + 1.0)) + b * k
            return 2.4 / np.sqrt(np.maximum(curv, 1e-12))

        def logpost(k):
            ll = np.bincount(leaf, weights=nb1_log_pmf(N, mu, k[leaf]), minlength=L)
            return ll + a * np.log(k) - b * k

        cur = logpost(kap)
        acc = np.zeros(L)
        n_out = 0
        for _ in range(max(1, int(self.mh_steps))):
            s_cur = scale(kap)
            x_cur = np.log(kap)
            x_prop = x_cur + s_cur * rng.standard_normal(L)
            prop = np.exp(x_prop)
            inside = (prop >= KAPPA_MIN) & (prop <= KAPPA_MAX)
            safe = np.where(inside, prop, kap)
            new = logpost(safe)
            s_prop = scale(safe)
            log_q_fwd = -np.log(s_cur) - 0.5 * ((x_prop - x_cur) / s_cur) ** 2
            log_q_rev = -np.log(s_prop) - 0.5 * ((x_cur - x_prop) / s_prop) ** 2
            u = np.log(rng.random(L))
            log_ratio = np.where(inside, new - cur + log_q_rev - log_q_fwd, -np.inf)
            take = u < log_ratio
            kap = np.where(take, prop, kap)
            cur = np.where(take, new, cur)
            acc += take
            n_out += int((~inside).sum())
        return kap, acc / max(1, int(self.mh_steps)), n_out

    def init_state(self, N, v, rng):
        kap = root_dispersion(N, v, form=self.moment_form)
        return {"xi": np.maximum(rng.gamma(kap, 1.0 / kap, size=len(N)), 1e-12)}

    def _mh_kappa(self, leaf, L, N, v, lam, kap0, rng):
        """Metropolis steps on log kappa targeting p(kappa | N, lam) = prior x
        marginal NB likelihood (common kappa; xi integrated out)."""
        a, b = self.a, self.b
        mu = lam[leaf] * v
        def logpost(k):
            return float(np.sum(nb1_log_pmf(N, mu, k))) + a * np.log(k) - b * k
        kap = float(kap0)
        cur = logpost(kap)
        # proposal scale from the small-mu information of log kappa plus the prior
        # curvature; state dependent, so the Hastings ratio is included
        n = float(len(N)); mubar = float(mu.mean())
        def scale(k):
            return 2.4 / np.sqrt(max(n * mubar**2 / (2.0 * k * (k + 1.0)) + b * k, 1e-12))
        acc = 0.0
        n_out = 0
        for _ in range(max(1, int(self.mh_steps))):
            s_cur = scale(kap)
            x_cur = np.log(kap)
            x_prop = x_cur + s_cur * rng.standard_normal()
            prop = float(np.exp(x_prop))
            # The target is the prior truncated to [KAPPA_MIN, KAPPA_MAX] (a numerical
            # safeguard; the Gamma(a, b) prior has mass ~1e-4 outside it).  A proposal
            # outside the range is rejected, which is exact for that target; clipping
            # it to the boundary would put an atom there that the continuous Hastings
            # ratio below does not describe.  The count of such proposals is reported.
            inside = KAPPA_MIN <= prop <= KAPPA_MAX
            if inside:
                new = logpost(prop)
                s_prop = scale(prop)
                log_q_fwd = -np.log(s_cur) - 0.5 * ((x_prop - x_cur) / s_cur) ** 2
                log_q_rev = -np.log(s_prop) - 0.5 * ((x_cur - x_prop) / s_prop) ** 2
                log_ratio = new - cur + log_q_rev - log_q_fwd
            else:
                n_out += 1
                log_ratio = -np.inf
            if np.log(rng.random()) < log_ratio:
                kap, cur, acc = prop, new, acc + 1
        return kap, acc / max(1, int(self.mh_steps)), n_out

    def _stats(self, leaf, L, N, v, state):
        xi = state["xi"]
        return dict(
            n=np.bincount(leaf, minlength=L).astype(float),
            S_N=np.bincount(leaf, weights=N.astype(float), minlength=L),
            S_xi=np.bincount(leaf, weights=xi, minlength=L),
            S_xiv=np.bincount(leaf, weights=xi * v, minlength=L),
            S_logxi=np.bincount(leaf, weights=np.log(xi), minlength=L),
        )

    def node_log_evidence(self, leaf, L, N, v, state):
        st = self._stats(leaf, L, N, v, state)
        a, b = self.alpha, self.beta
        lam_block = (
            a * np.log(b)
            - gammaln(a)
            + gammaln(a + st["S_N"])
            - (a + st["S_N"]) * np.log(b + st["S_xiv"])
        )
        if self.kappa_mode == "common":
            # the kappa factor depends only on portfolio totals: partition invariant
            return lam_block
        if self.kappa_mode == "leaf":
            Delta = st["S_xi"] - st["n"] - st["S_logxi"]
            return lam_block + nb_shape_log_evidence(st["n"], Delta, self.a, self.b)
        kap, _ = moment_dispersion(leaf, L, N, v, form=self.moment_form)
        kap_block = (
            st["n"] * (kap * np.log(kap) - gammaln(kap))
            + kap * st["S_logxi"]
            - kap * st["S_xi"]
        )
        return lam_block + kap_block

    def const_log_evidence(self, N, v, state):
        xi = state["xi"]
        return float(np.sum(N * np.log(v) - gammaln(N + 1.0) + (N - 1.0) * np.log(xi)))

    def gibbs(self, leaf, L, N, v, state, rng):
        st = self._stats(leaf, L, N, v, state)
        lam = rng.gamma(self.alpha + st["S_N"], 1.0 / (self.beta + st["S_xiv"]))
        if self.kappa_mode == "common":
            # kappa | N, lam by Metropolis under the marginal NB likelihood (xi
            # integrated out), then xi | N, lam, kappa: a partially collapsed step.
            # kappa is global, so a tree move -- whose acceptance ratio does not
            # involve it -- leaves the previous kappa consistent with the new state
            # (T is independent of kappa given xi); the walk may always start there.
            # Only the very first sweep starts from the root moment estimate.
            prev = state.get("kappa")
            k0 = float(prev[0]) if prev is not None else root_dispersion(N, v, form=self.moment_form)
            k, acc, n_out = self._mh_kappa(leaf, L, N, v, lam, k0, rng)
            kap = np.full(L, k)
            undef = np.zeros(L, dtype=bool)
            state["kappa_mh_accept"] = acc
            state["shape_mh"] = (int(self.mh_steps), int(round(acc * self.mh_steps)), n_out)
        elif self.kappa_mode == "leaf":
            # kappa_A | xi_A exactly (the valid refresh after any tree move), then
            # Metropolis moves under the marginal NB likelihood started from that
            # draw, or from the previous kappa when the tree has not changed, then
            # xi | N, lam, kappa below: the partially collapsed step of the PIG leaf.
            Delta = np.maximum(st["S_xi"] - st["n"] - st["S_logxi"], 0.0)
            kap = nb_shape_draw(st["n"], Delta, self.a, self.b, rng)
            prev = state.get("kappa")
            reuse = (prev is not None and len(prev) == L
                     and not state.get("tree_changed", True))
            start = prev if reuse else kap
            kap, acc, n_out = self._mh_kappa_leaf(leaf, L, N, v, lam, start, rng)
            undef = np.zeros(L, dtype=bool)
            state["kappa_mh_accept"] = acc
            state["shape_mh"] = (int(self.mh_steps) * L, int(round(float(np.sum(acc)) * self.mh_steps)), n_out)
        else:
            kap, undef = moment_dispersion(leaf, L, N, v, form=self.moment_form)
        # xi_j | . ~ Gamma(kappa + N_j, kappa + lam v_j)
        # floor: at kappa near KAPPA_MIN a Gamma(kappa, .) draw underflows to 0 about
        # once per thousand policies, and log(0) then poisons the node evidence
        state["xi"] = np.maximum(rng.gamma(kap[leaf] + N, 1.0 / (kap[leaf] + lam[leaf] * v)), 1e-300)
        state["lam"] = lam
        state["kappa"] = kap
        state["kappa_undefined"] = undef
        return state

    def posterior_means(self, leaf, L, N, v, state):
        st = self._stats(leaf, L, N, v, state)
        if self.kappa_mode == "common" and state.get("kappa") is not None:
            kap = np.full(L, float(state["kappa"][0])); undef = np.zeros(L, dtype=bool)
        elif self.kappa_mode == "leaf":
            Delta = np.maximum(st["S_xi"] - st["n"] - st["S_logxi"], 0.0)
            _, kap = nb_shape_log_evidence(st["n"], Delta, self.a, self.b, want_mean=True)
            undef = np.zeros(L, dtype=bool)
        else:
            kap, undef = moment_dispersion(leaf, L, N, v, form=self.moment_form)
        return {
            "lam": (self.alpha + st["S_N"]) / (self.beta + st["S_xiv"]),
            "kappa": kap,
            "kappa_undefined": undef,
        }

    def log_pmf(self, N, v, par, idx):
        return nb1_log_pmf(N, par["lam"][idx] * v, par["kappa"][idx])

    def dic(self, leaf, L, N, v, state):
        par = self.posterior_means(leaf, L, N, v, state)
        lp = self.log_pmf(N, v, par, leaf)
        D = -2.0 * np.bincount(leaf, weights=lp, minlength=L)
        S_N = np.bincount(leaf, weights=N.astype(float), minlength=L)
        A = self.alpha + S_N
        qD = 2.0 * S_N * (np.log(A) - digamma(A))
        n_t = np.bincount(leaf, minlength=L).astype(float)
        if self.kappa_mode == "leaf":
            # One fitted shape PER LEAF.
            #
            # APPROXIMATION, declared.  p_D for a parameter block is
            # 2[log f(y | theta-bar) - E log f(y | theta)].  For the shape of the
            # NB leaf under its augmented (given-xi) conditional the exact value
            # has no closed form, because that conditional -- prior x
            # {kappa^kappa e^{-kappa}/Gamma(kappa)}^n e^{-kappa Delta} -- is not a
            # Gamma kernel.  Stirling's expansion of that block,
            #   kappa^kappa e^{-kappa}/Gamma(kappa) = sqrt(kappa/2 pi) e^{-1/(12 kappa)+...},
            # replaces it by Gamma(a + n/2, b + Delta), the same law the conjugate
            # PIG leaf has exactly, whose p_D contribution is
            # n (log A_k - digamma A_k) with A_k = a + n/2.  The relative error of
            # the Stirling factor is O(n/kappa); ``shape_pd="empirical"`` replaces
            # the whole term by the posterior deviance of retained draws.
            if self.shape_pd == "empirical":
                qD = qD + self._empirical_shape_pd(leaf, L, N, v, state, par)
            else:
                A_k = self.a + 0.5 * n_t
                qD = qD + n_t * (np.log(A_k) - digamma(A_k))
        elif self.kappa_mode == "common":
            # ONE fitted shape for the WHOLE TREE, not one per leaf.
            #
            # DEFECT-2 FIX.  ``Chain.current_dic`` sums ``qD`` over the leaves, so a
            # contribution written per leaf is counted L times.  The archived code
            # added 1.0 in every leaf here, which counted the single shared kappa
            # L times and inflated the DIC of an L-leaf tree by exactly 2(L-1).
            # Spreading the single parameter over the leaves makes the sum 1.
            # (PIGLeaf already did this for ``tau_mode="common"``, by dividing its
            # analytic term by L; the two common-shape models were inconsistent.)
            qD = qD + 1.0 / max(L, 1)
        elif self.shape_dic == "empirical_bayes":
            # frozen: a per-leaf moment plug-in, recomputed from each leaf's own
            # data at every sweep.  One fitted parameter per leaf, by convention.
            qD = qD + 1.0
        elif self.shape_dic != "zero":       # pragma: no cover
            raise ValueError(self.shape_dic)
        return D, qD, par

    def _empirical_shape_pd(self, leaf, L, N, v, state, par):
        """Posterior deviance contribution of the leaf-specific shape, from the
        retained draws in ``state["kappa_draws"]`` (n_draw x L) rather than from
        the Gamma/Stirling approximation.  Returns an array of length L:

            2 [ log f(y_A | lam-bar, kappa-bar) - E_kappa log f(y_A | lam-bar, kappa) ]

        with the frequency held at its posterior mean so that only the shape's
        contribution is measured, which is what the analytic term also does."""
        draws = state.get("kappa_draws")
        if draws is None:                                   # pragma: no cover
            raise ValueError("shape_pd='empirical' needs state['kappa_draws']")
        draws = np.atleast_2d(np.asarray(draws, dtype=float))
        mu = par["lam"][leaf] * v
        at_mean = np.bincount(leaf, weights=nb1_log_pmf(N, mu, par["kappa"][leaf]),
                              minlength=L)
        acc = np.zeros(L)
        for row in draws:
            acc += np.bincount(leaf, weights=nb1_log_pmf(N, mu, np.asarray(row)[leaf]),
                               minlength=L)
        return 2.0 * (at_mean - acc / len(draws))


@dataclass
class PIGLeaf:
    """Poisson-inverse Gaussian leaf.

    ``tau_mode`` selects the treatment of the inverse Gaussian shape:

      ``"conjugate"``  tau_t ~ Gamma(a, b) per leaf, integrated in closed form
                       (Theorems 4.1-4.2);
      ``"common"``     a single tau shared by all leaves (Proposition 5.2), so
                       its factor is partition invariant and drops out of the
                       tree search;
      ``"frozen"``     tau_t fixed at the node moment estimate, the treatment of
                       the thesis.

    ``exposure="rate"`` is PIG1 (z ~ IG(1, tau)); ``exposure="shape"`` is PIG2
    (z ~ IG(1, tau v)), Section 6.1.

    ``tau_update`` selects how the shape is refreshed in the conjugate and
    common modes:

      ``"gibbs"``     tau | z from its Gamma full conditional, then z | tau.  The
                      alternation is exact but slow at insurance frequencies: the
                      fraction of missing information for tau is 1 - mu^2/(tau(tau+1)),
                      about 99.6% at mu = 0.1, tau = 1 (Remark 4.1).
      ``"marginal"``  tau | N, lambda by a Metropolis step on log tau targeting the
                      marginal PIG likelihood (elementary, by the pmf recursion),
                      then z | N, lambda, tau.  The pair (tau, z) is then a draw from
                      p(tau | N, lambda) p(z | N, lambda, tau), so the joint posterior is
                      preserved (partially collapsed Gibbs, van Dyk & Park 2008), and the
                      mixing of tau no longer depends on mu.  The tree score is
                      unaffected, as it integrates tau out.
    """

    alpha: float = 1.0
    beta: float = 1.0
    a: float = 2.0                      # Remark 3.4: a > 1 keeps the predictive variance finite
    b: float = 1.0                      # prior mean a/b = 2 by default
    # Set b = a / tau_hat(root) when the chain starts.  Sensible on a large portfolio,
    # where the root moment estimate is reliable; NOT on a small one at insurance
    # frequencies, where that estimate is very noisy and the likelihood in tau is
    # flat towards infinity (information O(mu^2)), so a prior centred on a wild
    # estimate is not overridden.  Off by default; the data analysis turns it on.
    prior_mean_from_root: bool = False
    # See NB1Leaf.shape_dic.  Applies only to ``tau_mode="frozen"``.
    shape_dic: str = "empirical_bayes"
    tau_mode: str = "conjugate"
    exposure: str = "rate"
    moment_form: str = "corrected"
    tau_update: str = "marginal"
    mh_steps: int = 3
    name: str = ""
    needs_latents: bool = True

    def __post_init__(self):
        if not self.name:
            tag = {"conjugate": "conj", "common": "common", "frozen": "frozen"}[self.tau_mode]
            self.name = f"PIG{'1' if self.exposure == 'rate' else '2'}-{tag}"

    # -- sufficient statistics ---------------------------------------------
    def _stats(self, leaf, L, N, v, state):
        z = state["z"]
        # PIG1: z ~ IG(1, tau),   Q  = sum (z-1)^2 / z
        # PIG2: z ~ IG(1, tau v), Qv = sum v (z-1)^2 / z
        # In both cases prod_j sqrt(shape) contributes tau^(n/2): the exponent of
        # tau is half the *number* of observations, not half the exposure.
        qcontrib = (z - 1.0) ** 2 / z
        if self.exposure == "shape":
            qcontrib = qcontrib * v
        return dict(
            n=np.bincount(leaf, minlength=L).astype(float),
            S_N=np.bincount(leaf, weights=N.astype(float), minlength=L),
            S_zv=np.bincount(leaf, weights=z * v, minlength=L),
            Q=np.bincount(leaf, weights=qcontrib, minlength=L),
        )

    def init_state(self, N, v, rng):
        tau = root_dispersion(N, v, form=self.moment_form, lo=TAU_MIN, hi=TAU_MAX)
        if self.prior_mean_from_root and self.tau_mode in ("conjugate", "common"):
            # prior mean a/b of the shape set at the root (Remark 3.4); idempotent
            # across the restarts and target sizes of one fit, which share the data
            self.b = self.a / tau
        shape = tau * v if self.exposure == "shape" else np.full(len(N), tau)
        return {"z": rinvgauss(np.ones(len(N)), shape, rng)}

    # -- evidence -----------------------------------------------------------
    def _lam_block(self, S_N, S_zv):
        a, b = self.alpha, self.beta
        return a * np.log(b) - gammaln(a) + gammaln(a + S_N) - (a + S_N) * np.log(b + S_zv)

    def _tau_block_conj(self, n, Q):
        """log int_I tau^{a+n/2-1} e^{-(b+Q/2) tau} dtau  with the Gamma(a, b) prior
        truncated to I = [TAU_MIN, TAU_MAX], the same range the draws and the
        Metropolis steps target.  The untruncated Gamma integral times

            P{Gamma(a + n/2, b + Q/2) in I} / P{Gamma(a, b) in I}

        is exact; the first factor depends on the leaf through (n, Q), so it does
        not cancel from a tree move and is not a constant that may be dropped."""
        a, b = self.a, self.b
        n = np.atleast_1d(np.asarray(n, dtype=float)); Q = np.atleast_1d(np.asarray(Q, dtype=float))
        return (a * np.log(b) - gammaln(a)
                + _log_int_gamma_kernel(a + 0.5 * n, b + 0.5 * Q)
                - _log_gamma_mass(np.array([a]), np.array([b]))[0])

    def node_log_evidence(self, leaf, L, N, v, state):
        st = self._stats(leaf, L, N, v, state)
        out = self._lam_block(st["S_N"], st["S_zv"])
        if self.tau_mode == "conjugate":
            out = out + self._tau_block_conj(st["n"], st["Q"])
        elif self.tau_mode == "frozen":
            tau, _ = moment_dispersion(leaf, L, N, v, form=self.moment_form,
                                       lo=TAU_MIN, hi=TAU_MAX)
            out = out + 0.5 * st["n"] * np.log(tau) - 0.5 * tau * st["Q"]
        # "common": the tau factor depends only on the portfolio totals and so
        # is identical for every tree (Proposition 5.2); it is omitted here.
        return out

    def global_log_evidence(self, leaf, L, N, v, state):
        """The partition-invariant tau factor, needed only for ``tau_mode='common'``."""
        if self.tau_mode != "common":
            return 0.0
        st = self._stats(leaf, L, N, v, state)
        return float(self._tau_block_conj(st["n"].sum(), st["Q"].sum())[0])

    def const_log_evidence(self, N, v, state):
        z = state["z"]
        out = np.sum(N * np.log(v * z) - gammaln(N + 1.0) - 1.5 * np.log(z)
                     - 0.5 * np.log(2.0 * np.pi))
        if self.exposure == "shape":
            out = out + 0.5 * np.sum(np.log(v))
        return float(out)

    # -- Gibbs --------------------------------------------------------------
    def _draw_tau(self, st, leaf, L, N, v, rng):
        if self.tau_mode == "conjugate":
            tau = _gamma_in_range(self.a + 0.5 * st["n"], self.b + 0.5 * st["Q"], rng)
            undef = np.zeros(L, dtype=bool)
        elif self.tau_mode == "common":
            t = _gamma_in_range(self.a + 0.5 * st["n"].sum(), self.b + 0.5 * st["Q"].sum(), rng)
            tau = np.full(L, float(t))
            undef = np.zeros(L, dtype=bool)
        else:
            tau, undef = moment_dispersion(leaf, L, N, v, form=self.moment_form,
                                           lo=TAU_MIN, hi=TAU_MAX)
        return tau, undef

    def _marginal_loglik_by_leaf(self, leaf, L, N, v, lam, tau):
        """sum_j log f_PIG(N_j | lam_t v_j, tau_t [v_j]) for every leaf t."""
        mu = lam[leaf] * v
        shape = tau[leaf] * v if self.exposure == "shape" else tau[leaf]
        lp = pig_log_pmf(N, mu, shape)
        return np.bincount(leaf, weights=lp, minlength=L)

    def _mh_tau(self, leaf, L, N, v, lam, tau0, rng):
        """Metropolis steps on log tau targeting p(tau | N, lam) = prior x marginal
        PIG likelihood, leaf by leaf (or for the single common tau)."""
        common = self.tau_mode == "common"
        a, b = self.a, self.b
        n_t = np.bincount(leaf, minlength=L).astype(float)
        mubar = np.bincount(leaf, weights=lam[leaf] * v, minlength=L) / np.maximum(n_t, 1.0)
        tau = np.asarray(tau0, dtype=float).copy()
        # proposal scale from the small-mu Fisher information of log tau plus the
        # prior curvature, 2.4/sqrt(curvature): the classical 1-d scaling
        def scale(t):
            curv = n_t * mubar**2 / (2.0 * t * (t + 1.0)) + b * t
            if common:
                curv = np.full(L, curv.sum())
            return 2.4 / np.sqrt(np.maximum(curv, 1e-12))
        def logpost(t):
            ll = self._marginal_loglik_by_leaf(leaf, L, N, v, lam, t)
            lprior = a * np.log(t) - b * t          # Gamma(a,b) density x Jacobian of log
            if common:
                return np.full(L, ll.sum() + lprior[0])
            return ll + lprior
        cur = logpost(tau)
        acc = np.zeros(L)
        n_out = 0
        for _ in range(max(1, int(self.mh_steps))):
            s_cur = scale(tau)
            if common:
                eps = np.full(L, rng.standard_normal())
            else:
                eps = rng.standard_normal(L)
            x_cur = np.log(tau)
            x_prop = x_cur + s_cur * eps
            prop = np.exp(x_prop)
            # The target is the prior truncated to [TAU_MIN, TAU_MAX] (a numerical
            # safeguard; the Gamma(a, b) prior has mass ~1e-4 outside it).  A proposal
            # outside the range is rejected, which is exact for that target; clipping
            # it to the boundary would put an atom there that the continuous Hastings
            # ratio below does not describe.  The target is only evaluated inside.
            inside = (prop >= TAU_MIN) & (prop <= TAU_MAX)
            safe = np.where(inside, prop, tau)
            new = logpost(safe)
            # The proposal scale depends on the current state, so the random walk
            # is not symmetric: include the Hastings ratio q(x_cur | x_prop) / q(x_prop | x_cur).
            s_prop = scale(safe)
            log_q_fwd = -np.log(s_cur) - 0.5 * ((x_prop - x_cur) / s_cur) ** 2
            log_q_rev = -np.log(s_prop) - 0.5 * ((x_cur - x_prop) / s_prop) ** 2
            u = np.log(rng.random(L)) if not common else np.full(L, np.log(rng.random()))
            log_ratio = np.where(inside, new - cur + log_q_rev - log_q_fwd, -np.inf)
            take = u < log_ratio
            tau = np.where(take, prop, tau)
            cur = np.where(take, new, cur)
            acc += take
            n_out += int((~inside).sum()) if not common else int(not inside[0])
        return tau, acc / max(1, int(self.mh_steps)), n_out

    def gibbs(self, leaf, L, N, v, state, rng):
        st = self._stats(leaf, L, N, v, state)
        lam = rng.gamma(self.alpha + st["S_N"], 1.0 / (self.beta + st["S_zv"]))
        tau, undef = self._draw_tau(st, leaf, L, N, v, rng)
        if self.tau_update == "marginal" and self.tau_mode in ("conjugate", "common"):
            # Metropolis moves on tau under p(tau | N, lam) with z integrated out,
            # followed (below) by a fresh draw of z given the new tau.  Each move is
            # a valid Metropolis step on the full augmented target, with the
            # z-part of the proposal drawn from its exact conditional, so the joint
            # posterior is preserved.  The walk must start from a tau that is
            # consistent with the current state: the conditional draw ``tau`` just
            # made is always such a value; the previous sweep's tau is one too
            # when the tree has not changed, because lambda | z does not depend on
            # tau (Proposition 3.1(ii)), and starting there mixes faster.  After an
            # accepted tree move the stored tau refers to other leaves and is stale.
            prev = state.get("tau")
            reuse = (prev is not None and len(prev) == L
                     and not state.get("tree_changed", True))
            start = prev if reuse else tau
            tau, acc, n_out = self._mh_tau(leaf, L, N, v, lam, start, rng)
            state["tau_mh_accept"] = acc
            common = self.tau_mode == "common"
            n_prop = int(self.mh_steps) * (1 if common else L)
            n_acc = float(acc[0] if common else np.sum(acc)) * int(self.mh_steps)
            state["shape_mh"] = (n_prop, int(round(n_acc)), n_out)

        lam_i, tau_i = lam[leaf], tau[leaf]
        if self.exposure == "rate":
            A = 2.0 * lam_i * v + tau_i
            B = tau_i
        else:  # exposure in the mixing shape: z ~ IG(1, tau v)
            A = (2.0 * lam_i + tau_i) * v
            B = tau_i * v
        state["z"] = rgig(N - 0.5, A, B, rng)
        state["lam"] = lam
        state["tau"] = tau
        state["tau_undefined"] = undef
        return state

    def posterior_means(self, leaf, L, N, v, state):
        return self._means_from_stats(self._stats(leaf, L, N, v, state), leaf, L, N, v)

    def _means_from_stats(self, st, leaf, L, N, v):
        lam = (self.alpha + st["S_N"]) / (self.beta + st["S_zv"])
        if self.tau_mode == "conjugate":
            # the mean of the shape posterior under the prior truncated to
            # [TAU_MIN, TAU_MAX], the same law the draws and the evidence use
            tau = _trunc_gamma_mean(self.a + 0.5 * st["n"], self.b + 0.5 * st["Q"])
            undef = np.zeros(L, dtype=bool)
        elif self.tau_mode == "common":
            t = _trunc_gamma_mean(self.a + 0.5 * st["n"].sum(), self.b + 0.5 * st["Q"].sum())[0]
            tau = np.full(L, t)
            undef = np.zeros(L, dtype=bool)
        else:
            tau, undef = moment_dispersion(leaf, L, N, v, form=self.moment_form,
                                           lo=TAU_MIN, hi=TAU_MAX)
        return {"lam": lam, "tau": tau, "tau_undefined": undef}

    def log_pmf(self, N, v, par, idx):
        lam, tau = par["lam"][idx], par["tau"][idx]
        if self.exposure == "rate":
            return pig_log_pmf(N, lam * v, tau)
        return pig_log_pmf(N, lam * v, tau * v)

    def dic(self, leaf, L, N, v, state):
        st = self._stats(leaf, L, N, v, state)
        par = self._means_from_stats(st, leaf, L, N, v)
        lp = self.log_pmf(N, v, par, leaf)
        D = -2.0 * np.bincount(leaf, weights=lp, minlength=L)
        A_lam = self.alpha + st["S_N"]
        qD = 2.0 * st["S_N"] * (np.log(A_lam) - digamma(A_lam))
        if self.tau_mode == "conjugate":
            A_tau = self.a + 0.5 * st["n"]
            qD = qD + st["n"] * (np.log(A_tau) - digamma(A_tau))
        elif self.tau_mode == "common":
            # one shared shape: divided by L so that the sum over leaves counts it once
            A_tau = self.a + 0.5 * st["n"].sum()
            qD = qD + (st["n"].sum() * (np.log(A_tau) - digamma(A_tau))) / max(L, 1)
        elif self.shape_dic == "empirical_bayes":
            qD = qD + 1.0            # frozen: one per-leaf plug-in per leaf
        elif self.shape_dic != "zero":       # pragma: no cover
            raise ValueError(self.shape_dic)
        return D, qD, par


def nb2_log_pmf(N, lam, kappa, v):
    """log NB2 pmf: mean lam*v, variance lam*v(1 + lam/kappa), exposure in the shape."""
    N = np.asarray(N, dtype=float)
    kv = kappa * v
    return (
        gammaln(N + kv)
        - gammaln(kv)
        - gammaln(N + 1.0)
        + kv * (np.log(kappa) - np.log(kappa + lam))
        + N * (np.log(lam) - np.log(kappa + lam))
    )


@dataclass
class NB2Leaf:
    """Negative binomial leaf with exposure in the mixing shape (Section 6.1's
    negative binomial counterpart): N | xi ~ Poisson(lam v xi), xi ~ Gamma(kappa v,
    kappa v), so Var(N) = lam v (1 + lam/kappa) and the dispersion index does not
    depend on exposure.  Dispersion frozen at the node moment estimate, which for
    this parameterisation needs no exposure correction."""

    alpha: float = 1.0
    beta: float = 1.0
    # See NB1Leaf.shape_dic.  NB2's dispersion is always a per-leaf moment plug-in.
    shape_dic: str = "empirical_bayes"
    name: str = "NB2"
    needs_latents: bool = True

    def init_state(self, N, v, rng):
        kap = root_dispersion(N, v, form="nb2")
        return {"xi": np.maximum(rng.gamma(kap, 1.0 / kap, size=len(N)), 1e-12)}

    def _kappa(self, leaf, L, N, v):
        return moment_dispersion(leaf, L, N, v, form="nb2")

    def node_log_evidence(self, leaf, L, N, v, state):
        xi = state["xi"]
        kap, _ = self._kappa(leaf, L, N, v)
        kv = kap[leaf] * v
        S_N = np.bincount(leaf, weights=N.astype(float), minlength=L)
        S_xiv = np.bincount(leaf, weights=xi * v, minlength=L)
        a, b = self.alpha, self.beta
        lam_block = (
            a * np.log(b) - gammaln(a) + gammaln(a + S_N) - (a + S_N) * np.log(b + S_xiv)
        )
        # sum_j [ kv log(kv) - lgamma(kv) + kv log(xi) - kv xi ]
        contrib = kv * np.log(kv) - gammaln(kv) + kv * np.log(xi) - kv * xi
        kap_block = np.bincount(leaf, weights=contrib, minlength=L)
        return lam_block + kap_block

    def const_log_evidence(self, N, v, state):
        xi = state["xi"]
        return float(np.sum(N * np.log(v) - gammaln(N + 1.0) + (N - 1.0) * np.log(xi)))

    def gibbs(self, leaf, L, N, v, state, rng):
        kap, undef = self._kappa(leaf, L, N, v)
        xi = state["xi"]
        S_N = np.bincount(leaf, weights=N.astype(float), minlength=L)
        S_xiv = np.bincount(leaf, weights=xi * v, minlength=L)
        lam = rng.gamma(self.alpha + S_N, 1.0 / (self.beta + S_xiv))
        kv = kap[leaf] * v
        state["xi"] = rng.gamma(kv + N, 1.0 / (kv + lam[leaf] * v))
        state["lam"] = lam
        state["kappa"] = kap
        state["kappa_undefined"] = undef
        return state

    def posterior_means(self, leaf, L, N, v, state):
        xi = state["xi"]
        kap, undef = self._kappa(leaf, L, N, v)
        S_N = np.bincount(leaf, weights=N.astype(float), minlength=L)
        S_xiv = np.bincount(leaf, weights=xi * v, minlength=L)
        return {"lam": (self.alpha + S_N) / (self.beta + S_xiv),
                "kappa": kap, "kappa_undefined": undef}

    def log_pmf(self, N, v, par, idx):
        return nb2_log_pmf(N, par["lam"][idx], par["kappa"][idx], v)

    def dic(self, leaf, L, N, v, state):
        par = self.posterior_means(leaf, L, N, v, state)
        lp = self.log_pmf(N, v, par, leaf)
        D = -2.0 * np.bincount(leaf, weights=lp, minlength=L)
        S_N = np.bincount(leaf, weights=N.astype(float), minlength=L)
        A = self.alpha + S_N
        qD = 2.0 * S_N * (np.log(A) - digamma(A))
        if self.shape_dic == "empirical_bayes":
            qD = qD + 1.0            # frozen per-leaf plug-in: one per leaf
        elif self.shape_dic != "zero":       # pragma: no cover
            raise ValueError(self.shape_dic)
        return D, qD, par
