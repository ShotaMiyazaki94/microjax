"""Fit or marginalize the source and blend fluxes in a microlensing light curve.

For a fixed magnification curve ``A``, the model ``F = Fs*A + Fb`` is linear
in the two fluxes. ``linear_chi2`` fits them directly. The likelihood
functions integrate over their Gaussian priors, allowing independent or
correlated photometric errors.
"""

__all__ = [
    "linear_chi2",
    "nll_ulens",
    "nll_ulens_general",
]

from typing import Tuple, Union

import jax.numpy as jnp
from jax.scipy.linalg import cho_solve, solve

# Consistent array alias used across modules
Array = jnp.ndarray

def linear_chi2(x: Array, y: Array, err: Union[float, Array] = 0.0) -> Tuple[float, float, float, float, float]:
    """Fit ``y = b*x + a`` by weighted least squares.

    Pass equal-length one-dimensional arrays. For microlensing photometry,
    ``x`` is the magnification, ``y`` the measured flux, ``b`` the source flux
    and ``a`` the blend flux. The fit needs at least two distinct ``x`` values.

    Use one standard deviation ``err`` for all observations or one per point.
    Omitted or nonpositive uncertainties give unit weight. The result
    ``(b, be, a, ae, chi2)`` gives both estimates with their standard errors
    and the minimum chi-square. The errors use the supplied weights without
    rescaling by the reduced chi-square.
    """
    err = jnp.broadcast_to(err, x.shape)
    wt = 1.0 / jnp.where(err > 0, err, 1.0) ** 2
    sumw = jnp.sum(wt)
    sumx = jnp.sum(wt * x)
    sumy = jnp.sum(wt * y)
    sumxx = jnp.sum(wt * x * x)
    sumxy = jnp.sum(wt * x * y)
    det = sumw * sumxx - sumx * sumx

    a = (sumxx * sumy - sumx * sumxy) / det
    b = (sumw * sumxy - sumx * sumy) / det

    residual = y - a - b * x
    chi2 = jnp.sum(wt * residual ** 2)
    ae = jnp.sqrt(sumxx / det)
    be = jnp.sqrt(sumw / det)
    return b, be, a, ae, chi2


def nll_ulens(
    flux: Array,
    M: Array,
    sigma2_obs: Array,
    sigma2_fs: float,
    sigma2_fb: float,
) -> float:
    """Integrate out the source and blend fluxes for independent Gaussian errors.

    Pass ``flux`` and its variances ``sigma2_obs`` as vectors of length ``n``.
    Row ``i`` of the ``(n, 2)`` design matrix ``M`` is ``[A[i], 1]``.
    The source and blend fluxes have independent, zero-mean Gaussian priors
    with variances ``sigma2_fs`` and ``sigma2_fb``. All variances must be positive.

    Return the scalar negative log likelihood including the log determinant
    and omitting the constant ``n/2 * log(2*pi)``.
    """
    prior_variance = jnp.array([sigma2_fs, sigma2_fb])
    precision = M.T @ (M / sigma2_obs[:, None]) + jnp.diag(1 / prior_variance)
    cholesky = jnp.linalg.cholesky(precision)
    mean = cho_solve((cholesky, True), M.T @ (flux / sigma2_obs))

    # This avoids subtracting two large quadratic forms for a nearly flat model.
    residual = flux - M @ mean
    mahalanobis = jnp.sum(residual**2 / sigma2_obs) + jnp.sum(mean**2 / prior_variance)
    logdet = (
        jnp.log(sigma2_obs).sum()
        + jnp.log(prior_variance).sum()
        + 2 * jnp.log(jnp.diag(cholesky)).sum()
    )
    return 0.5 * (mahalanobis + logdet)


def nll_ulens_general(
    flux: Array,
    M: Array,
    C: Array,
    mu: Array,
    Lambda: Array,
) -> float:
    """Marginalize source and blend fluxes with correlated noise or priors.

    For ``n`` flux measurements, use the design matrix ``M`` of :func:`nll_ulens`
    and an ``(n, n)`` observational covariance ``C``. Give the prior mean ``mu``
    and covariance ``Lambda`` in source, blend order with shapes ``(2,)`` and
    ``(2, 2)``. Both covariance matrices must be symmetric positive definite.

    The marginal flux distribution has mean ``M @ mu`` and covariance
    ``C + M @ Lambda @ M.T``. Return its negative log likelihood with the
    constant ``n/2 * log(2*pi)`` omitted.
    """
    # Inverse of prior covariance
    Lambda_inv = jnp.linalg.inv(Lambda)            # shape (2, 2)

    # Solve C⁻¹ @ M efficiently
    Cinv_M = solve(C, M)                            # shape (n, 2)
    Mt_Cinv_M = M.T @ Cinv_M                        # shape (2, 2)

    # Posterior precision matrix
    A = Lambda_inv + Mt_Cinv_M                      # shape (2, 2)

    # Residual vector r = flux - M @ mu
    r = flux - M @ mu                               # shape (n,)

    # Solve C⁻¹ @ r efficiently
    Cinv_r = solve(C, r)                            # shape (n,)
    Mt_Cinv_r = M.T @ Cinv_r                        # shape (2,)

    # Posterior mean (optional, not returned but used for Mahalanobis term)
    posterior_mean = jnp.linalg.solve(A, Mt_Cinv_r) # shape (2,)

    # Mahalanobis term
    mahal_term = jnp.dot(r, Cinv_r) - Mt_Cinv_r @ posterior_mean

    # Log-determinant terms
    _, logdet_C = jnp.linalg.slogdet(C)
    _, logdet_Lambda = jnp.linalg.slogdet(Lambda)
    _, logdet_A = jnp.linalg.slogdet(A)

    # Final negative log-likelihood
    nll = 0.5 * (mahal_term + logdet_C + logdet_Lambda + logdet_A)
    return nll
