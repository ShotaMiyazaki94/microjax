"""Likelihood and simple linear fits for microlensing photometry.

This module provides small, JAX-friendly utilities to compute weighted linear
least-squares fits and negative log-likelihoods (NLL) under Gaussian models.
Two NLL variants are implemented:

- ``nll_ulens``: fast path with diagonal observational noise and diagonal
  Gaussian priors on source and blend fluxes.
- ``nll_ulens_general``: full-rank observational covariance and arbitrary
  Gaussian priors (mean and covariance).

All routines operate on ``jnp.ndarray`` inputs and are differentiable, making
them suitable for gradient-based optimization or inference.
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

    Pass one-dimensional arrays of equal length for ``x``, ``y`` and the
    standard deviations ``err``. For equal weights use ``jnp.ones_like(y)``.
    The current implementation requires an explicit array for ``err``
    even when the uncertainty is constant. Nonpositive entries receive
    unit weight.

    Returns ``(b, be, a, ae, chi2)``, giving the slope and its standard
    error, the intercept and its standard error, and the minimum chi-square.
    """
    wt = jnp.where(err > 0, 1.0 / (err ** 2), 1.0)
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
    """Marginal negative log likelihood for independent Gaussian errors.

    For ``n`` observations, pass the flux vector, the ``(n, 2)`` design matrix
    ``M`` and the vector of observational variances ``sigma2_obs``. The source
    and blend fluxes have independent, zero-mean Gaussian priors with
    variances ``sigma2_fs`` and ``sigma2_fb``.

    The result includes the determinant term and omits the constant
    ``n/2 * log(2*pi)``.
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
    """Marginal negative log likelihood with a full covariance matrix.

    As in :func:`nll_ulens`, ``M`` has one row per observation and two
    columns for source and blend flux. Pass the observational covariance
    ``C`` with shape ``(n, n)``, the prior mean ``mu`` with shape ``(2,)``
    and the prior covariance ``Lambda`` with shape ``(2, 2)``. Both covariance
    matrices must be symmetric positive definite. The same additive
    constant is omitted.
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
