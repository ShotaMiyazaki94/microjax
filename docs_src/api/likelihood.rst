Flux fitting and likelihoods
============================

For :math:`F = F_s A + F_b`, ``linear_chi2(A, flux, sigma)`` fits the
source and blend fluxes and returns ``(Fs, Fs_err, Fb, Fb_err, chi2)``.
Pass the flux **standard deviations** as the third argument (``err``).

.. autofunction:: microjax.likelihood.linear_chi2

Marginal likelihoods
--------------------

Both functions integrate over :math:`F_s` and :math:`F_b` under Gaussian
priors. The design matrix is ``M = jnp.column_stack((A, jnp.ones_like(A)))``.
For independent errors, pass the flux **variances** ``sigma**2`` to
``nll_ulens``. For correlated errors, pass the covariance matrix ``C`` to
``nll_ulens_general``. See :doc:`../inference` for an example.

.. autofunction:: microjax.likelihood.nll_ulens

.. autofunction:: microjax.likelihood.nll_ulens_general
