Flux fitting and likelihoods
============================

For :math:`F = F_s A + F_b`, ``linear_chi2(A, flux, sigma)`` returns
``(Fs, Fs_err, Fb, Fb_err, chi2)``. Pass **standard deviations** to this fit.

.. autofunction:: microjax.likelihood.linear_chi2

Marginal likelihoods
--------------------

Both functions integrate over :math:`F_s` and :math:`F_b` under Gaussian
priors. Use ``M = jnp.column_stack((A, jnp.ones_like(A)))`` and pass
**variances** or a covariance matrix. See :doc:`../inference` for an example.

.. autofunction:: microjax.likelihood.nll_ulens

.. autofunction:: microjax.likelihood.nll_ulens_general
