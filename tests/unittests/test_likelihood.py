"""Check weighted flux fits for shared, individual and omitted measurement errors."""

import jax
import jax.numpy as jnp
import numpy as np

from microjax.likelihood import linear_chi2


def test_linear_chi2_constant_uncertainty():
    x = jnp.array([1.0, 2.0, 3.0])
    y = 2 * x + 1
    np.testing.assert_allclose(linear_chi2(x, y), linear_chi2(x, y, jnp.ones_like(x)))
    expected = (2, 0.5 / np.sqrt(2), 1, 0.5 * np.sqrt(7 / 3), 0)
    np.testing.assert_allclose(jax.jit(linear_chi2)(x, y, 0.5), expected)


def test_linear_chi2_nonpositive_uncertainties_have_unit_weight():
    x = jnp.array([-1.0, 0.0, 1.0])
    y = jnp.array([1.0, 4.0, 3.0])
    err = jnp.array([0.0, 0.5, -2.0])
    expected = (1, 1 / np.sqrt(2), 10 / 3, 1 / np.sqrt(6), 16 / 3)
    np.testing.assert_allclose(linear_chi2(x, y, err), expected)
