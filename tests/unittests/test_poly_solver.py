"""Check polynomial roots and implicit derivatives for the general and fixed-step solvers."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from microjax.poly_solver import (
    poly_roots,
    poly_roots_self_inversive_fixed,
    poly_roots_self_inversive_robust_fixed,
)


@pytest.mark.parametrize(
    "coeffs, expected",
    [([1, 1, -2], [-2, 1]), ([1, -6, 11, -6], [1, 2, 3])],
    ids=["quadratic", "cubic"],
)
def test_poly_roots(coeffs, expected):
    roots = poly_roots(jnp.asarray([coeffs], dtype=jnp.complex128))[0]
    np.testing.assert_allclose(np.sort_complex(roots), expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize("solver", [poly_roots_self_inversive_fixed, poly_roots_self_inversive_robust_fixed])
def test_fixed_self_inversive_roots_and_implicit_jvp(solver):
    expected = np.asarray(
        [
            np.exp(0.3j),
            np.exp(-0.8j),
            2.0 * np.exp(0.5j),
            0.5 * np.exp(0.5j),
            3.0 * np.exp(-1.0j),
            (1.0 / 3.0) * np.exp(-1.0j),
        ]
    )
    coeffs = jnp.asarray(np.poly(expected), dtype=jnp.complex128)
    roots = solver(coeffs[None, :])[0]
    relative_residual = jnp.abs(jnp.polyval(coeffs, roots)) / jnp.maximum(
        jnp.polyval(jnp.abs(coeffs), jnp.abs(roots)),
        jnp.finfo(jnp.float64).tiny,
    )
    assert float(jnp.max(relative_residual)) < 1e-12

    tangent = jnp.asarray(
        [0.2 - 0.1j, -0.3 + 0.4j, 0.1j, 0.0, 0.0, 0.0, 0.0],
        dtype=jnp.complex128,
    )

    def root_sum(values):
        return jnp.sum(solver(values[None, :])[0])

    _, computed = jax.jvp(root_sum, (coeffs,), (tangent,))
    expected_tangent = -(
        tangent[1] * coeffs[0] - coeffs[1] * tangent[0]
    ) / coeffs[0] ** 2
    assert jnp.allclose(computed, expected_tangent, rtol=1e-10, atol=1e-10)


def test_fixed_self_inversive_solver_supports_degree_eight():
    expected = np.asarray(
        [
            np.exp(0.2j),
            np.exp(-0.7j),
            np.exp(1.4j),
            np.exp(-2.2j),
            2.0 * np.exp(0.4j),
            0.5 * np.exp(0.4j),
            3.0 * np.exp(-1.0j),
            (1.0 / 3.0) * np.exp(-1.0j),
        ]
    )
    coefficients = jnp.asarray(
        np.poly(expected), dtype=jnp.complex128
    )
    roots = poly_roots_self_inversive_fixed(coefficients[None, :])[0]
    relative_residual = jnp.abs(jnp.polyval(coefficients, roots)) / jnp.maximum(
        jnp.polyval(jnp.abs(coefficients), jnp.abs(roots)),
        jnp.finfo(jnp.float64).tiny,
    )
    assert float(jnp.max(relative_residual)) < 1e-12
