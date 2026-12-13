"""Check eccentric anomalies and their derivatives for lens and source orbits."""

import jax
import numpy as np
import pytest

from microjax.trajectory._kepler import solve_kepler_newton


@pytest.mark.parametrize("dtype, tol", [(np.float32, 5e-6), (np.float64, 2e-14)])
def test_kepler_recovers_unwrapped_anomalies(dtype, tol):
    # Generate M from known E, covering both sides of periapsis and several turns.
    E = np.array([-18.1, -np.pi, -0.3, 0.0, 0.3, 1.5, np.pi, 13.5], dtype=dtype)
    ecc = np.array([0.0, 0.0167, 0.8, 0.999, 0.999999], dtype=dtype)[:, None]
    M = E - ecc * np.sin(E)
    actual = jax.jit(solve_kepler_newton)(M, ecc)
    assert actual.dtype == dtype
    np.testing.assert_allclose(actual, np.broadcast_to(E, M.shape), rtol=0, atol=tol)


def test_kepler_high_eccentricity_and_implicit_derivatives():
    # Starting Newton at M + e sin(M) used to miss this root by 0.125 rad.
    M, ecc = 0.04, 0.999
    E = 0.6224202126474282  # Root computed with 50 decimal digits.
    np.testing.assert_allclose(solve_kepler_newton(M, ecc), E, rtol=0, atol=1e-15)
    expected = np.array([1.0, np.sin(E)]) / (1.0 - ecc * np.cos(E))
    for jac in (jax.jacfwd, jax.jacrev):
        actual = jac(solve_kepler_newton, argnums=(0, 1))(M, ecc)
        np.testing.assert_allclose(actual, expected, rtol=1e-14)


@pytest.mark.parametrize("dtype, tol", [(np.float32, 5e-7), (np.float64, 2e-15)])
def test_kepler_near_parabolic_periapsis(dtype, tol):
    ecc = np.nextafter(dtype(1), dtype(0))
    # At this scale the linear and cubic terms contribute equally. Higher
    # powers are below the precision of the respective floating-point type.
    E = np.array([0.0, np.sqrt(6 * (1 - ecc))], dtype=dtype)
    M = (1 - ecc) * E + ecc * E**3 / 6
    actual, derivative = jax.jvp(lambda m: solve_kepler_newton(m, ecc), (M,), (np.ones_like(M),))
    np.testing.assert_allclose(actual, E, rtol=tol)
    np.testing.assert_allclose(derivative, 1 / (1 - ecc + ecc * E**2 / 2), rtol=tol)

    # At the next periapsis the anomaly is 2π, independent of eccentricity.
    assert jax.grad(solve_kepler_newton, argnums=1)(dtype(2 * np.pi), ecc) == 0
