"""Check that point matching gives a permutation even when distances tie."""

import jax
import jax.numpy as jnp
import numpy as np

from microjax.utils import match_points


def test_match_points_restores_order():
    a = jnp.array([0j, 1j, -1j])
    b = jnp.array([1j, -1j, 0j])
    np.testing.assert_array_equal(b[match_points(a, b)], a)


def test_match_points_resolves_ties_without_reusing_points():
    a = jnp.array([0j, 0j, 1j])
    b = jnp.array([2j, 1j, -1j])
    np.testing.assert_array_equal(jax.jit(match_points)(a, b), [1, 2, 0])
