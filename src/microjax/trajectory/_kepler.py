"""Kepler's equation for the Earth, binary lens and binary source."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

Array = jnp.ndarray


def solve_kepler_newton(M: float | Array, ecc: float | Array, *, n_iter: int = 5) -> Array:
    """Solve ``E - ecc * sin(E) = M`` for the unwrapped eccentric anomaly.

    Give mean anomaly ``M`` in radians and ``0 <= ecc < 1``. The inputs broadcast.
    The iteration count is static under JIT. Derivatives follow the implicit
    equation and assume that Newton's method has converged.
    """
    dtype = jnp.result_type(M, ecc, float)
    M = jnp.asarray(M, dtype)
    # A fixed circular source needs no solve. Traced eccentricities still
    # use the implicit derivative, including when a fit passes through zero.
    if isinstance(ecc, (float, int)) and ecc == 0:
        return M
    turns = 2 * jnp.pi * jnp.round(M / (2 * jnp.pi))
    # Keep both the solve and its derivative on the same turn.
    return _solve(M - turns, jnp.asarray(ecc, dtype), n_iter) + turns


def _slope(E, ecc):
    """Evaluate ``1 - ecc * cos(E)`` without cancellation near periapsis."""
    return (1 - ecc) + 2 * ecc * jnp.sin(E / 2) ** 2


@partial(jax.custom_jvp, nondiff_argnums=(2,))
def _solve(M, ecc, n_iter):
    """Solve for the principal eccentric anomaly on [-π, π]."""
    # Near periapsis M ≈ (1 - e) E + e E³/6. Start on the smaller of
    # the linear and nearly parabolic scales, even as e approaches one.
    magnitude = jnp.minimum(jnp.abs(M) / (1 - ecc), jnp.cbrt(6 * jnp.abs(M)))
    E = jnp.copysign(magnitude, M)

    for _ in range(n_iter):
        # For small E, compute E - sin(E) directly through order E¹¹.
        z = E * E
        tail = E * z / 6 * (1 - z / 20 * (1 - z / 42 * (1 - z / 72 * (1 - z / 110))))
        mean = jnp.where(jnp.abs(E) < 0.2, (1 - ecc) * E + ecc * tail, E - ecc * jnp.sin(E))
        E = E - (mean - M) / _slope(E, ecc)
    return E


@_solve.defjvp
def _solve_jvp(n_iter, primals, tangents):
    """Differentiate Kepler's equation at its root, including at M = 0."""
    M, ecc = primals
    dM, de = tangents
    E = _solve(M, ecc, n_iter)
    return E, (dM + jnp.sin(E) * de) / _slope(E, ecc)
