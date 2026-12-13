"""Kepler's equation for the Earth and binary-lens orbits.

Both models use a fixed number of Newton steps. Each chooses a starting
anomaly and an iteration count appropriate to its orbit.
"""

from __future__ import annotations

import jax.numpy as jnp

Array = jnp.ndarray


def solve_kepler_newton(
    M: float | Array,
    ecc: float | Array,
    *,
    n_iter: int = 10,
    init: str = "m_plus_esinm",
) -> Array:
    """Solve ``M = E - ecc * sin(E)`` for the eccentric anomaly ``E``.

    Pass the mean anomaly ``M`` in radians and eccentricity ``0 <= ecc < 1``.
    The result is in radians with the broadcast shape of ``M`` and ``ecc``.
    Newton's method takes ``n_iter`` steps from ``M + ecc * sin(M)`` by default.
    With ``init="parallax_empirical"`` it starts at
    ``M + 0.85 * ecc * sign(sin(M))``.
    """
    M = jnp.asarray(M)
    ecc = jnp.asarray(ecc, dtype=M.dtype)

    if init == "m_plus_esinm":
        E = M + ecc * jnp.sin(M)
    elif init == "parallax_empirical":
        E = M + jnp.sign(jnp.sin(M)) * 0.85 * ecc
    else:
        raise ValueError(
            "Unsupported init strategy. Use 'm_plus_esinm' or 'parallax_empirical'."
        )

    for _ in range(n_iter):
        f = E - ecc * jnp.sin(E) - M
        fp = 1.0 - ecc * jnp.cos(E)
        E = E - f / fp

    return E
