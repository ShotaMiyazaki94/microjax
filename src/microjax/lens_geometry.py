"""Shared lens geometry and coordinate transforms.

Public source coordinates use the centre of mass of lenses 1 and 2.
Adding a third lens leaves this origin fixed. Subtract ``shifted`` to
work in the midpoint frame, where the first two lenses lie at ±a.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp


class BinaryGeometry(NamedTuple):
    """Half-separation, mass fraction at +a and midpoint in public coordinates."""

    a: jnp.ndarray
    e1: jnp.ndarray
    shifted: jnp.ndarray


def binary_geometry(s: float, q: float) -> BinaryGeometry:
    """Return the half-separation, secondary mass fraction and midpoint offset.

    For ``q = m2/m1`` the primary lies at ``-s*q/(1+q)`` and the secondary
    at ``s/(1+q)`` in the centre-of-mass frame. Subtract ``shifted`` to put
    the two lenses at ``-a`` and ``+a``.
    """
    a = 0.5 * s
    return BinaryGeometry(a, q / (1.0 + q), a * (1.0 - q) / (1.0 + q))


class TripleLensGeometry(NamedTuple):
    """Mass fractions, third-lens position and offsets for the two centres of mass."""

    a: jnp.ndarray
    e1: jnp.ndarray
    e2: jnp.ndarray
    e3: jnp.ndarray
    r3_complex: jnp.ndarray
    shifted: jnp.ndarray
    total_shifted: jnp.ndarray


def triple_lens_geometry(
    s: float,
    q: float,
    q3: float,
    r3: float,
    psi: float,
) -> TripleLensGeometry:
    """Convert ``s``, ``q = m2/m1`` and ``q3 = m3/m1`` to triple-lens geometry.

    In the midpoint frame, the primary at ``-a`` has fraction ``e2``, the
    secondary at ``+a`` has ``e1``, and the third lens at ``r3 * exp(1j*psi)``
    has ``e3``. The angle ``psi`` is in radians.

    The midpoint is at ``shifted`` relative to the binary centre of mass
    and at ``total_shifted`` relative to the three-body centre of mass.
    """

    total_mass = 1.0 + q + q3
    binary = binary_geometry(s, q)
    a = binary.a
    e1 = q / total_mass
    e2 = 1.0 / total_mass
    e3 = q3 / total_mass
    r3_complex = r3 * jnp.exp(1j * psi)
    total_center_of_mass_midpoint = -a * e2 + a * e1 + e3 * r3_complex
    total_shifted = -total_center_of_mass_midpoint
    return TripleLensGeometry(
        a, e1, e2, e3, r3_complex, binary.shifted, total_shifted
    )
