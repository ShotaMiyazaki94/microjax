"""Shared lens geometry and coordinate transforms.

Public source coordinates use the centre of mass of lenses 1 and 2.
Adding a third lens leaves this origin fixed. Subtract ``shifted`` to
work in the midpoint frame, where the first two lenses lie at ±a.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp


class LightCurveGeometry(NamedTuple):
    """Source track and lens snapshot in the fixed axes of the reference epoch.

    The complex array ``source`` follows the observation times. The positions
    ``lenses`` and the rows of ``critical`` and ``caustics`` describe the lens
    at one ``epoch``. The origin is the centre of mass of lenses 1 and 2.
    All coordinates use the Einstein radius of the total mass.
    """

    source: jnp.ndarray
    lenses: jnp.ndarray
    critical: jnp.ndarray
    caustics: jnp.ndarray
    epoch: float

    def plot(self, ax, *, color="#942942"):
        """Draw the caustics, source track and lens positions on Matplotlib axes."""
        ax.plot(self.caustics.real.T, self.caustics.imag.T, color="#24374a", lw=1.2)
        marker = "o" if self.source.size == 1 else None
        ax.plot(self.source.real, self.source.imag, color=color, lw=1.6, marker=marker)
        ax.plot(self.lenses.real, self.lenses.imag, "x", color="#24374a", ms=5)
        ax.set_aspect("equal")
        return ax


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

    @property
    def midpoint_params(self):
        """Return the lens-equation inputs for images relative to the binary midpoint."""
        return dict(a=self.a, e1=self.e1, e2=self.e2, r3_complex=self.r3_complex)


def third_lens_from_midpoint(s, r3, psi_old):
    """Convert a saved midpoint distance and angle to ``(s3, psi)`` from lens 1.

    Both angles are in radians. The midpoint lies ``s / 2`` along the
    positive real axis from lens 1. Only the third-lens coordinates change.
    The inputs may be scalars or arrays of posterior samples.
    """
    d13 = 0.5 * s + r3 * jnp.exp(1j * psi_old)
    return jnp.abs(d13), jnp.angle(d13)


def triple_lens_geometry(
    s: float,
    q: float,
    q3: float,
    s3: float,
    psi: float,
) -> TripleLensGeometry:
    """Convert ``s``, ``q = m2/m1`` and ``q3 = m3/m1`` to triple-lens geometry.

    Measure ``s3`` from lens 1 to lens 3 and ``psi`` counterclockwise from
    the lens 1 to lens 2 direction in radians. In the midpoint frame,
    lens 1 is at ``-a``, so lens 3 is at ``r3_complex = -a + s3 * exp(1j*psi)``.
    The mass fractions of lenses 1, 2 and 3 are ``e2``, ``e1`` and ``e3``.

    The midpoint is at ``shifted`` relative to the binary centre of mass
    and at ``total_shifted`` relative to the three-body centre of mass.
    """

    total_mass = 1.0 + q + q3
    binary = binary_geometry(s, q)
    a = binary.a
    e1 = q / total_mass
    e2 = 1.0 / total_mass
    e3 = q3 / total_mass
    r3_complex = s3 * jnp.exp(1j * psi) - a
    total_center_of_mass_midpoint = -a * e2 + a * e1 + e3 * r3_complex
    total_shifted = -total_center_of_mass_midpoint
    return TripleLensGeometry(
        a, e1, e2, e3, r3_complex, binary.shifted, total_shifted
    )
