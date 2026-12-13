# This file is a modified and extended version of code from the `caustics` package:
#   https://github.com/fbartolic/caustics
# Originally developed by Fran Bartolic under the MIT License.
#
# modifications and extensions have been made by Shota Miyazaki for the `microjax` project.
#
# SPDX-FileCopyrightText: 2022 Fran Bartolic
# SPDX-FileCopyrightText: 2025 Shota Miyazaki
# SPDX-License-Identifier: MIT

"""Point-source magnification, critical curves and caustics.

``mag_point_source`` and ``critical_and_caustic_curves`` use the centre
of mass of lenses 1 and 2 as the origin. The lower-level mappings
``lens_eq`` and ``lens_eq_det_jac`` use their midpoint. Coordinates are
complex numbers in units of the total angular Einstein radius.

Adapted from Fran Bartolic's ``caustics`` under the MIT License.
"""

__all__ = [
    "lens_eq",
    "lens_eq_det_jac",
    "critical_and_caustic_curves",
    "mag_point_source",
]

from functools import partial

import jax
import jax.numpy as jnp
from jax import jit, lax

from .coeffs import (
    _poly_coeffs_binary,
    _poly_coeffs_critical_binary,
    _poly_coeffs_critical_triple,
    _poly_coeffs_triple_CM,
)
from .lens_geometry import binary_geometry, triple_lens_geometry
from .poly_solver import poly_roots
from .utils import match_points


def _validate_nlenses(nlenses: int) -> None:
    """Validate the static lens-count argument before entering either model."""
    if nlenses not in (2, 3):
        raise ValueError("`nlenses` must be 2 or 3.")


@partial(jit, static_argnames=("nlenses",))
def lens_eq(z: jax.Array, nlenses: int = 2, **params) -> jax.Array:
    """Map complex image positions ``z`` to the source plane.

    For mass fractions ``m_j`` at ``z_j``, the lens equation is
    ``w = z - sum(m_j / conj(z - z_j))``.

    Use the midpoint of the first two lenses as the origin. For a binary,
    pass the half-separation ``a`` and the mass fraction ``e1`` at ``+a``.
    The primary at ``-a`` has the remaining mass.

    For ``nlenses=3``, supply the primary fraction ``e2`` explicitly.
    The third mass has fraction ``1-e1-e2`` and position ``r3 * exp(1j*psi)``
    with ``psi`` in radians. Distances use the total angular Einstein radius.

    The output has the shape of ``z``. For a proposed image of a source
    at ``w``, the magnitude of ``lens_eq(z, ...) - w`` measures its residual.
    """
    _validate_nlenses(nlenses)
    a, e1 = params["a"], params["e1"]
    zbar = jnp.conjugate(z)
    if nlenses == 2:
        return z - e1 / (zbar - a) - (1.0 - e1) / (zbar + a)

    e2 = params["e2"]
    r3 = params["r3"] * jnp.exp(1j * params["psi"])
    return (
        z
        - e1 / (zbar - a)
        - e2 / (zbar + a)
        - (1.0 - e1 - e2) / (zbar - jnp.conjugate(r3))
    )


@partial(jit, static_argnames=("nlenses",))
def lens_eq_det_jac(z: jax.Array, nlenses: int = 2, **params) -> jax.Array:
    """Return the signed Jacobian determinant of :func:`lens_eq` at ``z``.

    The arguments, coordinate frame and output shape match the lens mapping.
    The sign gives the image parity. Each physical image contributes
    ``1 / abs(detJ)`` to the point-source magnification. The determinant
    vanishes on a critical curve.
    """
    _validate_nlenses(nlenses)
    a, e1 = params["a"], params["e1"]
    zbar = jnp.conjugate(z)
    if nlenses == 2:
        shear = e1 / (zbar - a) ** 2 + (1.0 - e1) / (zbar + a) ** 2
    else:
        e2 = params["e2"]
        r3 = params["r3"] * jnp.exp(1j * params["psi"])
        shear = (
            e1 / (zbar - a) ** 2
            + e2 / (zbar + a) ** 2
            + (1.0 - e1 - e2) / (zbar - jnp.conjugate(r3)) ** 2
        )
    return 1.0 - jnp.abs(shear) ** 2


def _midpoint_parameters(nlenses, params):
    """Translate the public separation and mass ratios into lens-equation inputs.

    Return the lens geometry, including the midpoint offset ``shifted``,
    and keyword arguments for ``lens_eq`` in that frame.
    """
    _validate_nlenses(nlenses)
    s, q = params["s"], params["q"]
    if nlenses == 2:
        lens = binary_geometry(s, q)
        return lens, dict(a=lens.a, e1=lens.e1)

    r3, psi = params["r3"], params["psi"]
    lens = triple_lens_geometry(s, q, params["q3"], r3, psi)
    return lens, dict(a=lens.a, e1=lens.e1, e2=lens.e2, r3=r3, psi=psi)


@partial(jit, static_argnames=("npts", "nlenses"))
def critical_and_caustic_curves(
    npts: int = 200,
    nlenses: int = 2,
    **params,
):
    """Return the critical curves and their caustics for a binary or triple lens.

    Pass lens parameters as in :func:`mag_point_source`. The solver samples
    ``npts`` phases of the unit-modulus shear and matches roots at successive
    phases. Each image-plane point maps to the source-plane point at the
    same index.

    Both complex arrays use the centre of mass of lenses 1 and 2 and have
    shape ``(2 * nlenses, npts)``. Each row tracks one root over a phase
    cycle. A closed curve can span several rows.
    """
    lens, midpoint = _midpoint_parameters(nlenses, params)
    phi = jnp.linspace(-jnp.pi, jnp.pi, npts)
    if nlenses == 2:
        coeffs = _poly_coeffs_critical_binary(phi, lens.a, lens.e1)
    else:
        coeffs = _poly_coeffs_critical_triple(phi, lens.a, lens.r3_complex, lens.e1, lens.e2)

    # Track each branch by matching roots at consecutive angles.
    def match_branches(previous, current):
        """Keep branch indices continuous by matching each root to the previous phase."""
        matched = current[match_points(previous, current)]
        return matched, matched

    roots = poly_roots(coeffs)
    _, curves = lax.scan(match_branches, roots[0], roots)
    critical = curves.T
    caustics = lens_eq(critical, nlenses=nlenses, **midpoint)
    return critical + lens.shifted, caustics + lens.shifted


@partial(jit, static_argnames=("nlenses",))
def _images_point_source(w: jax.Array, nlenses: int = 2, **params):
    """Find image candidates and identify those that satisfy the lens equation.

    Both ``w`` and the returned images are relative to the binary midpoint.
    Eliminating the conjugate coordinate introduces extra roots, so map
    each candidate back to the source plane. Accept residuals below ``1e-6``
    for binaries and ``1e-3`` for triples.

    Images and their boolean mask have shape ``(5, *w.shape)`` for a binary
    or ``(10, *w.shape)`` for a triple. The root order can vary between sources.
    """
    _validate_nlenses(nlenses)
    a, e1 = params["a"], params["e1"]
    if nlenses == 2:
        z = poly_roots(_poly_coeffs_binary(w, a, e1))
        tolerance = 1e-6
    else:
        r3 = params["r3"] * jnp.exp(1j * params["psi"])
        coeffs, shift_cm = _poly_coeffs_triple_CM(w, a, r3, e1, params["e2"])
        z = poly_roots(coeffs) + shift_cm
        tolerance = 1e-3

    z = jnp.moveaxis(z, -1, 0)
    residual = lens_eq(z, nlenses=nlenses, **params) - w
    return z, jnp.abs(residual) < tolerance


@partial(jit, static_argnames=("nlenses",))
def mag_point_source(w, nlenses=2, **params):
    """Sum the absolute magnifications of all physical point-source images.

    Pass a complex source position ``w`` or an array relative to the centre
    of mass of lenses 1 and 2. Use the total angular Einstein radius for
    all distances. For a binary, pass separation ``s`` and ratio ``q = m2/m1``.

    For a triple, set ``nlenses=3`` and add ``q3 = m3/m1``, ``r3`` and ``psi``.
    The third lens lies at distance ``r3`` and angle ``psi`` (radians) from
    the binary midpoint. The source origin stays fixed.

    The result has the shape of ``w``. Each image contributes ``1 / abs(detJ)``,
    so the point-source magnification diverges on a caustic.
    """
    lens, midpoint = _midpoint_parameters(nlenses, params)
    z, mask = _images_point_source(w - lens.shifted, nlenses=nlenses, **midpoint)
    det = lens_eq_det_jac(z, nlenses=nlenses, **midpoint)
    return (1.0 / jnp.abs(det) * mask).sum(axis=0)
