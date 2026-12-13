"""Lens positions, deflections and image polynomials for the CPU solver.

Positions are in Einstein-radius units relative to the centre of mass of
the first two lenses. The polynomial solver can shift the origin locally
to resolve small images close to a lens.
"""

from typing import NamedTuple

import jax.numpy as jnp

from microjax.lens_geometry import binary_geometry, triple_lens_geometry

from ..coefficients import binary_quintic_coefficients


class CpuLens(NamedTuple):
    """Binary separation and mass ratio, plus one position and mass fraction per lens."""

    s: jnp.ndarray
    q: jnp.ndarray
    positions: jnp.ndarray
    masses: jnp.ndarray


def binary_lens(s, q):
    """Place lenses separated by ``s`` on the real axis, with ``q = m2/m1``."""
    geometry = binary_geometry(s, q)
    positions = jnp.asarray([-geometry.a, geometry.a]) + geometry.shifted
    masses = jnp.asarray([1.0 - geometry.e1, geometry.e1])
    return CpuLens(jnp.asarray(s), jnp.asarray(q), positions, masses)


def triple_lens(s, q, q3, r3, psi):
    """Add a third mass with ``q3 = m3/m1``, preserving the binary origin.

    Measure ``r3`` from the binary midpoint and ``psi`` in radians from the
    positive real axis.
    """
    geometry = triple_lens_geometry(s, q, q3, r3, psi)
    positions = jnp.asarray([-geometry.a, geometry.a, geometry.r3_complex]) + geometry.shifted
    masses = jnp.asarray([geometry.e2, geometry.e1, geometry.e3])
    return CpuLens(jnp.asarray(s), jnp.asarray(q), positions, masses)


def lens_map(z, lens):
    """Map complex image positions to source positions of the same shape."""
    difference = jnp.conj(jnp.asarray(z)[..., None] - lens.positions)
    return z - jnp.sum(lens.masses / difference, axis=-1)


def lens_shear(z, lens):
    """Return the complex shear in ``dw = dz + shear * conj(dz)``.

    The lens Jacobian has determinant ``1 - abs(shear)**2``, which vanishes
    on a critical curve.
    """
    difference = jnp.conj(jnp.asarray(z)[..., None] - lens.positions)
    return jnp.sum(lens.masses / difference**2, axis=-1)


def other_lens_deflection(lens):
    """Deflection at each lens position from all the other masses."""
    diagonal = jnp.eye(lens.positions.size, dtype=bool)
    separation = jnp.conj(lens.positions[:, None] - lens.positions[None, :])
    terms = lens.masses[None, :] / jnp.where(diagonal, 1.0, separation)
    return jnp.sum(jnp.where(diagonal, 0.0j, terms), axis=-1)


def _polynomial_product_ascending(left, right):
    """Multiply polynomials in ascending powers along the last axis.

    Leading axes broadcast. The short coefficient sums unroll at trace time.
    """
    terms = []
    for output_index in range(left.shape[-1] + right.shape[-1] - 1):
        products = [
            left[..., index] * right[..., output_index - index]
            for index in range(left.shape[-1])
            if 0 <= output_index - index < right.shape[-1]
        ]
        value = products[0]
        for product in products[1:]:
            value = value + product
        terms.append(value)
    return jnp.stack(terms, axis=-1)


def source_polynomial(w, lens):
    """Build the polynomial for the images of the source at ``w``.

    The last axis holds coefficients in descending powers. Add the returned
    shift to each root before testing it against the original lens equation.

    The binary quintic is centred on the secondary to preserve small mass
    terms. For a triple, compare the mean source position with each lens
    mapped through the other two masses, in units of that lens's Einstein
    radius. Expanding about the closest match reduces cancellation near
    small images and gives all samples on a limb the same origin.
    """
    if lens.positions.shape[0] == 2:
        return binary_quintic_coefficients(w, s=lens.s, q=lens.q)
    w = jnp.asarray(w)
    background = lens.positions - other_lens_deflection(lens)
    score = jnp.abs(jnp.mean(w) - background) ** 2 / lens.masses
    shifted = lens.positions[jnp.argmin(score)]
    multiply = _polynomial_product_ascending
    factors = [jnp.stack((shifted - position, jnp.ones_like(shifted))) for position in lens.positions]
    denominator = multiply(multiply(factors[0], factors[1]), factors[2])
    deflection = sum(
        lens.masses[index] * multiply(factors[(index + 1) % 3], factors[(index + 2) % 3]) for index in range(3)
    )
    # Eliminating conjugate(z) gives T_j=(conj(w)-conj(z_j))*D+R,
    # then P=(z-w)*product(T_j)-D*sum(m_j*product(T_k,k!=j)).
    terms = [
        jnp.conj(w - position)[..., None] * denominator + jnp.pad(deflection, (0, 1)) for position in lens.positions
    ]
    numerator = multiply(
        jnp.stack((shifted - w, jnp.ones_like(w)), axis=-1), multiply(multiply(terms[0], terms[1]), terms[2])
    )
    eliminated = sum(
        lens.masses[index] * multiply(terms[(index + 1) % 3], terms[(index + 2) % 3]) for index in range(3)
    )
    product = multiply(denominator, eliminated)
    padding = [(0, 0)] * (product.ndim - 1) + [(0, 1)]
    return (numerator - jnp.pad(product, padding))[..., ::-1], shifted
