"""Find where a line in the image plane crosses the lensed source limb.

Fixing a strip coordinate or a polar angle leaves one real unknown ``t``
in ``z = offset + t * direction``. At a crossing the lens map sends ``z``
to the source limb. The physical roots delimit the integration intervals.
"""

from __future__ import annotations

from functools import reduce

import jax
import jax.numpy as jnp

from microjax.poly_solver import _root_jvp

from .lens import _polynomial_product_ascending, lens_map, lens_shear

Array = jnp.ndarray


def line_level_set_coefficients(offset, direction, w_center, rho, *, lens):
    """Return normalised real coefficients in descending powers of ``t``.

    Write ``lens_map(z) - w_center = N(t) / D(t)``. Clearing the denominators
    in the limb condition gives ``|N|^2 - rho^2 |D|^2 = 0``, a polynomial of
    degree six for a binary lens and eight for a triple.
    """

    w_center = jnp.asarray(w_center)
    offset = jnp.asarray(offset, dtype=w_center.dtype)
    direction = jnp.asarray(direction, dtype=w_center.dtype)
    # For z = offset + t * direction, each factor is conj(z - z_j).
    # Clearing the lens denominators cancels factor j in deflection term j.
    multiply = _polynomial_product_ascending
    factors = [jnp.asarray([jnp.conj(offset - position), jnp.conj(direction)]) for position in lens.positions]
    denominator = reduce(multiply, factors)
    deflection = sum(mass * reduce(multiply, factors[:j] + factors[j + 1 :]) for j, mass in enumerate(lens.masses))
    numerator = multiply(jnp.asarray([offset - w_center, direction]), denominator) - jnp.pad(deflection, (0, 2))
    square = multiply(numerator, jnp.conj(numerator))
    denominator_square = multiply(denominator, jnp.conj(denominator))
    coefficients = jnp.real(square - rho**2 * jnp.pad(denominator_square, (0, 2)))[::-1]
    return coefficients / jnp.maximum(jnp.max(jnp.abs(coefficients)), jnp.finfo(w_center.real.dtype).tiny)


def _local_line_polynomial(offset, direction, w_center, rho, lens):
    """Centre each line before forming powers to limit cancellation.

    Project the binary deflection zero onto the line. For a triple, choose
    the lens with the smallest sum of squared distance to the line and
    squared Einstein radius. Return one coefficient row per flattened line
    and the shift in ``t`` with the original broadcast shape.
    """
    offset, direction = jnp.broadcast_arrays(offset, direction)
    direction_norm = jnp.real(direction * jnp.conj(direction))
    if lens.positions.shape[0] == 2:
        # Project the zero of the binary deflection onto the line.
        origin = lens.s * (1 - lens.q) / (1 + lens.q)
    else:
        # Include each lens's Einstein-radius scale: a near-origin primary
        # otherwise wins every polar ray even when a tiny distant image
        # determines the polynomial's conditioning.
        relative = (lens.positions - offset[..., None]) * jnp.conj(direction[..., None])
        scale = relative.imag**2 / direction_norm[..., None] + lens.masses
        origin = lens.positions[jnp.argmin(scale, axis=-1)]
    center = jnp.real((origin - offset) * jnp.conj(direction)) / direction_norm
    local_offset = offset + center * direction
    coefficients = jax.vmap(
        lambda location, vector: line_level_set_coefficients(location, vector, w_center, rho, lens=lens)
    )(local_offset.reshape(-1), direction.reshape(-1))
    return coefficients, center


@jax.custom_jvp
def _companion_roots(coefficients: Array) -> Array:
    """Solve a real companion matrix and polish its roots with four Newton steps."""

    coefficients = jnp.asarray(coefficients)
    degree = coefficients.shape[0] - 1
    monic = coefficients / coefficients[0]
    matrix = jnp.zeros((degree, degree), dtype=coefficients.dtype)
    matrix = matrix.at[0, :].set(-monic[1:])
    matrix = matrix.at[1:, :-1].set(jnp.eye(degree - 1, dtype=coefficients.dtype))
    roots = jnp.linalg.eigvals(matrix)
    complex_coefficients = coefficients.astype(roots.dtype)
    derivative_coefficients = jnp.polyder(complex_coefficients)
    for _ in range(4):
        residual = jnp.polyval(complex_coefficients, roots)
        derivative = jnp.polyval(derivative_coefficients, roots)
        roots = roots - residual / derivative
    return roots


@_companion_roots.defjvp
def _companion_roots_jvp(primals, tangents):
    """Differentiate each simple polynomial root via ``dz = -dP(z) / P'(z)``."""
    return _root_jvp(_companion_roots, primals, tangents)


def line_level_set_roots(offset, direction, w_center, rho, *, lens):
    """Restore the original line coordinate for every polynomial root.

    The last axis contains all six or eight roots, including complex roots.
    Only real roots can locate physical crossings.
    """
    coefficients, center = _local_line_polynomial(offset, direction, w_center, rho, lens)
    roots = jax.vmap(_companion_roots)(coefficients)
    return roots.reshape(center.shape + (coefficients.shape[-1] - 1,)) + center[..., None]


def paired_intervals(coordinates, valid):
    """Pair sorted entries and exits along a full line starting outside the images.

    Return lower and upper bounds along the last axis. Incomplete or unused
    pairs have zero width.
    """
    ordered = jnp.sort(jnp.where(valid, coordinates, jnp.inf), axis=-1)
    lower, upper = ordered[..., ::2], ordered[..., 1::2]
    complete = jnp.isfinite(upper)
    return jnp.where(complete, lower, 0.0), jnp.where(complete, upper, 0.0)


def _safe_physical_line_radii(radius, real, offset, direction, w_center, rho, lens):
    """Place unused coordinates far from lens poles before evaluating the lens map."""
    offset, direction = jnp.broadcast_arrays(offset, direction)
    far = (
        4 + jnp.abs(offset) + jnp.abs(lens.s) + jnp.max(jnp.abs(lens.positions)) + jnp.abs(w_center) + jnp.abs(rho)
    ) / jnp.maximum(jnp.abs(direction), jnp.finfo(radius.dtype).tiny)
    return jnp.where(real, radius, far[..., None])


def _physical_line_level_and_slope(radius, offset, direction, w_center, rho, lens):
    """Evaluate ``H = |lens_map(z) - w_center|^2 - rho^2`` and ``dH/dt``.

    Here ``radius`` is the signed line coordinate ``t``, including on a strip.
    Evaluate the lens map directly to avoid cancellation in the expanded
    polynomial.
    """
    offset, direction = jnp.broadcast_arrays(offset, direction)
    image = offset[..., None] + radius * direction[..., None]
    delta = lens_map(image, lens) - w_center
    level = jnp.real(delta * jnp.conj(delta)) - rho**2
    motion = direction[..., None] + lens_shear(image, lens) * jnp.conj(direction[..., None])
    slope = 2 * jnp.real(jnp.conj(delta) * motion)
    return level, slope


@jax.custom_jvp
def physical_line_level_set_roots(offset, direction, w_center, rho, lens):
    """Try one Newton correction to each real root using the original lens map.

    Accept a step only if the residual does not grow and the step stays
    within a quarter of the gap to the nearest other real root. This keeps
    close entry and exit points separate. Non-real roots are retained for
    classification only. The derivative follows finite real crossings.
    """
    roots = line_level_set_roots(offset, direction, w_center, rho, lens=lens)
    real = roots.imag == 0
    pairs = real[..., :, None] & real[..., None, :] & ~jnp.eye(roots.shape[-1], dtype=bool)

    radius = roots.real
    safe = _safe_physical_line_radii(radius, real, offset, direction, w_center, rho, lens)
    level, slope = _physical_line_level_and_slope(safe, offset, direction, w_center, rho, lens)
    step = level / slope
    proposed = radius - step
    safe_proposed = _safe_physical_line_radii(proposed, real, offset, direction, w_center, rho, lens)
    proposed_level, _ = _physical_line_level_and_slope(safe_proposed, offset, direction, w_center, rho, lens)
    separation = jnp.min(jnp.where(pairs, jnp.abs(radius[..., :, None] - radius[..., None, :]), jnp.inf), axis=-1)
    accept = (
        real
        & jnp.isfinite(proposed)
        & jnp.isfinite(proposed_level)
        & jnp.isfinite(separation)
        & (jnp.abs(step) <= 0.25 * separation)
        & (jnp.abs(proposed_level) <= jnp.abs(level))
    )
    corrected = jnp.where(accept, proposed, radius)
    return jnp.where(real, corrected.astype(roots.dtype), roots)


@physical_line_level_set_roots.defjvp
def _real_crossings_jvp(primals, tangents):
    """Follow simple crossings by implicit differentiation of ``H(t, p) = 0``.

    The motion is ``dt = -dH / (dH/dt)`` with the numerator evaluated at fixed
    ``t``. This requires a nonzero slope and a locally unchanged root mask.
    """
    # Re-enter the solve so higher derivatives include the motion of the crossings.
    roots = physical_line_level_set_roots(*primals)
    active = (roots.imag == 0) & jnp.isfinite(roots)
    radius = _safe_physical_line_radii(roots.real, active, *primals)
    # For H(t, p) = 0 hold t fixed to get the partial derivative with respect to p.
    _, partial_level, slope = jax.jvp(
        lambda *p: _physical_line_level_and_slope(radius, *p), primals, tangents, has_aux=True
    )
    motion = -jnp.where(active, partial_level, 0.0) / jnp.where(active, slope, 1.0)
    return roots, motion.astype(roots.dtype)


def real_crossings(offset, direction, w_center, rho, lens):
    """Return signed line coordinates and separate masks for real and finite roots.

    Non-real roots have placeholder coordinate zero. Callers combine the
    masks before pairing the crossings.
    """
    # Form the boolean masks outside the custom JVP so JAX handles their tangents.
    roots = physical_line_level_set_roots(offset, direction, w_center, rho, lens)
    real = roots.imag == 0
    return jnp.where(real, roots.real, 0.0), real, jnp.isfinite(roots)
