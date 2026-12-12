"""Physical lens-boundary line roots in a locally centered coordinate."""

from __future__ import annotations

from functools import reduce

import jax
import jax.numpy as jnp

from .lens import _polynomial_product_ascending, lens_map, lens_shear

Array = jnp.ndarray


def line_level_set_coefficients(offset, direction, w_center, rho, *, lens):
    """Return the real degree ``2*N+2`` source-disc polynomial on one line."""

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
    """Form coefficients locally instead of translating rounded monomials."""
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
    powers = jnp.arange(degree, 0, -1, dtype=coefficients.dtype)
    derivative_coefficients = complex_coefficients[:-1] * powers
    for _ in range(4):
        residual = jnp.polyval(complex_coefficients, roots)
        derivative = jnp.polyval(derivative_coefficients, roots)
        roots = roots - residual / derivative
    return roots


@_companion_roots.defjvp
def _companion_roots_jvp(primals, tangents):
    # For a simple root of P(z) = 0, dz = -dP(z) / P'(z).
    (coefficients,) = primals
    (coefficient_tangent,) = tangents
    roots = _companion_roots(coefficients)
    complex_coefficients = coefficients.astype(roots.dtype)
    complex_tangent = coefficient_tangent.astype(roots.dtype)
    degree = coefficients.shape[0] - 1
    powers = jnp.arange(degree, 0, -1, dtype=coefficients.dtype)
    derivative_coefficients = complex_coefficients[:-1] * powers
    derivative_at_roots = jnp.polyval(derivative_coefficients, roots)
    exponents = jnp.arange(degree, -1, -1)
    vandermonde = roots[:, None] ** exponents[None, :]
    root_tangent = -(vandermonde @ complex_tangent) / derivative_at_roots
    return roots, root_tangent


def line_level_set_roots(offset, direction, w_center, rho, *, lens):
    """Return all real/complex intersections in the original line coordinate."""
    coefficients, center = _local_line_polynomial(offset, direction, w_center, rho, lens)
    roots = jax.vmap(_companion_roots)(coefficients)
    return roots.reshape(center.shape + (coefficients.shape[-1] - 1,)) + center[..., None]


def paired_intervals(roots, valid):
    """Pair consecutive crossings on the full line, which starts and ends outside the images."""
    ordered = jnp.sort(jnp.where(valid, roots.real, jnp.inf), axis=-1)
    lower, upper = ordered[..., ::2], ordered[..., 1::2]
    complete = jnp.isfinite(upper)
    return jnp.where(complete, lower, 0.0), jnp.where(complete, upper, 0.0)


def _safe_physical_line_radii(radius, real, offset, direction, w_center, rho, lens):
    """Keep unused complex-root lanes away from real-axis lens poles."""
    offset, direction = jnp.broadcast_arrays(offset, direction)
    far = (
        4 + jnp.abs(offset) + jnp.abs(lens.s) + jnp.max(jnp.abs(lens.positions)) + jnp.abs(w_center) + jnp.abs(rho)
    ) / jnp.maximum(jnp.abs(direction), jnp.finfo(radius.dtype).tiny)
    return jnp.where(real, radius, far[..., None])


def _physical_line_level_and_slope(radius, offset, direction, w_center, rho, lens):
    """Evaluate the unexpanded lens constraint and its line derivative."""
    offset, direction = jnp.broadcast_arrays(offset, direction)
    image = offset[..., None] + radius * direction[..., None]
    delta = lens_map(image, lens) - w_center
    level = jnp.real(delta * jnp.conj(delta)) - rho**2
    motion = direction[..., None] + lens_shear(image, lens) * jnp.conj(direction[..., None])
    slope = 2 * jnp.real(jnp.conj(delta) * motion)
    return level, slope


@jax.custom_jvp
def physical_line_level_set_roots(offset, direction, w_center, rho, lens):
    """Refine real roots physically, preserving complex lanes and their implicit derivatives."""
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
def _physical_line_roots_jvp(primals, tangents):
    # Re-enter the complete solve so higher forward derivatives include root
    # motion. Complex roots retain their polynomial derivative and identity.
    roots = physical_line_level_set_roots(*primals)
    offset, direction, w_center, rho, lens = primals
    real = roots.imag == 0
    radius = _safe_physical_line_radii(roots.real, real, offset, direction, w_center, rho, lens)
    _, partial_level = jax.jvp(
        lambda *parameters: _physical_line_level_and_slope(radius, *parameters)[0], primals, tangents
    )
    _, slope = _physical_line_level_and_slope(radius, *primals)
    physical_tangent = -partial_level / jnp.where(real, slope, 1)
    # Reuse the solved complex lanes for their polynomial implicit derivative.
    (coefficients, center), (dcoefficients, dcenter) = jax.jvp(_local_line_polynomial, primals, tangents)
    degree = roots.shape[-1]
    local_roots = (roots - center[..., None]).reshape((-1, degree))
    derivative = coefficients[:, :-1] * jnp.arange(degree, 0, -1, dtype=coefficients.dtype)
    numerator = jax.vmap(jnp.polyval)(dcoefficients.astype(roots.dtype), local_roots)
    denominator = jax.vmap(jnp.polyval)(derivative.astype(roots.dtype), local_roots)
    polynomial_tangent = (-numerator / denominator).reshape(roots.shape) + dcenter[..., None]
    return roots, jnp.where(real, physical_tangent.astype(roots.dtype), polynomial_tangent)
