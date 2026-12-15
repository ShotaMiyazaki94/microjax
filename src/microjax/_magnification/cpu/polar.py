"""Integrate image brightness on rays from the binary centre of mass.

Tangencies and critical crossings divide the angular range into cells.
At fixed angle the source-limb constraint is a polynomial in radius.
Its real roots locate the radial intervals that contribute to the flux.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .line_roots import line_level_set_roots, paired_intervals, real_crossings
from .polar_tangency import _angular_trace_endpoints
from .projection_moments import integrate_adaptive_moments, integrate_segments
from .result import ANGULAR_MOMENT_EXHAUSTED, ANGULAR_MOMENT_SUPPORT, INVALID_ROOTS
from .support_events import _critical_event_image_seeds, _event_equations, _observed_critical_events

Array = jnp.ndarray


def integrate_polar_images(w_center, rho, *, lens, trace):
    """Return the two integrated image moments and a status for the polar solve.

    The status records unreliable angular boundaries or invalid radial roots.
    """
    cells, active, support_valid = _angular_support_cells_from_events(w_center, rho, lens=lens, trace=trace)
    integral = integrate_adaptive_moments(
        lambda theta: _profile_ray_moments(theta, w_center, rho, lens=lens), cells, active
    )
    status = jnp.where(support_valid, jnp.int32(0), jnp.int32(ANGULAR_MOMENT_SUPPORT))
    status |= jnp.where(integral.status == 0, jnp.int32(0), jnp.int32(INVALID_ROOTS | ANGULAR_MOMENT_EXHAUSTED))
    return integral.value, status


def _profile_ray_moments(theta, w_center, rho, *, lens):
    """Integrate ``r dr`` and ``mu r dr`` at each angle in radians.

    Return both moments and a nonfinite-root count for each ray.
    """
    direction = jnp.exp(1j * theta)
    lower, upper, active, invalid = _radial_intervals(direction, w_center, rho, lens=lens, refine_roots=True)
    moments = integrate_segments(
        lower, upper, active, w_center, rho, lens=lens, offset=0j, direction=direction, polar=True
    )
    return moments, invalid


def _radial_intervals(
    direction: Array,
    w_center: Array,
    rho: Array,
    *,
    lens,
    refine_roots: bool = False,
) -> tuple[Array, Array, Array, Array]:
    """Find occupied intervals on rays with complex unit vectors ``direction``.

    Pair crossings on the entire line, clip to positive radii and check
    each midpoint against the source disk. Return lower and upper radii,
    an occupancy mask and the number of nonfinite roots per ray. Only the
    brightness integral needs the extra root refinement.
    """

    if refine_roots:
        radii, real, finite = real_crossings(0.0j, direction, w_center, rho, lens)
    else:
        roots = line_level_set_roots(0.0j, direction, w_center, rho, lens=lens)
        radii, real, finite = roots.real, roots.imag == 0, jnp.isfinite(roots)
    # Pair before clipping so a segment through the origin starts at r = 0.
    lower, upper = paired_intervals(radii, real & finite)
    lower, upper = jnp.maximum(lower, 0.0), jnp.maximum(upper, 0.0)
    # Nearly coincident roots can enclose a spurious segment. Check the lens map.
    midpoint = 0.5 * (lower + upper) * direction[:, None]
    values = _stable_radial_level_value(midpoint, w_center, rho, lens=lens)
    inside = (upper > lower) & (values <= 0)
    invalid = jnp.sum(~finite, axis=-1, dtype=jnp.int32)
    return lower, upper, inside, invalid


def _stable_radial_level_value(
    image: Array,
    w_center: Array,
    rho: Array,
    *,
    lens,
) -> Array:
    """Test for source-disk membership without subtracting squared magnitudes.

    For ``lens_map(image) - w_center = N / D``, the sign of
    ``|N| - rho |D|`` is nonpositive inside the disk and on its limb.
    """

    factors = jnp.conj(image[..., None] - lens.positions)
    denominator = jnp.prod(factors, axis=-1)
    numerator = (image - w_center) * denominator
    for index in range(lens.positions.shape[0]):
        other = jnp.concatenate((factors[..., :index], factors[..., index + 1 :]), axis=-1)
        numerator = numerator - lens.masses[index] * jnp.prod(other, axis=-1)
    return jnp.abs(numerator) - rho * jnp.abs(denominator)


def _angular_support_cells_from_events(
    w_center,
    rho,
    *,
    lens,
    trace,
):
    """Return angular cell bounds in radians, occupancy and a validity flag.

    Split the circle at image extrema, critical crossings and quadrant
    boundaries. Keep cells containing a physical trace point even when a
    midpoint ray would miss a thin image. Use that ray to classify only
    the remaining nonempty cells.
    """

    physical_limb = trace.image_limb
    physical_mask = trace.physical_mask
    trace_endpoints, trace_valid = _angular_trace_endpoints(w_center, rho, lens=lens, trace=trace)
    roots = jnp.exp(1j * trace_endpoints)
    valid = jnp.isfinite(roots)
    probe = _critical_event_image_seeds(physical_limb, physical_mask, w_center, rho, lens)
    probe_positions = _critical_event_positions(probe.critical_images, probe.critical_valid, w_center, rho, lens)
    roots = jnp.concatenate([roots, probe_positions])
    valid = jnp.concatenate([valid, probe.critical_valid])
    critical, critical_valid, event_overflow = _observed_critical_events(trace, w_center, rho, lens)
    critical = _critical_event_positions(critical, critical_valid, w_center, rho, lens)
    roots = jnp.concatenate([roots, critical])
    valid = jnp.concatenate([valid, critical_valid])

    roots = jnp.concatenate([roots, jnp.asarray([1j, -1 + 0j, -1j], dtype=roots.dtype)])
    valid = jnp.concatenate([valid, jnp.ones(3, dtype=bool)])

    angles = jnp.mod(jnp.angle(roots), 2 * jnp.pi)
    order = jnp.argsort(jnp.where(valid, angles, jnp.inf))
    values = jnp.where(valid[order], angles[order], jnp.inf)
    scale = (jnp.abs(roots[order]) + jnp.max(jnp.abs(lens.positions)) + rho) / jnp.maximum(
        jnp.abs(roots[order]), jnp.finfo(rho.dtype).tiny
    )
    tolerance = 8 * jnp.finfo(rho.dtype).eps * (scale[1:] + scale[:-1])
    duplicate = jnp.concatenate([jnp.asarray([False]), jnp.diff(values) <= tolerance])
    unique = jnp.isfinite(values) & ~duplicate
    maximum_extrema = 8 * physical_limb.shape[0] + 8
    overflow = jnp.sum(unique) > maximum_extrema
    index = jnp.nonzero(unique, size=maximum_extrema, fill_value=-1)[0]
    endpoints = jnp.where(index >= 0, values[jnp.maximum(index, 0)], 2 * jnp.pi)
    endpoints = jnp.concatenate(
        [
            jnp.zeros(1, dtype=rho.dtype),
            endpoints,
            jnp.full(1, 2 * jnp.pi, dtype=rho.dtype),
        ]
    )
    cells = jnp.stack([endpoints[:-1], endpoints[1:]], axis=-1)
    midpoint = jnp.mean(cells, axis=-1)
    nonempty = cells[:, 1] > cells[:, 0]
    trace_angle = jnp.mod(jnp.angle(physical_limb.reshape(-1)), 2 * jnp.pi)
    contains_trace = jnp.any(
        physical_mask.reshape(-1)[None, :]
        & (trace_angle[None, :] >= cells[:, 0, None])
        & (trace_angle[None, :] <= cells[:, 1, None]),
        axis=-1,
    )
    needed = nonempty & ~contains_trace

    def classify(inputs):
        """Probe nonempty angular cells that contain no sampled limb point."""
        angle, enabled = inputs

        def evaluate(_):
            """Check the central ray for an illuminated interval and return its status."""
            _, _, inside, invalid = _radial_intervals(jnp.exp(1j * angle[None]), w_center, rho, lens=lens)
            return jnp.any(inside), invalid[0]

        return jax.lax.cond(
            enabled,
            evaluate,
            lambda _: (jnp.asarray(False), jnp.int32(0)),
            None,
        )

    midpoint_inside, invalid = jax.lax.map(classify, (midpoint, needed))
    active = nonempty & (midpoint_inside | contains_trace)
    support_valid = trace_valid & ~overflow & ~event_overflow & jnp.all(invalid == 0)
    return cells, active, support_valid


@jax.custom_jvp
def _critical_event_positions(roots, valid, w_center, rho, lens):
    """Keep the Newton positions and attach implicit derivatives to valid crossings."""

    return roots


@_critical_event_positions.defjvp
def _critical_event_positions_jvp(primals, tangents):
    """Move each angular cut with its intersection of the limb image and critical curve.

    A valid crossing requires a nonsingular two-equation Jacobian for
    this derivative. Rejected candidates contribute zero motion.
    """
    roots, valid, w_center, rho, lens = primals
    _, _, dw, drho, dlens = tangents
    xy = jnp.stack([roots.real, roots.imag], axis=-1)
    # Rejected candidates never become cuts. Their failed Newton trajectories
    # may have undefined derivatives even when the final positions are finite.
    safe_xy = jnp.where(valid[:, None], xy, jnp.asarray([0.417, 0.263]))

    def differentiate(position):
        """Solve the linearised limb and critical-curve equations for complex image motion."""

        def equations(position, w_center, rho, lens):
            """Impose both the limb constraint and a vanishing lens Jacobian determinant."""
            return _event_equations(position, w_center, rho, lens, critical=True, axis=1 + 0j)

        matrix = jax.jacfwd(equations)(position, w_center, rho, lens)
        _, rhs = jax.jvp(
            lambda w, rho, lens: equations(position, w, rho, lens),
            (w_center, rho, lens),
            (dw, drho, dlens),
        )
        # For H=(source-limb level, det lens Jacobian)=0, differentiation
        # gives H_xy dz + H_parameters dp = 0. This retains the moving-cut
        # contribution without differentiating sixteen auxiliary Newton steps.
        determinant = matrix[0, 0] * matrix[1, 1] - matrix[1, 0] * matrix[0, 1]
        dx = (-matrix[1, 1] * rhs[0] + matrix[0, 1] * rhs[1]) / determinant
        dy = (matrix[1, 0] * rhs[0] - matrix[0, 0] * rhs[1]) / determinant
        return dx + 1j * dy

    derivative = jax.vmap(differentiate)(safe_xy)
    return roots, jnp.where(valid, derivative, 0j)
