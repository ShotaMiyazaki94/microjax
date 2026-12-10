"""Integrate image brightness in polar coordinates over angular cells and radial intervals."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .lens import lens_map
from .line_roots import line_level_set_roots, physical_line_level_set_roots
from .polar_tangency import _angular_trace_endpoints
from .projection_moments import integrate_adaptive_moments, limb_darkening_mu, profile_quadrature
from .result import ANGULAR_MOMENT_EXHAUSTED, ANGULAR_MOMENT_SUPPORT, INVALID_ROOTS
from .support_events import _critical_event_image_seeds, _event_equations, _observed_critical_events

Array = jnp.ndarray


def integrate_polar_images(w_center, rho, *, lens, trace):
    """Find the occupied angular intervals and integrate their uniform and limb-darkening moments."""
    cells, active, support_valid = _angular_support_cells_from_events(w_center, rho, lens=lens, trace=trace)
    integral = integrate_adaptive_moments(
        lambda theta: _profile_ray_moments(theta, w_center, rho, lens=lens), cells, active
    )
    status = jnp.where(support_valid, jnp.int32(0), jnp.int32(ANGULAR_MOMENT_SUPPORT))
    status |= jnp.where(integral.status == 0, jnp.int32(0), jnp.int32(INVALID_ROOTS | ANGULAR_MOMENT_EXHAUSTED))
    return integral.value, status


def _profile_ray_moments(theta, w_center, rho, *, lens):
    lower, upper, active, invalid = _physical_ray_intervals(theta, w_center, rho, lens=lens, refine_roots=True)
    nodes, weights, jacobi_weight = profile_quadrature(w_center.real.dtype)

    def one_angle(angle, lo, hi, inside):
        midpoint = 0.5 * (lo + hi)
        half_width = 0.5 * (hi - lo)
        radius = midpoint[:, None] + half_width[:, None] * nodes[None, :]
        images = radius * jnp.exp(1j * angle)
        mu = limb_darkening_mu(lens_map(images, lens), w_center, rho, inside[:, None])
        smooth = radius * mu / jacobi_weight[None, :]
        values = half_width * jnp.sum(weights[None, :] * smooth, axis=-1)
        return jnp.sum(jnp.where(inside, values, 0.0))

    profile = jax.vmap(one_angle)(theta, lower, upper, active)
    uniform = 0.5 * jnp.sum(jnp.where(active, (upper - lower) * (upper + lower), 0.0), axis=-1)
    return jnp.stack((uniform, profile), axis=-1), invalid


def _physical_ray_intervals(
    theta: Array,
    w_center: Array,
    rho: Array,
    *,
    lens,
    refine_roots: bool = False,
) -> tuple[Array, Array, Array, Array]:
    """Classify radial intervals, refining the roots when integrating their brightness moments."""

    solve = physical_line_level_set_roots if refine_roots else line_level_set_roots
    roots = solve(0.0j, jnp.exp(1.0j * theta), w_center, rho, lens=lens)
    valid = (roots.imag == 0) & jnp.isfinite(roots.real) & (roots.real >= 0)
    radii = jnp.sort(jnp.where(valid, roots.real, jnp.inf), axis=-1)
    outer = jnp.maximum(jnp.max(jnp.where(valid, roots.real, 0), axis=-1) + 1, 1)
    radii = jnp.where(jnp.isfinite(radii), radii, outer[:, None])
    boundaries = jnp.concatenate([jnp.zeros_like(outer[:, None]), radii, outer[:, None]], axis=-1)
    lower, upper = boundaries[:, :-1], boundaries[:, 1:]
    values = _stable_radial_level_value(theta, 0.5 * (lower + upper), w_center, rho, lens=lens)
    inside = (values <= 0) & (upper > lower) & jnp.any(valid, axis=-1)[:, None]
    invalid = jnp.sum(~jnp.isfinite(roots), axis=-1, dtype=jnp.int32)
    return lower, upper, inside, invalid


def _stable_radial_level_value(
    angles: Array,
    radii: Array,
    w_center: Array,
    rho: Array,
    *,
    lens,
) -> Array:
    """Evaluate ``|N| - rho |D|`` without squared-level-set cancellation."""

    trailing = max(0, radii.ndim - angles.ndim)
    unit = jnp.exp(1j * jnp.reshape(angles, angles.shape + (1,) * trailing))
    image = radii * unit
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
    """Build fixed-capacity cells from the existing trace and physical events.

    A physical trace point retains its cell even when a midpoint ray would
    miss a thin image. Classify cells without a trace point using their
    midpoint ray.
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
        angle, enabled = inputs

        def evaluate(_):
            lower, upper, inside, invalid = _physical_ray_intervals(angle[None], w_center, rho, lens=lens)
            return jnp.any(inside & (upper > lower)), invalid[0]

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
    """Keep fixed-Newton positions, differentiating their defining equations."""

    return roots


@_critical_event_positions.defjvp
def _critical_event_positions_jvp(primals, tangents):
    roots, valid, w_center, rho, lens = primals
    _, _, dw, drho, dlens = tangents
    xy = jnp.stack([roots.real, roots.imag], axis=-1)
    # Rejected candidates never become cuts. Their failed Newton trajectories
    # may have undefined derivatives even when the final positions are finite.
    safe_xy = jnp.where(valid[:, None], xy, jnp.asarray([0.417, 0.263]))

    def differentiate(position):
        def equations(position, w_center, rho, lens):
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
