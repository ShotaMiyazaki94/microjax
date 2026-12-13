"""Integrate image brightness over parallel strips.

Project the images onto a Cartesian axis. Tangencies and critical-curve
crossings divide that axis into cells. At each quadrature point a line
perpendicular to the axis cuts out one or more image segments.
"""

import jax
import jax.numpy as jnp

from .line_roots import (
    line_level_set_coefficients,
    line_level_set_roots,
    paired_intervals,
    real_crossings,
)
from .projection_moments import integrate_adaptive_moments, integrate_segments
from .result import ANGULAR_MOMENT_TOPOLOGY, INVALID_ROOTS
from .support_events import _critical_event_image_seeds, _observed_critical_events, _refine_support_events


def integrate_cartesian_images(w_center, rho, *, lens, trace, axis, topology_uncertain):
    """Return the two integrated image moments and a status for the strip solve.

    The complex unit vector ``axis`` selects the outer integration coordinate.
    The status records uncertain geometry and invalid strip crossings.
    """
    cells, active, topology_uncertain = _cartesian_support_cells_from_events(
        w_center, rho, lens=lens, trace=trace, axis=axis, topology_uncertain=topology_uncertain
    )
    integral = integrate_adaptive_moments(
        lambda x: _strip_profile_moments(x, w_center, rho, lens=lens, axis=axis), cells, active
    )
    status = jnp.where(topology_uncertain, jnp.int32(ANGULAR_MOMENT_TOPOLOGY), jnp.int32(0))
    status |= jnp.where(integral.status == 0, jnp.int32(0), jnp.int32(INVALID_ROOTS))
    return integral.value, status


def _strip_profile_moments(abscissa, w_center, rho, *, lens, axis):
    """Return two moments and an invalid-root count for each strip coordinate.

    Test real crossings against the polynomial in the original line
    coordinate. Rejected real roots and odd crossing counts flag the strip.
    """
    offset, direction = abscissa * axis, 1j * axis
    coefficients = jax.vmap(lambda z: line_level_set_coefficients(z, direction, w_center, rho, lens=lens))(offset)
    roots, real, finite = real_crossings(offset, direction, w_center, rho, lens)
    residual = jnp.abs(jax.vmap(jnp.polyval)(coefficients, roots))
    valid = real & finite & (residual <= 2.0e-7)
    lower, upper = paired_intervals(roots, valid)
    active = upper > lower
    root_count = jnp.sum(valid, axis=-1, dtype=jnp.int32)
    invalid = jnp.sum((~valid) & real, axis=-1, dtype=jnp.int32) + jnp.mod(root_count, 2)
    moments = integrate_segments(
        lower, upper, active, w_center, rho, lens=lens, offset=offset, direction=direction, polar=False
    )
    return moments, invalid


def _cartesian_support_cells_from_events(
    w_center,
    rho,
    *,
    lens,
    trace,
    axis,
    topology_uncertain,
):
    """Return projected cell bounds, an occupancy mask and an uncertainty flag.

    Keep cells containing a physical limb sample. An undetected turn can
    leave a thin image in a cell whose midpoint strip misses it. Test the
    midpoint only in the remaining cells. The fixed output has space for
    ``maximum_extrema + 1`` cells and flags overflow as uncertain geometry.
    """

    maximum_extrema = 4 * trace.image_limb.shape[0]
    roots, valid, event_overflow = _cartesian_projection_events(trace, w_center, rho, lens, axis)
    coordinate = jnp.real(roots * jnp.conj(axis))
    order = jnp.argsort(jnp.where(valid, coordinate, jnp.inf))
    values = jnp.where(valid[order], coordinate[order], jnp.inf)
    scale = jnp.abs(roots[order]) + jnp.max(jnp.abs(lens.positions)) + rho
    tolerance = 8 * jnp.finfo(values.dtype).eps * (scale[1:] + scale[:-1])
    duplicate = jnp.concatenate([jnp.asarray([False]), jnp.diff(values) <= tolerance])
    unique = jnp.isfinite(values) & ~duplicate
    index = jnp.nonzero(unique, size=maximum_extrema + 2, fill_value=-1)[0]
    endpoints = jnp.where(index >= 0, values[jnp.maximum(index, 0)], jnp.inf)
    cells = jnp.stack([endpoints[:-1], endpoints[1:]], axis=-1)
    active = jnp.isfinite(cells[:, 1]) & (cells[:, 1] > cells[:, 0])

    projected = jnp.real(trace.image_limb * jnp.conj(axis)).reshape(-1)
    witnessed = active & jnp.any(
        trace.physical_mask.reshape(-1)[None, :]
        & (projected[None, :] > cells[:, 0, None])
        & (projected[None, :] < cells[:, 1, None]),
        axis=1,
    )
    unproven = active & ~witnessed
    indices = jnp.nonzero(unproven, size=active.size, fill_value=0)[0]

    def classify(i, mask):
        """Keep an unsampled cell if its midpoint line has at least two real roots."""
        cell = indices[i]
        midpoint = cells[cell, 0] + 0.5 * (cells[cell, 1] - cells[cell, 0])
        roots = line_level_set_roots(midpoint * axis, 1j * axis, w_center, rho, lens=lens)
        real = (roots.imag == 0) & jnp.isfinite(roots.real)
        return mask.at[cell].set(jnp.sum(real) >= 2)

    occupied = jax.lax.fori_loop(0, jnp.sum(unproven, dtype=jnp.int32), classify, witnessed)
    # Capacity loss is structural uncertainty, even when the returned cells
    # happen to produce a finite integral. Preserve it through the existing
    # support/status contract without changing the selected integration route.
    truncated = jnp.sum(unique, dtype=jnp.int32) > maximum_extrema + 2
    return cells, active & occupied, topology_uncertain | truncated | event_overflow


def _cartesian_projection_events(trace, w_center, rho, lens, axis):
    """Locate candidate strip boundaries in the image plane.

    Seed tangencies from projected extremes, four limb phases and an
    extra sample between possible fold crossings. Include critical points
    from that probe and from observed changes in image count. Return the
    positions, validity mask and any overflow of observed branch ends.
    """

    image_limb = trace.image_limb
    physical_mask = trace.physical_mask
    coordinate = jnp.real(image_limb * jnp.conj(axis))
    lo = jnp.argmin(jnp.where(physical_mask, coordinate, jnp.inf), axis=1)
    hi = jnp.argmax(jnp.where(physical_mask, coordinate, -jnp.inf), axis=1)
    rows = jnp.arange(image_limb.shape[0])
    branch = jnp.concatenate([image_limb[rows, lo], image_limb[rows, hi]])
    branch_valid = jnp.concatenate([jnp.any(physical_mask, axis=1)] * 2)
    phases = jnp.arange(4) * image_limb.shape[1] // 4
    scouts = image_limb[:, phases].reshape(-1)
    # Rejected algebraic roots can still seed a physical projection event.
    scout_valid = jnp.ones(scouts.shape, dtype=bool)
    probe = _critical_event_image_seeds(image_limb, physical_mask, w_center, rho, lens)
    seeds = jnp.concatenate([scouts, branch, probe.images])
    enabled = jnp.concatenate([scout_valid, branch_valid, probe.physical_mask])
    roots, valid = _refine_support_events(seeds, w_center, rho, lens, critical=False, axis=axis)
    observed, observed_valid, overflow = _observed_critical_events(trace, w_center, rho, lens)
    return (
        jnp.concatenate([roots, probe.critical_images, observed]),
        jnp.concatenate([valid & enabled, probe.critical_valid, observed_valid]),
        overflow,
    )
