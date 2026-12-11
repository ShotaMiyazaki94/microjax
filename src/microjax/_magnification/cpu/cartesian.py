"""Integrate Cartesian image strips bounded by projection tangencies and critical crossings."""

import jax
import jax.numpy as jnp

from .lens import lens_map
from .line_roots import line_level_set_coefficients, line_level_set_roots, physical_line_level_set_roots
from .projection_moments import integrate_adaptive_moments, limb_darkening_mu, profile_quadrature
from .result import ANGULAR_MOMENT_TOPOLOGY, INVALID_ROOTS
from .support_events import _critical_event_image_seeds, _observed_critical_events, _refine_support_events


def integrate_cartesian_images(w_center, rho, *, lens, trace, axis, topology_uncertain):
    """Find the occupied strips and integrate their uniform and limb-darkening moments."""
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
    coefficients = jax.vmap(lambda x: line_level_set_coefficients(x * axis, 1j * axis, w_center, rho, lens=lens))(
        abscissa
    )
    roots = physical_line_level_set_roots(abscissa * axis, 1j * axis, w_center, rho, lens=lens)
    real = roots.imag == 0
    residual = jnp.abs(jax.vmap(jnp.polyval)(coefficients, roots))
    valid = real & (residual <= 2.0e-7)
    ordered = jnp.sort(jnp.where(valid, roots.real, jnp.inf), axis=-1)
    root_count = jnp.sum(valid, axis=-1, dtype=jnp.int32)
    pair = jnp.arange(0, roots.shape[-1], 2)
    active = pair[None, :] + 1 < root_count[:, None]
    lower = jnp.where(active, ordered[:, pair], 0.0)
    upper = jnp.where(active, ordered[:, pair + 1], 0.0)
    invalid = jnp.sum((~valid) & real, axis=-1, dtype=jnp.int32) + jnp.mod(root_count, 2)
    nodes, weights, jacobi_weight = profile_quadrature(w_center.real.dtype)

    def one_strip(x, lo, hi, interval_active):
        midpoint = 0.5 * (lo + hi)
        half_width = 0.5 * (hi - lo)
        ordinate = midpoint[:, None] + half_width[:, None] * nodes[None, :]
        images = x * axis + ordinate * (1j * axis)
        mu = limb_darkening_mu(lens_map(images, lens), w_center, rho, interval_active[:, None])
        profile = half_width * jnp.sum(weights[None, :] * (mu / jacobi_weight[None, :]), axis=-1)
        return (jnp.sum(jnp.where(interval_active, hi - lo, 0.0)), jnp.sum(jnp.where(interval_active, profile, 0.0)))

    uniform, profile = jax.vmap(one_strip)(abscissa, lower, upper, active)
    return jnp.stack((uniform, profile), axis=-1), invalid


def _cartesian_support_cells_from_events(
    w_center,
    rho,
    *,
    lens,
    trace,
    axis,
    topology_uncertain,
):
    """Sort physical events and integrate only cells with image evidence.

    The fixed output has ``maximum_extrema + 1`` cells. Finite Newton seeds
    do not certify event completeness. A physical trace point therefore
    proves occupancy independently of the midpoint classifier; it must not
    be discarded when an unobserved projection turn lies inside a cell.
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
    """Resolve projection and critical events with one common seed schedule."""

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
