"""One trace, one selected chart, one bounded two-moment integral on CPU."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .angular_limb_dark import _mag_limb_dark_angular_moment_from_support
from .angular_projection_support import _angular_support_cells_from_events
from .cartesian_limb_dark import _mag_limb_dark_cartesian_impl
from .projection_support import _cartesian_support_cells_from_events
from .support import trace_source_limb_record
from .lens import binary_lens

Array = jnp.ndarray
ONE_SHOT_UNRESOLVED_GEOMETRY = 1 << 22


class OneShotState(NamedTuple):
    """Only trace quantities used for route selection or structural status."""

    topology_uncertain: Array
    limb_topology: Array
    ghost_residual_ratio: Array
    polar_conditioning: Array
    maximum_angular_step: Array
    active_images_min: Array
    active_images_max: Array


def _trace_state(
    w_center: Array,
    rho: Array,
    *,
    lens,
    n_limb: int,
):
    """Trace once and extract the state used by both brightness profiles."""

    trace = trace_source_limb_record(
        w_center,
        rho,
        lens=lens,
        n_limb=n_limb,
    )
    image_limb = trace.image_limb
    physical_mask = trace.physical_mask
    image_counts = trace.image_counts
    limb_topology = jnp.any(image_counts != image_counts[0])
    residual = trace.residual
    ghost_residuals = jnp.where(~physical_mask, residual, jnp.inf)
    ghost = jnp.min(ghost_residuals)
    minimum_images = lens.positions.shape[0] + 1
    invalid_count = jnp.any((image_counts < minimum_images) | ((image_counts - minimum_images) % 2 != 0))
    topology = (
        limb_topology
        | invalid_count
        | (ghost <= 4.0 * rho)
        | ~jnp.all(jnp.isfinite(jnp.where(physical_mask, image_limb, 0.0j)))
    )

    following_limb = trace.following_limb
    outgoing_edge_active = trace.outgoing_edge_active
    angular_step = trace.angular_step
    tangential_motion = jnp.sum(
        jnp.where(
            outgoing_edge_active,
            0.5 * (jnp.abs(image_limb) + jnp.abs(following_limb)) * angular_step,
            0.0,
        )
    )
    radial_motion = jnp.sum(jnp.where(outgoing_edge_active, trace.radial_step, 0.0))
    motion_floor = 128.0 * jnp.finfo(w_center.real.dtype).eps
    polar_conditioning = tangential_motion / jnp.maximum(radial_motion, motion_floor)
    state = OneShotState(
        topology,
        limb_topology,
        ghost / jnp.maximum(rho, jnp.finfo(rho.dtype).tiny),
        polar_conditioning,
        jnp.max(jnp.where(outgoing_edge_active, angular_step, 0.0)),
        jnp.min(image_counts),
        jnp.max(image_counts),
    )
    return trace, state


def _select_chart(limb_trace, state, w_center):
    """Compare x/y projections and polar motion from the same image trace."""
    image_limb = limb_trace.image_limb
    minimum_images = 3 if image_limb.shape[0] == 5 else 4
    physical_mask = limb_trace.physical_mask
    branch_end = ~limb_trace.previous_mask | ~limb_trace.following_mask

    def projection_diagnostics(axis):
        projected = jnp.real(image_limb * jnp.conjugate(axis))
        projected_previous = jnp.real(limb_trace.previous_limb * jnp.conjugate(axis))
        projected_following = jnp.real(limb_trace.following_limb * jnp.conjugate(axis))
        # A sampled turn still contributes an extremum at a fold transition.
        projected_turn = (projected - projected_previous) * (projected_following - projected) <= 0.0
        extrema = jnp.sum(physical_mask & (projected_turn | branch_end), dtype=jnp.int32)
        lower = jnp.min(jnp.where(physical_mask, projected, jnp.inf))
        upper = jnp.max(jnp.where(physical_mask, projected, -jnp.inf))
        span = jnp.maximum(upper - lower, 128.0 * jnp.finfo(w_center.real.dtype).eps)
        steps = jnp.where(limb_trace.outgoing_edge_active, jnp.abs(projected_following - projected), 0.0)
        return extrema, jnp.max(steps) / span

    x_axis = jnp.asarray(1.0 + 0.0j, dtype=w_center.dtype)
    y_axis = jnp.asarray(0.0 + 1.0j, dtype=w_center.dtype)
    x_extrema, x_step = projection_diagnostics(x_axis)
    y_extrema, y_step = projection_diagnostics(y_axis)
    # Closed image loops have paired extrema. Prefer the projection with
    # valid parity, then the count nearest two extrema per image.
    always_minimum_images = (state.active_images_min == minimum_images) & (state.active_images_max == minimum_images)
    expected_extrema = 2 * minimum_images
    y_closer = jnp.abs(y_extrema - expected_extrema) < jnp.abs(x_extrema - expected_extrema)
    x_odd = (x_extrema % 2) != 0
    y_odd = (y_extrema % 2) != 0
    use_y = always_minimum_images & ((x_odd & ~y_odd) | ((x_odd == y_odd) & y_closer))
    axis = jnp.where(use_y, y_axis, x_axis)
    # A closed projected image loop has paired extrema.  An odd number of
    # sampled turns together with a large traced angular jump identifies a
    # branch whose narrow turning sector is poorly represented by Cartesian
    # nodes. Route that trace to the polar integral.
    source_phase_step = 2.0 * jnp.pi / jnp.asarray(image_limb.shape[1], dtype=w_center.real.dtype)
    underresolved_projected_turn = jnp.where(use_y, y_odd, x_odd) & (
        state.maximum_angular_step > 0.3 * source_phase_step
    )
    # Compare unresolved image motion per trace sample in both coordinates.
    polar_motion_score = state.polar_conditioning * (
        state.maximum_angular_step / jnp.maximum(source_phase_step, 1.0e-30)
    )
    # Closed traces compare against the larger of the two projected gaps.
    cartesian_motion_score = jnp.maximum(x_step, y_step)
    # At a fold, compare against the selected Cartesian axis.
    cartesian_selected_score = jnp.where(use_y, y_step, x_step)
    prefer_polar_at_fold = (
        state.limb_topology
        & (state.active_images_min == minimum_images)
        & (state.active_images_max == minimum_images + 2)
        & (state.polar_conditioning > 1.0)
        & (polar_motion_score > cartesian_selected_score)
    )
    prefer_polar_on_closed_trace = ~state.limb_topology & (
        state.topology_uncertain | underresolved_projected_turn | (polar_motion_score > cartesian_motion_score)
    )
    cartesian_resolved = always_minimum_images & ~state.topology_uncertain & (cartesian_motion_score <= 4.0e-4)
    use_polar = (
        (state.maximum_angular_step > 0.004 * source_phase_step)
        & (prefer_polar_at_fold | prefer_polar_on_closed_trace)
        & ~cartesian_resolved
    )
    return axis, jax.lax.stop_gradient(use_polar)


def mag_cpu_one_shot(w_center, rho, *, lens, u1=0.0):
    """Integrate uniform and linear-LD moments on a shared geometry.

    The 112-point limb trace and bounded quadrature are fixed. Both moments
    control allocation, including at u1=0. A structural warning preserves
    the best-effort value and never triggers a second chart or a retry.
    """
    w_center = jnp.asarray(w_center)
    rho = jnp.asarray(rho, dtype=w_center.real.dtype)
    u1 = jnp.asarray(u1, dtype=w_center.real.dtype)
    trace, state = _trace_state(w_center, rho, lens=lens, n_limb=112)
    axis, use_polar = _select_chart(trace, state, w_center)

    def cartesian(_):
        support = _cartesian_support_cells_from_events(
            w_center,
            rho,
            lens=lens,
            trace=trace,
            axis=axis,
            topology_uncertain=state.topology_uncertain,
        )
        return _mag_limb_dark_cartesian_impl(
            w_center,
            rho,
            lens=lens,
            u1=u1,
            axis=axis,
            support=support,
        )

    def angular(_):
        support = _angular_support_cells_from_events(
            w_center,
            rho,
            lens=lens,
            trace=trace,
            minimum_ghost_residual=state.ghost_residual_ratio * rho,
            limb_topology=state.limb_topology,
        )
        return _mag_limb_dark_angular_moment_from_support(
            w_center,
            rho,
            lens=lens,
            u1=u1,
            support=support,
        )

    result = jax.lax.cond(use_polar, angular, cartesian, operand=None)
    minimum_images = lens.positions.shape[0] + 1
    trace_valid = (
        jnp.all((trace.image_counts >= minimum_images) & ((trace.image_counts - minimum_images) % 2 == 0))
        & (~state.topology_uncertain | jnp.isfinite(state.ghost_residual_ratio))
        & jnp.isfinite(state.polar_conditioning)
        & jnp.isfinite(state.maximum_angular_step)
    )
    buried_unresolved = (
        (state.active_images_min == minimum_images)
        & (state.active_images_max == minimum_images)
        & (state.ghost_residual_ratio >= 100.0)
        & (state.ghost_residual_ratio < 1000.0)
        & (state.polar_conditioning >= 1000.0)
    )
    return result._replace(
        status=result.status
        | jnp.where(
            trace_valid & ~buried_unresolved,
            jnp.int32(0),
            jnp.int32(ONE_SHOT_UNRESOLVED_GEOMETRY),
        )
    )


def mag_binary_cpu_one_shot(w_center, rho, *, s, q, u1=0.0):
    return mag_cpu_one_shot(w_center, rho, lens=binary_lens(s, q), u1=u1)
