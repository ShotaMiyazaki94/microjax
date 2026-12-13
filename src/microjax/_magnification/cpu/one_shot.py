"""Compute the magnification of one finite source on the CPU.

Trace the limb to choose between parallel strips and polar rays. Integrate
image area and the limb-darkening term in those coordinates, then combine
them to obtain the ratio of lensed to unlensed flux.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .cartesian import integrate_cartesian_images
from .polar import integrate_polar_images
from .polar_tangency import angular_candidates
from .projection_moments import magnification_from_moments
from .result import CpuMagnificationResult, NONFINITE, ONE_SHOT_UNRESOLVED_GEOMETRY
from .support import trace_source_limb

Array = jnp.ndarray


def mag_cpu_one_shot(w_center, rho, *, lens, u1=0.0):
    """Integrate the images of one disk centred at ``w_center`` with radius ``rho``.

    A 112-point limb trace sets the geometry. Image area and the integral
    of the limb-darkening term both guide refinement, even at ``u1=0``.
    A warning preserves the result from the selected coordinates without
    triggering a second integration.
    """
    w_center = jnp.asarray(w_center)
    rho = jnp.asarray(rho, dtype=w_center.real.dtype)
    u1 = jnp.asarray(u1, dtype=w_center.real.dtype)
    trace, state = _trace_state(w_center, rho, lens=lens, n_limb=112)
    axis, use_polar = _select_chart(trace, state, w_center)

    moments, integration_status = jax.lax.cond(
        use_polar,
        lambda: integrate_polar_images(w_center, rho, lens=lens, trace=trace),
        lambda: integrate_cartesian_images(
            w_center, rho, lens=lens, trace=trace, axis=axis, topology_uncertain=state.topology_uncertain
        ),
    )
    magnification = magnification_from_moments(moments, rho, u1)
    status = (
        state.status | integration_status | jnp.where(jnp.isfinite(magnification), jnp.int32(0), jnp.int32(NONFINITE))
    )
    return CpuMagnificationResult(magnification, status)


class OneShotState(NamedTuple):
    """Image counts, motion and warning flags used to choose the integration coordinates."""

    topology_uncertain: Array
    image_count_changes: Array
    minimum_images_only: Array
    spans_one_extra_pair: Array
    tangential_to_radial_motion: Array
    maximum_angular_step: Array
    status: Array


def _trace_state(
    w_center: Array,
    rho: Array,
    *,
    lens,
    n_limb: int,
):
    """Return the limb trace and diagnostics for choosing strips or rays.

    Changes in image count and small lens-equation residuals of rejected
    roots can signal a nearby caustic. Compare tangential and radial travel
    only on edges with a physical image and equal counts at both ends.
    """

    trace = trace_source_limb(
        w_center,
        rho,
        lens=lens,
        n_limb=n_limb,
    )
    image_limb = trace.image_limb
    physical_mask = trace.physical_mask
    image_counts = trace.image_counts
    fewest, most = jnp.min(image_counts), jnp.max(image_counts)
    image_count_changes = fewest != most
    residual = trace.residual
    ghost_residuals = jnp.where(~physical_mask, residual, jnp.inf)
    ghost = jnp.min(ghost_residuals)
    minimum_images = lens.positions.shape[0] + 1
    invalid_count = jnp.any((image_counts < minimum_images) | ((image_counts - minimum_images) % 2 != 0))
    topology_uncertain = (
        image_count_changes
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
    tangential_to_radial_motion = tangential_motion / jnp.maximum(radial_motion, motion_floor)
    ghost_ratio = ghost / jnp.maximum(rho, jnp.finfo(rho.dtype).tiny)
    maximum_angular_step = jnp.max(jnp.where(outgoing_edge_active, angular_step, 0.0))
    minimum_images_only = (fewest == minimum_images) & (most == minimum_images)
    spans_one_extra_pair = (fewest == minimum_images) & (most == minimum_images + 2)
    trace_valid = (
        ~invalid_count
        & (~topology_uncertain | jnp.isfinite(ghost_ratio))
        & jnp.isfinite(tangential_to_radial_motion)
        & jnp.isfinite(maximum_angular_step)
    )
    buried_unresolved = (
        minimum_images_only & (ghost_ratio >= 100.0) & (ghost_ratio < 1000.0) & (tangential_to_radial_motion >= 1000.0)
    )
    status = jnp.where(trace_valid & ~buried_unresolved, jnp.int32(0), jnp.int32(ONE_SHOT_UNRESOLVED_GEOMETRY))
    state = OneShotState(
        topology_uncertain=topology_uncertain,
        image_count_changes=image_count_changes,
        minimum_images_only=minimum_images_only,
        spans_one_extra_pair=spans_one_extra_pair,
        tangential_to_radial_motion=tangential_to_radial_motion,
        maximum_angular_step=maximum_angular_step,
        status=status,
    )
    return trace, state


def _projected_extrema_and_gap(trace, axis):
    """Count projected turns and branch ends and measure the largest gap.

    The gap is the largest projected step divided by the full span along ``axis``.
    """
    projected = jnp.real(trace.image_limb * jnp.conjugate(axis))
    previous = jnp.real(trace.previous_limb * jnp.conjugate(axis))
    following = jnp.real(trace.following_limb * jnp.conjugate(axis))
    turns = (projected - previous) * (following - projected) <= 0.0
    branch_end = ~trace.previous_mask | ~trace.following_mask
    extrema = jnp.sum(trace.physical_mask & (turns | branch_end), dtype=jnp.int32)
    lower = jnp.min(jnp.where(trace.physical_mask, projected, jnp.inf))
    upper = jnp.max(jnp.where(trace.physical_mask, projected, -jnp.inf))
    span = jnp.maximum(upper - lower, 128.0 * jnp.finfo(axis.real.dtype).eps)
    steps = jnp.where(trace.outgoing_edge_active, jnp.abs(following - projected), 0.0)
    return extrema, jnp.max(steps) / span


def _select_chart(trace, state, w_center):
    """Return a Cartesian projection axis and a flag selecting polar rays.

    Strips usually suffice for compact images. Long arcs or a missed turn
    on a closed loop can favour rays. When image counts change, consider
    rays only for one extra pair with predominantly tangential motion.
    The step and gap thresholds are sampling heuristics.
    """
    x_axis = jnp.asarray(1.0 + 0.0j, dtype=w_center.dtype)
    y_axis = jnp.asarray(0.0 + 1.0j, dtype=w_center.dtype)
    x_extrema, x_gap = _projected_extrema_and_gap(trace, x_axis)
    y_extrema, y_gap = _projected_extrema_and_gap(trace, y_axis)
    # On minimum-image loops, prefer even extrema, then the count closest to two per image. Ties keep x.
    expected_extrema = 2 * trace.image_counts[0]
    y_closer = jnp.abs(y_extrema - expected_extrema) < jnp.abs(x_extrema - expected_extrema)
    x_odd = (x_extrema % 2) != 0
    y_odd = (y_extrema % 2) != 0
    use_y = state.minimum_images_only & jnp.where(x_odd == y_odd, y_closer, x_odd)
    axis = jnp.where(use_y, y_axis, x_axis)

    source_phase_step = 2.0 * jnp.pi / jnp.asarray(trace.image_limb.shape[1], dtype=w_center.real.dtype)
    angular_step = state.maximum_angular_step
    polar_score = state.tangential_to_radial_motion * (angular_step / source_phase_step)
    max_xy_gap = jnp.maximum(x_gap, y_gap)

    # Closed loops have paired extrema. An odd total with a large angular step suggests a missed turn.
    possible_missed_turn = jnp.where(use_y, y_odd, x_odd) & (angular_step > 0.3 * source_phase_step)
    well_sampled_in_xy = state.minimum_images_only & ~state.topology_uncertain & (max_xy_gap <= 4.0e-4)
    polar_for_loops = ~well_sampled_in_xy & (
        state.topology_uncertain | possible_missed_turn | (polar_score > max_xy_gap)
    )

    # At a fold the Cartesian axis is x. Switch when an extra image pair appears and tangential motion dominates.
    polar_for_fold = state.spans_one_extra_pair & (state.tangential_to_radial_motion > 1.0) & (polar_score > x_gap)
    appreciable_angular_step = angular_step > 0.004 * source_phase_step
    use_polar = appreciable_angular_step & jnp.where(state.image_count_changes, polar_for_fold, polar_for_loops)
    # A tiny third-lens image can switch root slots repeatedly. Its apparent
    # branch ends can crowd out every turn of a bright image in the polar list.
    if trace.image_limb.shape[0] == 10:
        candidates, capacity, _, _ = angular_candidates(trace)
        use_polar &= jnp.sum(candidates) <= capacity
    return axis, jax.lax.stop_gradient(use_polar)
