"""Integrate the flux contributed by successive image-plane rings.

A sine-squared change of radius resolves the square-root behaviour
where an image first intersects a ring. Fixed and adaptive passes
share the same ring integrand and angular error estimates.
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp

from .rules import (
    G15_W_ON_GK31,
    GK31_W,
    GK31_X,
    GL19_W,
    GL19_X,
    GL23_W,
    GL23_X,
    GL47_W,
    GL47_X,
)
from ..geometry.topology import RADIAL_OK, RADIAL_TOLERANCE

Array = jnp.ndarray
# Each entry is the total child count over the original topology cell. The
# short static schedule preserves JIT shapes while refining only failed cells.
_RADIAL_SUBDIVISION_SCHEDULE = (2, 4, 8, 16)
# Kronrod 31-point rule with embedded Gauss 15-point weights. One 31-node
# radial batch supplies a high-order value and an independent error estimate.


class RadialIntegrand(NamedTuple):
    """Store flux per unit radius, its absolute error estimate, and status at a node."""

    value: Array
    error: Array
    status: Array


class RadialIntegral(NamedTuple):
    """Store a radial integral, two error estimates, and the combined status.

    ``propagated_error`` comes from the angular integrations. The total
    ``error`` also includes the difference between radial quadrature rules
    when a second rule is available.
    """

    value: Array
    error: Array
    propagated_error: Array
    status: Array


def _sine_squared_nodes(lower: Array, upper: Array, nodes: Array) -> tuple[Array, Array]:
    """Map nodes from ``[-1, 1]`` to a radial interval, returning radii and Jacobians."""

    dtype = jnp.asarray(lower).dtype
    angle = 0.25 * jnp.pi * (jnp.asarray(nodes, dtype=dtype) + 1.0)
    width = upper - lower
    radii = lower + width * jnp.sin(angle) ** 2
    jacobian = 0.25 * jnp.pi * width * jnp.sin(2.0 * angle)
    return radii, jacobian


def _evaluate_nodes(integrand, radii: Array, interval_parameter: Array | None):
    """Evaluate all radii in one interval with the same optional chart parameters."""

    if interval_parameter is None:
        return jax.vmap(integrand)(radii)
    return jax.vmap(lambda radius: integrand(radius, interval_parameter))(radii)


def _quadrature_rule(
    integrand: Callable[[Array], RadialIntegrand],
    lower: Array,
    upper: Array,
    nodes: Array,
    weights: Array,
    interval_parameter: Array | None = None,
) -> RadialIntegral:
    """Apply a single Gauss rule and propagate angular errors with absolute weights."""

    dtype = jnp.asarray(lower).dtype
    radii, jacobian = _sine_squared_nodes(lower, upper, nodes)
    evaluated = _evaluate_nodes(integrand, radii, interval_parameter)
    combined_weight = jnp.asarray(weights, dtype=dtype) * jacobian
    value = jnp.sum(combined_weight * evaluated.value)
    error = jnp.sum(jnp.abs(combined_weight) * evaluated.error)
    status = jnp.bitwise_or.reduce(evaluated.status)
    return RadialIntegral(value, error, error, status)


def _integrate_cell(
    integrand: Callable[[Array], RadialIntegrand],
    lower: Array,
    upper: Array,
    interval_parameter: Array | None = None,
) -> RadialIntegral:
    """Integrate one interval with 31 Kronrod nodes and an embedded Gauss rule.

    The 15-point Gauss estimate reuses a subset of the ring evaluations.
    Add its absolute difference from the Kronrod value to the propagated
    angular error.
    """
    dtype = jnp.asarray(lower).dtype
    kronrod_weight = jnp.asarray(GK31_W, dtype=dtype)
    gauss_weight = jnp.asarray(G15_W_ON_GK31, dtype=dtype)
    radii, jacobian = _sine_squared_nodes(lower, upper, GK31_X)
    evaluated = _evaluate_nodes(integrand, radii, interval_parameter)
    kronrod_combined_weight = kronrod_weight * jacobian
    gauss_combined_weight = gauss_weight * jacobian
    kronrod_value = jnp.sum(kronrod_combined_weight * evaluated.value)
    gauss_value = jnp.sum(gauss_combined_weight * evaluated.value)
    propagated_error = jnp.sum(jnp.abs(kronrod_combined_weight) * evaluated.error)
    embedded_error = jnp.abs(kronrod_value - gauss_value)
    error = propagated_error + embedded_error
    finite = jnp.isfinite(kronrod_value) & jnp.isfinite(error)
    status = jnp.bitwise_or(
        jnp.bitwise_or.reduce(evaluated.status),
        jnp.where(finite, jnp.int32(RADIAL_OK), jnp.int32(RADIAL_TOLERANCE)),
    )
    return RadialIntegral(kronrod_value, error, propagated_error, status)


def _integrate_cell_gl47(
    integrand: Callable[[Array], RadialIntegrand],
    lower: Array,
    upper: Array,
    interval_parameter: Array | None = None,
) -> RadialIntegral:
    """Use 47 Gauss nodes for the value and compare with an independent 23-point rule."""

    coarse = _quadrature_rule(
        integrand,
        lower,
        upper,
        GL23_X,
        GL23_W,
        interval_parameter,
    )
    fine = _quadrature_rule(
        integrand,
        lower,
        upper,
        GL47_X,
        GL47_W,
        interval_parameter,
    )
    error = fine.propagated_error + jnp.abs(fine.value - coarse.value)
    finite = jnp.isfinite(fine.value) & jnp.isfinite(error)
    status = jnp.bitwise_or(
        jnp.bitwise_or(coarse.status, fine.status),
        jnp.where(finite, jnp.int32(RADIAL_OK), jnp.int32(RADIAL_TOLERANCE)),
    )
    return RadialIntegral(fine.value, error, fine.propagated_error, status)


def _integrate_cell_gl19(
    integrand: Callable[[Array], RadialIntegrand],
    lower: Array,
    upper: Array,
    interval_parameter: Array | None = None,
) -> RadialIntegral:
    """Use 19 Gauss nodes and report only the propagated angular error."""

    result = _quadrature_rule(
        integrand, lower, upper, GL19_X, GL19_W, interval_parameter
    )
    finite = jnp.isfinite(result.value) & jnp.isfinite(result.error)
    status = jnp.bitwise_or(
        result.status,
        jnp.where(finite, jnp.int32(RADIAL_OK), jnp.int32(RADIAL_TOLERANCE)),
    )
    return result._replace(status=status)


def _refine_cell_uniform(
    integrand: Callable[[Array], RadialIntegrand],
    lower: Array,
    upper: Array,
    subdivisions: int,
    interval_parameter: Array | None = None,
) -> RadialIntegral:
    """Split an interval into equal widths and sum the Gauss–Kronrod results."""

    edges = jnp.linspace(lower, upper, subdivisions + 1)
    if interval_parameter is None:
        children = jax.vmap(lambda lo, hi: _integrate_cell(integrand, lo, hi))(edges[:-1], edges[1:])
    else:
        children = jax.vmap(lambda lo, hi: _integrate_cell(integrand, lo, hi, interval_parameter))(
            edges[:-1], edges[1:]
        )
    value = jnp.sum(children.value)
    propagated_error = jnp.sum(children.propagated_error)
    error = jnp.sum(children.error)
    status = jnp.bitwise_or.reduce(children.status)
    return RadialIntegral(value, error, propagated_error, status)


def _chunked_refined_cells(
    integrand: Callable[[Array], RadialIntegrand],
    intervals: Array,
    n_active: Array,
    chunk_size: int,
    subdivisions: int,
    interval_parameters: Array | None = None,
) -> RadialIntegral:
    """Integrate the first ``n_active`` intervals in batches with uniform subdivision.

    Return one result per original interval, with zeros for unused rows.
    """

    capacity = intervals.shape[0]
    pad = (-capacity) % chunk_size
    interval_chunks = jnp.pad(intervals, ((0, pad), (0, 0))).reshape(-1, chunk_size, 2)
    starts = jnp.arange(interval_chunks.shape[0], dtype=jnp.int32) * chunk_size
    dtype = intervals.dtype
    offsets = jnp.arange(chunk_size, dtype=jnp.int32)

    if interval_parameters is not None:
        parameter_chunks = jnp.pad(interval_parameters, (0, pad)).reshape(
            (-1, chunk_size) + interval_parameters.shape[1:]
        )

    def evaluate(inputs):
        """Skip batches beyond the active prefix and refine the others in parallel."""
        if interval_parameters is None:
            start, bounds = inputs
            parameters = None
        else:
            start, bounds, parameters = inputs

        def active(cell_bounds):
            """Reuse the first valid bounds and chart parameters in padded rows."""
            slot_active = start + offsets < n_active
            safe_bounds = jnp.where(slot_active[:, None], cell_bounds, cell_bounds[0])
            if parameters is None:
                evaluated = jax.vmap(
                    lambda interval: _refine_cell_uniform(
                        integrand,
                        interval[0],
                        interval[1],
                        subdivisions,
                    )
                )(safe_bounds)
            else:
                safe_parameters = jnp.where(
                    slot_active.reshape((chunk_size,) + (1,) * (parameters.ndim - 1)),
                    parameters,
                    parameters[0],
                )
                evaluated = jax.vmap(
                    lambda interval, parameter: _refine_cell_uniform(
                        integrand,
                        interval[0],
                        interval[1],
                        subdivisions,
                        parameter,
                    )
                )(safe_bounds, safe_parameters)
            return RadialIntegral(
                jnp.where(slot_active, evaluated.value, 0.0),
                jnp.where(slot_active, evaluated.error, 0.0),
                jnp.where(slot_active, evaluated.propagated_error, 0.0),
                jnp.where(slot_active, evaluated.status, jnp.int32(0)),
            )

        def inactive(_):
            """Return a batch of zeros without constructing subintervals."""
            return RadialIntegral(
                jnp.zeros(chunk_size, dtype=dtype),
                jnp.zeros(chunk_size, dtype=dtype),
                jnp.zeros(chunk_size, dtype=dtype),
                jnp.zeros(chunk_size, dtype=jnp.int32),
            )

        return jax.lax.cond(start < n_active, active, inactive, bounds)

    map_inputs = (
        (starts, interval_chunks) if interval_parameters is None else (starts, interval_chunks, parameter_chunks)
    )
    result = jax.lax.map(evaluate, map_inputs)
    return RadialIntegral(
        result.value.reshape(-1)[:capacity],
        result.error.reshape(-1)[:capacity],
        result.propagated_error.reshape(-1)[:capacity],
        result.status.reshape(-1)[:capacity],
    )


def fixed_radial_integral(
    integrand: Callable[[Array], RadialIntegrand],
    intervals: Array,
    n_intervals: Array,
    absolute_tolerance: Array,
    *,
    relative_tolerance: Array = 0.0,
    initial_status: Array = 0,
    chunk_size: int = 16,
    subdivisions: int = 4,
    single_cell_order: int = 31,
    interval_parameters: Array | None = None,
) -> RadialIntegral:
    """Integrate the first ``n_intervals`` rows of radial bounds in a single pass.

    Each row holds a lower and upper radius and may have a corresponding
    entry in ``interval_parameters``. For unsplit intervals, ``single_cell_order``
    selects the 19-point Gauss, 31-point Kronrod, or 47-point Gauss rule.
    The 19-point rule reports only propagated angular error. The other
    two also estimate radial error by comparison with a lower-order rule.

    When ``subdivisions`` exceeds one, use Gauss–Kronrod on each equal
    subinterval. Exceeding the combined absolute and relative tolerance
    sets ``RADIAL_TOLERANCE`` without repeating the calculation.
    """

    if not 1 <= subdivisions <= 16:
        raise ValueError("subdivisions must be between 1 and 16")
    if single_cell_order not in (19, 31, 47):
        raise ValueError("single_cell_order must be 19, 31, or 47")
    if interval_parameters is not None and (interval_parameters.shape[0] != intervals.shape[0]):
        raise ValueError("interval_parameters must have one entry per interval")
    if subdivisions == 1:
        cells = _chunked_initial_cells(
            integrand,
            intervals,
            n_intervals,
            chunk_size,
            order=single_cell_order,
            interval_parameters=interval_parameters,
        )
    else:
        cells = _chunked_refined_cells(
            integrand,
            intervals,
            n_intervals,
            chunk_size,
            subdivisions,
            interval_parameters=interval_parameters,
        )

    active = jnp.arange(intervals.shape[0]) < n_intervals
    value = jnp.sum(jnp.where(active, cells.value, 0.0))
    error = jnp.sum(jnp.where(active, cells.error, 0.0))
    propagated_error = jnp.sum(jnp.where(active, cells.propagated_error, 0.0))
    status = jnp.bitwise_or(
        jnp.asarray(initial_status, dtype=jnp.int32),
        jnp.bitwise_or.reduce(jnp.where(active, cells.status, 0)),
    )
    tolerance = absolute_tolerance + relative_tolerance * jnp.abs(value)
    status = jnp.bitwise_or(
        status,
        jnp.where(
            jnp.isfinite(value) & jnp.isfinite(error) & (error <= tolerance),
            jnp.int32(RADIAL_OK),
            jnp.int32(RADIAL_TOLERANCE),
        ),
    )
    return RadialIntegral(value, error, propagated_error, status)


def _chunked_initial_cells(
    integrand: Callable[[Array], RadialIntegrand],
    intervals: Array,
    n_active: Array,
    chunk_size: int,
    order: int = 31,
    interval_parameters: Array | None = None,
) -> RadialIntegral:
    """Apply the chosen radial rule to the active intervals in fixed-size batches."""

    capacity = intervals.shape[0]
    pad = (-capacity) % chunk_size
    chunks = jnp.pad(intervals, ((0, pad), (0, 0))).reshape(-1, chunk_size, 2)
    starts = jnp.arange(chunks.shape[0], dtype=jnp.int32) * chunk_size
    offsets = jnp.arange(chunk_size, dtype=jnp.int32)
    dtype = intervals.dtype

    if interval_parameters is not None:
        parameter_chunks = jnp.pad(interval_parameters, (0, pad)).reshape(
            (-1, chunk_size) + interval_parameters.shape[1:]
        )

    def evaluate(inputs):
        """Evaluate a batch only if it contains at least one active radial interval."""
        if interval_parameters is None:
            start, chunk = inputs
            parameters = None
        else:
            start, chunk, parameters = inputs

        def active(values):
            """Apply the selected rule and mask any duplicate rows in the last batch."""
            slot_active = start + offsets < n_active
            # A partially active chunk used to evaluate padded ``[0, 0]``
            # cells and mask their results afterwards.  Their zero radial node
            # can make the angular polynomial degenerate; reverse mode then
            # encounters ``0 * NaN`` even though the slot has zero cotangent.
            # Reusing the first valid bounds keeps the whole chunk vectorized
            # while ensuring every deliberately over-computed cell is regular.
            safe_values = jnp.where(slot_active[:, None], values, values[0])
            integrate_cell = {
                19: _integrate_cell_gl19,
                31: _integrate_cell,
                47: _integrate_cell_gl47,
            }[order]
            if parameters is None:
                evaluated = jax.vmap(lambda bounds: integrate_cell(integrand, *bounds))(safe_values)
            else:
                safe_parameters = jnp.where(
                    slot_active.reshape((chunk_size,) + (1,) * (parameters.ndim - 1)),
                    parameters,
                    parameters[0],
                )
                evaluated = jax.vmap(lambda bounds, parameter: integrate_cell(integrand, *bounds, parameter))(
                    safe_values, safe_parameters
                )
            return RadialIntegral(
                jnp.where(slot_active, evaluated.value, 0.0),
                jnp.where(slot_active, evaluated.error, 0.0),
                jnp.where(slot_active, evaluated.propagated_error, 0.0),
                jnp.where(slot_active, evaluated.status, jnp.int32(0)),
            )

        def inactive(_):
            """Return a batch of zeros without solving for angular roots."""
            return RadialIntegral(
                jnp.zeros(chunk_size, dtype=dtype),
                jnp.zeros(chunk_size, dtype=dtype),
                jnp.zeros(chunk_size, dtype=dtype),
                jnp.zeros(chunk_size, dtype=jnp.int32),
            )

        return jax.lax.cond(start < n_active, active, inactive, chunk)

    map_inputs = (starts, chunks) if interval_parameters is None else (starts, chunks, parameter_chunks)
    result = jax.lax.map(evaluate, map_inputs)
    return RadialIntegral(
        result.value.reshape(-1)[:capacity],
        result.error.reshape(-1)[:capacity],
        result.propagated_error.reshape(-1)[:capacity],
        result.status.reshape(-1)[:capacity],
    )


def adaptive_radial_integral(
    integrand: Callable[[Array], RadialIntegrand],
    intervals: Array,
    n_intervals: Array,
    absolute_tolerance: Array,
    *,
    relative_tolerance: Array = 0.0,
    initial_status: Array = 0,
    chunk_size: int = 16,
    max_subdivisions: int = 8,
) -> RadialIntegral:
    """Refine radial intervals until the global error estimate meets tolerance.

    Start with one Gauss–Kronrod evaluation per active interval. If the
    total error exceeds ``absolute_tolerance + relative_tolerance * abs(value)``,
    refine intervals whose error exceeds their share by radial width.
    A root or geometry failure prevents further subdivision.

    ``max_subdivisions`` limits the number of equal pieces per original
    interval to 1, 2, 4, 8, or 16. A remaining tolerance failure sets
    ``RADIAL_TOLERANCE`` in the returned status.
    """

    if max_subdivisions not in (1, 2, 4, 8, 16):
        raise ValueError("max_subdivisions must be one of 1, 2, 4, 8, or 16")

    initial = _chunked_initial_cells(integrand, intervals, n_intervals, chunk_size)
    active = jnp.arange(intervals.shape[0]) < n_intervals
    widths = jnp.where(active, intervals[:, 1] - intervals[:, 0], 0.0)
    total_width = jnp.maximum(jnp.sum(widths), jnp.finfo(intervals.dtype).tiny)

    # A failed angular root set cannot be repaired by radial subdivision and is
    # left for the caller's higher-level retry/reject path. Numerically valid
    # cells that miss their allocated budget are compacted and refined together,
    # retaining GPU parallelism instead of entering one scalar recursive map per
    # cell.
    def replace_failed(current, needs_refinement, subdivisions):
        """Batch the selected intervals for refinement and restore their original order."""
        n_refine = jnp.sum(needs_refinement, dtype=jnp.int32)
        sentinel = intervals.shape[0]
        refine_indices = jnp.nonzero(
            needs_refinement,
            size=intervals.shape[0],
            fill_value=sentinel,
        )[0]
        safe_indices = jnp.where(refine_indices < sentinel, refine_indices, 0)
        compact_intervals = intervals[safe_indices]
        compact_refined = _chunked_refined_cells(
            integrand,
            compact_intervals,
            n_refine,
            chunk_size,
            subdivisions,
        )
        extra_float = jnp.zeros(1, intervals.dtype)
        extra_status = jnp.zeros(1, dtype=jnp.int32)
        value = jnp.concatenate((current.value, extra_float))
        error = jnp.concatenate((current.error, extra_float))
        propagated = jnp.concatenate((current.propagated_error, extra_float))
        status = jnp.concatenate((current.status, extra_status))
        value = value.at[refine_indices].set(compact_refined.value)
        error = error.at[refine_indices].set(compact_refined.error)
        propagated = propagated.at[refine_indices].set(compact_refined.propagated_error)
        status = status.at[refine_indices].set(compact_refined.status)
        return RadialIntegral(value[:-1], error[:-1], propagated[:-1], status[:-1])

    def cells_needing_refinement(current):
        """Select intervals above their share of the tolerance if the total error is high."""

        value = jnp.sum(jnp.where(active, current.value, 0.0))
        error = jnp.sum(jnp.where(active, current.error, 0.0))
        status = jnp.bitwise_or(
            jnp.asarray(initial_status, dtype=jnp.int32),
            jnp.bitwise_or.reduce(jnp.where(active, current.status, 0)),
        )
        tolerance = absolute_tolerance + relative_tolerance * jnp.abs(value)
        global_failure = (status == RADIAL_OK) & jnp.isfinite(error) & (error > tolerance)
        local_tolerance = tolerance * widths / total_width
        return global_failure & active & (current.status == RADIAL_OK) & (current.error > local_tolerance)

    needs_refinement = cells_needing_refinement(initial)
    refined = initial
    for subdivisions in _RADIAL_SUBDIVISION_SCHEDULE:
        if subdivisions > max_subdivisions:
            break
        refined = replace_failed(refined, needs_refinement, subdivisions)
        needs_refinement = cells_needing_refinement(refined)
    value = jnp.sum(jnp.where(active, refined.value, 0.0))
    error = jnp.sum(jnp.where(active, refined.error, 0.0))
    propagated_error = jnp.sum(jnp.where(active, refined.propagated_error, 0.0))
    status = jnp.bitwise_or(
        jnp.asarray(initial_status, dtype=jnp.int32),
        jnp.bitwise_or.reduce(jnp.where(active, refined.status, 0)),
    )
    status = jnp.bitwise_or(
        status,
        jnp.where(
            jnp.isfinite(error) & (error <= absolute_tolerance + relative_tolerance * jnp.abs(value)),
            jnp.int32(RADIAL_OK),
            jnp.int32(RADIAL_TOLERANCE),
        ),
    )
    return RadialIntegral(value, error, propagated_error, status)
