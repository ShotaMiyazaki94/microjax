"""Integrate the source brightness along the illuminated arcs of a ring.

A sine-squared change of angle clusters quadrature nodes at both ends
of an arc, where the limb-darkening law can have a steep gradient.
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp

from ..roots.angular import (
    ANGULAR_OK,
    ANGULAR_ROOT_FAILURE,
    AngularIntervals,
)
from .rules import G15_W_ON_GK31, GK31_W, GK31_X

Array = jnp.ndarray


class AngularIntegral(NamedTuple):
    """Store the ring's brightness integral over angle, its error estimate, and status."""

    value: Array
    error: Array
    status: Array


def _integrate_interval(integrand: Callable[[Array], Array], lower: Array, upper: Array) -> tuple[Array, Array, Array]:
    """Return the Kronrod integral, its difference from Gauss, and a finiteness flag."""

    dtype = jnp.asarray(lower).dtype
    x = jnp.asarray(GK31_X, dtype=dtype)
    angle = 0.25 * jnp.pi * (x + 1.0)
    width = upper - lower
    theta = lower + width * jnp.sin(angle) ** 2
    jacobian = 0.25 * jnp.pi * width * jnp.sin(2.0 * angle)
    values = jax.vmap(integrand)(theta)
    kronrod = jnp.sum(jnp.asarray(GK31_W, dtype=dtype) * jacobian * values)
    gauss = jnp.sum(jnp.asarray(G15_W_ON_GK31, dtype=dtype) * jacobian * values)
    finite = jnp.isfinite(kronrod) & jnp.isfinite(gauss)
    return kronrod, jnp.abs(kronrod - gauss), finite


def _integrate_interval_subdivided(
    integrand: Callable[[Array], Array],
    lower: Array,
    upper: Array,
    subdivisions: int,
) -> tuple[Array, Array, Array]:
    """Split an arc into equal angles and sum the integrals and absolute errors."""

    if subdivisions == 1:
        return _integrate_interval(integrand, lower, upper)
    edges = jnp.linspace(lower, upper, subdivisions + 1)
    value, error, finite = jax.vmap(lambda lo, hi: _integrate_interval(integrand, lo, hi))(edges[:-1], edges[1:])
    return jnp.sum(value), jnp.sum(error), jnp.all(finite)


def integrate_angular_profile(
    integrand: Callable[[Array], Array],
    intervals: AngularIntervals,
    *,
    endpoint_value_bound: Array = 0.0,
    subdivisions: int = 1,
) -> AngularIntegral:
    """Integrate ``integrand(theta)`` over all active arcs of one ring.

    Split each arc into one, two, or four parts. For each part, compare
    the 15-point Gauss and 31-point Kronrod estimates. Multiply the root
    uncertainty by ``endpoint_value_bound``, a bound on the absolute limb
    intensity, and add it to the quadrature error estimate.
    """

    if subdivisions not in (1, 2, 4):
        raise ValueError("subdivisions must be one of 1, 2, or 4")

    active = jnp.arange(intervals.intervals.shape[0]) < intervals.n_intervals

    def integrate_nonempty(bounds):
        """Sum the active arcs and combine quadrature and boundary uncertainties."""
        # Duplicate the first physical interval into inactive static slots.
        # Evaluating their padded ``[0, 0]`` bounds can hit the square-root
        # singularity of a limb profile and poison reverse mode through a
        # zero cotangent. The duplicated results are still masked below.
        safe_bounds = jnp.where(active[:, None], bounds, bounds[0])
        values, errors, finite = jax.vmap(
            lambda pair: _integrate_interval_subdivided(integrand, pair[0], pair[1], subdivisions)
        )(safe_bounds)
        value = jnp.sum(jnp.where(active, values, 0.0))
        embedded_error = jnp.sum(jnp.where(active, errors, 0.0))
        error = embedded_error + jnp.abs(endpoint_value_bound) * intervals.error
        all_finite = jnp.all(jnp.where(active, finite, True)) & jnp.isfinite(error)
        status = jnp.bitwise_or(
            intervals.status,
            jnp.where(
                all_finite,
                jnp.int32(ANGULAR_OK),
                jnp.int32(ANGULAR_ROOT_FAILURE),
            ),
        )
        return AngularIntegral(value, error, status)

    def integrate_empty(_):
        """Return zero flux while retaining any uncertainty in the boundary roots."""
        dtype = intervals.intervals.dtype
        error = jnp.abs(endpoint_value_bound) * intervals.error
        status = jnp.bitwise_or(
            intervals.status,
            jnp.where(
                jnp.isfinite(error),
                jnp.int32(ANGULAR_OK),
                jnp.int32(ANGULAR_ROOT_FAILURE),
            ),
        )
        return AngularIntegral(jnp.asarray(0.0, dtype=dtype), error, status)

    return jax.lax.cond(
        intervals.n_intervals > 0,
        integrate_nonempty,
        integrate_empty,
        intervals.intervals,
    )
