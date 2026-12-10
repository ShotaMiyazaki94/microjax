"""Polar inverse-ray moments with twelve inner Jacobi nodes."""

from __future__ import annotations
import jax
import jax.numpy as jnp
from .lens import lens_map
from .angular_moment import _physical_ray_intervals
from .angular_projection_support import _angular_support_cells_from_events
from .projection_moments import (
    integrate_adaptive_moments,
    limb_darkening_mu,
    profile_quadrature,
)
from .result import ANGULAR_MOMENT_EXHAUSTED, ANGULAR_MOMENT_SUPPORT, INVALID_ROOTS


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


def integrate_polar_images(w_center, rho, *, lens, trace):
    """Find the occupied angular intervals and integrate their uniform and limb-darkening moments."""
    cells, active, support_valid = _angular_support_cells_from_events(w_center, rho, lens=lens, trace=trace)
    integral = integrate_adaptive_moments(
        lambda theta: _profile_ray_moments(theta, w_center, rho, lens=lens), cells, active
    )
    status = jnp.where(support_valid, jnp.int32(0), jnp.int32(ANGULAR_MOMENT_SUPPORT))
    status |= jnp.where(integral.status == 0, jnp.int32(0), jnp.int32(INVALID_ROOTS | ANGULAR_MOMENT_EXHAUSTED))
    return integral.value, status
