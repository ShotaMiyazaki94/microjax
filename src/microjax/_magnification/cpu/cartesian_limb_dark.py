"""Cartesian inverse-ray moments with twelve inner Jacobi nodes."""

from __future__ import annotations
import jax
import jax.numpy as jnp
from .lens import lens_map
from .line_roots import line_level_set_coefficients, physical_line_level_set_roots
from .projection_moments import (
    integrate_adaptive_moments,
    limb_darkening_mu,
    profile_quadrature,
)
from .projection_support import _cartesian_support_cells_from_events
from .result import ANGULAR_MOMENT_TOPOLOGY, INVALID_ROOTS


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
