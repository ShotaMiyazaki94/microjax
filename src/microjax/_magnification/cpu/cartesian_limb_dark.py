"""Cartesian inverse-ray moments with twelve inner Jacobi nodes."""

from __future__ import annotations
import jax
import jax.numpy as jnp
from .lens import lens_map
from .line_roots import line_level_set_coefficients, physical_line_level_set_roots
from .projection_moments import (
    integrate_adaptive_moments,
    limb_darkening_mu,
    magnification_from_moments,
    profile_quadrature,
)
from .result import CpuMagnificationResult, INVALID_ROOTS, NONFINITE
from .angular_moment import ANGULAR_MOMENT_TOPOLOGY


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


def _mag_limb_dark_cartesian_impl(w_center, rho, *, lens, u1, axis, support):
    """Integrate one traced Cartesian support with the shared bounded allocator."""
    cells, active, topology_uncertain = support
    integral = integrate_adaptive_moments(
        lambda x: _strip_profile_moments(x, w_center, rho, lens=lens, axis=axis), cells, active
    )
    magnification = magnification_from_moments(integral.value, rho, u1)
    status = (
        jnp.where(topology_uncertain, jnp.int32(ANGULAR_MOMENT_TOPOLOGY), jnp.int32(0))
        | jnp.where(integral.status == 0, jnp.int32(0), jnp.int32(INVALID_ROOTS))
        | jnp.where(jnp.isfinite(magnification), jnp.int32(0), jnp.int32(NONFINITE))
    )
    return CpuMagnificationResult(magnification, status)
