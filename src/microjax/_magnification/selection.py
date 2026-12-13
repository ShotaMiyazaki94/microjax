"""Decide where a finite source needs image-plane integration.

Near a caustic the disk can include another pair of images, so a small
multipole correction at its centre alone is insufficient. The tests here
also examine nonphysical polynomial roots and the proximity of cusps
and planetary caustics.
"""

from __future__ import annotations

from functools import partial

import jax.numpy as jnp
from jax import jit, lax

from microjax.lens_geometry import binary_geometry
from microjax.multipole import mag_hexadecapole
from microjax.point_source import _images_point_source

Array = jnp.ndarray


@partial(jit, static_argnames=("nlenses"))
def _caustics_proximity_test(
    w: Array,
    z: Array,
    z_mask: Array,
    rho: float,
    delta_mu_multi: Array,
    nlenses: int = 2,
    c_m: float = 1e-02,
    gamma: float = 0.02,
    c_f: float = 4.0,
    rho_min: float = 1e-03,
    **params,
) -> Array:
    """Return a boolean mask of sources that pass the caustic checks.

    ``w`` and the image candidates ``z`` use the midpoint frame. The leading
    axis of ``z`` and ``z_mask`` enumerates polynomial roots. The first test
    combines the absolute multipole correction with a cusp estimate. The
    second asks whether a pair of rejected roots could become physical
    within the disk. For a triple, the closest such pair sets the limit.

    ``True`` permits the approximation subject to the caller's other checks.
    """
    if nlenses == 2:
        a, e1 = params["a"], params["e1"]
        lens_positions = jnp.asarray([a, -a])
        lens_masses = jnp.asarray([e1, 1.0 - e1])

    elif nlenses == 3:
        a, e1, e2 = params["a"], params["e1"], params["e2"]
        if "r3_complex" in params:
            r3_complex = params["r3_complex"]
        else:
            r3_complex = params["r3"] * jnp.exp(1j * params["psi"])
        lens_positions = jnp.asarray([a, -a, r3_complex])
        lens_masses = jnp.asarray([e1, e2, 1.0 - e1 - e2])
    else:
        raise ValueError("nlenses must be 2 or 3")

    # A moving binary has one column per source. Broadcast over images only.
    expansion = (1,) * z.ndim
    positions = lens_positions[:, None, :] if lens_positions.ndim == 2 else lens_positions.reshape((-1,) + expansion)
    masses = lens_masses.reshape((-1,) + expansion)

    def derivative_sum(value, power):
        """Sum inverse powers of the lens separations with the mass fractions as weights."""
        return jnp.sum(
            masses / (value[None, ...] - positions) ** power,
            axis=0,
        )

    def f(value):
        """Evaluate the negative deflection term at the supplied complex coordinate."""
        return -derivative_sum(value, 1)

    def f_p(value):
        """Evaluate the first derivative used in the Jacobian factors."""
        return derivative_sum(value, 2)

    def f_pp(value):
        """Evaluate the second derivative needed for the cusp and false-image tests."""
        return -2.0 * derivative_sum(value, 3)

    zbar = jnp.conjugate(z)
    zhat = jnp.conjugate(w) - f(z)

    # Derivatives
    fp_z = f_p(z)
    fpp_z = f_pp(z)
    fp_zbar = f_p(zbar)
    fp_zhat = f_p(zhat)
    fpp_zbar = f_pp(zbar)
    J = 1.0 - jnp.abs(fp_z * fp_zbar)

    # Multipole test and cusp test
    mu_cusp = 6 * jnp.imag(3 * fp_zbar**3.0 * fpp_z**2.0) / J**5 * (rho + rho_min) ** 2
    mu_cusp = jnp.sum(jnp.abs(mu_cusp) * z_mask, axis=0)
    test_multipole_and_cusp = gamma * mu_cusp + delta_mu_multi < c_m

    # False images test
    Jhat = 1 - jnp.abs(fp_z * fp_zhat)
    factor = jnp.abs(J * Jhat**2 / (Jhat * fpp_zbar * fp_z - jnp.conjugate(Jhat) * fpp_z * fp_zbar * fp_zhat))
    if nlenses == 2:
        # A binary polynomial has one conjugate ghost pair, so the historical
        # half-sum estimates that pair's caustic distance.
        false_image_scale = 0.5 * (~z_mask * factor).sum(axis=0)
    else:
        # A triple polynomial can carry several unrelated ghost pairs. Summing
        # all six false-root scales lets distant pairs hide the one that is
        # about to become physical. Every pair must therefore clear the guard.
        false_image_scale = jnp.min(jnp.where(~z_mask, factor, jnp.inf), axis=0)
    test_false_images = jnp.all(z_mask, axis=0) | (false_image_scale > c_f * (rho + rho_min))
    return test_false_images & test_multipole_and_cusp


def _planetary_caustic_test(w: Array, rho: float, *, a, e1, c_p: float = 2.0) -> Array:
    """Test whether a small companion's caustic is safely away from the source.

    Compare the distance from ``w`` to the estimated centre in the midpoint
    frame with a scale set by the source radius and the caustic size.
    The caller applies this test only for ``q < 0.01``.
    """
    s = 2 * a
    q = e1 / (1.0 - e1)
    # The leading-order centre s - 1/s relative to the primary is a - 1/s
    # relative to the midpoint used by w.
    w_pc = a - 1 / s
    delta_pc = 3 * jnp.sqrt(q) / s
    return (w_pc - w).real ** 2 + (w_pc - w).imag ** 2 > c_p * (rho**2 + delta_pc**2)


def _binary_prefilter(
    w_points: Array,
    rho: float,
    u1: float,
    s: float | Array,
    q: float,
    c_m: float = 1.0e-2,
    c_f: float = 5.0,
    gamma: float = 2.0e-2,
) -> tuple[Array, Array, Array, Array]:
    """Estimate binary magnifications and flag positions for full integration.

    Pass source positions in the binary centre-of-mass frame and either a
    fixed separation or one separation per position. The four
    outputs are the estimate for ``u1``, an acceptance mask, the absolute
    multipole correction and a magnification scale floored at one.

    The last two outputs and the selection tests use a uniform disk. This
    keeps the decision to integrate independent of the brightness profile.
    The CPU solver applies an additional relative correction threshold.
    """

    if jnp.ndim(s) > 1 or jnp.shape(s) not in ((), jnp.shape(w_points)):
        raise ValueError("s must be a scalar or a 1-D array matching w_points")
    lens = binary_geometry(s, q)
    w_points_shifted = w_points - lens.shifted

    z, z_mask = _images_point_source(w_points_shifted, nlenses=2, a=lens.a, e1=lens.e1)
    # One geometric expansion supplies both the requested coefficient and
    # the coefficient-independent (u1=0) shortcut gate. The singleton image
    # axis broadcasts only the final profile weights, including when u1=0.
    magnification, correction = mag_hexadecapole(
        z[..., None],
        z_mask[..., None],
        rho,
        nlenses=2,
        u1=jnp.stack((u1, jnp.zeros_like(u1))),
        a=lens.a[:, None] if jnp.ndim(s) else lens.a,
        e1=lens.e1,
    )
    mu_multi = magnification[..., 0]
    trigger_mu_multi = magnification[..., 1]
    trigger_delta_mu_multi = correction[..., 1]
    test1 = _caustics_proximity_test(
        w_points_shifted,
        z,
        z_mask,
        rho,
        trigger_delta_mu_multi,
        nlenses=2,
        a=lens.a,
        e1=lens.e1,
        c_m=c_m,
        c_f=c_f,
        gamma=gamma,
    )
    accepted = lax.cond(
        q < 0.01,
        lambda _: test1 & _planetary_caustic_test(w_points_shifted, rho, a=lens.a, e1=lens.e1),
        lambda _: test1,
        operand=None,
    )
    trigger_scale = jnp.maximum(jnp.abs(trigger_mu_multi), 1.0)
    return mu_multi, accepted, trigger_delta_mu_multi, trigger_scale
