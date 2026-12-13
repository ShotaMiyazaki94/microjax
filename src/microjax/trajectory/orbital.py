"""Project a binary-lens orbit onto the sky.

At the reference epoch the projected binary lies along the local x axis.
In units of the initial projected separation, its 3D position and velocity
are (1, 0, szs) and (w1, w2, w3). Both bound orbit models propagate these
vectors directly, so a circular orbit needs no periastron direction.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from ._kepler import solve_kepler_newton

Array = jnp.ndarray


def linear_orbital_motion(
    t: float | Array,
    s0: float,
    alpha0: float,
    ds_dt: float = 0.0,
    dalpha_dt: float = 0.0,
    tref: float = 0.0,
) -> tuple[Array, Array]:
    """Advance the projected separation and lens-axis angle at constant rates.

    For ``dt = t - tref``, return ``(s0 + ds_dt * dt, alpha0 + dalpha_dt * dt)``
    with each result shaped like ``t``. The rates are in Einstein radii and
    radians per unit time. The lens rotation rate ``dalpha_dt`` corresponds
    to ``dtheta_dt`` in :func:`~microjax.make_linear_binary_lightcurve`.
    """
    dt = jnp.asarray(t) - tref
    return s0 + ds_dt * dt, alpha0 + dalpha_dt * dt


def to_rotating_lens_frame(w: complex | Array, alpha: float | Array) -> Array:
    """Express a complex sky position ``w`` in the binary-lens frame.

    Measure ``alpha`` counterclockwise from the sky frame's real axis to
    the lens axis in radians. The rotation ``w * exp(-1j * alpha)`` places
    both lenses on the real axis and preserves the origin.
    """
    return jnp.asarray(w) * jnp.exp(-1j * jnp.asarray(alpha))


def _project_orbit(s0, alpha0, w1, w2, w3, szs, f, g):
    """Project the propagated separation vector f * r0 + g * v0 onto the sky."""
    x = f + g * w1
    y = g * w2
    z = f * szs + g * w3
    return s0 * jnp.sqrt(x * x + y * y), alpha0 + jnp.arctan2(y, x), s0 * z


def circular_orbital_motion(
    t: float | Array,
    s0: float,
    alpha0: float,
    w1: float = 0.0,
    w2: float = 0.0,
    w3: float = 0.0,
    tref: float = 0.0,
) -> tuple[Array, Array, Array]:
    """Project a circular binary orbit specified by three instantaneous rates.

    At ``tref``, the projected separation is ``s0`` and the lens axis is at
    angle ``alpha0``. Specify ``w1 = (ds/dt)/s0``, ``w2 = d(theta_L)/dt`` and
    ``w3 = (ds_z/dt)/s0`` at that epoch per time unit of ``t``. Positive
    ``w2`` rotates the lens axis counterclockwise.

    A circular orbit requires perpendicular position and velocity vectors,
    so ``s_z(tref) / s0 = -w1 / w3``. When ``w1 = w3 = 0``, assume a face-on
    orbit. A nonzero ``w1`` with zero ``w3`` gives NaNs.

    Return ``(s_t, alpha_t, sz_t)`` at each epoch. Both projected and signed
    line-of-sight separations are in Einstein radii. The sky angle in radians
    is ``alpha0`` plus the change in position angle in ``[-pi, pi]``.
    """
    dt = jnp.asarray(t) - tref
    safe_w3 = jnp.where(w3 == 0, 1.0, w3)
    szs = jnp.where(w3 == 0, 0.0, -w1 / safe_w3)
    szs = jnp.where((w3 == 0) & (w1 != 0), jnp.nan, szs)

    # The angular frequency is |v0| / |r0|. Keep sqrt differentiable at rest.
    speed2 = w1 * w1 + w2 * w2 + w3 * w3
    omega = jnp.sqrt(jnp.where(speed2 == 0, 1.0, speed2) / (1.0 + szs * szs))
    phase = jnp.where(speed2 == 0, 0.0, omega * dt)
    f = jnp.cos(phase)
    g = dt * jnp.sinc(phase / jnp.pi)
    return _project_orbit(s0, alpha0, w1, w2, w3, szs, f, g)


@partial(jax.custom_jvp, nondiff_argnums=(3,))
def _eccentric_anomaly_change(delta_m, k, h, n_iter):
    """Solve Kepler's equation from the reference epoch using k,h = e cos E0, e sin E0."""
    e0 = jnp.arctan2(h, k)
    ecc = jnp.sqrt(k * k + h * h)
    e = solve_kepler_newton(e0 - h + delta_m, ecc, n_iter=n_iter)
    return jnp.where(delta_m == 0, 0.0, e - e0)


@_eccentric_anomaly_change.defjvp
def _eccentric_anomaly_change_jvp(n_iter, primals, tangents):
    """Differentiate ΔM = ΔE - k sin ΔE + h (1 - cos ΔE), valid even at e = 0."""
    delta_m, k, h = primals
    dm, dk, dh = tangents
    de = _eccentric_anomaly_change(delta_m, k, h, n_iter)
    sin_de, cos_de = jnp.sin(de), jnp.cos(de)
    tangent = (dm + dk * sin_de - dh * (1.0 - cos_de)) / (1.0 - k * cos_de + h * sin_de)
    return de, tangent


def keplerian_orbital_motion(
    t: float | Array,
    s0: float,
    alpha0: float,
    w1: float = 0.0,
    w2: float = 0.0,
    w3: float = 0.0,
    szs: float = 0.0,
    ar: float = 1.0,
    tref: float = 0.0,
    kepler_newton_iter: int = 5,
) -> tuple[Array, Array, Array]:
    """Project a bound Keplerian binary orbit from its state at ``tref``.

    Use the same rates, units and return values as :func:`circular_orbital_motion`.
    Supply ``szs = s_z(tref) / s0`` and ``ar = a / r(tref)``, the semimajor axis
    divided by the initial 3D separation. A bound ellipse requires ``ar > 0.5``
    and nonzero angular momentum. Zero rates give a static binary.

    Kepler's equation is solved with ``kepler_newton_iter`` Newton steps.
    Keep this argument static when compiling the function with JAX.
    """
    dt = jnp.asarray(t) - tref
    r2 = 1.0 + szs * szs
    speed2 = w1 * w1 + w2 * w2 + w3 * w3

    # The vis-viva equation gives n. Zero rates need no phase advance.
    n = jnp.sqrt(jnp.where(speed2 == 0, 1.0, speed2) / ((2.0 * ar - 1.0) * r2)) / ar
    delta_m = jnp.where(speed2 == 0, 0.0, n * dt)
    k = 1.0 - 1.0 / ar  # e cos E0
    h = (w1 + szs * w3) / (n * ar * ar * r2)  # e sin E0
    delta_e = _eccentric_anomaly_change(delta_m, k, h, kepler_newton_iter)

    # Keep both Lagrange coefficients periodic to avoid subtracting large
    # elapsed times after many revolutions.
    one_minus_cos = 2.0 * jnp.sin(0.5 * delta_e) ** 2
    f = 1.0 - ar * one_minus_cos
    g = jnp.where(speed2 == 0, dt, (jnp.sin(delta_e) / ar + h * one_minus_cos) / n)
    return _project_orbit(s0, alpha0, w1, w2, w3, szs, f, g)
