"""Source orbital motion relative to the primary's tangent at a reference epoch."""

import jax.numpy as jnp

from ._kepler import solve_kepler_newton


def xallarap_offsets(
    t, *, xi, period, tref, inclination=0.0, phase=0.0, node=0.0, ecc=0.0, omega=0.0, q_source=None
):
    """Return the source's orbital displacement as ``(delta_tau, delta_beta)``.

    Give the primary's barycentric semimajor axis ``xi`` in Einstein radii,
    the orbital ``period`` in the time units of ``t``, and eccentricity
    ``0 <= ecc < 1``. All angles are in radians. ``phase`` is the mean anomaly
    at ``tref``, ``omega`` the argument of periastron, and ``node`` the angle
    from positive tau towards positive beta to the ascending node.
    Zero inclination is face-on. For a circular orbit set ``omega=0`` and
    use ``phase`` for the angle from the node.

    The primary's offset and its time derivative vanish at ``tref``.
    To model two luminous sources, pass the positive mass ratio
    ``q_source = M2 / M1``. The result is then a pair of offset tuples,
    one per star. Both use the primary's reference position and velocity.
    """
    dt = jnp.asarray(t) - tref
    n = 2 * jnp.pi / period
    E0 = solve_kepler_newton(phase, ecc)
    E = solve_kepler_newton(phase + n * dt, ecc)
    dE_dt = n / (1 - ecc * jnp.cos(E0))
    minor = jnp.sqrt(1 - ecc**2)

    # Orient the orbital ellipse in its plane, incline it about the node,
    # then rotate the sky projection into the (tau, beta) frame.
    def project(x, y):
        """Project a point or velocity in units of the primary's semimajor axis."""
        z = (x + 1j * y) * jnp.exp(1j * omega)
        return xi * jnp.exp(1j * node) * (z.real + 1j * jnp.cos(inclination) * z.imag)

    r = project(jnp.cos(E) - ecc, minor * jnp.sin(E))
    r0 = project(jnp.cos(E0) - ecc, minor * jnp.sin(E0))
    v0 = project(-jnp.sin(E0), minor * jnp.cos(E0)) * dE_dt
    tangent = r0 + dt * v0
    primary = r - tangent
    if q_source is None:
        return primary.real, primary.imag

    secondary = -r / q_source - tangent
    return (primary.real, primary.imag), (secondary.real, secondary.imag)
