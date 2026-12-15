"""Combine source motion, observer parallax and lens rotation in the lens plane."""

import jax.numpy as jnp


def source_trajectory(t, t0, tE, u0, alpha=0.0, *, parallax=None, xallarap=None, lens_angle=0.0):
    """Return complex source positions in the instantaneous lens frame.

    The straight track passes the origin at signed distance ``u0`` at ``t0``
    and travels one Einstein radius per ``tE``. Both ``alpha`` (track direction)
    and ``lens_angle`` (lens axis) are measured counterclockwise from the
    same fixed axis in radians. With the initial lens axis as that axis,
    ``alpha`` is the usual light-curve angle and ``lens_angle`` starts at zero.

    Supply ``parallax`` and ``xallarap`` as optional ``(delta_tau, delta_beta)``
    pairs for one source. Add both in the track frame before applying the
    rotation by ``alpha - lens_angle``.
    """
    tau = (jnp.asarray(t) - t0) / tE
    beta = u0
    for offsets in (parallax, xallarap):
        if offsets is not None:
            d_tau, d_beta = offsets
            tau = tau + d_tau
            beta = beta + d_beta
    return (tau + 1j * beta) * jnp.exp(1j * (alpha - lens_angle))
