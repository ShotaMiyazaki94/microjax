"""Compatibility names for lens orbital motion and source rotation.

New code can call the orbit functions in :mod:`microjax.trajectory.orbital`
and rotate the source with :func:`to_rotating_lens_frame`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .orbital import (
    circular_orbital_motion,
    keplerian_orbital_motion,
    linear_orbital_motion,
    to_rotating_lens_frame,
)

Array = jnp.ndarray

__all__ = [
    "linear_orbital_motion",
    "linear_orbital_motion_jit",
    "linear_orbital_motion_state",
    "linear_orbital_motion_state_jit",
    "circular_orbital_motion_3d",
    "circular_orbital_motion_3d_jit",
    "circular_orbital_motion_3d_state",
    "circular_orbital_motion_3d_state_jit",
    "elliptic_orbital_motion_3d",
    "elliptic_orbital_motion_3d_jit",
    "elliptic_orbital_motion_3d_state",
    "elliptic_orbital_motion_3d_state_jit",
    "to_rotating_lens_frame",
]

elliptic_orbital_motion_3d = keplerian_orbital_motion


def circular_orbital_motion_3d(
    t: float | Array,
    s0: float,
    alpha0: float,
    w1: float = 0.0,
    w2: float = 0.0,
    w3: float = 0.0,
    tref: float = 0.0,
) -> tuple[Array, Array, Array]:
    """Return :func:`circular_orbital_motion` with the sky angle wrapped to [-pi, pi]."""
    s, angle, sz = circular_orbital_motion(t, s0, alpha0, w1, w2, w3, tref)
    return s, angle - 2 * jnp.pi * jnp.round(angle / (2 * jnp.pi)), sz


def linear_orbital_motion_state(
    t: float | Array,
    w: complex | Array,
    s0: float,
    alpha0: float,
    ds_dt: float = 0.0,
    dalpha_dt: float = 0.0,
    tref: float = 0.0,
) -> tuple[Array, Array, Array]:
    """Prepend the source in the lens frame to :func:`linear_orbital_motion`."""
    s, angle = linear_orbital_motion(t, s0, alpha0, ds_dt, dalpha_dt, tref)
    return to_rotating_lens_frame(w, angle), s, angle


def circular_orbital_motion_3d_state(
    t: float | Array,
    w: complex | Array,
    s0: float,
    alpha0: float,
    w1: float = 0.0,
    w2: float = 0.0,
    w3: float = 0.0,
    tref: float = 0.0,
) -> tuple[Array, Array, Array, Array]:
    """Prepend the source in the lens frame to :func:`circular_orbital_motion_3d`."""
    s, angle, sz = circular_orbital_motion_3d(t, s0, alpha0, w1, w2, w3, tref)
    return to_rotating_lens_frame(w, angle), s, angle, sz


def elliptic_orbital_motion_3d_state(
    t: float | Array,
    w: complex | Array,
    s0: float,
    alpha0: float,
    w1: float = 0.0,
    w2: float = 0.0,
    w3: float = 0.0,
    szs: float = 0.0,
    ar: float = 1.0,
    tref: float = 0.0,
    kepler_newton_iter: int = 5,
) -> tuple[Array, Array, Array, Array]:
    """Prepend the source in the lens frame to :func:`keplerian_orbital_motion`."""
    s, angle, sz = keplerian_orbital_motion(t, s0, alpha0, w1, w2, w3, szs, ar, tref, kepler_newton_iter)
    return to_rotating_lens_frame(w, angle), s, angle, sz


linear_orbital_motion_jit = jax.jit(linear_orbital_motion)
linear_orbital_motion_state_jit = jax.jit(linear_orbital_motion_state)
circular_orbital_motion_3d_jit = jax.jit(circular_orbital_motion_3d)
circular_orbital_motion_3d_state_jit = jax.jit(circular_orbital_motion_3d_state)
elliptic_orbital_motion_3d_jit = jax.jit(elliptic_orbital_motion_3d, static_argnames=("kepler_newton_iter",))
elliptic_orbital_motion_3d_state_jit = jax.jit(
    elliptic_orbital_motion_3d_state, static_argnames=("kepler_newton_iter",)
)
