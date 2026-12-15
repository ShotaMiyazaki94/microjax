"""Check the common track frame, xallarap reference tangent and binary-source geometry."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from microjax import trajectory as tr


def test_trajectory_completion_and_explicit_compatibility_imports():
    from microjax.trajectory import (
        compute_parallax_ephem,
        elliptic_orbital_motion_3d,
        linear_orbital_motion_state_jit,
        lom,
    )

    visible = {name for name in dir(tr) if not name.startswith("_")}
    assert len(visible) == 8
    assert visible | {"compute_parallax_ephem", "linear_orbital_motion_state_jit"} <= set(tr.__all__)
    assert {"source_trajectory", "parallax_offsets", "keplerian_orbital_motion"} <= visible
    assert not any(name.endswith(("_jit", "_state", "_3d")) for name in visible)
    assert compute_parallax_ephem is tr.parallax_offsets
    assert elliptic_orbital_motion_3d is tr.keplerian_orbital_motion
    assert linear_orbital_motion_state_jit is lom.linear_orbital_motion_state_jit


def test_circular_xallarap_references_the_primary_tangent_for_both_stars():
    t = jnp.array([0.0, 1.0, 2.0, 4.0])
    xi, q = 0.1, 0.5
    first, second = tr.xallarap_offsets(t, xi=xi, period=4.0, tref=0.0, q_source=q)
    angle = np.pi * t / 2
    orbit = xi * np.exp(1j * angle)
    tangent = xi * (1 + 1j * angle)
    np.testing.assert_allclose(first[0] + 1j * first[1], orbit - tangent, atol=1e-15)
    np.testing.assert_allclose(second[0] + 1j * second[1], -orbit / q - tangent, atol=1e-15)
    np.testing.assert_allclose(tr.xallarap_offsets(t, xi=xi, period=4.0, tref=0.0), first)


def test_eccentric_source_orbit_at_known_anomalies():
    # Choose the anomalies first so the reference does not need a Kepler solver.
    E = np.array([-0.7, 0.1, 1.2, 2.1, 4.0])
    ecc, period, xi = 0.67, 63.4, 0.024
    inc, omega, node = 1.1, 0.83, -0.5
    M = E - ecc * np.sin(E)
    n = 2 * np.pi / period
    dt = (M - M[1]) / n
    minor = np.sqrt(1 - ecc**2)
    position = np.array([np.cos(E) - ecc, minor * np.sin(E)])
    velocity = n * np.array([-np.sin(E[1]), minor * np.cos(E[1])]) / (1 - ecc * np.cos(E[1]))
    residual = position - position[:, 1:2] - velocity[:, None] * dt

    def rotate(a):
        return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

    expected = xi * rotate(node) @ np.diag([1, np.cos(inc)]) @ rotate(omega) @ residual
    offsets = dict(xi=xi, period=period, tref=100.0, phase=M[1], ecc=ecc, omega=omega, node=node, inclination=inc)
    actual = jax.jit(tr.xallarap_offsets)(100.0 + dt, **offsets)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-15)
    velocity_at_ref = jax.jacfwd(lambda t: tr.xallarap_offsets(t, **offsets))(100.0)
    np.testing.assert_allclose(velocity_at_ref, 0, rtol=0, atol=1e-15)


@pytest.mark.parametrize("tref", [0.0, 2458400.0])
def test_bundled_ephemeris_rejects_relative_days_and_full_julian_dates(tref):
    with pytest.raises(ValueError, match="tref.*2450000"):
        tr.set_parallax_ephem(tref, RA=270.0, Dec=-30.0)


def test_parallax_and_xallarap_are_added_before_lens_rotation():
    t = jnp.array([8391.0, 8400.0, 8427.5])
    projector = tr.set_parallax_ephem(8400.0, 270.0, -30.0)
    par = tr.parallax_offsets(t, 0.1, -0.05, projector)
    full = tr.compute_parallax_ephem(t + 2450000, 0.1, -0.05, projector, times_are_absolute=True)
    np.testing.assert_allclose(par, full)
    np.testing.assert_allclose(tr.parallax_offsets(t[1], 0.1, -0.05, projector), 0.0, atol=1e-15)
    xal = tr.xallarap_offsets(t, xi=0.015, period=56.0, tref=8400.0, phase=0.4)
    angle = 0.007 * (t - 8400)
    w = tr.source_trajectory(t, 8400.0, 40.0, 0.1, 0.7, parallax=par, xallarap=xal, lens_angle=angle)
    track = (t - 8400.0) / 40.0 + par[0] + xal[0] + 1j * (0.1 + par[1] + xal[1])
    np.testing.assert_allclose(w, track * np.exp(0.7j) * np.exp(-1j * angle), atol=1e-15)
