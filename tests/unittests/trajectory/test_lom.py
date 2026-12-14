"""Check orbital separation, rotation and source positions in the moving lens frame."""

import jax
import numpy as np
import jax.numpy as jnp

from microjax.trajectory.orbital import circular_orbital_motion, keplerian_orbital_motion
from microjax.trajectory.lom import (
    circular_orbital_motion_3d,
    circular_orbital_motion_3d_jit,
    circular_orbital_motion_3d_state,
    circular_orbital_motion_3d_state_jit,
    elliptic_orbital_motion_3d,
    elliptic_orbital_motion_3d_jit,
    elliptic_orbital_motion_3d_state,
    elliptic_orbital_motion_3d_state_jit,
    linear_orbital_motion,
    linear_orbital_motion_jit,
    linear_orbital_motion_state,
    linear_orbital_motion_state_jit,
    to_rotating_lens_frame,
)


def test_linear_orbital_motion_matches_formula():
    t = jnp.array([98.0, 100.0, 104.0], dtype=jnp.float64)
    s0 = 1.2
    alpha0 = 0.3
    ds_dt = -2.0e-3
    dalpha_dt = 5.0e-4
    tref = 100.0

    s_t, alpha_t = linear_orbital_motion(
        t, s0=s0, alpha0=alpha0, ds_dt=ds_dt, dalpha_dt=dalpha_dt, tref=tref
    )

    dt = np.array(t) - tref
    np.testing.assert_allclose(np.array(s_t), s0 + ds_dt * dt, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(
        np.array(alpha_t), alpha0 + dalpha_dt * dt, rtol=0.0, atol=1e-15
    )


def test_linear_orbital_motion_jit_consistency():
    t = jnp.linspace(0.0, 10.0, 17)
    args = dict(s0=0.95, alpha0=1.1, ds_dt=1.0e-3, dalpha_dt=-2.5e-3, tref=4.0)
    s_ref, alpha_ref = linear_orbital_motion(t, **args)
    s_jit, alpha_jit = linear_orbital_motion_jit(t, **args)

    np.testing.assert_allclose(np.array(s_jit), np.array(s_ref), rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(
        np.array(alpha_jit), np.array(alpha_ref), rtol=0.0, atol=1e-15
    )


def test_to_rotating_lens_frame_rotation():
    w = jnp.array([1.0 + 0.0j, 0.0 + 1.0j], dtype=jnp.complex128)
    alpha = jnp.pi / 2.0
    w_lens = to_rotating_lens_frame(w, alpha)

    expected = np.array([0.0 - 1.0j, 1.0 + 0.0j], dtype=np.complex128)
    np.testing.assert_allclose(np.array(w_lens), expected, rtol=0.0, atol=1e-15)


def test_linear_orbital_motion_state_reduces_to_fixed_rotation():
    t = jnp.array([0.0, 1.0, 2.0], dtype=jnp.float64)
    w = jnp.array([1.0 + 0.0j, 1.0 + 0.0j, 1.0 + 0.0j], dtype=jnp.complex128)
    w_lens, s_t, alpha_t = linear_orbital_motion_state(
        t=t,
        w=w,
        s0=1.0,
        alpha0=jnp.pi / 4.0,
        ds_dt=0.0,
        dalpha_dt=0.0,
        tref=0.0,
    )

    np.testing.assert_allclose(np.array(s_t), np.ones(3), rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(
        np.array(alpha_t), np.full(3, np.pi / 4.0), rtol=0.0, atol=1e-15
    )
    np.testing.assert_allclose(
        np.array(w_lens),
        np.exp(-1j * np.pi / 4.0) * np.ones(3, dtype=np.complex128),
        rtol=0.0,
        atol=1e-15,
    )


def test_linear_orbital_motion_state_jit_consistency():
    t = jnp.linspace(-2.0, 3.0, 8)
    w = jnp.exp(1j * t)
    args = dict(s0=0.9, alpha0=0.2, ds_dt=1.0e-3, dalpha_dt=-2.0e-2, tref=0.5)

    w_ref, s_ref, a_ref = linear_orbital_motion_state(t=t, w=w, **args)
    w_jit, s_jit, a_jit = linear_orbital_motion_state_jit(t=t, w=w, **args)

    np.testing.assert_allclose(np.array(w_jit), np.array(w_ref), rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(np.array(s_jit), np.array(s_ref), rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(np.array(a_jit), np.array(a_ref), rtol=0.0, atol=1e-15)


def test_circular_orbital_motion_projects_an_inclined_circle():
    # The binary crosses the sky plane at tref. Its velocity there is tilted by inc.
    tref = 2450000.0
    phase = jnp.linspace(-2.0, 2.0, 17)
    omega = 0.125
    inc = 0.7
    radius = 1.15
    alpha0 = 0.4
    s, angle, sz = circular_orbital_motion(
        tref + phase / omega, radius, alpha0, w2=omega * np.cos(inc), w3=omega * np.sin(inc), tref=tref
    )
    np.testing.assert_allclose(s * np.cos(angle - alpha0), radius * np.cos(phase), rtol=0, atol=1e-14)
    np.testing.assert_allclose(s * np.sin(angle - alpha0), radius * np.sin(phase) * np.cos(inc), rtol=0, atol=1e-14)
    np.testing.assert_allclose(sz, radius * np.sin(phase) * np.sin(inc), rtol=0, atol=1e-14)


def test_negative_w3_reflects_the_orbit_through_the_sky_plane():
    t = jnp.linspace(-20.0, 20.0, 9)
    args = dict(s0=1.1, alpha0=-0.7, w1=-0.03, w2=0.01)

    s, angle, sz = circular_orbital_motion(t, w3=-0.02, **args)
    reflected = circular_orbital_motion(t, w3=0.02, **args)
    np.testing.assert_allclose((s, angle, -sz), reflected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(sz[4], -1.65, rtol=0, atol=1e-14)

    rates = jax.jacfwd(lambda time: circular_orbital_motion(time, w3=-0.02, **args))(0.0)
    np.testing.assert_allclose(rates, (-0.033, 0.01, -0.022), rtol=0, atol=1e-14)


def test_circular_orbit_requires_velocity_perpendicular_to_separation():
    values = circular_orbital_motion(1.0, s0=1.0, alpha0=0.0, w1=0.01, w3=0.0)
    assert np.isnan(values).all()


def test_static_and_face_on_orbits_have_finite_derivatives():
    t = jnp.array([-2, 0, 3])
    for orbit in (circular_orbital_motion, keplerian_orbital_motion):
        for rate in (0.0, -0.1):
            s, angle, sz = orbit(t, s0=1.2, alpha0=0.3, w2=rate)
            np.testing.assert_allclose(s, 1.2, rtol=0, atol=1e-15)
            np.testing.assert_allclose(angle, 0.3 + rate * t, rtol=0, atol=1e-15)
            np.testing.assert_allclose(sz, 0.0, rtol=0, atol=1e-15)
            derivative = jax.grad(lambda w2: orbit(3.0, 1.2, 0.3, w2=w2)[1])(rate)
            np.testing.assert_allclose(derivative, 3.0, rtol=0, atol=1e-14)


def test_keplerian_circular_limit_and_gradients():
    t = jnp.linspace(-30, 30, 7)
    rates = (0.01, 0.02, -0.04)

    def orbit(params):
        """Vary line-of-sight separation and semimajor axis across e=0."""
        return jnp.array(keplerian_orbital_motion(t, 1.1, -0.7, *rates, *params))

    params = jnp.array([0.25, 1.0])
    expected = circular_orbital_motion(t, 1.1, -0.7, *rates)
    np.testing.assert_allclose(orbit(params), expected, rtol=0, atol=1e-14)

    jac = jax.jit(jax.jacfwd(orbit))(params)
    for i, step in enumerate(jnp.eye(2) * 1e-5):
        difference = (orbit(params + step) - orbit(params - step)) / 2e-5
        np.testing.assert_allclose(jac[..., i], difference, rtol=1e-7, atol=1e-9)


def test_high_eccentricity_positions_from_periastron():
    # Select eccentric anomalies first, so the expected positions need no solver.
    ecc = 0.999
    a = 1.5
    n = 0.025
    inc = 0.6
    E = np.array([-0.7, 0.0, 0.62, 1.3, 2.5, 2 * np.pi + 0.3])
    times = (E - ecc * np.sin(E)) / n
    s0 = a * (1 - ecc)
    speed = a * n * np.sqrt((1 + ecc) / (1 - ecc))
    s, angle, sz = keplerian_orbital_motion(
        times, s0, 0.0, w2=speed * np.cos(inc) / s0, w3=speed * np.sin(inc) / s0, ar=a / s0
    )
    x = a * (np.cos(E) - ecc)
    y = a * np.sqrt(1 - ecc**2) * np.sin(E)
    np.testing.assert_allclose(s * np.cos(angle), x, rtol=0, atol=1e-12)
    np.testing.assert_allclose(s * np.sin(angle), y * np.cos(inc), rtol=0, atol=1e-12)
    np.testing.assert_allclose(sz, y * np.sin(inc), rtol=0, atol=1e-12)


def test_circular_orbital_motion_3d_reduces_to_linear_angle_only():
    t = jnp.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=jnp.float64)
    w = jnp.exp(1j * t)
    s0 = 0.95
    alpha0 = 0.2
    w2 = -3.0e-2

    w_lens, s_t, alpha_t, sz_t = circular_orbital_motion_3d_state(
        t=t, w=w, s0=s0, alpha0=alpha0, w1=0.0, w2=w2, w3=0.0, tref=0.0
    )

    np.testing.assert_allclose(np.array(s_t), np.full(t.shape, s0), rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(np.array(alpha_t), alpha0 + w2 * np.array(t), rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(np.array(sz_t), np.zeros(t.shape), rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(
        np.array(w_lens),
        np.array(to_rotating_lens_frame(w, alpha_t)),
        rtol=0.0,
        atol=1e-15,
    )


def test_circular_orbital_motion_3d_jit_consistency():
    t = jnp.linspace(0.0, 10.0, 21, dtype=jnp.float64)
    args = dict(s0=1.3, alpha0=-0.3, w1=2.0e-2, w2=1.0e-2, w3=4.0e-2, tref=4.0)

    s_ref, a_ref, sz_ref = circular_orbital_motion_3d(t, **args)
    s_jit, a_jit, sz_jit = circular_orbital_motion_3d_jit(t, **args)

    np.testing.assert_allclose(np.array(s_jit), np.array(s_ref), rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(np.array(a_jit), np.array(a_ref), rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(np.array(sz_jit), np.array(sz_ref), rtol=0.0, atol=1e-15)


def test_circular_orbital_motion_3d_state_jit_consistency():
    t = jnp.linspace(-3.0, 3.0, 13, dtype=jnp.float64)
    w = (0.1 * t) + 1j * (0.2 - 0.05 * t)
    args = dict(s0=1.0, alpha0=0.1, w1=1.0e-2, w2=-2.0e-2, w3=2.5e-2, tref=0.7)

    w_ref, s_ref, a_ref, sz_ref = circular_orbital_motion_3d_state(t=t, w=w, **args)
    w_jit, s_jit, a_jit, sz_jit = circular_orbital_motion_3d_state_jit(t=t, w=w, **args)

    np.testing.assert_allclose(np.array(w_jit), np.array(w_ref), rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(np.array(s_jit), np.array(s_ref), rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(np.array(a_jit), np.array(a_ref), rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(np.array(sz_jit), np.array(sz_ref), rtol=0.0, atol=1e-15)


def test_elliptic_orbital_motion_3d_jit_consistency():
    t = jnp.linspace(-10.0, 10.0, 31, dtype=jnp.float64)
    args = dict(
        s0=1.15,
        alpha0=0.2,
        w1=1.0e-2,
        w2=-1.3e-2,
        w3=8.0e-3,
        szs=0.25,
        ar=0.9,
        tref=5000.0,
        kepler_newton_iter=12,
    )

    s_ref, a_ref, sz_ref = elliptic_orbital_motion_3d(t, **args)
    s_jit, a_jit, sz_jit = elliptic_orbital_motion_3d_jit(t, **args)

    np.testing.assert_allclose(np.array(s_jit), np.array(s_ref), rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(np.array(a_jit), np.array(a_ref), rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(np.array(sz_jit), np.array(sz_ref), rtol=0.0, atol=1e-14)


def test_elliptic_orbital_motion_3d_state_rotation_consistency():
    t = jnp.linspace(-4.0, 4.0, 17, dtype=jnp.float64)
    w = (0.03 * t + 0.1) + 1j * (0.15 - 0.02 * t)
    args = dict(
        s0=0.95,
        alpha0=-0.5,
        w1=7.0e-3,
        w2=1.2e-2,
        w3=-4.0e-3,
        szs=-0.1,
        ar=0.8,
        tref=100.0,
        kepler_newton_iter=10,
    )

    w_ref, s_ref, a_ref, sz_ref = elliptic_orbital_motion_3d_state(t=t, w=w, **args)
    w_jit, s_jit, a_jit, sz_jit = elliptic_orbital_motion_3d_state_jit(t=t, w=w, **args)

    np.testing.assert_allclose(np.array(w_ref), np.array(to_rotating_lens_frame(w, a_ref)), rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(np.array(w_jit), np.array(w_ref), rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(np.array(s_jit), np.array(s_ref), rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(np.array(a_jit), np.array(a_ref), rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(np.array(sz_jit), np.array(sz_ref), rtol=0.0, atol=1e-14)
