"""Compare circular and Keplerian binary light curves with VBBinaryLensing."""

import numpy as np
import pytest

pytest.importorskip("VBBinaryLensing")

from microjax.trajectory.lom import circular_orbital_motion_3d
from microjax.trajectory.lom import elliptic_orbital_motion_3d


@pytest.fixture(scope="module")
def vbbl():
    """Set the reference solver's magnification tolerance for the orbital comparisons."""
    import VBBinaryLensing as vb

    solver = vb.VBBinaryLensing()
    # The 3.7 light-curve wrappers otherwise inherit an effectively exact
    # default that can make even a few finite-source samples take minutes.
    solver.Tol = 1e-8
    return solver


def _vbbl_lightcurve_magnification(method, params, times):
    """Call either the current two-argument or legacy parallax-array API."""

    times_list = times.tolist()
    try:
        result = method(params, times_list)
    except TypeError:
        zeros = [0.0] * times.size
        result = method(params, times_list, zeros, zeros, zeros)

    values = np.asarray(result)
    # VBBinaryLensing 3.7 returns [magnification, y1, y2, separation].
    # Older wrappers returned the magnification vector directly.
    return values[0] if values.ndim == 2 else values


def _times_uniform(t0: float, n_times: int = 1000) -> np.ndarray:
    """Uniform time grid over the full comparison window."""
    return np.linspace(t0 - 20.0, t0 + 20.0, n_times)


def _compare_lightcurve(vbbl, vb_method, orbit, vb_rates, rates, atol):
    """Compare VB's moving binary with static lenses at the microJAX orbit positions."""
    s0, q, u0, alpha0 = 1.2, 0.1, 0.03, 0.4
    rho, tE, t0 = 1e-3, 30.0, 5000.0
    times = _times_uniform(t0)
    vbbl.t0_par = t0
    params = [
        np.log(s0),
        np.log(q),
        u0,
        alpha0,
        np.log(rho),
        np.log(tE),
        t0,
        0.0,  # pi_E parallel
        0.0,  # pi_E perpendicular
        *vb_rates,
    ]
    expected = _vbbl_lightcurve_magnification(vb_method, params, times)

    separation, angle, _ = orbit(times, s0, alpha0, *rates, tref=t0)
    # Use the source-coordinate convention of the VB light-curve wrappers.
    source = -((times - t0) / tE + 1j * u0) * np.exp(1j * np.asarray(angle))
    actual = [
        vbbl.BinaryMag2(float(s), q, float(w.real), float(w.imag), rho) for s, w in zip(np.asarray(separation), source)
    ]
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=atol)


@pytest.mark.parametrize(
    "w1,w2,w3",
    [
        (1.0e-2, -2.0e-2, 3.0e-2),
        (-3.0e-2, 1.0e-2, -2.0e-2),
    ],
)
def test_circular_orbital_motion_3d_matches_vbbl_orbital_lightcurve(vbbl, w1, w2, w3):
    # Reflection through the sky plane leaves the light curve unchanged.
    # Avoid the legacy VBBL floor that replaces negative w3 with +1e-8.
    _compare_lightcurve(
        vbbl,
        vbbl.BinaryLightCurveOrbital,
        circular_orbital_motion_3d,
        vb_rates=(w1, w2, abs(w3)),
        rates=(w1, w2, w3),
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "w1,w2,w3,szs,ar",
    [
        (1.0e-2, -2.0e-2, 3.0e-2, 0.2, 0.85),
        (-8.0e-3, 1.1e-2, -6.0e-3, -0.15, 0.95),
    ],
)
def test_elliptic_orbital_motion_3d_matches_vbbl_kepler_lightcurve(vbbl, w1, w2, w3, szs, ar):
    # VBBL adds 1e-8 to the semimajor-axis ratio before propagating the orbit.
    _compare_lightcurve(
        vbbl,
        vbbl.BinaryLightCurveKepler,
        elliptic_orbital_motion_3d,
        vb_rates=(w1, w2, w3, szs, ar - 1e-8),
        rates=(w1, w2, w3, szs, ar),
        atol=1e-8,
    )


def test_uniform_grid_has_1000_samples():
    t0 = 5000.0
    times = _times_uniform(t0)
    assert times.size == 1000
