"""Check the triple-lens coordinate shifts used by limb tracing and multipole sums."""

import jax
import jax.numpy as jnp
import numpy as np

from microjax._magnification.gpu.lightcurve import _triple_prefilter
from microjax._magnification.gpu.geometry.limb import calc_source_limb
from microjax.lens_geometry import third_lens_from_midpoint, triple_lens_geometry
from microjax.multipole import mag_hexadecapole
from microjax.point_source import _images_point_source, lens_eq, mag_point_source


D13 = 0.45 + 0.4 * np.exp(0.7j)
PARAMS = {"s": 0.9, "q": 0.3, "q3": 0.2, "s3": abs(D13), "psi": np.angle(D13)}


def test_saved_midpoint_fits_preserve_third_lens_position():
    # Lens 1 is 0.6 left of the midpoint. The last two offsets form 3-4-5 triangles.
    r3 = jnp.array([0.0, 0.8, 0.8])
    psi_old = jnp.array([0.0, jnp.pi / 2, -jnp.pi / 2])
    s3, psi = jax.jit(third_lens_from_midpoint)(1.2, r3, psi_old)
    np.testing.assert_allclose(s3, [0.6, 1.0, 1.0], atol=1e-15)
    geometry = triple_lens_geometry(1.2, 0.3, 0.2, s3, psi)
    np.testing.assert_allclose(geometry.r3_complex, [0.0, 0.8j, -0.8j], atol=1e-15)


def test_third_lens_position_has_regular_derivatives_at_binary_midpoint():
    def position(params):
        s, s3, psi = params
        return triple_lens_geometry(s, 0.3, 0.2, s3, psi).r3_complex

    # Lens 3 lies exactly at the midpoint, where a polar angle about it is undefined.
    params = jnp.array([0.9, 0.45, 0.0])
    np.testing.assert_allclose(position(params), 0.0, atol=1e-15)
    np.testing.assert_allclose(jax.jacfwd(position)(params), [-0.5, 1.0, 0.45j], atol=1e-15)


def test_triple_source_limb_round_trips_between_coordinate_frames():
    geometry = triple_lens_geometry(**PARAMS)
    center = jnp.asarray(-0.1 + 0.2j)
    rho = 1e-3
    n_limb = 32
    images_binary_com, mask = calc_source_limb(
        center, rho, n_limb, nlenses=3, **PARAMS
    )
    images_midpoint = images_binary_com - geometry.shifted
    mapped_midpoint = lens_eq(
        images_midpoint,
        nlenses=3,
        **geometry.midpoint_params,
    )
    angles = jnp.linspace(0.0, 2.0 * jnp.pi, n_limb)
    source_midpoint = (
        center + rho * jnp.exp(1j * angles) - geometry.shifted
    )
    residual = jnp.abs(mapped_midpoint - source_midpoint[None, :])
    assert np.any(np.asarray(mask))
    assert np.all(np.asarray(residual)[np.asarray(mask)] < 1e-6)


def test_triple_limb_polish_preserves_physical_images_near_third_lens():
    params = {
        "s": 1.1,
        "q": 0.1,
        "q3": 0.01,
        "s3": np.abs(0.85 + 1.2j),
        "psi": np.angle(0.85 + 1.2j),
    }
    geometry = triple_lens_geometry(**params)
    alpha = np.deg2rad(50.0)
    time = 8.5
    center = (-0.1 * np.sin(alpha) + time / 10.0 * np.cos(alpha)) + 1j * (
        0.1 * np.cos(alpha) + time / 10.0 * np.sin(alpha)
    )
    n_limb = 80
    images, mask = calc_source_limb(center, 0.01, n_limb, nlenses=3, **params)
    source = center + 0.01 * jnp.exp(1j * jnp.linspace(0.0, 2.0 * jnp.pi, n_limb))
    raw_images, raw_mask = _images_point_source(
        source - geometry.shifted,
        nlenses=3,
        **geometry.midpoint_params,
    )
    residual = jnp.abs(
        lens_eq(
            images - geometry.shifted,
            nlenses=3,
            **geometry.midpoint_params,
        )
        - (source - geometry.shifted)[None, :]
    )

    assert raw_images.shape == images.shape
    assert np.array_equal(np.asarray(mask), np.asarray(raw_mask))
    assert np.all(np.asarray(mask).sum(axis=0) >= 4)
    assert np.all(np.asarray(residual)[np.asarray(mask)] < 1e-6)


def test_triple_lightcurve_multipole_baseline_uses_binary_center_of_mass():
    geometry = triple_lens_geometry(**PARAMS)
    points = jnp.asarray([-0.1 + 0.2j, 0.3 - 0.1j])
    rho = 1e-3
    lens_params = geometry.midpoint_params
    images, mask = _images_point_source(
        points - geometry.shifted, nlenses=3, **lens_params
    )
    expected, _ = mag_hexadecapole(
        images, mask, rho, nlenses=3, u1=0.0, **lens_params
    )
    actual, _ = _triple_prefilter(points, rho, u1=0.0, **PARAMS)
    assert np.allclose(
        np.asarray(actual), np.asarray(expected), rtol=1e-12, atol=1e-12
    )


def test_triple_multipole_point_source_limit_keeps_third_lens_azimuth():
    geometry = triple_lens_geometry(**PARAMS)
    points = jnp.asarray([0.8 + 0.4j, 1.5 - 0.7j, -1.2 + 0.9j])
    lens_params = geometry.midpoint_params
    images, mask = _images_point_source(
        points - geometry.shifted, nlenses=3, **lens_params
    )
    multipole, _ = mag_hexadecapole(
        images,
        mask,
        1e-10,
        nlenses=3,
        **lens_params,
    )
    point_source = jnp.asarray(
        [mag_point_source(point, nlenses=3, **PARAMS) for point in points]
    )
    assert np.allclose(
        np.asarray(multipole),
        np.asarray(point_source),
        rtol=1e-11,
        atol=1e-12,
    )
