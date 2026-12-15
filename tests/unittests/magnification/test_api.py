"""Configuration is bound once; calls expose physical parameters only."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import microjax as mj
from microjax import trajectory as tr
from microjax._magnification.cpu import lightcurve as cpu_lightcurve
from microjax._magnification.gpu import lightcurve as gpu_lightcurve
from microjax.point_source import critical_and_caustic_curves


@pytest.mark.parametrize("lens", ["binary", "triple"])
def test_factory_binds_solver_and_settings(monkeypatch, lens):
    make_mag = getattr(mj, f"make_mag_{lens}")
    config = getattr(mj, f"{lens.title()}MagConfig")(source_tile_size=16)
    calls = []

    def gpu(w, rho, **parameters):
        calls.append(parameters)
        return w.real + 2 * rho

    def cpu(w, rho, **parameters):
        return mj.CpuMagnificationResult(w.real + rho, jnp.zeros(w.shape, dtype=jnp.int32))

    monkeypatch.setattr(gpu_lightcurve, f"mag_{lens}", gpu)
    monkeypatch.setattr(cpu_lightcurve, f"mag_{lens}", cpu)
    mag_gpu = make_mag(backend="gpu", config=config)
    mag_cpu = make_mag(backend="cpu")
    mag_default = make_mag()
    mag_info = make_mag(return_info=True)
    make_curve = getattr(mj, f"make_{lens}_lightcurve")
    curve_default = make_curve()
    curve_gpu = make_curve(backend="gpu", config=config)

    # After creation the functions keep their solvers, rather than dispatching
    # through a mutable module setting at each evaluation.
    monkeypatch.setattr(gpu_lightcurve, f"mag_{lens}", None)
    monkeypatch.setattr(cpu_lightcurve, f"mag_{lens}", None)
    w = jnp.asarray([0.1 + 0.2j])
    mag_kwargs = dict(s=1.0, q=0.1, u1=0.5)
    if lens == "triple":
        mag_kwargs.update(q3=0.01, s3=1.2, psi=0.7)
    np.testing.assert_array_equal(mag_gpu(w, 0.01, **mag_kwargs), w.real + 0.02)
    np.testing.assert_array_equal(mag_default(w, 0.01, **mag_kwargs), mag_cpu(w, 0.01, **mag_kwargs))
    np.testing.assert_array_equal(mag_info(w, 0.01, **mag_kwargs).magnification, w.real + 0.01)
    assert calls == [{**mag_kwargs, "config": config}]

    parameters = [0.0, 1.0, 0.2, mag_kwargs["q"], mag_kwargs["s"], 0.0, 0.01]
    if lens == "triple":
        parameters += [mag_kwargs["q3"], mag_kwargs["s3"], mag_kwargs["psi"]]
    parameters = jnp.asarray(parameters)
    times = jnp.asarray([0.1])
    np.testing.assert_array_equal(curve_default(parameters=parameters, times=times), times + 0.01)
    np.testing.assert_array_equal(curve_gpu(parameters, times), times + 0.02)
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        mag_cpu(w, 0.01, **mag_kwargs, backend="gpu")


def test_configuration_errors_are_reported_at_creation():
    with pytest.raises(ValueError, match="backend must be"):
        mj.make_binary_lightcurve(backend="unknown")
    with pytest.raises(ValueError, match="return_info"):
        mj.make_mag_binary(backend="gpu", return_info=True)
    with pytest.raises(ValueError, match="config applies only"):
        mj.make_mag_triple(backend="cpu", config=mj.TripleMagConfig())


@pytest.mark.parametrize(
    "model, extra",
    [
        (mj.binary_lightcurve, {}),
        (mj.linear_binary_lightcurve, dict(ds_dt=0.002, dtheta_dt=0.015)),
        (mj.circular_binary_lightcurve, dict(w1=0.0, w2=0.015, w3=0.01)),
        (mj.keplerian_binary_lightcurve, dict(w1=0.01, w2=0.02, w3=0.01, szs=0.25, ar=0.9)),
        (mj.triple_lightcurve, dict(q3=0.01, s3=1.2, psi=0.7)),
    ],
)
def test_named_lightcurves_preserve_vector_order(model, extra):
    common = dict(t0=0.0, tE=30.0, u0=0.1, q=0.03, s=1.1, alpha=0.7, rho=0.01)
    expected = {**common, **extra}
    assert model.parameter_names == tuple(expected)
    vector = jnp.array(list(expected.values()))
    shuffled = dict(reversed(list(expected.items())))
    times = jnp.array([-1.0, 0.2])
    np.testing.assert_allclose(model(shuffled, times, u1=0.5), model(vector, times, u1=0.5), rtol=1e-10)


def _mock_magnification(w, rho, *, s, q, **kwargs):
    """Expose both components of the trajectory without the expensive image integral."""
    return mj.CpuMagnificationResult(w.real + 2 * w.imag + s * q + rho, jnp.zeros(w.shape, dtype=int))


def test_named_jacobian_matches_vector_columns(monkeypatch):
    monkeypatch.setattr(cpu_lightcurve, "mag_binary", _mock_magnification)
    model = mj.make_keplerian_binary_lightcurve()
    p = jnp.array([0.0, 30.0, 0.1, 0.03, 1.1, 0.7, 0.01, 0.01, 0.02, 0.01, 0.25, 0.9])
    times = jnp.array([-3.0, 1.0])
    derivative = jax.jit(jax.jacfwd(model))
    named = derivative(dict(zip(model.parameter_names, p)), times)
    columns = jnp.column_stack([named[name] for name in model.parameter_names])
    np.testing.assert_allclose(columns, derivative(p, times), rtol=1e-12, atol=1e-13)


def test_keplerian_named_motion_matches_explicit_offsets_and_derivatives(monkeypatch):
    monkeypatch.setattr(cpu_lightcurve, "mag_binary", _mock_magnification)
    curve = mj.make_keplerian_binary_lightcurve()
    lens = dict(t0=8402.0, tE=45.0, u0=0.1, q=0.15, s=1.15, alpha=0.2, rho=0.005)
    lens.update(w1=0.01, w2=0.02, w3=0.01, szs=0.25, ar=0.9)
    source = dict(xi=0.023, period=65.0, inclination=0.4, phase=1.1, node=-0.3, ecc=0.2, omega=0.7)
    motion = dict(source, piEN=0.11, piEE=-0.05)
    times = jnp.array([8387.0, 8400.0, 8424.0])
    tref = 8400.0
    observer = mj.earth_observer(RA=270.0, Dec=-30.0, tref=tref)

    def named(p):
        return curve({**lens, **p}, times, observer=observer, tref=tref)

    def explicit(p):
        parallax = tr.parallax_offsets(times, p["piEN"], p["piEE"], observer)
        xallarap = tr.xallarap_offsets(times, tref=tref, **{key: p[key] for key in source})
        return curve(lens, times, parallax=parallax, xallarap=xallarap, tref=tref)

    np.testing.assert_allclose(jax.jit(named)(motion), explicit(motion), rtol=1e-11, atol=1e-12)
    actual = jax.jit(jax.jacfwd(named))(motion)
    expected = jax.jacfwd(explicit)(motion)
    for key in motion:
        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-11, atol=1e-12, err_msg=key)


def test_triple_named_motion_and_explicit_offsets_use_the_same_track(monkeypatch):
    monkeypatch.setattr(cpu_lightcurve, "mag_triple", _mock_magnification)
    curve = mj.make_triple_lightcurve()
    times = jnp.array([8390.0, 8402.0, 8425.0])
    lens = dict(t0=8402.0, tE=45.0, u0=0.1, q=0.15, s=1.15, alpha=0.2, rho=0.005, q3=0.01, s3=1.2, psi=0.7)
    observer = mj.earth_observer(RA=270.0, Dec=-30.0, tref=8400.0)
    parallax = tr.parallax_offsets(times, 0.11, -0.05, observer)
    xallarap = tr.xallarap_offsets(times, xi=0.023, period=65.0, tref=lens["t0"])
    sky = dict(piEN=0.11, piEE=-0.05)
    source = dict(xi=0.023, period=65.0)

    for params, par, xal in [(sky, parallax, None), (source, None, xallarap), ({**sky, **source}, parallax, xallarap)]:
        w = tr.source_trajectory(times, 8402.0, 45.0, 0.1, 0.2, parallax=par, xallarap=xal)
        expected = _mock_magnification(w, **lens).magnification
        named = curve({**lens, **params}, times, observer=observer if par is not None else None)
        np.testing.assert_allclose(named, expected, rtol=1e-12)
        np.testing.assert_allclose(curve(lens, times, parallax=par, xallarap=xal), expected, rtol=1e-12)


def test_linear_geometry_rotates_the_lens_snapshot_and_keeps_the_source_track_fixed():
    params = dict(t0=8402.0, tE=30.0, u0=0.1, q=0.25, s=1.0, alpha=0.7, rho=0.01)
    params.update(ds_dt=0.05, dtheta_dt=0.1, piEN=0.11, piEE=-0.05)
    times = jnp.array([8387.0, 8400.0, 8424.0])
    observer = mj.earth_observer(RA=270.0, Dec=-30.0, tref=8400.0)
    geometry = mj.linear_binary_lightcurve.geometry
    initial = geometry(params, times, tref=8400.0, observer=observer, npts=100)
    later = geometry(params, times, tref=8400.0, epoch=8405.0, observer=observer, npts=100)

    dtau, dbeta = tr.parallax_offsets(times, 0.11, -0.05, observer)
    track = ((times - 8402.0) / 30.0 + dtau + 1j * (0.1 + dbeta)) * np.exp(0.7j)
    np.testing.assert_allclose(initial.source, track, atol=1e-12)
    np.testing.assert_allclose(later.source, track, atol=1e-12)
    assert initial.epoch == 8400.0 and later.epoch == 8405.0
    np.testing.assert_allclose(initial.lenses, [-0.2, 0.8])

    # Five days after tref the separation is 1.25 and the axis has turned +0.5 radians.
    rotation = np.exp(0.5j)
    critical, caustics = critical_and_caustic_curves(npts=100, s=1.25, q=0.25)
    np.testing.assert_allclose(later.lenses, np.array([-0.25, 1.0]) * rotation)
    np.testing.assert_allclose(later.critical, critical * rotation, atol=1e-12)
    np.testing.assert_allclose(later.caustics, caustics * rotation, atol=1e-12)


def test_triple_geometry_uses_lens_one_for_the_third_body_and_t0_for_the_epoch():
    params = jnp.array([4.0, 20.0, 0.1, 0.5, 1.5, 0.0, 0.01, 0.1, 0.8, jnp.pi / 2])
    times = jnp.array([3.0, 4.0, 6.0])
    geometry = mj.triple_lightcurve.geometry(params, times, npts=100)
    assert geometry.epoch == 4.0
    np.testing.assert_allclose(geometry.source, (times - 4.0) / 20.0 + 0.1j)
    np.testing.assert_allclose(geometry.lenses, [-0.5, 1.0, -0.5 + 0.8j])
    assert geometry.critical.shape == geometry.caustics.shape == (6, 100)


def test_unknown_parameter_names_and_old_triple_coordinates():
    params = dict(t0=0.0, tE=30.0, u0=0.1, q=0.03, s=1.1, alpha=0.7, rho=0.01)
    times = jnp.array([0.0])
    typo = params.copy()
    typo["te"] = typo.pop("tE")
    with pytest.raises(ValueError, match="tE.*te"):
        mj.binary_lightcurve(typo, times)
    with pytest.raises(ValueError, match="third_lens_from_midpoint"):
        mj.triple_lightcurve(dict(params, q3=0.01, r3=0.7, psi=0.5), times)
    with pytest.raises(ValueError, match="Expected 10 triple parameters"):
        mj.triple_lightcurve(jnp.ones(9), times)


def test_motion_inputs_require_complete_parameters_and_one_specification_per_effect():
    lens = dict(t0=8400.0, tE=30.0, u0=0.1, q=0.03, s=1.1, alpha=0.7, rho=0.01)
    times = jnp.array([8400.0])
    observer = mj.earth_observer(RA=270.0, Dec=-30.0, tref=8400.0)
    par = dict(lens, piEN=0.0, piEE=0.0)
    with pytest.raises(ValueError, match="observer"):
        mj.binary_lightcurve(par, times)
    for extra in [{}, dict(piEN=0.0), dict(piEE=0.0)]:
        with pytest.raises(ValueError, match="piEN and piEE"):
            mj.binary_lightcurve(dict(lens, **extra), times, observer=observer)
    for extra in [dict(xi=0.0), dict(period=30.0), dict(phase=1.0)]:
        with pytest.raises(ValueError, match="xi and period"):
            mj.binary_lightcurve(dict(lens, **extra), times)
    with pytest.raises(ValueError, match="precomputed parallax"):
        mj.binary_lightcurve(par, times, observer=observer, parallax=(0.0, 0.0))
    with pytest.raises(ValueError, match="precomputed xallarap"):
        mj.binary_lightcurve(dict(lens, xi=0.0, period=30.0), times, xallarap=(0.0, 0.0))
    with pytest.raises(ValueError, match="xallarap_offsets"):
        mj.binary_lightcurve(dict(lens, q_source=0.5), times)


def test_light_curve_and_geometry_reject_offsets_that_would_broadcast():
    lens = dict(t0=8400.0, tE=30.0, u0=0.1, q=0.03, s=1.1, alpha=0.7, rho=0.01)
    times = jnp.array([8390.0, 8400.0, 8410.0])
    for evaluate in (mj.binary_lightcurve, mj.binary_lightcurve.geometry):
        with pytest.raises(ValueError, match="piEN and piEE.*observer"):
            evaluate(lens, times, parallax=(0.15, 0.22))
        with pytest.raises(ValueError, match="xi and period"):
            evaluate(lens, times, xallarap=(0.01, 50.0))
        with pytest.raises(ValueError, match="shape of times"):
            evaluate(lens, times, parallax=(jnp.zeros_like(times), jnp.zeros(1)))


def test_precomputed_offsets_accept_pairs_and_stacked_arrays_under_jit(monkeypatch):
    monkeypatch.setattr(cpu_lightcurve, "mag_binary", _mock_magnification)
    curve = jax.jit(mj.make_binary_lightcurve())
    lens = dict(t0=0.0, tE=10.0, u0=0.1, q=0.03, s=1.1, alpha=0.0, rho=0.01)
    times = jnp.array([-1.0, 0.0, 2.0])
    offsets = (0.1 * times, 0.03 * times**2)
    expected = curve(lens, times) + offsets[0] + 2 * offsets[1]
    np.testing.assert_allclose(curve(lens, times, parallax=offsets), expected)
    np.testing.assert_allclose(curve(lens, times, xallarap=jnp.stack(offsets)), expected)


@pytest.mark.parametrize(
    "factory, orbit_params",
    [
        (mj.make_binary_lightcurve, []),
        (mj.make_linear_binary_lightcurve, [0.002, 0.015]),
        (mj.make_circular_binary_lightcurve, [0.0, 0.015, 0.0]),
        (mj.make_keplerian_binary_lightcurve, [0.0, 0.015, 0.0, 0.0, 1.0]),
    ],
)
def test_binary_models_rotate_the_offset_track_from_the_lens_reference_epoch(factory, orbit_params):
    # For a face-on circle both orbital models reduce to a constant rotation.
    # Choose different t0 and tref to catch an accidental rotation about t0.
    times = jnp.array([-5.0, -1.0, 0.0, 4.0, 6.0])
    parameters = jnp.array([0.0, 30.0, 0.1, 0.03, 1.1, 0.7, 0.01, *orbit_params])
    parallax = (0.001 * times**2, -0.001 * times)
    xallarap = (0.003 * jnp.cos(times), 0.002 * jnp.sin(times))
    curve = factory(return_info=True)
    result = curve(parameters, times, tref=-1.0, u1=0.5, parallax=parallax, xallarap=xallarap)

    tau = times / 30.0 + parallax[0] + xallarap[0]
    beta = 0.1 + parallax[1] + xallarap[1]
    angle = 0.7 - (0.015 if orbit_params else 0.0) * (times + 1.0)
    s = 1.1 + 0.002 * (times + 1.0) if factory is mj.make_linear_binary_lightcurve else 1.1
    mag = mj.make_mag_binary(return_info=True)
    expected = mag((tau + 1j * beta) * jnp.exp(1j * angle), 0.01, s=s, q=0.03, u1=0.5)
    np.testing.assert_allclose(result.magnification, expected.magnification, rtol=1e-10)
    np.testing.assert_array_equal(result.status, expected.status)
    with pytest.raises(ValueError, match=f"Expected {len(parameters)} binary parameters"):
        curve(parameters[:-1], times)
