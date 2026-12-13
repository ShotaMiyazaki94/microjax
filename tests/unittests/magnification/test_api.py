"""Configuration is bound once; calls expose physical parameters only."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import microjax as mj
from microjax._magnification.cpu import lightcurve as cpu_lightcurve
from microjax._magnification.gpu import lightcurve as gpu_lightcurve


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


def test_named_jacobian_matches_vector_columns(monkeypatch):
    # Isolate the parameter interface from the expensive image integral.
    def mag(w, rho, *, s, q, u1):
        return mj.CpuMagnificationResult(w.real + 2 * w.imag + s * q + rho, jnp.zeros(w.shape, dtype=int))

    monkeypatch.setattr(cpu_lightcurve, "mag_binary", mag)
    model = mj.make_keplerian_binary_lightcurve()
    p = jnp.array([0.0, 30.0, 0.1, 0.03, 1.1, 0.7, 0.01, 0.01, 0.02, 0.01, 0.25, 0.9])
    times = jnp.array([-3.0, 1.0])
    derivative = jax.jit(jax.jacfwd(model))
    named = derivative(dict(zip(model.parameter_names, p)), times)
    columns = jnp.column_stack([named[name] for name in model.parameter_names])
    np.testing.assert_allclose(columns, derivative(p, times), rtol=1e-12, atol=1e-13)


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
