"""Independent critical triple-lens values and the ten-parameter forward Jacobian."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from microjax import make_mag_triple, make_triple_lightcurve

pytestmark = pytest.mark.fast
REFERENCES = json.loads((Path(__file__).resolve().parents[3] / "tools" / "cpu_triple_cases.json").read_text())


def test_triple_values_and_shared_brightness_geometry():
    mag_triple = make_mag_triple(backend="cpu", return_info=True)
    parameter_names = ("rho", "s", "q", "q3", "s3", "psi")
    traces = []

    @jax.jit
    def evaluate(source, parameters, coefficient):
        traces.append(None)
        rho, s, q, q3, s3, psi = parameters
        return mag_triple(source, rho, s=s, q=q, q3=q3, s3=s3, psi=psi, u1=coefficient)

    # Independent VBM values cover two central-caustic cases, the third-body
    # fold, comparable masses, and small/wide and tiny third-lens images. The reference
    # tolerance was tightened independently before freezing these inputs.
    for case in REFERENCES["cases"]:
        source = jnp.asarray([complex(*case["source"])])
        parameters = jnp.asarray([case[key] for key in parameter_names])
        result = evaluate(source, parameters, jnp.asarray(0.5, dtype=jnp.float64))
        assert result._fields == ("magnification", "status")
        np.testing.assert_allclose(result.magnification, [case["magnification"]], rtol=1e-3, atol=0)

    # A tiny third image changes root slots so often that its apparent branch
    # ends crowd the bright images out of the angular list. Uniform VBM reference.
    result = evaluate(
        jnp.asarray([0.0046 - 0.0015j]),
        jnp.asarray([1e-4, 1.0, 1e-5, 1e-7, 3.5, 0.0]),
        jnp.asarray(0.0, dtype=jnp.float64),
    )
    np.testing.assert_allclose(result.magnification, [210.468619455], rtol=1e-3, atol=0)

    # Uniform is the zero coefficient of the same compiled model. Check the
    # affine normalized flux at one full-solve point and one distant source.
    case = REFERENCES["cases"][0]
    parameters = jnp.asarray([case[key] for key in parameter_names])
    for source in (complex(*case["source"]), 5.0 + 3.0j):
        coefficients = (0.0, 0.5, 1.0)
        results = [
            evaluate(jnp.asarray([source]), parameters, jnp.asarray(coefficient, dtype=jnp.float64))
            for coefficient in coefficients
        ]
        flux = [result.magnification * (1 - coefficient / 3) for result, coefficient in zip(results, coefficients)]
        np.testing.assert_allclose(flux[1], (flux[0] + flux[2]) / 2, rtol=2e-12, atol=0)
        for result in results[1:]:
            np.testing.assert_array_equal(result.status, results[0].status)
    assert len(traces) == 1

    # At psi=0 the midpoint is a valid third lens (VBM MultiMagDark, Tol=RelTol=1e-8).
    # The endpoints coincide with lens 1 and lens 2 and reduce the polynomial degree.
    source = jnp.asarray([complex(*case["source"])])
    coefficient = jnp.asarray(0.5, dtype=jnp.float64)
    aligned = parameters.at[5].set(0.0)
    midpoint = aligned.at[4].set(case["s"] / 2)
    result = evaluate(source, midpoint, coefficient)
    np.testing.assert_allclose(result.magnification, [4.912088930754928], rtol=1e-3, atol=0)
    for invalid in (
        parameters.at[3].set(0.0),  # zero third mass
        aligned.at[4].set(-0.5),  # negative separation
        aligned.at[4].set(0.0),
        aligned.at[4].set(case["s"]),
    ):
        result = evaluate(source, invalid, coefficient)
        assert np.isnan(result.magnification).all()
        assert (result.status != 0).all()


def test_triple_forward_jacobian_matches_independent_reference():
    reference = REFERENCES["forward_jacobian"]

    times = [reference["observation_time"]] + [
        case["observation_time"] for case in REFERENCES["critical_forward_jacobians"]
    ]
    lightcurve = make_triple_lightcurve()
    parameters = jnp.asarray(reference["parameters"])

    # VBM Tol=RelTol=1e-9, centered finite differences, independent of the
    # JAX graph. Halving the stored steps changed all ten columns by <8e-8
    # relative. This position requires the full finite-source calculation.
    derivative = jax.jit(jax.jacfwd(lightcurve, argnums=0))
    actual = np.asarray(derivative(parameters, jnp.asarray(times), u1=0.5))
    np.testing.assert_allclose(actual[0], reference["derivatives"], rtol=1e-3, atol=1e-6)

    # Central and third-body caustics have independent selected-column references.
    for row, case in zip(actual[1:], REFERENCES["critical_forward_jacobians"]):
        np.testing.assert_allclose(row[case["parameter_indices"]], case["derivatives"], rtol=1e-3, atol=1e-6)
