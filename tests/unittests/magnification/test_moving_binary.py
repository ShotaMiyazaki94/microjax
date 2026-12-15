"""Pair each binary-lens separation with the source at the same epoch."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from microjax import BinaryMagConfig, make_mag_binary
from microjax._magnification.gpu import lightcurve as gpu
from microjax._magnification.gpu.integrators import BoundaryMagnificationResult


def _mixed_epochs(first=-0.22122504688671182 - 0.18562985524981634j, separation=0.9, second=0.03 + 0.01j):
    """Interleave two caustic-region sources with three well-separated ones."""
    w = jnp.array([2 + 1j, first, 1.42 + 0.38j, second, -0.4 - 0.5j])
    s = jnp.array([1.04, separation, 1.23, 1.0, 0.95])
    return w, s


def test_moving_binary_matches_individual_limb_darkened_epochs():
    # The second case includes a known topology warning at the first rejected epoch.
    mag = make_mag_binary(return_info=True)
    planetary = _mixed_epochs(-1.5000374877251226 + 0.007457018064540743j, 0.5, 3e-5 + 1e-5j)
    for rho, q, (w, s) in [
        (0.03, 0.01, _mixed_epochs()),
        (0.0004053600464421104, 4.393970560760786e-6, planetary),
    ]:
        result = mag(w, rho, s=s, q=q, u1=0.5)
        reference = [mag(z[None], rho, s=a, q=q, u1=0.5) for z, a in zip(w, s)]
        np.testing.assert_allclose(result.magnification, [r.magnification[0] for r in reference], rtol=1e-10)
        np.testing.assert_array_equal(result.status, [r.status[0] for r in reference])


def test_separation_derivative_follows_the_corresponding_epoch():
    mag = make_mag_binary()
    w, s = _mixed_epochs()
    ds = jnp.array([0.2, -0.4, -0.05, 0.32, 0.16])

    def model(separations):
        return mag(w, 0.03, s=separations, q=0.01, u1=0.5)

    derivative = jax.jit(lambda x: jax.jvp(model, (x,), (ds,))[1])(s)
    step = 1e-6
    finite_difference = (model(s + step * ds) - model(s - step * ds)) / (2 * step)
    np.testing.assert_allclose(derivative, finite_difference, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_binary_separation_shape(backend):
    mag = make_mag_binary(backend=backend)
    empty = mag(jnp.array([], dtype=complex), 0.01, s=jnp.array([]), q=0.3)
    assert empty.shape == (0,)
    for shape in [(1,), (3, 1)]:
        with pytest.raises(ValueError, match="matching w_points"):
            mag(jnp.ones(3, dtype=complex), 0.01, s=jnp.ones(shape), q=0.3)


@pytest.mark.parametrize("u1", [0.0, 0.5])
def test_gpu_compacts_source_and_separation_together(monkeypatch, u1):
    # Only indices 1 and 3 need integration. A partial tile pads both
    # operands with the first rejected pair before the scatter.
    w, s = _mixed_epochs()

    def boundary(z, rho, *, s, **kwargs):
        return BoundaryMagnificationResult(z.real + s, 0.0, jnp.int32(0))

    monkeypatch.setattr(gpu, "mag_limb_dark_boundary", boundary)
    monkeypatch.setattr(gpu, "mag_uniform_boundary", boundary)
    config = BinaryMagConfig(source_tile_size=3)
    result = gpu.mag_binary.__wrapped__(w, 0.03, s=s, q=0.01, u1=u1, config=config)
    np.testing.assert_allclose(result[1::2], (w.real + s)[1::2])
