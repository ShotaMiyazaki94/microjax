# microJAX

<img src="https://raw.githubusercontent.com/ShotaMiyazaki94/microjax/develop/logo/microjax.png" alt="microJAX logo" width="280">

microJAX computes binary- and triple-lens microlensing light curves and
their parameter derivatives. The default CPU integrator supports finite
sources with linear limb darkening. The
[GPU integrator](https://shotamiyazaki94.github.io/microjax/working_with_jax.html#cpu-and-gpu)
is optional. For fits near caustics, start with the CPU integrator and
check [derivative accuracy](https://shotamiyazaki94.github.io/microjax/working_with_jax.html#numerical-accuracy).

For single-lens microlensing (1L1S), including finite-source
magnification and astrometric centroid shifts, see
[singlens](https://github.com/ShotaMiyazaki94/singlens),
a complementary JAX package.

[Documentation](https://shotamiyazaki94.github.io/microjax/) ·
[Installation](https://shotamiyazaki94.github.io/microjax/getting_started.html) ·
[Binary lens](https://shotamiyazaki94.github.io/microjax/usage.html) ·
[Triple lens](https://shotamiyazaki94.github.io/microjax/examples/index.html) ·
[Benchmarks](https://shotamiyazaki94.github.io/microjax/benchmarks.html) ·
[API](https://shotamiyazaki94.github.io/microjax/modules.html) ·
[Citation](https://shotamiyazaki94.github.io/microjax/citing.html)

## Installation

Version 0.2.0 requires Python 3.9 or later and JAX 0.4.30 or later.
To install from [PyPI](https://pypi.org/project/microjaxx/), run

```sh
python -m pip install microjaxx==0.2.0
```

To install the same version directly from the Git tag, run

```sh
python -m pip install git+https://github.com/ShotaMiyazaki94/microjax.git@v0.2.0
```

**Upgrading from 0.1.1.** The
[new API](https://github.com/ShotaMiyazaki94/microjax/blob/develop/CHANGELOG.md)
replaces `microjax.inverse_ray`. Triple-lens models now measure the
position of lens 3 from lens 1. [Convert saved midpoint coordinates](https://shotamiyazaki94.github.io/microjax/coordinates.html#triple-midpoint-migration)
before reusing a fit.

## A binary light curve

Pass a dictionary of physical parameters and the observation times.
Use radians for `alpha`.

```python
import jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import microjax as mj

times = jnp.linspace(-5.0, 10.0, 500)
params = dict(t0=0.0, tE=10.0, u0=0.1, q=0.001, s=1.0,
              alpha=jnp.deg2rad(50.0), rho=0.005)
A = mj.binary_lightcurve(params, times, u1=0.5)
```

Use `mj.binary_lightcurve.geometry(params, times).plot(ax)` to plot the
source track, caustics and lens positions on a Matplotlib axis.
The [binary motion example](https://github.com/ShotaMiyazaki94/microjax/blob/develop/example/cpu/binary_motion.py) compares
the light curves and geometry for a longer event with annual parallax
and a Keplerian lens orbit. All binary and triple light curves also
support source orbital motion (xallarap). For a circular source orbit,
specify `xi` and `period`. The angles `inclination`, `phase` and `node`
default to zero.
For known source positions, use `mj.mag_binary` or `mj.mag_triple`.

## License

microJAX is released under the [MIT License](https://github.com/ShotaMiyazaki94/microjax/blob/develop/LICENSE).
Code adapted from `caustics` retains its [MIT notice](https://github.com/ShotaMiyazaki94/microjax/blob/develop/LICENSES/caustics-MIT.txt).
