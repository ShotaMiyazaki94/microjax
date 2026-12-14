# microJAX

<img src="logo/microjax.png" alt="microJAX logo" width="280">

microJAX computes microlensing light curves and their parameter derivatives
for binary and triple lenses. It supports finite sources with linear limb
darkening on CPU and GPU.

[Documentation](https://shotamiyazaki94.github.io/microjax/) ·
[Installation](https://shotamiyazaki94.github.io/microjax/getting_started.html) ·
[First light curve](https://shotamiyazaki94.github.io/microjax/usage.html) ·
[Examples](https://shotamiyazaki94.github.io/microjax/examples/index.html) ·
[Benchmarks](https://shotamiyazaki94.github.io/microjax/benchmarks.html) ·
[API](https://shotamiyazaki94.github.io/microjax/modules.html) ·
[Citation](https://shotamiyazaki94.github.io/microjax/citing.html)

## A binary light curve

With the development version, pass a dictionary of physical parameters
and the observation times. Use radians for `alpha`.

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
The [binary motion example](example/cpu/binary_motion.py) compares
the light curves and geometry for a longer event with annual parallax
and a Keplerian lens orbit. All binary and triple light curves also
support source orbital motion (xallarap). For a circular source orbit,
specify `xi` and `period`. The angles `inclination`, `phase` and `node`
default to zero.
For known source positions, use `mj.mag_binary` or `mj.mag_triple`.

## License

microJAX is released under the [MIT License](LICENSE).
Code adapted from `caustics` retains its [MIT notice](LICENSES/caustics-MIT.txt).
