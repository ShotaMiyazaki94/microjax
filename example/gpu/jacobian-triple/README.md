# Triple-lens Jacobian on GPU

With microJAX, Matplotlib and GPU-enabled JAX installed, run from the repository root.

```bash
python example/gpu/jacobian-triple/code/jacobian.py
```

The [CPU triple event](../../cpu/README.md#triple-lens) has 1,000 observations
and fixed `u1=0.5`. The ten Jacobian columns follow
`t0, tE, u0, q, s, alpha, rho, q3, s3, psi`.
Both separations start at lens 1. The angle `psi` runs counterclockwise
from the direction of lens 2 to that of lens 3, in radians.

![Triple light curve, image geometry and ten forward derivatives](jacobian.png)

Check derivatives near caustics before using them in a fit. At day 8.24324,
the GPU algorithm with `n_limb=128` gave derivatives with respect to `q3`
and `s3` about 20% and 9% below the [independent reference values](../../../tools/cpu_triple_cases.json).
This check and the plot used the GPU algorithm on a CPU with four sources
per batch. Compare with the CPU integrator at the epochs of interest.

Use `--quick` for a smaller run, `--u1` for limb darkening and `--n-points`
for time sampling. The script saves the curves, Jacobian and figures in
`outputs/` or the directory given by `--output-dir`. In `benchmark.json`,
the first call includes compilation and later calls reuse it.

See the [VBMicrolensing comparison](../compare-triple-vbml/README.md)
for magnification accuracy.
