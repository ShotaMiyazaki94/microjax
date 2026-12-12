# Triple-lens Jacobian on GPU

With microJAX, Matplotlib and GPU-enabled JAX installed, run from the repository root.

```bash
python example/gpu/jacobian-triple/code/jacobian.py
```

The [CPU triple event](../../cpu/README.md#triple-lens) has 1,000 observations
and fixed `u1=0.5`. The ten Jacobian columns follow
`t0, tE, u0, q, s, alpha, rho, q3, r3, psi`.

![Triple light curve, image geometry and ten forward derivatives](jacobian.png)

Use `--quick` for a smaller run, `--u1` for limb darkening and `--n-points`
for time sampling. The script saves the curves, Jacobian and figures in
`outputs/` or the directory given by `--output-dir`. In `benchmark.json`,
the first call includes compilation and later calls reuse it.

See the [VBMicrolensing comparison](../compare-triple-vbml/README.md)
for magnification accuracy.
