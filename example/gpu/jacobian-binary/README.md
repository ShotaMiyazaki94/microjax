# Binary-lens Jacobian on GPU

With microJAX, Matplotlib and GPU-enabled JAX installed, run from the repository root.

```bash
python example/gpu/jacobian-binary/code/jacobian.py
```

The [CPU binary event](../../cpu/README.md#binary-lens) has 500 observations
and fixed `u1=0.5`. The seven Jacobian columns follow
`t0, tE, u0, q, s, alpha, rho`.

![Binary light curve, image geometry and seven forward derivatives](jacobian.png)

Use `--quick` for a smaller run, `--u1` for limb darkening and `--n-points`
for time sampling. The script saves the curves, Jacobian and figures in
`outputs/` or the directory given by `--output-dir`. In `benchmark.json`,
the first call includes compilation and later calls reuse it.

See the [VBMicrolensing comparison](../compare-binary-vbml/README.md)
for magnification accuracy.
