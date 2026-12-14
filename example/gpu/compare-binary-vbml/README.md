# Binary magnification benchmark

Compare microJAX on GPU with VBMicrolensing along a binary-lens trajectory.
With microJAX and GPU-enabled JAX installed, run from the repository root.

```bash
python -m pip install VBMicrolensing==5.5 matplotlib
python example/gpu/compare-binary-vbml/code/compare_binary_profiles.py
```

The default run evaluates 1,000 positions for `s=0.9`, `q=0.01` and
`rho=0.005`, with both uniform and limb-darkened sources (`u1=0.5`).
Use `--points`, `--s`, `--q`, `--rho` and `--u1` to change these settings.

VBMicrolensing uses `Tol=RelTol=1e-4` for timing and `1e-6` for residuals.
Timings are medians of three calls after compilation. Set `--repeats`
to change the count.

## Outputs

In `outputs/`, `benchmark_binary_profiles.json` records settings, timings
and errors. `compare_binary_uniform_limb_dark.png` shows the light curves,
residuals and caustics. For each profile, the `*_max_residual_icrs.*`
files show the image geometry at the largest residual.

For parameter derivatives, see the [binary Jacobian example](../jacobian-binary/README.md).
