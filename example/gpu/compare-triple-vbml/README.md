# Triple magnification benchmark

Compare microJAX on GPU with VBMicrolensing along the
[triple-lens trajectory](../jacobian-triple/README.md).
With microJAX and GPU-enabled JAX installed, run from the repository root.

```bash
python -m pip install VBMicrolensing==5.5 matplotlib
python example/gpu/compare-triple-vbml/code/compare_triple_profiles.py
```

The default run evaluates 1,000 positions with 128 limb samples for both
uniform and limb-darkened sources (`u1=0.5`). Use `--quick` for 24 positions
and 80 limb samples, `--accuracy` for the VBMicrolensing tolerance and
`--repeats` for the timing count.

## Outputs

In `outputs/`, `benchmark_triple_profiles.json` records settings, timings
and errors. `compare_triple_uniform_limb_dark.png` shows the light curves,
residuals and caustics. For each profile, the `*_max_residual_icrs.*`
files show the image geometry at the largest residual.
Use `--diagnostic-n-limb` to change the 80 samples used for this illustration
or `--no-plot` to save only the numerical report.

VBMicrolensing is an optional LGPL-3.0 dependency. Cite Bozza et al.,
*A&A* **694**, A219 (2025), when using its multiple-lens solver.
