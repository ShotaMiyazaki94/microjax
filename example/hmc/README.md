# HMC injection–recovery

Fit 360 simulated binary-lens observations with NumPyro's NUTS sampler.
The [tutorial](https://shotamiyazaki94.github.io/microjax/inference.html)
explains the priors, flux marginalization and posterior plots.

Run from the repository root. **Each run replaces `results/hmc/binary/`.**

```bash
python -m pip install -e . 'numpyro>=0.19' scipy matplotlib corner
python example/hmc/injection_recovery.py
```

The script fits a local solution before the progress bar appears.
Six CPU workers split the observation times for one chain with
500 warm-up steps and 1,000 retained draws.

## Saved output

- `run.json` records the settings and `summary.json` the diagnostics and intervals.
- `samples.npz` contains the seven event parameters. In `curves.npz`,
  `flux_draws` pairs each sample with a joint draw of source and blend flux.
- `lightcurve.png` compares the fit with the injection. `corner.png` shows
  the joint posterior of the nine parameters.

To redraw both figures from the saved arrays, run
`python example/hmc/plot.py`.
