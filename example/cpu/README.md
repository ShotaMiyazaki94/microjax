# CPU light curves and Jacobians

Run [lightcurve.py](lightcurve.py) from the repository root after
`python -m pip install -e . matplotlib`. The script computes magnification
and its Jacobian together using `jax.jacfwd`, with `u1=0.5` fixed.
Change `params` and `times` in `main()` to try another event.
The top panel evaluates the model at 5,001 times to resolve the peaks.
The derivative panels, CSV and Jacobian use the original observation times.

## Binary lens

```bash
python example/cpu/lightcurve.py
```

The 500 × 7 Jacobian has one row per observation and columns in the order
`t0, tE, u0, q, s, alpha, rho`. The [GPU example](../gpu/jacobian-binary/README.md)
uses the same event.

![Binary light curve, caustics, source trajectory and seven parameter derivatives](lightcurve.png)

## Triple lens

```bash
python example/cpu/lightcurve.py --lens triple
```

The 1000 × 10 Jacobian adds `q3, s3, psi`. As in the
[GPU example](../gpu/jacobian-triple/README.md), the third lens has
`q3=0.01` and lies at `d13 = 0.85 + 1.2j` relative to lens 1.
Its separation is `s3 = abs(d13)` and its angle from the binary axis
is `psi = np.angle(d13)` in radians.

![Triple light curve, caustics, source trajectory and ten parameter derivatives](triple_jacobian.png)

## Outputs

Each run saves `lightcurve.png`, `lightcurve.csv` (time and magnification)
and `jacobian_forward.npy`. Binary results go to `results/cpu/example/`
and triple results to `results/cpu/example/triple/`.
