# CPU light curves and Jacobians

Run [lightcurve.py](lightcurve.py) from the repository root after
`python -m pip install -e . matplotlib`. The script computes magnification
and its Jacobian together using `jax.jacfwd`, with `u1=0.5` fixed.
Change `params` and `times` in `main()` to try another event.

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

The 1000 × 10 Jacobian adds `q3, r3, psi`. The third lens has
`q3=0.01` and lies at `0.3+1.2j` relative to the binary midpoint,
as in the [GPU example](../gpu/jacobian-triple/README.md).

![Triple light curve, caustics, source trajectory and ten parameter derivatives](triple_jacobian.png)

## Outputs

Each run saves `lightcurve.png`, `lightcurve.csv` (time and magnification)
and `jacobian_forward.npy`. Binary results go to `results/cpu/example/`
and triple results to `results/cpu/example/triple/`.
