# Changelog

## Unreleased — 0.2.0

This release introduces a new API for binary- and triple-lens modeling.

- Import `mag_binary` and `mag_triple` directly from `microjax` to calculate
  magnification at source positions. Use `make_mag_binary` or `make_mag_triple`
  to choose `backend="cpu"` or `backend="gpu"` once; CPU is the default.
- For event modeling, `make_binary_lightcurve` and `make_triple_lightcurve`
  return `lightcurve(parameters, times, u1=...)`. Binary parameters are
  `[t0, tE, u0, q, s, alpha, rho]`. Triples append `[q3, s3, psi]`.
  These fixed-length arrays support JIT compilation and forward Jacobians.
- Triple lenses now measure both separations from lens 1, as in
  VBMicrolensing's `TripleLightCurve`. The source origin remains the centre
  of mass of lenses 1 and 2. **Convert saved midpoint parameters before use.**
  Both arrays have ten entries, so the old convention cannot be detected
  from the length. For each old fit or posterior draw, replace the last two
  entries together and recompute any parameter derivatives.

  ```python
  d13 = s / 2 + r3 * np.exp(1j * psi_old)
  s3, psi = np.abs(d13), np.angle(d13)
  ```

  The low-level lens mapping and multipole expansion take the complex
  midpoint coordinate `r3_complex`. Obtain their keyword arguments from
  `triple_lens_geometry(s, q, q3, s3, psi).midpoint_params`.
- Moving binary lenses use `make_linear_binary_lightcurve`,
  `make_circular_binary_lightcurve` or `make_keplerian_binary_lightcurve`.
  All four binary curves accept `parallax` and `xallarap` offsets. For a
  custom trajectory, `mag_binary` accepts a separation per position.
- Added `source_trajectory` and `xallarap_offsets` for one or two luminous
  sources. The ephemeris function `compute_parallax_ephem` is also available
  as `parallax_offsets`. Earlier orbit, `_state` and `_jit` names still work.
- Circular lens orbits now preserve the sign of `w3`. Reversing it mirrors
  the orbit across the sky plane. A nonzero `w1` with `w3=0` cannot describe
  a circular orbit and returns NaNs. Keplerian orbits use the supplied `ar`
  without adding `1e-8`. The Kepler solver now handles high eccentricity
  near periastron and differentiates the implicit equation.
- CPU binary and triple calculations share an adaptive image integrator.
  Uniform and linearly limb-darkened sources use the same calculation, with
  `u1=0` selecting a uniform brightness profile. `return_info=True` adds
  status flags without discarding the calculated magnification.
- GPU calculations integrate image boundaries in batches. `BinaryMagConfig`
  and `TripleMagConfig` control boundary sampling and batching.
- Added CPU and GPU examples with light curves, image geometry, and parameter
  derivatives, plus CPU accuracy and speed maps against VBMicrolensing.
- Added a CPU HMC injection–recovery example with local-fit initialization,
  Gaussian flux marginalization, and joint event/flux posterior plots.
- Stabilized the Gaussian flux likelihood for nearly constant magnification.
- Fixed `linear_chi2` for omitted and scalar uncertainties. Omitting `err`
  gives unit weights, and a single standard deviation applies to every point.
- `microjax.utils` now exports only `match_points`. Use masked `jax.numpy`
  operations in place of `first_nonzero`, `last_nonzero`, `first_zero`,
  `min_zero_avoiding`, `max_zero_avoiding` and `sparse_argsort`.
  To replace `mean_zero_avoiding` while keeping the all-zero result,
  use `jnp.where(jnp.all(x == 0), 0.0, jnp.nanmean(x, where=x != 0))`.
  For `trapz_zero_avoiding`, apply `jax.scipy.integrate.trapezoid` to the
  valid samples.
- Removed the old dense-grid, retry, and contour implementations and their
  separate APIs. Numerical internals now live under `microjax._magnification`.
  CPU and GPU implementations share the coordinate transforms in
  `microjax.lens_geometry` with the point-source solver.
- Single-lens modeling has moved to
  [singlens](https://github.com/ShotaMiyazaki94/singlens).

For the published methods-paper implementation, use the `v0.1.1` Git tag or
`microjaxx==0.1.1`. The API above replaces the previous `inverse_ray` imports
and per-call backend arguments.

## 0.1.1 — paper version

- Archived implementation associated with Miyazaki & Kawahara (2025), ApJ,
  994, 144.
- Software archive: <https://doi.org/10.5281/zenodo.17247892>.
