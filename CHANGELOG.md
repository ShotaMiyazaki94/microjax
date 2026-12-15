# Changelog

## 0.2.0 — 2026-12-15

The default CPU integrator computes binary- and triple-lens light curves
and their forward derivatives for uniform and linearly limb-darkened
sources. This release requires Python 3.9 or later and JAX 0.4.30 or later.

### Upgrading from 0.1.1

The new functions replace `microjax.inverse_ray`. Select the integration
algorithm when creating a function with `make_*`. For the implementation
used in the methods paper, use the `v0.1.1` Git tag or `microjaxx==0.1.1`.

- Call `binary_lightcurve(parameters, times, u1=...)` or `triple_lightcurve`
  for a static lens. For a moving binary use `linear_binary_lightcurve`,
  `circular_binary_lightcurve` or `keplerian_binary_lightcurve`.
- Each light curve exposes `.geometry(parameters, times, epoch=...)` for
  the source track, lens positions, critical curves and caustics. Use
  `.plot(ax)` on the result to draw the source plane in fixed axes.
- All five models accept annual parallax and xallarap. For parallax, add
  `piEN` and `piEE` to the parameter dictionary and pass an `earth_observer`.
  For xallarap, add `xi` and `period` with optional `inclination`, `phase`,
  `node`, `ecc` and `omega`. Precomputed `parallax` and `xallarap` each
  require two offset arrays matching `times`. Scalar pairs raise `ValueError`.
  With the bundled Earth ephemeris, `earth_observer` checks that a fixed
  `tref` falls within 2000–2050. Use dates minus 2450000.
- Pass a dictionary to get derivatives by name with `jax.jacfwd`. For an
  array, `parameter_names` gives the input and Jacobian column order.
  Binary parameters are `[t0, tE, u0, q, s, alpha, rho]`. Triples append
  `[q3, s3, psi]`.
- Use `mag_binary` or `mag_triple` at known source positions. A binary
  can take a separation per position. All seven functions use the CPU
  algorithm by default. Use their `make_` counterparts for GPU evaluation
  or CPU status flags.
- Triple lenses now measure both separations from lens 1, as in
  VBMicrolensing's `TripleLightCurve`. The source origin remains the centre
  of mass of lenses 1 and 2. **Convert saved midpoint parameters before use.**
  Both arrays have ten entries, so the old convention cannot be detected
  from the length. For each old fit or posterior draw, replace the last two
  entries together and recompute any parameter derivatives.

  ```python
  from microjax.lens_geometry import third_lens_from_midpoint
  s3, psi = third_lens_from_midpoint(s, r3, psi_old)
  ```

  The low-level lens mapping and multipole expansion take the complex
  midpoint coordinate `r3_complex`. Obtain their keyword arguments from
  `triple_lens_geometry(s, q, q3, s3, psi).midpoint_params`.

### Source and lens motion

- Added `source_trajectory` and `xallarap_offsets` for one or two luminous
  sources. The ephemeris function `compute_parallax_ephem` is also available
  as `parallax_offsets`. `dir(microjax.trajectory)` shows the eight main
  functions. Earlier orbit, `_state` and `_jit` imports still work.
- Circular lens orbits now preserve the sign of `w3`. Reversing it mirrors
  the orbit across the sky plane. A nonzero `w1` with `w3=0` cannot describe
  a circular orbit and returns NaNs. Keplerian orbits use the supplied `ar`
  without adding `1e-8`. The Kepler solver now handles high eccentricity
  near periastron and differentiates the implicit equation.

### Magnification and inference

- CPU binary and triple calculations share an adaptive image integrator.
  Uniform and linearly limb-darkened sources use the same calculation, with
  `u1=0` selecting a uniform brightness profile. `return_info=True` adds
  status flags without discarding the calculated magnification.
- The optional GPU integrator uses image boundaries. `BinaryMagConfig`
  and `TripleMagConfig` control boundary sampling and batching. Near
  caustics, compare derivatives with the CPU result before fitting.
  See the [triple-lens example](https://shotamiyazaki94.github.io/microjax/working_with_jax.html#numerical-accuracy)
  for the effect of finite boundary sampling.
- GPU configuration checks that `n_limb` is an integer. The minimum is
  64 for a binary and 4 for a triple, including the repeated endpoint
  for the triple. The defaults remain 64 and 128, respectively.
- Added CPU and GPU examples with light curves, image geometry, and parameter
  derivatives, plus CPU accuracy and speed maps against VBMicrolensing.
- Added a CPU HMC injection–recovery example with local-fit initialization,
  Gaussian flux marginalization, and joint event/flux posterior plots.
- Stabilized the Gaussian flux likelihood for nearly constant magnification.
- Fixed `linear_chi2` for omitted and scalar uncertainties. Omitting `err`
  gives unit weights, and a single standard deviation applies to every point.

### Removed functions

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

## 0.1.1 — paper version

- Archived implementation associated with Miyazaki & Kawahara (2025), ApJ,
  994, 144.
- Software archive for v0.1.1: <https://doi.org/10.5281/zenodo.17247893>.
