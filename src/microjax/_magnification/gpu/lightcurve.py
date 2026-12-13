"""Evaluate finite-source magnification along a trajectory on the GPU.

Use the hexadecapole approximation where the caustic checks permit it.
Group the remaining positions into batches for image-plane integration,
then restore the original trajectory order.
"""

from __future__ import annotations

from functools import partial

import jax.numpy as jnp
from jax import jit, lax, vmap

from .config import DEFAULT_BINARY_CONFIG, DEFAULT_TRIPLE_CONFIG, BinaryMagConfig, TripleMagConfig
from .integrators import mag_limb_dark_boundary, mag_uniform_boundary, mag_uniform_triple_boundary
from .geometry.topology import RADIAL_CAPACITY, RADIAL_TOPOLOGY
from .roots.angular import ANGULAR_CAPACITY, ANGULAR_DEGENERATE, ANGULAR_ROOT_FAILURE
from ..selection import _binary_prefilter, _caustics_proximity_test
from microjax.lens_geometry import triple_lens_geometry
from microjax.multipole import mag_hexadecapole
from microjax.point_source import _images_point_source

# Consistent array alias used across modules
Array = jnp.ndarray
# Geometry padding and error diagnostics are implementation details of the
# public one-pass path. They are fixed here so users do not mistake them for
# accuracy guarantees or physical model parameters.
_BOUNDARY_MARGIN_R = 0.5
_BOUNDARY_ABSOLUTE_TOLERANCE = 1.0e-5
# The high-level scheduler expresses radial-region batching through each
# configuration's radial_chunk_size, leaving the redundant compatibility flag
# off.
_PARALLEL_REGIONS = False
# The public one-pass path does not guarantee or adapt to this empirical
# radial-error threshold. Keep it as an internal diagnostic setting rather
# than presenting it as a user-controlled accuracy knob.
_BOUNDARY_RELATIVE_TOLERANCE = 1.0e-4
_FAST_RADIAL_INTERVAL_CAPACITY = 40


def _tiled_vmap_active_scalar(func, data, n_active, tile_size):
    """Evaluate a scalar function in tiles over the first ``n_active`` rows.

    The buffer size stays fixed during JIT execution. Skip whole inactive
    tiles and evaluate the last partially filled tile in full. Only the
    active prefix of the returned vector is meaningful.
    """

    if tile_size <= 0:
        raise ValueError("tile_size must be positive")

    n_items = data.shape[0]
    output_dtype = data.real.dtype
    if n_items == 0:
        return jnp.zeros((0,), dtype=output_dtype)

    pad_len = (-n_items) % tile_size
    padded = jnp.concatenate((data, jnp.repeat(data[:1], pad_len, axis=0)), axis=0)
    tiles = padded.reshape(-1, tile_size, *data.shape[1:])
    starts = jnp.arange(tiles.shape[0], dtype=jnp.int32) * tile_size

    def evaluate_tile(inputs):
        """Skip a tile when its first row lies beyond the active prefix."""
        start, tile = inputs
        return lax.cond(
            start < n_active,
            lambda values: vmap(func)(values),
            lambda _: jnp.zeros((tile_size,), dtype=output_dtype),
            tile,
        )

    values = lax.map(evaluate_tile, (starts, tiles))
    return values.reshape(-1)[:n_items]


def _triple_prefilter(
    w_points: Array,
    rho: float,
    u1: float,
    s: float,
    q: float,
    q3: float,
    r3: float,
    psi: float,
) -> tuple[Array, Array]:
    """Return a hexadecapole estimate and a boolean acceptance mask per source.

    Shift the trajectory from the binary centre of mass to the midpoint
    frame for both the point-source solve and the caustic proximity test.
    """

    lens = triple_lens_geometry(s, q, q3, r3, psi)
    w_points_shifted = w_points - lens.shifted
    lens_params = {
        "a": lens.a,
        "e1": lens.e1,
        "e2": lens.e2,
        "r3": r3,
        "psi": psi,
        "r3_complex": lens.r3_complex,
    }
    z, z_mask = _images_point_source(w_points_shifted, nlenses=3, **lens_params)
    mu_multi, delta_mu_multi = mag_hexadecapole(
        z,
        z_mask,
        rho,
        nlenses=3,
        u1=u1,
        **lens_params,
    )
    accepted = _caustics_proximity_test(
        w_points_shifted,
        z,
        z_mask,
        rho,
        delta_mu_multi,
        nlenses=3,
        **lens_params,
    )
    return mu_multi, accepted


def _select_full_points(w_points: Array, accepted: Array) -> tuple[Array, Array, Array]:
    """Pack positions that need integration at the front of a fixed-size array.

    Return positions, their original indices, and the active count. Padding
    duplicates a valid input position but carries an index one past the end.
    """

    sentinel = w_points.shape[0]
    n_active = jnp.sum(~accepted, dtype=jnp.int32)
    indices = jnp.nonzero(
        ~accepted,
        size=w_points.shape[0],
        fill_value=sentinel,
    )[0]
    # Duplicate the first rejected point into inactive buffer slots.  Using
    # trajectory point zero made padding cost depend on an unrelated source
    # position and produced a 5x A100 slowdown in one-active-lane batches.
    fallback_index = jnp.where(n_active > 0, indices[0], 0)
    safe_indices = jnp.where(indices < sentinel, indices, fallback_index)
    return w_points[safe_indices], indices, n_active


def _scatter_full_values(
    multipole: Array,
    indices: Array,
    full_values: Array,
) -> Array:
    """Restore trajectory order and discard padded values in an extra slot."""

    with_sentinel = jnp.concatenate((multipole, jnp.zeros_like(multipole[:1])))
    with_sentinel = with_sentinel.at[indices].set(full_values)
    return with_sentinel[:-1]


def _validated_magnification(result):
    """Keep finite one-pass estimates unless a root or geometry check failed.

    An error estimate above tolerance alone does not trigger a retry or
    invalidate a GPU light-curve sample.
    """

    structural_failure = (
        result.status
        & (ANGULAR_CAPACITY | ANGULAR_DEGENERATE | ANGULAR_ROOT_FAILURE | RADIAL_CAPACITY | RADIAL_TOPOLOGY)
    ) != 0
    valid = jnp.isfinite(result.magnification) & ~structural_failure
    return jnp.where(valid, result.magnification, jnp.nan)


def _boundary_options(config):
    """Set up one fixed radial pass per source with diagnostics enabled."""
    return dict(
        Nlimb=config.n_limb,
        margin_r=_BOUNDARY_MARGIN_R,
        angular_atol=_BOUNDARY_ABSOLUTE_TOLERANCE,
        relative_tolerance=_BOUNDARY_RELATIVE_TOLERANCE,
        parallel_regions=_PARALLEL_REGIONS,
        max_radial_subdivisions=1,
        radial_strategy="fixed",
        radial_chunk_size=config.radial_chunk_size,
        return_info=True,
    )


def _integrate_selected(w_points, multipole, accepted, boundary, config):
    """Integrate rejected samples in batches and restore their trajectory indices."""
    if w_points.shape[0] == 0:
        return multipole
    full_points, indices, n_active = _select_full_points(w_points, accepted)
    tile_size = min(config.source_tile_size, w_points.shape[0])
    full_values = _tiled_vmap_active_scalar(boundary, full_points, n_active, tile_size)
    return _scatter_full_values(multipole, indices, full_values)


@partial(
    jit,
    static_argnames=("u1", "config"),
)
def mag_binary(
    w_points: Array,
    rho: float,
    *,
    s: float | Array,
    q: float,
    u1: float = 0.0,
    config: BinaryMagConfig = DEFAULT_BINARY_CONFIG,
) -> Array:
    """Return one binary-lens magnification per complex position in ``w_points``.

    Use the binary centre of mass as the origin, with the secondary on the
    positive real axis. Supply source radius ``rho`` and separation ``s`` in
    Einstein radii and mass ratio ``q = m2/m1``. The separation can be a
    scalar or one value per source position. The linear limb-darkening
    coefficient ``u1`` and batch settings in ``config`` are static under JIT.

    Positions that fail the hexadecapole checks use 19 radial nodes per
    interval. A failed boundary or image-region check produces ``NaN``.
    A finite result has no guaranteed error bound.
    """

    s = jnp.asarray(s)
    multipole, accepted, _, _ = _binary_prefilter(w_points, rho, u1, s, q)

    options = dict(
        **_boundary_options(config),
        q=q,
        fixed_radial_order=19,
        robust_roots=False,
        certify_topology=False,
        _planetary_local_chart=True,
        _radial_interval_capacity=_FAST_RADIAL_INTERVAL_CAPACITY,
    )

    # Keep each moving lens with its source through compaction and tile padding.
    samples = jnp.stack((w_points, s), axis=-1) if s.ndim else w_points

    def boundary(sample):
        """Integrate one source at the projected separation of its epoch."""
        w, separation = (sample[0], sample[1].real) if s.ndim else (sample, s)
        if u1 == 0.0:
            result = mag_uniform_boundary(w, rho, s=separation, **options)
        else:
            result = mag_limb_dark_boundary(
                w, rho, s=separation, u1=u1, deep_topology_sampling=False, angular_profile_subdivisions=1, **options
            )
        return _validated_magnification(result)

    return _integrate_selected(samples, multipole, accepted, boundary, config)


@partial(
    jit,
    static_argnames=("u1", "config"),
)
def mag_triple(
    w_points: Array,
    rho: float,
    *,
    s: float,
    q: float,
    q3: float,
    r3: float,
    psi: float,
    u1: float = 0.0,
    config: TripleMagConfig = DEFAULT_TRIPLE_CONFIG,
) -> Array:
    """Return one triple-lens magnification per complex position in ``w_points``.

    Use the binary conventions of ``mag_binary`` for ``s``, ``q`` and ``u1``.
    Positions and ``rho`` use the Einstein radius of the total mass. The
    third lens has ``q3 = m3/m1`` and lies at ``r3 * exp(1j*psi)`` relative
    to the binary midpoint. The source origin remains the binary centre of mass.

    Positions that fail the hexadecapole checks use 31 radial nodes per
    interval. Local polar coordinates resolve small isolated images. For a
    uniform disk the value uses a sharp limb and the derivative uses a smooth
    taper. A failed boundary or image-region check produces ``NaN``.
    """

    multipole, accepted = _triple_prefilter(w_points, rho, u1, s, q, q3, r3, psi)

    options = dict(
        **_boundary_options(config),
        s=s,
        q=q,
        q3=q3,
        r3=r3,
        psi=psi,
        _compact_local_chart=True,
    )

    def boundary(w):
        """Integrate a triple-lens image with the selected source brightness law."""
        if u1 == 0.0:
            result = mag_uniform_triple_boundary(w, rho, fixed_radial_order=31, **options)
        else:
            result = mag_limb_dark_boundary(
                w, rho, nlenses=3, u1=u1, certify_topology=False, angular_profile_subdivisions=1, **options
            )
        return _validated_magnification(result)

    return _integrate_selected(w_points, multipole, accepted, boundary, config)
