"""Track images of evenly spaced points on a circular source limb.

Each source phase supplies starting roots for the next. The polished
images and their physical masks guide both the choice of integration
coordinates and the search for interval boundaries.
"""

from __future__ import annotations

from itertools import permutations
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from microjax.lens_geometry import binary_geometry
from microjax.point_source import lens_eq
from microjax.poly_solver import poly_roots

from .lens import lens_map, lens_shear, other_lens_deflection, source_polynomial

Array = jnp.ndarray
_BINARY_ROOT_PERMUTATIONS = np.asarray(tuple(permutations(range(5))), dtype=np.int32)


class LimbTrace(NamedTuple):
    """Polished images and their neighbours around the source limb.

    Arrays have shape ``(n_roots, n_limb)`` except for ``image_counts``, which
    has one entry per phase. Keep each root with its physical mask so that
    both integration methods use the same image boundaries.

    An edge is active only if its endpoints are physical and both phases
    have the same image count. A change in count breaks the trace. Both
    directions are stored because closing the loop can permute the roots.
    """

    image_limb: Array
    physical_mask: Array
    previous_limb: Array
    following_limb: Array
    previous_mask: Array
    following_mask: Array
    image_counts: Array
    residual: Array
    incoming_edge_active: Array
    outgoing_edge_active: Array
    angular_step: Array
    radial_step: Array


def _physical_image_mask(images_com: Array, w_com: Array, s: Array, q: Array) -> Array:
    """Keep the three best binary roots and any others within the residual tolerance."""

    lens = binary_geometry(s, q)
    mapped = lens_eq(images_com - lens.shifted, a=lens.a, e1=lens.e1)
    residual = jnp.abs(mapped - (w_com - lens.shifted))
    order = jnp.argsort(residual)
    rank = jnp.zeros_like(order).at[order].set(jnp.arange(order.size))
    residual_scale = jnp.maximum(1.0, jnp.abs(w_com))
    resolved = residual <= 1.0e-7 * residual_scale
    return (rank < 3) | resolved


def _polish_binary_images(
    images_com: Array,
    w_com: Array,
    s: Array,
    q: Array,
) -> Array:
    """Project near-physical quintic roots onto the exact lens equation.

    Close to a low-mass lens, the quintic can give a planetary image with a
    large lens-equation residual even when the position is nearly correct.
    Each limb trace takes two real Newton steps in the midpoint frame before
    counting images. A root must start near a solution, have a nonsingular
    Jacobian and reduce its residual to move. Return positions relative to
    the binary centre of mass.
    """

    real_dtype = images_com.real.dtype
    a, secondary_mass, midpoint_to_com = binary_geometry(s, q)
    images_midpoint = images_com - midpoint_to_com
    source_midpoint = w_com - midpoint_to_com
    residual_scale = jnp.maximum(1.0, jnp.abs(w_com))
    determinant_floor = jnp.sqrt(jnp.finfo(real_dtype).eps)

    initial_residual = lens_eq(images_midpoint, nlenses=2, a=a, e1=secondary_mass) - source_midpoint
    eligible = (
        jnp.isfinite(initial_residual.real)
        & jnp.isfinite(initial_residual.imag)
        & (jnp.abs(initial_residual) < 1.0e-4 * residual_scale)
    )

    polished = images_midpoint
    for _ in range(2):
        residual = lens_eq(polished, nlenses=2, a=a, e1=secondary_mass) - source_midpoint
        shear = (
            secondary_mass / (jnp.conjugate(polished) - a) ** 2
            + (1.0 - secondary_mass) / (jnp.conjugate(polished) + a) ** 2
        )
        shear_abs = jnp.abs(shear)
        determinant = (1.0 - shear_abs) * (1.0 + shear_abs)
        safe = eligible & (jnp.abs(determinant) > determinant_floor)
        step = (-residual + shear * jnp.conjugate(residual)) / jnp.where(
            safe,
            determinant,
            1.0,
        )
        candidate = polished + jnp.where(safe, step, 0.0 + 0.0j)
        candidate_residual = lens_eq(candidate, nlenses=2, a=a, e1=secondary_mass) - source_midpoint
        improves = (
            safe
            & jnp.isfinite(candidate.real)
            & jnp.isfinite(candidate.imag)
            & (jnp.abs(candidate_residual) < jnp.abs(residual))
        )
        polished = jnp.where(improves, candidate, polished)

    return polished + midpoint_to_com


def physical_image_mask(images, source, lens):
    """Select physical images of one source from its polished roots.

    For a triple lens, reject large residuals and merge roots whose
    separation is within their estimated position uncertainties. Prefer
    the smaller residual, breaking ties by root index. A binary lens
    always retains at least three roots.
    """
    if lens.positions.shape[0] == 2:
        return _physical_image_mask(images, source, lens.s, lens.q)
    residual, uncertainty = _physical_image_error(images, source, lens)
    resolved = jnp.isfinite(residual) & (residual <= 1.0e-7 * jnp.maximum(1.0, jnp.abs(source)))
    tolerance = 4 * (uncertainty[:, None] + uncertainty[None, :]) + 64 * jnp.finfo(images.real.dtype).eps * (
        1 + jnp.abs(images[:, None]) + jnp.abs(images[None, :])
    )
    coincident = jnp.abs(images[:, None] - images[None, :]) <= tolerance
    index = jnp.arange(images.size)
    preferred = (residual[None, :] < residual[:, None]) | (
        (residual[None, :] == residual[:, None]) & (index[None, :] < index[:, None])
    )
    return resolved & ~jnp.any(coincident & preferred & resolved[None, :], axis=1)


def _physical_image_error(images, source, lens):
    """Estimate source-plane residuals and image-plane errors from the lens map.

    The length of a Newton step estimates position error when the lens
    Jacobian is nonsingular.
    """
    residual = lens_map(images, lens) - source
    shear = lens_shear(images, lens)
    determinant = (1 - jnp.abs(shear)) * (1 + jnp.abs(shear))
    correction = (-residual + shear * jnp.conj(residual)) / jnp.where(determinant != 0, determinant, 1.0)
    return jnp.abs(residual), jnp.abs(correction)


def _polish_triple_candidates(images, source, lens, eligible):
    """Try six Newton steps per eligible image, keeping only improvements."""
    determinant_floor = jnp.sqrt(jnp.finfo(images.real.dtype).eps)

    def step(_, images):
        """Limit motion to a quarter of the distance to the nearest lens pole."""
        residual = lens_map(images, lens) - source
        shear = lens_shear(images, lens)
        determinant = (1 - jnp.abs(shear)) * (1 + jnp.abs(shear))
        safe = eligible & (jnp.abs(determinant) > determinant_floor)
        update = (-residual + shear * jnp.conj(residual)) / jnp.where(safe, determinant, 1.0)
        radius = 0.25 * jnp.min(jnp.abs(images[:, None] - lens.positions), axis=-1)
        update *= jnp.minimum(1.0, radius / jnp.maximum(jnp.abs(update), jnp.finfo(images.real.dtype).tiny))
        candidate = images + jnp.where(safe, update, 0.0j)
        improves = safe & jnp.isfinite(candidate) & (jnp.abs(lens_map(candidate, lens) - source) < jnp.abs(residual))
        return jnp.where(improves, candidate, images)

    return jax.lax.fori_loop(0, 6, step, images)


def polish_images(images, source, lens):
    """Polish algebraic roots and resolve small images near each triple lens.

    The degree-ten polynomial may lose an image near a low-mass lens even in
    translated coordinates. One local seed per lens supplements its roots.
    Each seed must pass the residual and distinctness tests to replace
    a rejected root. The triple-lens image count has no imposed minimum.
    """
    if lens.positions.shape[0] == 2:
        return _polish_binary_images(images, source, lens.s, lens.q)
    residual_scale = jnp.maximum(1.0, jnp.abs(source))
    residual = jnp.abs(lens_map(images, lens) - source)
    order = jnp.argsort(residual)
    rank = jnp.zeros_like(order).at[order].set(jnp.arange(images.size))
    eligible = jnp.isfinite(residual) & ((rank < 4) | (residual <= 1.0e-6 * residual_scale))
    # Locally w = z_j - m_j/conj(delta) - deflection_by_other_lenses.
    deflection = other_lens_deflection(lens)
    seeds = lens.positions - lens.masses / jnp.conj(source - lens.positions + deflection)
    finite = jnp.isfinite(seeds)
    seeds = jnp.where(finite, seeds, lens.positions + (2 + 1j))
    # All candidate updates are independent: share one fixed Newton schedule.
    count = images.size
    polished = _polish_triple_candidates(
        jnp.concatenate((images, seeds)), source, lens, jnp.concatenate((eligible, finite))
    )
    images, seeds = polished[:count], polished[count:]

    def insert(index, images):
        """Place a distinct physical seed in the nearest available root slot."""
        mask = physical_image_mask(images, source, lens)
        _, uncertainty = _physical_image_error(images, source, lens)
        residual, seed_uncertainty = _physical_image_error(seeds[index], source, lens)
        tolerance = 4 * (uncertainty + seed_uncertainty) + 64 * jnp.finfo(images.real.dtype).eps * (
            1 + jnp.abs(images) + jnp.abs(seeds[index])
        )
        distinct = ~jnp.any(mask & (jnp.abs(images - seeds[index]) <= tolerance))
        available = ~mask
        target = jnp.argmin(jnp.where(available, jnp.abs(images - seeds[index]), jnp.inf))
        replace = finite[index] & (residual <= 1.0e-7 * residual_scale) & distinct & jnp.any(available)
        return images.at[target].set(jnp.where(replace, seeds[index], images[target]))

    return jax.lax.fori_loop(0, lens.positions.size, insert, images)


def _trace_images(source_limb, lens):
    """Continue roots in phase order, then polish and classify in the public frame.

    Return positions and physical masks with one row per polynomial root
    and one column per source phase.
    """
    coefficients, image_shift = source_polynomial(source_limb, lens)

    first_roots = poly_roots(coefficients[:1])[0]

    def continue_roots(previous, coefficients):
        """Seed this limb phase with the algebraic roots from the previous phase."""
        roots = poly_roots(
            coefficients[None, :],
            custom_init=True,
            roots_init=previous[None, :],
        )[0]
        return roots, roots

    _, remaining_roots = jax.lax.scan(
        continue_roots,
        first_roots,
        coefficients[1:],
    )
    roots = jnp.concatenate((first_roots[None, :], remaining_roots), axis=0)
    images_com = roots + image_shift
    polished_images = jax.vmap(lambda images, source: polish_images(images, source, lens))(images_com, source_limb)
    image_mask = jax.vmap(lambda images, source: physical_image_mask(images, source, lens))(
        polished_images, source_limb
    )
    return jnp.moveaxis(polished_images, 0, 1), jnp.moveaxis(image_mask, 0, 1)


def trace_source_limb(
    w_center: complex | Array,
    rho: float | Array,
    *,
    lens,
    n_limb: int,
) -> LimbTrace:
    """Sample ``n_limb`` phases around the disk of radius ``rho`` at ``w_center``.

    Trace every polynomial root, including rejected candidates whose
    residuals can signal a nearby caustic. Record angular steps in radians
    and radial steps in Einstein-radius units about the binary centre of mass.
    """

    w_center = jnp.asarray(w_center)
    real_dtype = w_center.real.dtype
    phases = 2.0 * jnp.pi * jnp.arange(n_limb, dtype=real_dtype) / n_limb
    source_limb = w_center + jnp.asarray(rho, dtype=real_dtype) * jnp.exp(1.0j * phases)
    image_limb, physical_mask = _trace_images(source_limb, lens)
    previous_limb, following_limb, previous_mask, following_mask = tracked_limb_neighbors(image_limb, physical_mask)

    if lens.positions.shape[0] == 2:
        binary = binary_geometry(lens.s, lens.q)
        residual = jnp.abs(
            lens_eq(image_limb - binary.shifted, nlenses=2, a=binary.a, e1=binary.e1)
            - (source_limb[None, :] - binary.shifted)
        )
    else:
        residual = jnp.abs(lens_map(image_limb, lens) - source_limb[None, :])
    image_counts = jnp.sum(physical_mask, axis=0, dtype=jnp.int32)
    connected = physical_mask & following_mask
    incoming_connected = physical_mask & previous_mask
    same_previous_multiplicity = image_counts == jnp.roll(image_counts, 1)
    same_following_multiplicity = image_counts == jnp.roll(image_counts, -1)
    incoming_edge_active = incoming_connected & same_previous_multiplicity[None, :]
    outgoing_edge_active = connected & same_following_multiplicity[None, :]
    radius = jnp.abs(image_limb)
    following_radius = jnp.abs(following_limb)
    angular_step = jnp.abs(jnp.angle(following_limb * jnp.conjugate(image_limb)))
    radial_step = jnp.abs(following_radius - radius)
    return LimbTrace(
        image_limb,
        physical_mask,
        previous_limb,
        following_limb,
        previous_mask,
        following_mask,
        image_counts,
        residual,
        incoming_edge_active,
        outgoing_edge_active,
        angular_step,
        radial_step,
    )


def _minimum_cost_assignment(cost):
    """Assign each row to a distinct column while minimising the total cost.

    For ten roots, dynamic programming visits ``2**10`` subsets in ten
    vectorised updates. A ten-step backtrack recovers the permutation.
    This discrete choice contributes no derivative.
    """
    cost = jax.lax.stop_gradient(cost)
    n = cost.shape[0]
    cost = jnp.where(jnp.isfinite(cost), cost, jnp.finfo(cost.dtype).max / (4 * n))
    subsets = jnp.arange(1 << n, dtype=jnp.int32)
    bits = jnp.left_shift(jnp.int32(1), jnp.arange(n, dtype=jnp.int32))
    occupied = (subsets[:, None] & bits[None, :]) != 0
    parents = subsets[:, None] ^ bits[None, :]
    size = jax.lax.population_count(subsets)
    initial = jnp.full(subsets.shape, jnp.inf, dtype=cost.dtype).at[0].set(0.0)

    def extend(row, state):
        """Add one column to each smaller assignment and record the best choice."""
        optimum, choices = state
        candidates = jnp.where(occupied, optimum[parents] + cost[row, :], jnp.inf)
        selected = jnp.argmin(candidates, axis=1).astype(jnp.int32)
        values = jnp.take_along_axis(candidates, selected[:, None], axis=1)[:, 0]
        active = size == row + 1
        return jnp.where(active, values, optimum), jnp.where(active, selected, choices)

    _, choices = jax.lax.fori_loop(0, n, extend, (initial, jnp.zeros_like(subsets)))

    def backtrack(index, state):
        """Recover the minimum-cost permutation by removing one assigned column at a time."""
        subset, permutation = state
        selected = choices[subset]
        return subset ^ bits[selected], permutation.at[n - index - 1].set(selected)

    _, permutation = jax.lax.fori_loop(0, n, backtrack, (jnp.int32((1 << n) - 1), jnp.zeros((n,), dtype=jnp.int32)))
    return permutation


def tracked_limb_neighbors(
    image_limb: Array,
    image_mask: Array,
) -> tuple[Array, Array, Array, Array]:
    """Return previous and following image positions and their physical masks.

    Continuing the roots around a source enclosing a caustic can permute
    their order. A simple ``roll`` could therefore join unrelated images.
    Match the last phase to the first by minimising total squared distance,
    testing all 120 permutations for a binary and using an exact subset
    assignment for a triple.
    """

    first = image_limb[:, 0]
    last = image_limb[:, -1]
    if image_limb.shape[0] == 5:
        root_permutations = jnp.asarray(_BINARY_ROOT_PERMUTATIONS)
        assignment_cost = jnp.sum(jnp.abs(last[root_permutations] - first[None, :]) ** 2, axis=1)
        selected = jnp.argmin(jax.lax.stop_gradient(assignment_cost))
        closing_permutation = root_permutations[selected]
    else:
        closing_permutation = _minimum_cost_assignment(jnp.abs(first[:, None] - last[None, :]) ** 2)
    inverse_permutation = (
        jnp.zeros_like(closing_permutation)
        .at[closing_permutation]
        .set(jnp.arange(image_limb.shape[0], dtype=jnp.int32))
    )

    previous = jnp.roll(image_limb, 1, axis=1).at[:, 0].set(last[closing_permutation])
    following = jnp.roll(image_limb, -1, axis=1).at[:, -1].set(first[inverse_permutation])
    previous_mask = jnp.roll(image_mask, 1, axis=1).at[:, 0].set(image_mask[:, -1][closing_permutation])
    following_mask = jnp.roll(image_mask, -1, axis=1).at[:, -1].set(image_mask[:, 0][inverse_permutation])
    return previous, following, previous_mask, following_mask
