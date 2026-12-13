"""Locate rays tangent to images of the source limb.

At a tangency two radial crossings coincide. Their separation can grow
as the square root of angular distance from the tangent ray. Placing
an angular cell boundary there helps resolve a narrow image.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .lens import lens_map, lens_shear
from .support import LimbTrace

Array = jnp.ndarray


def angular_candidates(trace: LimbTrace):
    """Mark angular turns and branch ends on the physical image trace.

    Return the candidate mask, available capacity and signed angular
    increments in radians before and after each sample.
    """
    previous_step = jnp.angle(trace.image_limb * jnp.conj(trace.previous_limb))
    following_step = jnp.angle(trace.following_limb * jnp.conj(trace.image_limb))
    turn = previous_step * following_step <= 0.0
    endpoint = ~trace.previous_mask | ~trace.following_mask
    candidates = trace.physical_mask & (turn | endpoint)
    capacity = 4 * trace.image_limb.shape[0] + 4
    return candidates, capacity, previous_step, following_step


def _angular_trace_endpoints(
    w_center: Array,
    rho: Array,
    *,
    lens,
    trace: LimbTrace,
) -> tuple[Array, Array]:
    """Return sorted polar cuts from zero to ``2*pi`` and a validity flag.

    Fit a parabola through three connected samples to estimate each turn.
    A turn bracketed by two short, continuous steps can still delimit an
    image if the tangency solve fails. At a branch end use the sampled
    angle as the initial estimate.
    """

    physical_limb = trace.image_limb
    previous_limb, following_limb = trace.previous_limb, trace.following_limb
    incoming_edge_active, outgoing_edge_active = trace.incoming_edge_active, trace.outgoing_edge_active
    candidate_mask, maximum_extrema, previous_step, following_step = angular_candidates(trace)

    center = jnp.angle(physical_limb)
    minus = center - previous_step
    plus = center + following_step
    curvature = minus - 2.0 * center + plus
    safe_curvature = jnp.where(
        jnp.abs(curvature) > 64.0 * jnp.finfo(center.dtype).eps,
        curvature,
        1.0,
    )
    raw_offset = 0.5 * (minus - plus) / safe_curvature
    offset = jnp.clip(raw_offset, -1.0, 1.0)
    fitted = center + 0.5 * (plus - minus) * offset + 0.5 * curvature * offset**2
    fitted = jnp.where(
        incoming_edge_active & outgoing_edge_active,
        fitted,
        center,
    )
    fitted = jnp.mod(fitted, 2.0 * jnp.pi)

    flat_mask = candidate_mask.reshape(-1)
    # ``trace_source_limb`` carries every polynomial root forward as the
    # next solve's initial value. Opposite signed angular increments on one
    # continuously tracked branch therefore bracket a real support extremum,
    # even when the 2-D tangency Newton system is singular. Keep this as an
    # independent support certificate, guarded against root-slot jumps.
    previous_jump = jnp.abs(physical_limb - previous_limb)
    following_jump = jnp.abs(following_limb - physical_limb)
    image_scale = 1.0 + jnp.abs(physical_limb)
    branch_bracketed = (
        candidate_mask
        & incoming_edge_active
        & outgoing_edge_active
        & jnp.isfinite(previous_limb)
        & jnp.isfinite(physical_limb)
        & jnp.isfinite(following_limb)
        & (jnp.abs(previous_step) <= 0.5)
        & (jnp.abs(following_step) <= 0.5)
        & (previous_jump <= 0.5 * image_scale)
        & (following_jump <= 0.5 * image_scale)
    ).reshape(-1)
    n_extrema = jnp.sum(flat_mask, dtype=jnp.int32)
    indices = jnp.nonzero(flat_mask, size=maximum_extrema, fill_value=-1)[0]
    safe_indices = jnp.maximum(indices, 0)
    selected = fitted.reshape(-1)[safe_indices]
    selected = jnp.where(indices >= 0, selected, 2.0 * jnp.pi)
    selected_images = physical_limb.reshape(-1)[safe_indices]
    sampled_angles = jnp.mod(center, 2.0 * jnp.pi).reshape(-1)[safe_indices]

    selected, tangencies_valid = _refine_angular_tangencies(
        w_center,
        rho,
        lens=lens,
        initial_images=selected_images,
        initial_angles=sampled_angles,
        fallback_angles=selected,
        n_candidates=jnp.minimum(n_extrema, maximum_extrema),
        bracketed=branch_bracketed[safe_indices],
    )
    trace_finite = jnp.all(jnp.isfinite(physical_limb))
    valid = trace_finite & (n_extrema > 0) & (n_extrema <= maximum_extrema) & tangencies_valid
    endpoints = jnp.sort(
        jnp.concatenate(
            (
                jnp.asarray([0.0, 2.0 * jnp.pi], dtype=w_center.real.dtype),
                selected,
            )
        )
    )
    return endpoints, valid


def _refine_angular_tangencies(
    w_center: Array,
    rho: Array,
    *,
    lens,
    initial_images: Array,
    initial_angles: Array,
    fallback_angles: Array,
    n_candidates: Array,
    bracketed: Array,
) -> tuple[Array, Array]:
    """Refine tangent rays by solving ``H(r, theta) = dH/dr = 0``.

    Here ``H`` is the squared distance of the mapped point from the source
    centre minus ``rho**2``, scaled by ``rho**2``. Six damped Newton steps
    refine the position between trace samples. A failed solve retains
    the estimated angle and needs a bracketed turn to count as valid.

    Implicit derivatives follow the converged angles as the quadrature
    nodes move. Failed solves use the derivative of the returned estimate.
    Singular tangencies and changes in the chosen intervals or quadrature
    can make forward derivatives unreliable.
    """

    real_dtype = w_center.real.dtype
    rho_scale = jnp.maximum(rho**2, jnp.finfo(real_dtype).tiny)

    def refine_one(
        image,
        initial_angle,
        fallback_angle,
        is_bracketed,
    ):
        """Keep a converged tangency only if it remains near the sampled angle."""
        initial_state = jnp.stack((jnp.abs(image), initial_angle))

        def level_set(radius, angle):
            """Measure the signed source-limb residual at one polar image position."""
            image_point = radius * jnp.exp(1.0j * angle)
            mapped = lens_map(image_point, lens)
            return (jnp.abs(mapped - w_center) ** 2 - rho**2) / rho_scale

        radial_derivative = jax.grad(level_set, argnums=0)

        def equations(state):
            """Require a limb crossing with zero radial derivative at tangency."""
            radius, angle = state
            return jnp.stack(
                (
                    level_set(radius, angle),
                    radial_derivative(radius, angle),
                )
            )

        equation_jacobian = jax.jacfwd(equations)

        def newton_step(_, state):
            """Limit radial and angular motion separately and keep the radius positive."""
            residual = equations(state)
            jacobian = equation_jacobian(state)
            determinant = jacobian[0, 0] * jacobian[1, 1] - jacobian[0, 1] * jacobian[1, 0]
            safe_determinant = jnp.where(
                jnp.abs(determinant) > 128.0 * jnp.finfo(real_dtype).eps,
                determinant,
                1.0,
            )
            radial_step = (jacobian[1, 1] * residual[0] - jacobian[0, 1] * residual[1]) / safe_determinant
            angular_step = (-jacobian[1, 0] * residual[0] + jacobian[0, 0] * residual[1]) / safe_determinant
            radial_limit = 0.25 * jnp.maximum(jnp.abs(state[0]), 1.0e-3)
            step = jnp.stack(
                (
                    jnp.clip(radial_step, -radial_limit, radial_limit),
                    jnp.clip(angular_step, -0.25, 0.25),
                )
            )
            candidate = state - step
            candidate_valid = (
                jnp.all(jnp.isfinite(candidate))
                & jnp.all(jnp.isfinite(residual))
                & (jnp.abs(determinant) > 128.0 * jnp.finfo(real_dtype).eps)
                & (candidate[0] > 0.0)
            )
            return jnp.where(candidate_valid, candidate, state)

        refined = jax.lax.fori_loop(0, 6, newton_step, initial_state)
        final_residual = equations(refined)
        angular_displacement = jnp.abs(jnp.angle(jnp.exp(1.0j * (refined[1] - initial_angle))))
        converged = (
            jnp.all(jnp.isfinite(final_residual))
            & (jnp.max(jnp.abs(final_residual)) <= 1.0e-7)
            & (angular_displacement <= 0.35)
            & (refined[0] > 0.0)
        )
        angle = jnp.where(converged, refined[1], fallback_angle)
        return (jnp.mod(angle, 2.0 * jnp.pi), converged | is_bracketed, refined[0], converged)

    # The first n_candidates entries contain extrema. Leave the padded
    # fallback angles untouched and run Newton only on that prefix.
    initial_refined = jnp.mod(fallback_angles, 2.0 * jnp.pi)

    def refine_selected(index, state):
        """Write the refined endpoint and convergence flags into the candidate slot."""
        refined_angles, valid, radii, convergence = state
        angle, is_valid, radius, converged = refine_one(
            initial_images[index],
            initial_angles[index],
            fallback_angles[index],
            bracketed[index],
        )
        return (
            refined_angles.at[index].set(angle),
            valid & is_valid,
            radii.at[index].set(radius),
            convergence.at[index].set(converged),
        )

    refined, valid, radii, converged = jax.lax.fori_loop(
        jnp.int32(0),
        n_candidates,
        refine_selected,
        (initial_refined, jnp.asarray(True), jnp.abs(initial_images), jnp.zeros_like(bracketed)),
    )
    refined = jax.lax.stop_gradient(refined)
    refined = _implicit_angular_tangency_angles(
        refined,
        jax.lax.stop_gradient(radii),
        converged,
        w_center,
        rho,
        lens,
    )
    # A failed solve returns the fitted trace angle. Freezing that angle
    # drops a real endpoint dependency and disagrees with finite differences.
    refined = jnp.where(converged, refined, initial_refined)
    return refined, valid


@jax.custom_jvp
def _implicit_angular_tangency_angles(angles, radii, converged, w_center, rho, lens):
    """Keep the refined angles and differentiate only converged tangencies."""

    return angles


@_implicit_angular_tangency_angles.defjvp
def _implicit_angular_tangency_angles_jvp(primals, tangents):
    """Differentiate the limb constraint at a tangent ray.

    The radial term vanishes because ``dH/dr = 0``. Only the angular and
    parameter derivatives remain, provided ``dH/dtheta`` is nonzero.
    """
    angles, radii, converged, w_center, rho, lens = primals
    _, _, _, dw, drho, dlens = tangents
    # Failed Newton lanes retain their historical zero endpoint derivative.
    # Benign coordinates prevent undefined auxiliary tangents in those lanes.
    radius = jnp.where(converged, radii, 0.417)
    angle = jnp.where(converged, angles, 0.263)
    image = radius * jnp.exp(1.0j * angle)

    def level(w_center, rho, lens):
        """Vary the source and lens parameters while holding the tangent image fixed."""
        offset = lens_map(image, lens) - w_center
        return jnp.real(offset * jnp.conj(offset)) - rho * rho

    shear = lens_shear(image, lens)
    offset = lens_map(image, lens) - w_center
    image_motion = 1.0j * image - 1.0j * shear * jnp.conj(image)
    angular_derivative = 2 * jnp.real(jnp.conj(offset) * image_motion)
    _, parameter_derivative = jax.jvp(
        level,
        (w_center, rho, lens),
        (dw, drho, dlens),
    )
    # H(r, theta, p)=0 and H_r=0 imply dtheta=-H_p/H_theta. No
    # differentiation of Newton iterates or 2x2 implicit solve is needed.
    # A genuinely singular accepted tangency is not regularized by epsilon.
    denominator = jnp.where(converged, angular_derivative, 1.0)
    derivative = jnp.where(converged, -parameter_derivative / denominator, 0.0)
    return angles, derivative
