"""Solve polynomials for lens images, critical curves and source-limb crossings.

The general Ehrlich–Aberth solver iterates to a tolerance. The GPU
ring calculation uses fixed iteration counts for self-inversive
polynomials. All variants differentiate simple roots implicitly.
"""

from functools import partial
from typing import Optional, Tuple

import jax
import jax.numpy as jnp
from jax import custom_jvp, jit, lax

_DEFAULT_MAX_ITER = 100

__all__ = [
    "poly_roots",
    "poly_roots_self_inversive_robust_fixed",
    "poly_roots_self_inversive_fixed",
    "poly_roots_EA",
    "poly_roots_EA_self_inversive_robust_fixed",
    "poly_roots_EA_self_inversive_fixed",
    "poly_roots_EA_multi",
]

_FIXED_EA_ITERATIONS = 32
_ROBUST_EA_ITERATIONS = 40


def _as_complex(x: jax.Array) -> jax.Array:
    """Match complex precision to the input coefficients."""
    if jnp.iscomplexobj(x):
        return x
    return x.astype(jnp.result_type(x, jnp.complex64))


def _cauchy_radius(coeffs: jax.Array) -> jax.Array:
    """Bound root moduli by ``1 + max |c_i / c_0|``, flooring the denominator at machine epsilon."""
    eps = jnp.finfo(coeffs.real.dtype).eps
    denom = jnp.maximum(jnp.abs(coeffs[..., 0]), eps)
    return 1.0 + jnp.max(jnp.abs(coeffs[..., 1:]) / denom[..., None], axis=-1)


def _ea_step(
    roots: jax.Array,
    coeffs: jax.Array,
    dcoeffs: jax.Array,
    eps: float,
) -> Tuple[jax.Array, jax.Array]:
    """Update all roots simultaneously and return their complex corrections.

    The reciprocal separations couple the Newton steps so that different
    estimates can converge to distinct roots. When the corrected denominator
    is smaller than ``eps``, use the ordinary Newton step for that root.
    """
    f = jnp.polyval(coeffs, roots)
    fp = jnp.polyval(dcoeffs, roots)
    # Pairwise differences and reciprocal sum
    diffs = roots[:, None] - roots[None, :]
    inv_diffs = jnp.where(diffs == 0, 0.0 + 0.0j, 1.0 / diffs)
    s = jnp.sum(inv_diffs, axis=1)
    # Denominator stabilization: if nearly zero, fall back to Newton step
    den = fp - f * s
    den = jnp.where(jnp.abs(den) < eps, fp, den)
    update = f / den
    return roots - update, update


def _poly_roots_EA_self_inversive_impl(
    coeffs: jax.Array, iterations: int
) -> jax.Array:
    """Start just outside the unit circle and take a fixed number of steps.

    Angular boundary roots occur on the unit circle or in reciprocal
    conjugate pairs. Offset the initial phases by a quarter of a grid
    spacing and return every root for the caller to classify.
    """

    coeffs = _as_complex(coeffs)
    n = coeffs.shape[0] - 1
    assert n >= 1, "Polynomial degree must be >= 1"
    radius = jnp.asarray(1.1, dtype=coeffs.real.dtype)
    initial_roots = radius * jnp.exp(
        2j * jnp.pi * (jnp.arange(n) + 0.25) / n
    )
    derivative_coeffs = jnp.polyder(coeffs)
    eps = jnp.finfo(initial_roots.real.dtype).eps * 10.0

    def step(_, roots):
        """Advance every root, including those already close to convergence."""
        updated, _ = _ea_step(roots, coeffs, derivative_coeffs, eps)
        return updated

    return lax.fori_loop(0, iterations, step, initial_roots)


def _root_jvp(solver, primals, tangents):
    """Differentiate the equation ``P(z) = 0`` at each simple root.

    For coefficient perturbations ``dcoeffs``, the Vandermonde product
    evaluates ``dP(z)`` at the roots in descending power order. The root
    tangent is ``-dP(z) / P'(z)``. Initial guesses and iteration settings
    only affect the numerical solve. Repeated roots make this rule singular.
    """
    roots = solver(*primals)
    coeffs, dcoeffs = _as_complex(primals[0]), _as_complex(tangents[0])
    derivative = jnp.polyval(jnp.polyder(coeffs), roots)
    powers = jnp.arange(coeffs.shape[0] - 1, -1, -1)
    vandermonde = roots[:, None] ** powers[None, :]
    return roots, -(vandermonde @ dcoeffs) / derivative


@custom_jvp
def poly_roots_EA_self_inversive_fixed(coeffs: jax.Array) -> jax.Array:
    """Solve one self-inversive polynomial in 32 Ehrlich–Aberth steps.

    Pass ``n+1`` coefficients in descending order. The result contains all
    ``n`` complex roots, including those off the unit circle. In the ring
    integrator only validated unit-circle roots mark limb crossings.
    """

    return _poly_roots_EA_self_inversive_impl(coeffs, _FIXED_EA_ITERATIONS)


@poly_roots_EA_self_inversive_fixed.defjvp
def _poly_roots_EA_self_inversive_fixed_jvp(primals, tangents):
    """Apply the implicit derivative to the roots from the 32-step solve."""
    return _root_jvp(poly_roots_EA_self_inversive_fixed, primals, tangents)


@custom_jvp
def poly_roots_EA_self_inversive_robust_fixed(
    coeffs: jax.Array,
) -> jax.Array:
    """Solve one self-inversive polynomial with 40 Ehrlich–Aberth steps.

    The extra steps allow more time for closely spaced roots to separate.
    Inputs and outputs follow :func:`poly_roots_EA_self_inversive_fixed`.
    The caller still needs to check residuals.
    """

    return _poly_roots_EA_self_inversive_impl(coeffs, _ROBUST_EA_ITERATIONS)


@poly_roots_EA_self_inversive_robust_fixed.defjvp
def _poly_roots_EA_self_inversive_robust_fixed_jvp(primals, tangents):
    """Apply the same implicit derivative after the longer 40-step solve."""
    return _root_jvp(poly_roots_EA_self_inversive_robust_fixed, primals, tangents)


def _batched_roots(solver, coeffs):
    """Flatten the leading axes for a vectorized solve and restore them around the root axis."""
    ncoeffs = coeffs.shape[-1]
    roots = jax.vmap(solver)(coeffs.reshape((-1, ncoeffs)))
    return roots.reshape(coeffs.shape[:-1] + (ncoeffs - 1,))


@jit
def poly_roots_self_inversive_fixed(coeffs: jax.Array) -> jax.Array:
    """Apply the 32-step self-inversive solver across a batch of polynomials.

    For descending coefficients of shape ``(..., n+1)``, return roots of
    shape ``(..., n)``. Each batch entry is solved independently.
    """
    return _batched_roots(poly_roots_EA_self_inversive_fixed, coeffs)


@jit
def poly_roots_self_inversive_robust_fixed(coeffs: jax.Array) -> jax.Array:
    """Apply the 40-step self-inversive solver across a batch of polynomials.

    The coefficient and root axes follow :func:`poly_roots_self_inversive_fixed`.
    All members of the batch use the longer iteration count.
    """
    return _batched_roots(poly_roots_EA_self_inversive_robust_fixed, coeffs)


@custom_jvp
def poly_roots_EA(
    coeffs: jax.Array,
    initial_roots: Optional[jax.Array] = None,
    tol: float = 1e-12,
    max_iter: int = _DEFAULT_MAX_ITER,
) -> jax.Array:
    """Find all roots of one polynomial by simultaneous Ehrlich–Aberth iteration.

    Pass ``n+1`` real or complex coefficients in descending power order and
    optionally ``n`` complex initial guesses. The default guesses lie on a
    circle whose radius comes from the Cauchy bound.

    Each root stops moving once its absolute correction is at most ``tol``.
    After ``max_iter`` steps the function returns the current estimates even
    if some have yet to converge. For nearly real coefficients, imaginary
    parts smaller than ``10 * tol`` are set to zero.

    The result contains ``n`` complex roots in unspecified order. Derivatives
    assume simple roots and can become large near a repeated root.
    """
    coeffs = _as_complex(coeffs)
    n = coeffs.shape[0] - 1
    assert n >= 1, "Polynomial degree must be >= 1"

    # Initial roots by Cauchy bound on a circle
    if initial_roots is None:
        r = _cauchy_radius(coeffs)
        k = jnp.arange(n)
        initial_roots = r * jnp.exp(2j * jnp.pi * k / n)
    else:
        initial_roots = _as_complex(initial_roots)

    dcoeffs = jnp.polyder(coeffs)
    eps = jnp.finfo(initial_roots.real.dtype).eps * 10

    def cond_fun(carry):
        """Continue while a root is unresolved and iterations remain."""
        it, roots, done = carry
        return jnp.logical_and(it < max_iter, jnp.any(~done))

    def body_fun(carry):
        """Freeze converged roots while retaining their effect on the other updates."""
        it, roots, done = carry
        new_roots, update = _ea_step(roots, coeffs, dcoeffs, eps)
        done_now = jnp.abs(update) <= tol
        return it + 1, jnp.where(done, roots, new_roots), done | done_now

    init_done = jnp.zeros((n,), dtype=bool)
    init_state = (jnp.array(0, dtype=jnp.int32), initial_roots, init_done)
    _, roots, _ = lax.while_loop(cond_fun, body_fun, init_state)

    # Suppress tiny imaginary parts only for nearly real polynomials.
    def clean(r):
        """Drop roundoff-sized imaginary parts of roots near the real axis."""
        imag = jnp.where(jnp.abs(r.imag) < 10 * tol, 0.0, r.imag)
        return r.real + 1j * imag

    nearly_real = jnp.all(jnp.abs(coeffs.imag) < 10 * tol)
    return lax.cond(nearly_real, clean, lambda r: r, roots)


@poly_roots_EA.defjvp
def _poly_roots_EA_jvp(primals, tangents):
    """Differentiate the final roots independently of the iteration count."""
    return _root_jvp(poly_roots_EA, primals, tangents)


def poly_roots_EA_multi(
    coeffs_matrix: jax.Array,
    custom_init: bool = False,
    initial_roots_matrix: Optional[jax.Array] = None,
    tol: float = 1e-12,
    max_iter: int = _DEFAULT_MAX_ITER,
) -> jax.Array:
    """Apply :func:`poly_roots_EA` to each row of a ``(batch, n+1)`` matrix.

    The result has shape ``(batch, n)``. To seed each polynomial separately,
    set ``custom_init=True`` and pass ``initial_roots_matrix`` with that shape.
    The tolerance and iteration limit are shared across the batch.
    """
    if custom_init:
        return jax.vmap(lambda c, r: poly_roots_EA(c, r, tol, max_iter))(coeffs_matrix, initial_roots_matrix)
    else:
        return jax.vmap(lambda c: poly_roots_EA(c, None, tol, max_iter))(coeffs_matrix)


@partial(jit, static_argnames=("custom_init",))
def poly_roots(
    coeffs: jax.Array,
    custom_init: bool = False,
    roots_init: Optional[jax.Array] = None,
) -> jax.Array:
    """Return the complex roots of one polynomial or a batch in unspecified order.

    Supply coefficients of shape ``(..., n+1)``, highest power first. The
    result has shape ``(..., n)``. Set ``custom_init=True`` to supply guesses
    in ``roots_init`` with the same shape as the result. To control the
    tolerance or iteration limit, use :func:`poly_roots_EA_multi`.

    When solving a lens polynomial, check the roots against the original
    lens equation before treating them as physical images.
    """
    ncoeffs = coeffs.shape[-1]
    output_shape = coeffs.shape[:-1] + (ncoeffs - 1,)
    coeffs_flat = coeffs.reshape((-1, ncoeffs))
    if custom_init:
        roots_init = roots_init.reshape((coeffs_flat.shape[0], ncoeffs - 1))
        roots = poly_roots_EA_multi(coeffs_flat, custom_init=True, initial_roots_matrix=roots_init)
    else:
        roots = poly_roots_EA_multi(coeffs_flat)
    return roots.reshape(output_shape)
