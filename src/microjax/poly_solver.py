"""Ehrlich–Aberth solvers for polynomials in descending coefficient order.

The general solver stops at a tolerance. Self-inversive boundary polynomials
use fixed iteration counts. Both differentiate simple roots implicitly.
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
    """Initial radius 1 + max |c_i / c_0|, guarded for small leading coefficients."""
    eps = jnp.finfo(coeffs.real.dtype).eps
    denom = jnp.maximum(jnp.abs(coeffs[..., 0]), eps)
    return 1.0 + jnp.max(jnp.abs(coeffs[..., 1:]) / denom[..., None], axis=-1)


def _ea_step(
    roots: jax.Array,
    coeffs: jax.Array,
    dcoeffs: jax.Array,
    eps: float,
) -> Tuple[jax.Array, jax.Array]:
    """Return updated roots and the correction used to test convergence."""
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
    """Solve one self-inversive polynomial with a static EA iteration count."""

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
        updated, _ = _ea_step(roots, coeffs, derivative_coeffs, eps)
        return updated

    return lax.fori_loop(0, iterations, step, initial_roots)


def _root_jvp(solver, primals, tangents):
    """Differentiate P(z) = 0 at each simple root, giving dz = -dP(z) / P'(z)."""
    roots = solver(*primals)
    coeffs, dcoeffs = _as_complex(primals[0]), _as_complex(tangents[0])
    derivative = jnp.polyval(jnp.polyder(coeffs), roots)
    powers = jnp.arange(coeffs.shape[0] - 1, -1, -1)
    vandermonde = roots[:, None] ** powers[None, :]
    return roots, -(vandermonde @ dcoeffs) / derivative


@custom_jvp
def poly_roots_EA_self_inversive_fixed(coeffs: jax.Array) -> jax.Array:
    """Solve one self-inversive polynomial in 32 fixed Ehrlich–Aberth steps."""

    return _poly_roots_EA_self_inversive_impl(coeffs, _FIXED_EA_ITERATIONS)


@poly_roots_EA_self_inversive_fixed.defjvp
def _poly_roots_EA_self_inversive_fixed_jvp(primals, tangents):
    return _root_jvp(poly_roots_EA_self_inversive_fixed, primals, tangents)


@custom_jvp
def poly_roots_EA_self_inversive_robust_fixed(
    coeffs: jax.Array,
) -> jax.Array:
    """Solve one difficult polynomial with 40 fixed EA steps."""

    return _poly_roots_EA_self_inversive_impl(coeffs, _ROBUST_EA_ITERATIONS)


@poly_roots_EA_self_inversive_robust_fixed.defjvp
def _poly_roots_EA_self_inversive_robust_fixed_jvp(primals, tangents):
    return _root_jvp(poly_roots_EA_self_inversive_robust_fixed, primals, tangents)


def _batched_roots(solver, coeffs):
    ncoeffs = coeffs.shape[-1]
    roots = jax.vmap(solver)(coeffs.reshape((-1, ncoeffs)))
    return roots.reshape(coeffs.shape[:-1] + (ncoeffs - 1,))


@jit
def poly_roots_self_inversive_fixed(coeffs: jax.Array) -> jax.Array:
    """Vectorize the fixed self-inversive solver over coefficient batches."""
    return _batched_roots(poly_roots_EA_self_inversive_fixed, coeffs)


@jit
def poly_roots_self_inversive_robust_fixed(coeffs: jax.Array) -> jax.Array:
    """Vectorize the robust fixed solver over coefficient batches."""
    return _batched_roots(poly_roots_EA_self_inversive_robust_fixed, coeffs)


@custom_jvp
def poly_roots_EA(
    coeffs: jax.Array,
    initial_roots: Optional[jax.Array] = None,
    tol: float = 1e-12,
    max_iter: int = _DEFAULT_MAX_ITER,
) -> jax.Array:
    """Find all roots of a single polynomial using the Ehrlich–Aberth method.

    Pass a real or complex coefficient vector of length ``n+1`` and,
    optionally, ``n`` complex initial guesses. The default initial guesses
    lie on a circle given by the Cauchy bound. Iteration stops at the
    absolute update tolerance ``tol`` or after ``max_iter`` steps.

    The result contains ``n`` complex roots in unspecified order. JAX
    differentiates simple roots implicitly.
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
        it, roots, done = carry
        return jnp.logical_and(it < max_iter, jnp.any(~done))

    def body_fun(carry):
        it, roots, done = carry
        new_roots, update = _ea_step(roots, coeffs, dcoeffs, eps)
        done_now = jnp.abs(update) <= tol
        return it + 1, jnp.where(done, roots, new_roots), done | done_now

    init_done = jnp.zeros((n,), dtype=bool)
    init_state = (jnp.array(0, dtype=jnp.int32), initial_roots, init_done)
    _, roots, _ = lax.while_loop(cond_fun, body_fun, init_state)

    # Suppress tiny imaginary parts only for nearly real polynomials.
    def clean(r):
        imag = jnp.where(jnp.abs(r.imag) < 10 * tol, 0.0, r.imag)
        return r.real + 1j * imag

    nearly_real = jnp.all(jnp.abs(coeffs.imag) < 10 * tol)
    return lax.cond(nearly_real, clean, lambda r: r, roots)


@poly_roots_EA.defjvp
def _poly_roots_EA_jvp(primals, tangents):
    return _root_jvp(poly_roots_EA, primals, tangents)


def poly_roots_EA_multi(
    coeffs_matrix: jax.Array,
    custom_init: bool = False,
    initial_roots_matrix: Optional[jax.Array] = None,
    tol: float = 1e-12,
    max_iter: int = _DEFAULT_MAX_ITER,
) -> jax.Array:
    """Apply :func:`poly_roots_EA` to each row of a ``(batch, n+1)`` matrix.

    The result has shape ``(batch, n)``. Set ``custom_init=True`` to supply
    ``initial_roots_matrix`` with the same shape as the result.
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
    """Return the complex roots of one polynomial or a batch, in unspecified order.

    Coefficients have shape ``(..., n+1)`` for degree ``n``. Supply the
    highest power first. The result has shape ``(..., n)``. To start from
    known roots, set ``custom_init=True`` and pass ``roots_init`` with the
    same shape as the result.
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
