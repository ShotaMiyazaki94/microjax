# This file is a modified and extended version of code from the `caustics` package:
#   https://github.com/fbartolic/caustics
# Originally developed by Fran Bartolic under the MIT License.
#
# modifications and extensions have been made by Shota Miyazaki for the `microjax` project.
#
# SPDX-FileCopyrightText: 2022 Fran Bartolic
# SPDX-FileCopyrightText: 2025 Shota Miyazaki
# SPDX-License-Identifier: MIT

"""Utility helpers shared across microJAX modules."""

__all__ = [
    "match_points",
    "first_nonzero",
    "last_nonzero",
    "first_zero",
    "min_zero_avoiding",
    "max_zero_avoiding",
    "mean_zero_avoiding",
    "sparse_argsort",
    "trapz_zero_avoiding",
]
import jax
import jax.numpy as jnp
from jax import lax

Array = jnp.ndarray

def match_points(a: Array, b: Array) -> Array:
    """Match two one-dimensional arrays of complex points.

    For each point in ``a``, choose the nearest unused point in ``b``.
    The returned indices reorder ``b`` to match ``a``. This greedy assignment
    depends on the order of ``a``.
    """
    # First guess
    vals = jnp.argsort(jnp.abs(b - a[:, None]), axis=1)
    idcs = []
    for i, idx in enumerate(vals[:, 0]):
        # If index is duplicate choose the next best solution
        mask = ~jnp.isin(vals[i], jnp.array(idcs), assume_unique=True)
        idx = vals[i, first_nonzero(mask)]
        idcs.append(idx)

    return jnp.array(idcs)


def first_nonzero(x: Array, axis: int = 0) -> Array:
    """Return the first nonzero index along ``axis``, or 0 if none exists."""
    return jnp.argmax(x != 0.0, axis=axis)


def last_nonzero(x: Array, axis: int = 0) -> Array:
    """Return the last nonzero index in a one-dimensional array, or 0 if all entries are zero."""
    return lax.cond(
        jnp.any(x, axis=axis),  # if any non-zero
        lambda: (x.shape[axis] - 1)
        - jnp.argmax(jnp.flip(x, axis=axis) != 0, axis=axis),
        lambda: 0,
    )


def first_zero(x: Array, axis: int = 0) -> Array:
    """Return the first zero index along ``axis``, or 0 if none exists."""
    return jnp.argmax(x == 0.0, axis=axis)


def min_zero_avoiding(x: Array) -> Array:
    """Return the smallest nonzero entry in a one-dimensional array, or 0 if all entries are zero."""
    x = jnp.sort(x)
    min_x = jnp.min(x)
    cond = min_x == 0.0
    return jnp.where(cond, x[(x != 0).argmax(axis=0)], min_x)


def max_zero_avoiding(x: Array) -> Array:
    """Return the largest nonzero entry in a one-dimensional array, or 0 if all entries are zero."""
    x = jnp.sort(x)
    max_x = jnp.max(x)
    cond = max_x == 0.0
    return jnp.where(cond, -min_zero_avoiding(jnp.abs(x)), max_x)


def mean_zero_avoiding(x: Array) -> Array:
    """Average the nonzero entries, ignoring NaNs. An all-zero array gives 0."""
    mask = x == 0.0
    return jnp.where(jnp.all(mask), 0.0, jnp.nanmean(jnp.where(mask, jnp.nan, x)))


def sparse_argsort(a: Array) -> Array:
    """Return the indices that sort ``a`` with zeros treated as NaNs."""
    return jnp.where(a != 0, a, jnp.nan).argsort()


def trapz_zero_avoiding(y: Array, x: Array, tail_idx: int) -> Array:
    """Integrate ``y`` over ``x`` by the trapezoidal rule for zero-padded data.

    The calculation omits the segment from the last valid sample at
    ``tail_idx`` to the first padding entry. Later segments must have zero
    area.
    """
    I = jax.scipy.integrate.trapezoid(y, x=x)
    #I = jnp.trapz(y, x=x)
    xt, yt = x[tail_idx], y[tail_idx]
    xtp1, ytp1 = x[tail_idx + 1], y[tail_idx + 1]
    return lax.cond(
        tail_idx == len(x) - 1,
        lambda: I,
        lambda: I - 0.5 * ((yt + ytp1) * (xtp1 - xt)),
    )
