# This file is a modified and extended version of code from the `caustics` package:
#   https://github.com/fbartolic/caustics
# Originally developed by Fran Bartolic under the MIT License.
#
# modifications and extensions have been made by Shota Miyazaki for the `microjax` project.
#
# SPDX-FileCopyrightText: 2022 Fran Bartolic
# SPDX-FileCopyrightText: 2025 Shota Miyazaki
# SPDX-License-Identifier: MIT

"""Match roots at successive shear phases to trace continuous critical curves."""

import jax.numpy as jnp

__all__ = ["match_points"]


def match_points(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    """Return a permutation of ``b`` that follows the point order in ``a``.

    Pass two one-dimensional arrays of equal length. For each point in ``a``,
    choose the nearest unused point in ``b``, breaking ties by the original
    index. The matching is greedy, so the order of ``a`` matters.

    Indexing ``b[match_points(a, b)]`` puts the new positions in the order
    of the previous sample.
    """
    nearest = jnp.argsort(jnp.abs(b - a[:, None]), axis=1)
    matched = []
    for candidates in nearest:
        available = ~jnp.isin(candidates, jnp.array(matched), assume_unique=True)
        matched.append(candidates[jnp.argmax(available)])
    return jnp.array(matched)
