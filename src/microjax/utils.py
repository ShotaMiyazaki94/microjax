# This file is a modified and extended version of code from the `caustics` package:
#   https://github.com/fbartolic/caustics
# Originally developed by Fran Bartolic under the MIT License.
#
# modifications and extensions have been made by Shota Miyazaki for the `microjax` project.
#
# SPDX-FileCopyrightText: 2022 Fran Bartolic
# SPDX-FileCopyrightText: 2025 Shota Miyazaki
# SPDX-License-Identifier: MIT

"""Match image positions between adjacent samples."""

import jax.numpy as jnp

__all__ = ["match_points"]


def match_points(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    """Return indices that match points in ``b`` to points in ``a`` in order.

    For each point in ``a``, take the nearest unused point in ``b``.
    Equal distances are resolved by the original order in ``b``.
    """
    nearest = jnp.argsort(jnp.abs(b - a[:, None]), axis=1)
    matched = []
    for candidates in nearest:
        available = ~jnp.isin(candidates, jnp.array(matched), assume_unique=True)
        matched.append(candidates[jnp.argmax(available)])
    return jnp.array(matched)
