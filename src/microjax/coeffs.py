# This file is a modified and extended version of code from the `caustics` package:
#   https://github.com/fbartolic/caustics
# Originally developed by Fran Bartolic under the MIT License.
#
# modifications and extensions have been made by Shota Miyazaki for the `microjax` project.
#
# SPDX-FileCopyrightText: 2022 Fran Bartolic
# SPDX-FileCopyrightText: 2025 Shota Miyazaki
# SPDX-License-Identifier: MIT

"""Construct the polynomials for point-source images and critical curves.

Eliminating the conjugate image coordinate gives a quintic for a binary
or a degree-ten polynomial for a triple. Critical curves use a different
polynomial obtained by fixing the phase of the shear. In each case the
last axis lists coefficients in descending order.
"""

import jax.numpy as jnp


def _stack_coefficients(coefficients):
    """Collect coefficients along the last axis, preserving the source or phase axes."""
    # Stacking first preserves the floating-point results of the original JAX solve.
    return jnp.moveaxis(jnp.stack(coefficients), 0, -1)


def _poly_coeffs_critical_triple(phi, a, r3, e1, e2):
    """Return the sextic for one or more shear phases ``phi`` in radians.

    The lenses have fractions ``e1``, ``e2`` and ``1-e1-e2`` at ``+a``, ``-a``
    and the complex position ``r3``. Each phase yields six candidate points
    on the critical curves in the binary midpoint frame.
    """
    x = jnp.exp(-1j * phi)

    p_0 = x
    p_1 = -2 * x * r3
    p_2 = -2 * a**2 * x - 1 + x * r3**2
    p_3 = 4 * a**2 * x * r3 - 2 * a * e1 + 2 * a * e2 + 2 * e1 * r3 + 2 * e2 * r3
    p_4 = (
        a**4 * x
        - 3 * a**2 * e1
        - 3 * a**2 * e2
        + 2 * a**2
        - 2 * a**2 * x * r3**2
        + 4 * a * e1 * r3
        - 4 * a * e2 * r3
        - e1 * r3**2
        - e2 * r3**2
    )
    p_5 = -2 * a**4 * x * r3 + 2 * a**2 * e1 * r3 + 2 * a**2 * e2 * r3 - 2 * a * e1 * r3**2 + 2 * a * e2 * r3**2
    p_6 = a**4 * e1 + a**4 * e2 - a**4 + a**4 * x * r3**2 - a**2 * e1 * r3**2 - a**2 * e2 * r3**2

    return _stack_coefficients([p_0, p_1, p_2, p_3, p_4, p_5, p_6])


def _poly_coeffs_triple_CM(w, a, r3, e1, e2):
    """Construct the degree-ten image polynomial about the three-body centre of mass.

    Pass the source ``w`` and the complex third-lens position ``r3`` relative
    to the binary midpoint. The fractions at ``+a`` and ``-a`` are ``e1`` and
    ``e2``. In the centre-of-mass frame the mass-weighted positions sum to
    zero, simplifying the deflection numerator.

    Return the eleven descending coefficients and ``shift_cm``. Add this
    shift to the roots to test them in the original lens equation.
    """
    eps1, eps2, eps3 = e2, e1, 1.0 - e1 - e2
    shift_cm = (eps1 * (-a) + eps2 * a + eps3 * r3.real) + 1j * (r3.imag * eps3)
    ww = w - shift_cm
    r1 = -a - shift_cm
    r2 = a - shift_cm
    r3 = r3 - shift_cm

    # H = (z-r1)(z-r2)(z-r3) and G/H is the mass-weighted deflection.
    # In this frame H = z³ + aa z² + bb z + cc and G = z² + aa z + dd.
    aa = -(r1 + r2 + r3)
    bb = r1 * r2 + r1 * r3 + r2 * r3
    cc = -r1 * r2 * r3
    dd = eps1 * r2 * r3 + eps2 * r1 * r3 + eps3 * r1 * r2

    # hhij is the coefficient of z^j in H^i G^(3-i).
    hh39 = 1.0
    hh38 = 3.0 * aa
    hh37 = 3.0 * bb + 3.0 * aa * aa
    hh36 = 3.0 * cc + 6.0 * aa * bb + aa * aa * aa
    hh35 = 6.0 * aa * cc + 3.0 * bb * bb + 3.0 * aa * aa * bb
    hh34 = 6.0 * bb * cc + 3.0 * aa * aa * cc + 3.0 * aa * bb * bb
    hh33 = 3.0 * cc * cc + 6.0 * aa * bb * cc + bb * bb * bb
    hh32 = 3.0 * aa * cc * cc + 3.0 * bb * bb * cc
    hh31 = 3.0 * bb * cc * cc
    hh30 = cc * cc * cc

    hh28 = 1.0
    hh27 = 3.0 * aa
    hh26 = dd + 2.0 * bb + 3.0 * aa * aa
    hh25 = 2.0 * aa * dd + 4.0 * aa * bb + aa * aa * aa + 2.0 * cc
    hh24 = 2.0 * dd * bb + dd * aa * aa + 4.0 * aa * cc + 2.0 * aa * aa * bb + bb * bb
    hh23 = 2.0 * dd * cc + 2.0 * dd * aa * bb + 2.0 * aa * aa * cc + aa * bb * bb + 2.0 * bb * cc
    hh22 = 2.0 * cc * aa * dd + dd * bb * bb + 2.0 * aa * bb * cc + cc * cc
    hh21 = 2.0 * bb * cc * dd + aa * cc * cc
    hh20 = cc * cc * dd

    hh17 = 1.0
    hh16 = 3.0 * aa
    hh15 = 2.0 * dd + 3.0 * aa * aa + bb
    hh14 = 4.0 * aa * dd + aa * aa * aa + 2.0 * aa * bb + cc
    hh13 = dd * dd + 2.0 * aa * aa * dd + 2.0 * bb * dd + bb * aa * aa + 2.0 * aa * cc
    hh12 = aa * dd * dd + 2.0 * aa * bb * dd + 2.0 * cc * dd + cc * aa * aa
    hh11 = bb * dd * dd + 2.0 * aa * cc * dd
    hh10 = cc * dd * dd

    hh06 = 1.0
    hh05 = 3.0 * aa
    hh04 = 3.0 * dd + 3.0 * aa * aa
    hh03 = 6.0 * aa * dd + aa * aa * aa
    hh02 = 3.0 * dd * dd + 3.0 * aa * aa * dd
    hh01 = 3.0 * aa * dd * dd
    hh00 = dd * dd * dd

    wwbar = jnp.conjugate(ww)
    ww1bar = jnp.conjugate(ww - r1)
    ww2bar = jnp.conjugate(ww - r2)
    ww3bar = jnp.conjugate(ww - r3)

    wwaa = ww1bar + ww2bar + ww3bar
    wwbb = ww1bar * ww2bar + ww2bar * ww3bar + ww1bar * ww3bar
    wwcc = ww1bar * ww2bar * ww3bar
    wwdd = eps1 * ww2bar * ww3bar + eps2 * ww1bar * ww3bar + eps3 * ww1bar * ww2bar

    t3 = ww * wwcc + wwdd
    t2 = ww * wwbb + wwaa - wwbar
    t1 = ww * wwaa + 1.0

    p_10 = hh39 * wwcc
    p_9 = hh38 * wwcc + hh28 * wwbb - t3 * hh39
    p_8 = hh37 * wwcc + hh27 * wwbb + hh17 * wwaa - t3 * hh38 - t2 * hh28

    p_7 = hh36 * wwcc + hh26 * wwbb + hh16 * wwaa + hh06 - t3 * hh37 - t2 * hh27 - t1 * hh17
    p_6 = hh35 * wwcc + hh25 * wwbb + hh15 * wwaa + hh05 - t3 * hh36 - t2 * hh26 - t1 * hh16 - ww * hh06
    p_5 = hh34 * wwcc + hh24 * wwbb + hh14 * wwaa + hh04 - t3 * hh35 - t2 * hh25 - t1 * hh15 - ww * hh05
    p_4 = hh33 * wwcc + hh23 * wwbb + hh13 * wwaa + hh03 - t3 * hh34 - t2 * hh24 - t1 * hh14 - ww * hh04
    p_3 = hh32 * wwcc + hh22 * wwbb + hh12 * wwaa + hh02 - t3 * hh33 - t2 * hh23 - t1 * hh13 - ww * hh03
    p_2 = hh31 * wwcc + hh21 * wwbb + hh11 * wwaa + hh01 - t3 * hh32 - t2 * hh22 - t1 * hh12 - ww * hh02
    p_1 = hh30 * wwcc + hh20 * wwbb + hh10 * wwaa + hh00 - t3 * hh31 - t2 * hh21 - t1 * hh11 - ww * hh01
    p_0 = -t3 * hh30 - t2 * hh20 - t1 * hh10 - ww * hh00

    coeffs = _stack_coefficients([p_10, p_9, p_8, p_7, p_6, p_5, p_4, p_3, p_2, p_1, p_0])
    return coeffs, shift_cm


def _poly_coeffs_binary(w, a, e1):
    """Eliminate the conjugate image coordinate from the binary lens equation.

    ``w`` is relative to the lens midpoint, with mass fractions ``e1`` at
    ``+a`` and ``1-e1`` at ``-a``. Each source yields six coefficients.
    The five roots still need to be checked against the lens equation.
    """
    a2 = a * a
    a3 = a2 * a
    a4 = a2 * a2
    a5 = a3 * a2
    a6 = a3 * a3

    wbar = jnp.conjugate(w)
    e1sq = e1 * e1
    wbar2 = wbar * wbar
    w_wbar = w * wbar
    w_wbar2 = w * wbar2

    p_0 = -a2 + wbar2
    p_1 = a2 * w + a * (1.0 - 2.0 * e1) - w_wbar2 + wbar
    p_2 = 2.0 * a2 * (a2 - wbar2) + 2.0 * a * wbar * (2.0 * e1 - 1.0) - 2.0 * w_wbar
    p_3 = (
        2.0 * a2 * w_wbar2
        - 2.0 * a4 * w
        + 2.0 * a3 * (2.0 * e1 - 1.0)
        + 2.0 * a * w * wbar * (1.0 - 2.0 * e1)
        + a * (2.0 * e1 - 1.0)
        - w
    )
    p_4 = (
        -a6
        + a4 * wbar2
        + 2.0 * a3 * wbar * (1.0 - 2.0 * e1)
        + 2.0 * a2 * w * wbar
        + 2.0 * a2 * (2.0 * e1sq - 2.0 * e1 + 1.0)
        + 2.0 * a * w * (1.0 - 2.0 * e1)
    )
    p_5 = (
        a6 * w
        + a5 * (1.0 - 2.0 * e1)
        - a4 * (w * wbar2 + wbar)
        + 2.0 * a3 * w * wbar * (2.0 * e1 - 1.0)
        + a3 * (2.0 * e1 - 1.0)
        + a2 * w * (-4.0 * e1sq + 4.0 * e1 - 1.0)
    )

    return _stack_coefficients([p_0, p_1, p_2, p_3, p_4, p_5])


def _poly_coeffs_critical_binary(phi, a, e1):
    """Return the quartic for a binary critical curve at shear phase ``phi``.

    For mass fractions ``m_j`` at ``z_j = ±a``, solve
    ``sum(m_j / (z - z_j)**2) = exp(-1j * phi)`` for ``z``. Each phase gives
    four midpoint-frame positions where the Jacobian determinant vanishes.
    """
    p_0 = jnp.exp(-1j * phi)
    p_1 = jnp.zeros_like(phi)
    p_2 = -2 * a**2 * p_0 - 1.0
    p_3 = (-4 * a * e1 + 2 * a) * jnp.ones_like(phi)
    p_4 = a**4 * p_0 - a**2
    return _stack_coefficients([p_0, p_1, p_2, p_3, p_4])
