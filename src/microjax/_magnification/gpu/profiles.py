"""Evaluate the linear limb-darkening law at normalized source radii."""

import jax.numpy as jnp
from typing import Union

Array = jnp.ndarray


def linear_limb_intensity(d: Union[float, Array], u1: float = 0.0) -> Union[float, Array]:
    """Return the specific intensity at distance ``d`` in source radii.

    The integral over the unit disk is one. At the limb the intensity
    retains its limiting value and the distance derivative is set to zero.
    Moving arc endpoints supply the boundary term. Outside the disk the
    intensity vanishes.
    """

    d = jnp.asarray(d)
    strictly_inside = d < 1.0
    # ``sqrt(max(1-d**2, 0))`` has the correct value outside the disk but its
    # reverse rule forms ``0 * inf`` at the clipped square root. Boundary-root
    # quadrature can land a few ulps outside the limb, so evaluate a benign
    # radicand on the inactive branch before masking ``mu`` to zero. At exactly
    # the limb the intensity value is retained while the distance derivative
    # is zero; motion of the integration endpoint supplies the boundary term.
    safe_radicand = jnp.where(strictly_inside, 1.0 - d**2, 1.0)
    mu = jnp.where(strictly_inside, jnp.sqrt(safe_radicand), 0.0)
    normalization = 3.0 / (jnp.pi * (3.0 - u1))
    intensity = normalization * (1.0 - u1 * (1.0 - mu))
    return jnp.where(d <= 1.0, intensity, 0.0)
