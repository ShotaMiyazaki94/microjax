"""Map polar quadrature nodes to distances from the source centre."""

import jax.numpy as jnp
from microjax.point_source import lens_eq

Array = jnp.ndarray


def distance_from_source(
    r0: float,
    th_values: Array,
    w_center_shifted: complex,
    shifted: float,
    nlenses: int = 2,
    chart_center: complex = 0.0 + 0.0j,
    **_params,
) -> Array:
    """Return source-plane distances for the angles on one image-plane ring.

    ``chart_center`` is measured from the binary centre of mass. Subtracting
    ``shifted`` puts each node in the midpoint frame of ``w_center_shifted``.
    Distances have the shape of ``th_values`` and are in Einstein-radius units.
    """
    x_th = r0 * jnp.cos(th_values)
    y_th = r0 * jnp.sin(th_values)
    z_th = jnp.asarray(chart_center) + x_th + 1j * y_th
    image_mesh = lens_eq(z_th - shifted, nlenses=nlenses, **_params)
    distances = jnp.abs(image_mesh - w_center_shifted)
    return distances
