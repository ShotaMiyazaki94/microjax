"""Share precision choices and diagnostics across GPU flux integrators."""

from typing import NamedTuple, Union

import jax.numpy as jnp

Array = jnp.ndarray

# Eight cells retain A100 throughput while reducing the direct outer-vmap peak.
SEQUENTIAL_RADIAL_CHUNK_SIZE = 8


class BoundaryMagnificationResult(NamedTuple):
    """Return magnification, an absolute error estimate, and status bits.

    The status combines angular and radial diagnostics. A pass without an
    error estimate, such as Cartesian strip integration, reports ``NaN`` for it.
    """

    magnification: Array
    estimated_error: Array
    status: Array


def integration_dtypes(w_center: complex) -> tuple[jnp.dtype, jnp.dtype]:
    """Choose real and complex working types from the precision of the source position."""

    real_dtype = jnp.asarray(w_center).real.dtype
    complex_dtype = jnp.complex64 if real_dtype == jnp.float32 else jnp.complex128
    return real_dtype, complex_dtype


def unwrap_boundary_result(
    result: BoundaryMagnificationResult, return_info: bool, fatal_statuses: int
) -> Union[Array, BoundaryMagnificationResult]:
    """Return full diagnostics or the magnification with fatal failures set to NaN."""

    if return_info:
        return result
    fatal = (result.status & fatal_statuses) != 0
    return jnp.where(fatal, jnp.nan, result.magnification)
