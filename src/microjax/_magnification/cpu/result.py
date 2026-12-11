"""Value and structural status returned by the CPU solver."""

from typing import NamedTuple
import jax


class CpuMagnificationResult(NamedTuple):
    """Magnification and structural status, with one entry per source position."""

    magnification: jax.Array
    status: jax.Array


ANGULAR_MOMENT_TOPOLOGY = 1 << 17
ANGULAR_MOMENT_EXHAUSTED = 1 << 18
ANGULAR_MOMENT_SUPPORT = 1 << 19
INVALID_ROOTS = 1 << 20
NONFINITE = 1 << 21
ONE_SHOT_UNRESOLVED_GEOMETRY = 1 << 22
