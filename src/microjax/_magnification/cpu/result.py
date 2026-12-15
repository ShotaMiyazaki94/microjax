"""CPU magnifications and the warning bits carried through the integration."""

from typing import NamedTuple
import jax


class CpuMagnificationResult(NamedTuple):
    """Magnification and an integer status for each source position.

    A nonzero ``status`` combines warnings about the image geometry, roots
    or numerical result. The solver retains the computed magnification.
    A zero status gives no bound on its error.
    """

    magnification: jax.Array
    status: jax.Array


ANGULAR_MOMENT_TOPOLOGY = 1 << 17
ANGULAR_MOMENT_EXHAUSTED = 1 << 18
ANGULAR_MOMENT_SUPPORT = 1 << 19
INVALID_ROOTS = 1 << 20
NONFINITE = 1 << 21
ONE_SHOT_UNRESOLVED_GEOMETRY = 1 << 22
