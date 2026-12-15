"""Set the source-limb sampling and GPU batch sizes for a light curve."""

from dataclasses import dataclass
from operator import index


def _validate_positive_integer(name: str, value: int) -> None:
    """Require a positive integer count, excluding booleans."""

    if isinstance(value, bool):
        raise TypeError(f"{name} must be a positive integer")
    try:
        integer_value = index(value)
    except TypeError as error:
        raise TypeError(f"{name} must be a positive integer") from error
    if integer_value <= 0:
        raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class _BoundaryMagConfig:
    """Control how much of a finite-source calculation runs in parallel.

    ``source_tile_size`` groups source positions and ``radial_chunk_size``
    groups radial intervals within one position. These sizes and the limb
    sampling count are static under JIT, so changing them recompiles the kernel.
    """

    n_limb: int = 500
    source_tile_size: int = 100
    radial_chunk_size: int = 8

    def __post_init__(self) -> None:
        """Check the limb count and both batch dimensions."""

        _validate_positive_integer("n_limb", self.n_limb)
        _validate_positive_integer("source_tile_size", self.source_tile_size)
        _validate_positive_integer("radial_chunk_size", self.radial_chunk_size)


@dataclass(frozen=True)
class BinaryMagConfig(_BoundaryMagConfig):
    """Configure source-limb tracing and batching for a binary lens.

    The light-curve solver traces ``2 * n_limb - 1`` points around the source,
    including the repeated endpoint. The minimum base count is 64.
    """

    n_limb: int = 64
    source_tile_size: int = 512
    radial_chunk_size: int = 40

    def __post_init__(self) -> None:
        """Check the batch sizes and the minimum binary limb sampling count."""

        super().__post_init__()
        if self.n_limb < 64:
            raise ValueError("binary n_limb must be at least 64")


@dataclass(frozen=True)
class TripleMagConfig(_BoundaryMagConfig):
    """Configure source-limb tracing and batching for a triple lens.

    The light-curve solver traces ``n_limb`` points including the repeated
    endpoint. At least four samples are needed for three distinct points.
    This minimum does not ensure adequate resolution near a caustic.
    """

    n_limb: int = 128

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.n_limb < 4:
            raise ValueError("triple n_limb must be at least 4 including the repeated endpoint")


DEFAULT_BINARY_CONFIG = BinaryMagConfig()
DEFAULT_TRIPLE_CONFIG = TripleMagConfig()

__all__ = [
    "BinaryMagConfig",
    "DEFAULT_BINARY_CONFIG",
    "DEFAULT_TRIPLE_CONFIG",
    "TripleMagConfig",
]
