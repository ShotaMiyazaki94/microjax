"""Integrate the lensed flux for one source position.

Uniform sources need only the angular width of each illuminated arc.
A radial brightness profile also requires quadrature along each arc.
Local coordinates help resolve small images far from the lens centre.
"""

from .common import BoundaryMagnificationResult
from .limb_dark import mag_limb_dark_boundary
from .profile import mag_radial_profile_boundary
from .triple import mag_uniform_triple_boundary
from .uniform import mag_uniform_boundary

__all__ = [
    "BoundaryMagnificationResult",
    "mag_limb_dark_boundary",
    "mag_radial_profile_boundary",
    "mag_uniform_boundary",
    "mag_uniform_triple_boundary",
]
