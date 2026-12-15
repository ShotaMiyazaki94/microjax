"""Combine annual parallax, source orbital motion and a moving binary lens.

Use ``source_trajectory`` to place the source in the instantaneous lens
frame. The orbit functions give the projected separation and lens angle
at the same times. For custom ephemerides see ``microjax.trajectory.parallax``.
"""

from .source import source_trajectory
from .xallarap import xallarap_offsets
from .orbital import (
    circular_orbital_motion,
    keplerian_orbital_motion,
    linear_orbital_motion,
    to_rotating_lens_frame,
)
from .parallax import parallax_offsets, set_parallax_ephem

# Functions used by existing fits and custom ephemerides.
from .parallax import (
    EarthOrbitalParallaxProjector,
    HeliocentricEphemeris,
    compute_parallax,
    compute_parallax_ephem,
    earth_orbital_parallax_offsets,
    earth_orbital_parallax_offsets_jit,
    getpsi,
    load_builtin_earth_ephemeris,
    load_horizons_vectors_file,
    peri_vernal,
    prepare_projection_basis,
    project_earth_position,
    set_parallax,
)
from .lom import (
    circular_orbital_motion_3d,
    circular_orbital_motion_3d_jit,
    circular_orbital_motion_3d_state,
    circular_orbital_motion_3d_state_jit,
    elliptic_orbital_motion_3d,
    elliptic_orbital_motion_3d_jit,
    elliptic_orbital_motion_3d_state,
    elliptic_orbital_motion_3d_state_jit,
    linear_orbital_motion_jit,
    linear_orbital_motion_state,
    linear_orbital_motion_state_jit,
)

__all__ = [
    "source_trajectory",
    "set_parallax_ephem",
    "parallax_offsets",
    "xallarap_offsets",
    "linear_orbital_motion",
    "circular_orbital_motion",
    "keplerian_orbital_motion",
    "to_rotating_lens_frame",
]

# Keep older names in wildcard imports, but leave them out of completion.
_MODELLING_FUNCTIONS = __all__.copy()
__all__ += [
    "EarthOrbitalParallaxProjector",
    "HeliocentricEphemeris",
    "compute_parallax",
    "compute_parallax_ephem",
    "earth_orbital_parallax_offsets",
    "earth_orbital_parallax_offsets_jit",
    "getpsi",
    "load_builtin_earth_ephemeris",
    "load_horizons_vectors_file",
    "peri_vernal",
    "prepare_projection_basis",
    "project_earth_position",
    "set_parallax",
    "circular_orbital_motion_3d",
    "circular_orbital_motion_3d_jit",
    "circular_orbital_motion_3d_state",
    "circular_orbital_motion_3d_state_jit",
    "elliptic_orbital_motion_3d",
    "elliptic_orbital_motion_3d_jit",
    "elliptic_orbital_motion_3d_state",
    "elliptic_orbital_motion_3d_state_jit",
    "linear_orbital_motion_jit",
    "linear_orbital_motion_state",
    "linear_orbital_motion_state_jit",
]


def __dir__():
    """Show the modelling functions in interactive completion."""
    return _MODELLING_FUNCTIONS + [name for name in globals() if name.startswith("_")]
