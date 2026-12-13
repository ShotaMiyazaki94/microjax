"""Combine annual parallax, source orbital motion and a moving binary lens.

Use source_trajectory for one source in the instantaneous lens frame.
The orbit functions give the projected separation at the same epochs.
"""

from .source import source_trajectory
from .xallarap import xallarap_offsets
from .orbital import (
    circular_orbital_motion,
    keplerian_orbital_motion,
    linear_orbital_motion,
    to_rotating_lens_frame,
)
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
    parallax_offsets,
    peri_vernal,
    prepare_projection_basis,
    project_earth_position,
    set_parallax,
    set_parallax_ephem,
)

# Retain the original compiled and combined orbit functions for existing fits.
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
    "parallax_offsets",
    "xallarap_offsets",
    "circular_orbital_motion",
    "keplerian_orbital_motion",
    "circular_orbital_motion_3d",
    "circular_orbital_motion_3d_jit",
    "circular_orbital_motion_3d_state",
    "circular_orbital_motion_3d_state_jit",
    "elliptic_orbital_motion_3d",
    "elliptic_orbital_motion_3d_jit",
    "elliptic_orbital_motion_3d_state",
    "elliptic_orbital_motion_3d_state_jit",
    "linear_orbital_motion",
    "linear_orbital_motion_jit",
    "linear_orbital_motion_state",
    "linear_orbital_motion_state_jit",
    "to_rotating_lens_frame",
    "EarthOrbitalParallaxProjector",
    "HeliocentricEphemeris",
    "earth_orbital_parallax_offsets",
    "earth_orbital_parallax_offsets_jit",
    "compute_parallax",
    "compute_parallax_ephem",
    "getpsi",
    "load_builtin_earth_ephemeris",
    "load_horizons_vectors_file",
    "peri_vernal",
    "prepare_projection_basis",
    "project_earth_position",
    "set_parallax",
    "set_parallax_ephem",
]
