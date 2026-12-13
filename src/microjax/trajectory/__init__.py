"""Source trajectories with annual parallax and binary-lens orbital motion.

Add the parallax offsets to the along-track and transverse coordinates.
For a moving binary, rotate the resulting sky positions into the lens
frame and evaluate each epoch at its projected separation.
"""

from .lom import (
    circular_orbital_motion_3d,
    circular_orbital_motion_3d_jit,
    circular_orbital_motion_3d_state,
    circular_orbital_motion_3d_state_jit,
    elliptic_orbital_motion_3d,
    elliptic_orbital_motion_3d_jit,
    elliptic_orbital_motion_3d_state,
    elliptic_orbital_motion_3d_state_jit,
    linear_orbital_motion,
    linear_orbital_motion_jit,
    linear_orbital_motion_state,
    linear_orbital_motion_state_jit,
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
    peri_vernal,
    prepare_projection_basis,
    project_earth_position,
    set_parallax,
    set_parallax_ephem,
)

__all__ = [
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
