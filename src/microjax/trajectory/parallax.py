"""Annual microlensing parallax utilities (JAX-compatible).

Models
------
- Keplerian approximation with fixed Earth orbital parameters.
- Ephemeris-driven projector that interpolates bundled JPL Horizons Earth
  vectors on a uniform grid (works under JIT/autodiff).

Frames and units
----------------
- Coordinates are ICRS; RA/Dec in degrees.
- Times default to JD-2450000; functions that accept absolute JD state it.
- Sky-plane basis is orthonormal and orthogonal to the line of sight.

Primary entry points
--------------------
- ``peri_vernal``: nearest tabulated perihelion and its paired equinox.
- ``set_parallax`` / ``compute_parallax``: Keplerian Δtau, Δbeta offsets.
- ``set_parallax_ephem`` / ``compute_parallax_ephem``: ephemeris-based offsets
  with matching signature and sign conventions.
- ``earth_orbital_parallax_offsets[_jit]``: low-level projector-based offsets.

Sign conventions
----------------
- east = z_eq × los, north = los × east (east increases RA, north increases Dec).
- Apply as ``tau' = (t - t0)/tE + Δtau`` and ``u' = u0 + Δbeta``.
"""

from typing import Tuple, Union
from importlib import resources

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from ._kepler import solve_kepler_newton

Array = jnp.ndarray

def peri_vernal(tref: Union[float, Array]) -> Tuple[Array, Array]:
    """Return the tabulated perihelion nearest ``tref`` and its paired vernal equinox.

    Pass a single Julian date or JD minus 2450000. Both results are in
    days relative to JD 2450000. The tables cover 2000–2020. Dates outside
    that range select the nearest endpoint.
    """
    tref = jnp.where(tref > 2_450_000.0, tref - 2_450_000.0, tref)
    peris = jnp.array([
        1546.70833, 1913.87500, 2277.08333, 2643.70833, 3009.25000, 3372.54167,
        3740.16667, 4104.33333, 4468.50000, 4836.12500, 5199.50000, 5565.29167,
        5931.54167, 6294.70833, 6662.00000, 7026.79167, 7390.45833, 7758.08333,
        8121.75000, 8486.70833, 8853.83333
    ])
    vernals = jnp.array([
        1623.81597, 1989.06319, 2354.30278, 2719.54167, 3084.78403, 3450.02292,
        3815.26806, 4180.50486, 4545.74167, 4910.98889, 5276.23056, 5641.47292,
        6006.71806, 6371.95972, 6737.20625, 7102.44792, 7467.68750, 7832.93611,
        8198.17708, 8563.41528, 8928.65903
    ])
    dperi = jnp.abs(peris - tref)
    imin = jnp.argmin(dperi)
    return peris[imin], vernals[imin]

def getpsi(phi: Union[float, Array], ecc: float) -> Array:
    """Solve ``psi - ecc * sin(psi) = phi`` with five Newton steps.

    ``phi`` is a scalar or array of mean anomalies in radians. The result
    is the eccentric anomaly in radians for ``0 <= ecc < 1``.
    """
    return solve_kepler_newton(
        phi,
        ecc,
        n_iter=5,
        init="parallax_empirical",
    )

def prepare_projection_basis(rotaxis_deg: float, psi_offset: float, RA: float, Dec: float) -> Tuple[Array, Array, Array]:
    """Build the orbital rotation and the sky basis for a target.

    Pass the obliquity ``rotaxis_deg`` and ICRS coordinates ``RA`` and ``Dec``
    in degrees. ``psi_offset`` is the orbital angle from perihelion to the
    vernal equinox in radians.

    Returns the 3×3 rotation matrix from orbital to equatorial coordinates
    and the north and east unit vectors in the tangent plane.
    """
    # orbital frame -> ecliptic frame
    # psi_offset is an angle from perihelion to vernal equinox
    # (rotate about the z-axis to align with the x-axis with the vernal)
    Rz = jnp.array([
        [jnp.cos(-psi_offset), -jnp.sin(-psi_offset), 0],
        [jnp.sin(-psi_offset),  jnp.cos(-psi_offset), 0],
        [0,                   0,                    1]
    ])
    # ecliptic -> equatorial (rotate about x-axis)
    # rotaxis is an inclunation angle from equational to ecliptic frame
    rotaxis = jnp.deg2rad(rotaxis_deg)
    Rx = jnp.array([
        [1, 0,               0],
        [0, jnp.cos(rotaxis), -jnp.sin(rotaxis)],
        [0, jnp.sin(rotaxis),  jnp.cos(rotaxis)]
    ])
    R = Rx @ Rz

    alpha, delta = jnp.deg2rad(RA), jnp.deg2rad(Dec)
    los = jnp.array([
        jnp.cos(alpha) * jnp.cos(delta),
        jnp.sin(alpha) * jnp.cos(delta),
        jnp.sin(delta)
    ])
    z_eq = jnp.array([0.0, 0.0, 1.0])
    east = jnp.cross(z_eq, los)
    east /= jnp.linalg.norm(east)
    north = jnp.cross(los, east)
    north /= jnp.linalg.norm(north)

    return R, north, east

def project_earth_position(
    t: Union[float, Array],
    tperi: float,
    period: float,
    ecc: float,
    R: Array,
    north: Array,
    east: Array,
) -> Array:
    """Project Earth's heliocentric position onto the target tangent plane.

    Give observation times ``t`` and the perihelion epoch ``tperi`` in days
    relative to JD 2450000, the period in days and the eccentricity ``ecc``.
    Use ``R, north, east`` from :func:`prepare_projection_basis`.

    Returns an array of shape ``(2, N)`` in AU. The first row gives north
    and the second east, with one column per time.
    """
    t = jnp.atleast_1d(t)
    N = t.shape[0]
    phi = 2.0 * jnp.pi * (t - tperi) / period
    psi = getpsi(phi, ecc)

    # Sun-centered position, x-axis aligning with perihelion, z-axis aligning with ecliptic north 
    x_orb = jnp.cos(psi) - ecc
    y_orb = jnp.sin(psi) * jnp.sqrt(1.0 - ecc**2)
    r_orb = jnp.array([x_orb, y_orb, jnp.zeros(N)])
    r_eq = R @ r_orb # (3, N) shape

    q_north = jnp.dot(north, r_eq)
    q_east = jnp.dot(east, r_eq)
    return jnp.array([q_north, q_east])

def set_parallax(
    tref: float,
    tperi: float,
    tvernal: float,
    RA: float,
    Dec: float,
    rotaxis_deg: float = 23.44,
    ecc: float = 0.0167,
    period: float = 365.25636,
    dt: float = 0.1,
) -> Tuple[Array, Array, Array, Array, Array, float, float, float, float]:
    """Prepare a Keplerian approximation for :func:`compute_parallax`.

    Give the reference, perihelion and vernal equinox epochs in days
    relative to JD 2450000. If either ``tperi`` or ``tvernal`` is zero,
    :func:`peri_vernal` chooses both dates. Use degrees for the ICRS
    target coordinates ``RA, Dec`` and the obliquity ``rotaxis_deg``.
    ``ecc`` is Earth's orbital eccentricity and ``period`` is in days.

    The returned tuple ``(qne0, vne0, R, north, east, tref, tperi, period, ecc)``
    includes the projected position and velocity at ``tref``. A centred
    difference with step ``dt`` days estimates the velocity.
    """
    info_0 = peri_vernal(tref)
    info = jnp.where(tperi * tvernal == 0,
                     jnp.array(info_0),
                     jnp.array([tperi, tvernal]))
    tperi, tvernal = info
    phi_offset = 2 * jnp.pi * (tvernal - tperi) / period
    psi_offset = getpsi(phi_offset, ecc)
    costh = (jnp.cos(psi_offset) - ecc) / (1 - ecc * jnp.cos(psi_offset))
    sinth = jnp.sqrt(1.0 - ecc**2) * jnp.sin(psi_offset) / (1 - ecc * jnp.cos(psi_offset))
    f_rot = jnp.mod(jnp.arctan2(sinth, costh), 2 * jnp.pi)
    R, north, east = prepare_projection_basis(rotaxis_deg, f_rot, RA, Dec)
    qne0 = project_earth_position(tref, tperi, period, ecc, R, north, east)
    qne1 = project_earth_position(tref - dt, tperi, period, ecc, R, north, east)
    qne2 = project_earth_position(tref + dt, tperi, period, ecc, R, north, east)
    vne0 = 0.5 * (qne2 - qne1) / dt
    parallax_params = (qne0, vne0, R, north, east, tref, tperi, period, ecc)
    return parallax_params

def compute_parallax(
    t: Union[float, Array],
    piEN: float,
    piEE: float,
    parallax_params: Tuple[Array, Array, Array, Array, Array, float, float, float, float],
) -> Tuple[Array, Array]:
    """Return annual parallax offsets ``(delta_tau, delta_beta)``, one per time.

    Pass times in days relative to JD 2450000, the north and east
    microlensing parallax components ``piEN, piEE`` and the output of
    :func:`set_parallax`. The calculation removes the position and linear
    motion at the reference epoch.
    """
    qne0, vne0, R, north, east, tref, tperi, period, ecc = parallax_params
    qne = project_earth_position(t, tperi, period, ecc, R, north, east)
    dt_ref = t - tref
    # Vectorized form equivalent to the original comprehension over i in {0,1}
    qne_delta = qne - (qne0 + vne0 * dt_ref)
    dtn = piEN * qne_delta[0] + piEE * qne_delta[1]
    dum = piEN * qne_delta[1] - piEE * qne_delta[0]
    return dtn, dum


# ---------------------------------------------------------------------------
# Ephemeris-based parallax (jacscanomaly-compatible)
# ---------------------------------------------------------------------------

ARCSEC_TO_RAD = jnp.deg2rad(1.0 / 3600.0)
AU_C_DAY = 0.005775518331436995  # AU/c in days


def load_horizons_vectors_file(path: str) -> np.ndarray:
    """Parse a JPL Horizons cartesian-state table.

    Returns ndarray columns ``[t_jdtdb, x, y, z, vx, vy, vz]`` with times in
    JD TDB days, positions in AU, velocities in AU/day. Lines outside the
    ``$$SOE`` … ``$$EOE`` block are skipped; calendar date and LT/RG/RR fields
    are ignored.
    """
    rows = []
    in_block = False
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not in_block:
                if s.startswith("$$SOE"):
                    in_block = True
                continue
            else:
                if s.startswith("$$EOE"):
                    break
                if not s or s.startswith("*"):
                    continue

                parts = [p.strip() for p in s.split(",") if p.strip() != ""]
                if len(parts) < 8:
                    continue

                try:
                    t = float(parts[0])
                    x = float(parts[2]); y = float(parts[3]); z = float(parts[4])
                    vx = float(parts[5]); vy = float(parts[6]); vz = float(parts[7])
                except ValueError:
                    continue

                rows.append((t, x, y, z, vx, vy, vz))

    if not rows:
        raise ValueError("No ephemeris rows parsed. Check file format and $$SOE/$$EOE markers.")
    return np.asarray(rows, dtype=np.float64)


@jax.tree_util.register_pytree_node_class
class HeliocentricEphemeris:
    """State vectors on a uniform grid, in the input table's reference frame.

    Attributes
    ----------
    t
        Absolute Julian dates (TDB), shape ``(N,)``.
    r
        Position in AU, shape ``(N, 3)``.
    v
        Velocity in AU/day, shape ``(N, 3)``.
    """
    def __init__(self, t: jnp.ndarray, r: jnp.ndarray, v: jnp.ndarray):
        self.t = t
        self.r = r
        self.v = v

    def tree_flatten(self):
        return (self.t, self.r, self.v), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)

    @staticmethod
    def from_horizons_vectors_table(table_np: np.ndarray) -> "HeliocentricEphemeris":
        """Sort the output of ``load_horizons_vectors_file`` by date and store its state vectors."""
        tab = jnp.asarray(table_np)
        t = tab[:, 0]
        r = tab[:, 1:4]
        v = tab[:, 4:7]
        order = jnp.argsort(t)
        return HeliocentricEphemeris(t[order], r[order], v[order])


def interp_uniform_linear(xq, x0, dt, y):
    """Linear interpolation on a uniform grid (JAX friendly)."""
    xq = jnp.atleast_1d(xq)
    u = (xq - x0) / dt
    i0 = jnp.floor(u).astype(jnp.int32)
    i0 = jnp.clip(i0, 0, y.shape[0] - 2)
    w = u - i0.astype(u.dtype)
    y0 = y[i0]
    y1 = y[i0 + 1]
    return y0 + (y1 - y0) * (w[:, None] if y.ndim == 2 else w)


def get_north_east(RA_deg, Dec_deg):
    """Return sky-plane north/east unit vectors for the given ICRS coordinates."""
    lam = jnp.deg2rad(RA_deg)
    bet = jnp.deg2rad(Dec_deg)

    pole = jnp.array([0.0, 0.0, 1.0], dtype=lam.dtype)
    los = jnp.array(
        [jnp.cos(lam) * jnp.cos(bet), jnp.sin(lam) * jnp.cos(bet), jnp.sin(bet)],
        dtype=lam.dtype,
    )
    east = jnp.cross(pole, los)
    east = east / jnp.linalg.norm(east)
    north = jnp.cross(los, east)
    return north, east


def event_unit_vector(RA_deg, Dec_deg, dtype=jnp.float64):
    """ICRS line-of-sight unit vector for (RA, Dec) in degrees."""
    ra = jnp.deg2rad(jnp.asarray(RA_deg, dtype=dtype))
    dec = jnp.deg2rad(jnp.asarray(Dec_deg, dtype=dtype))
    cd, sd = jnp.cos(dec), jnp.sin(dec)
    ca, sa = jnp.cos(ra), jnp.sin(ra)
    return jnp.array([cd * ca, cd * sa, sd], dtype=dtype)


def light_time_corrected_time(t, t0, dt, rv, n_hat, au_c_day: float = AU_C_DAY, n_iter: int = 5):
    """Iteratively solve for emission time given reception time and light travel."""
    t = jnp.asarray(t)
    t_emit = t

    def body(_, t_emit_curr):
        rv_curr = interp_uniform_linear(t_emit_curr, t0, dt, rv)
        r_curr = rv_curr[..., :3]
        lt = jnp.sum(r_curr * n_hat, axis=-1) * au_c_day
        return t - lt

    return lax.fori_loop(0, n_iter, body, t_emit)


@jax.tree_util.register_pytree_node_class
class EarthOrbitalParallaxProjector:
    """Project Earth vectors onto the sky at ICRS coordinates in degrees.

    Pass an absolute Julian date for ``tref``. The projector removes the
    position and linear motion at that epoch. With ``use_HJD=True`` it
    also applies an iterative light-time correction using the supplied
    ephemeris.
    """
    def __init__(self, eph: HeliocentricEphemeris, RA_deg, Dec_deg, tref, *,
                 use_HJD: bool = True, light_time_iters: int = 5, au_c_day: float = AU_C_DAY):
        dtype = eph.t.dtype
        self.t0 = eph.t[0]
        self.dt = eph.t[1] - eph.t[0]
        self.tref = jnp.asarray(tref, dtype=dtype)

        self.use_HJD = bool(use_HJD)
        self.light_time_iters = int(light_time_iters)
        self.au_c_day = jnp.asarray(au_c_day, dtype=dtype)

        self.sky_north, self.sky_east = get_north_east(RA_deg, Dec_deg)
        self.n_hat = event_unit_vector(RA_deg, Dec_deg, dtype=dtype)

        self.rv = jnp.concatenate([eph.r, eph.v], axis=-1)

        if self.use_HJD:
            tref_eval = light_time_corrected_time(
                self.tref[None], self.t0, self.dt, self.rv, self.n_hat,
                au_c_day=self.au_c_day, n_iter=self.light_time_iters
            )[0]
        else:
            tref_eval = self.tref

        rv_ref = interp_uniform_linear(tref_eval[None], self.t0, self.dt, self.rv)[0]
        r_ref, v_ref = rv_ref[:3], rv_ref[3:]

        self.E_ref = -jnp.stack([r_ref @ self.sky_east, r_ref @ self.sky_north])
        self.V_ref = -jnp.stack([v_ref @ self.sky_east, v_ref @ self.sky_north])

    def tree_flatten(self):
        children = (
            self.t0, self.dt, self.tref, self.au_c_day,
            self.sky_north, self.sky_east, self.n_hat,
            self.rv, self.E_ref, self.V_ref
        )
        aux = (self.use_HJD, self.light_time_iters)
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        (
            obj.t0, obj.dt, obj.tref, obj.au_c_day,
            obj.sky_north, obj.sky_east, obj.n_hat,
            obj.rv, obj.E_ref, obj.V_ref
        ) = children
        (obj.use_HJD, obj.light_time_iters) = aux
        return obj


def earth_orbital_parallax_offsets(t, piEN, piEE, P: EarthOrbitalParallaxProjector):
    """Return ``(delta_tau, delta_beta)`` for absolute Julian dates and a projector ``P``."""
    t = jnp.asarray(t, dtype=P.tref.dtype)

    if P.use_HJD:
        t_eval = light_time_corrected_time(
            t, P.t0, P.dt, P.rv, P.n_hat,
            au_c_day=P.au_c_day, n_iter=P.light_time_iters
        )
    else:
        t_eval = t

    rv_t = interp_uniform_linear(t_eval, P.t0, P.dt, P.rv)
    r_t = rv_t[:, :3]

    E_t = -jnp.stack([r_t @ P.sky_east, r_t @ P.sky_north], axis=-1)
    ds = -((P.E_ref[None] - E_t) + P.V_ref[None] * (t - P.tref)[:, None])

    d_tau = piEN * ds[:, 1] + piEE * ds[:, 0]
    d_beta = -piEE * ds[:, 1] + piEN * ds[:, 0]
    return d_tau, d_beta


earth_orbital_parallax_offsets_jit = jax.jit(earth_orbital_parallax_offsets)


def load_builtin_earth_ephemeris() -> HeliocentricEphemeris:
    """Load the daily JPL Horizons Earth vectors for 2000–2050, relative to the Solar System barycentre."""
    try:
        path = resources.files("microjax.data").joinpath("earth_orbital_parallax_table.txt")
    except (FileNotFoundError, ModuleNotFoundError) as exc:
        raise FileNotFoundError("Bundled Horizons ephemeris not found.") from exc
    table = load_horizons_vectors_file(path)
    return HeliocentricEphemeris.from_horizons_vectors_table(table)


def set_parallax_ephem(
    tref: float,
    RA: float,
    Dec: float,
    *,
    eph: HeliocentricEphemeris | None = None,
    use_HJD: bool = True,
    light_time_iters: int = 5,
) -> EarthOrbitalParallaxProjector:
    """Build a projector at ``tref`` (JD minus 2450000) for ICRS ``RA, Dec`` in degrees.

    The default uses :func:`load_builtin_earth_ephemeris`. Pass ``eph`` to
    supply a different table. Set ``use_HJD=False`` to skip the light-time
    correction.
    """
    if eph is None:
        eph = load_builtin_earth_ephemeris()
    tref_abs = tref + 2_450_000.0
    return EarthOrbitalParallaxProjector(
        eph,
        RA,
        Dec,
        tref_abs,
        use_HJD=use_HJD,
        light_time_iters=light_time_iters,
    )


def compute_parallax_ephem(
    t: Union[float, Array],
    piEN: float,
    piEE: float,
    projector: EarthOrbitalParallaxProjector,
    *,
    times_are_absolute: bool = False,
) -> Tuple[Array, Array]:
    """Return offsets ``(delta_tau, delta_beta)`` for north and east parallax components ``piEN, piEE``.

    Use the projector returned by :func:`set_parallax_ephem`. By default,
    ``t`` contains dates in JD minus 2450000. Set ``times_are_absolute=True``
    for full Julian dates.
    """
    t_eval = jnp.asarray(t, dtype=projector.tref.dtype)
    if not times_are_absolute:
        t_eval = t_eval + 2_450_000.0
    d_tau, d_beta = earth_orbital_parallax_offsets_jit(t_eval, piEN, piEE, projector)
    return d_tau, d_beta
