"""Annual microlensing parallax in the geocentric frame.

Use Earth ephemerides or a Keplerian approximation to compute the
departure from uniform motion at a reference epoch. Add the offsets as
``tau = (t - t0) / tE + delta_tau`` and ``beta = u0 + delta_beta``.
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
    """Find the perihelion nearest ``tref`` and the following vernal equinox.

    Pass one full Julian date or JD minus 2450000. Both results are in
    days relative to JD 2450000. The table covers 2000–2020 and dates
    outside that range select the nearest endpoint.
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
    """Convert mean anomaly ``phi`` to eccentric anomaly ``psi`` in radians.

    Five Newton steps solve ``psi - ecc * sin(psi) = phi`` for Earth's
    orbit. Pass a floating-point scalar or array and ``0 <= ecc < 1``.
    """
    return solve_kepler_newton(
        phi,
        ecc,
        n_iter=5,
        init="parallax_empirical",
    )

def prepare_projection_basis(rotaxis_deg: float, psi_offset: float, RA: float, Dec: float) -> Tuple[Array, Array, Array]:
    """Build the orbital rotation and the target's tangent-plane basis.

    Pass the obliquity ``rotaxis_deg`` and ICRS coordinates ``RA``, ``Dec``
    in degrees. Give the true anomaly at the vernal equinox
    ``psi_offset`` in radians, measured from perihelion.

    Return ``(R, north, east)``. The ``(3, 3)`` matrix ``R`` rotates orbital
    vectors to equatorial coordinates. The two unit vectors point towards
    increasing declination and right ascension, respectively.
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
    """Project the Keplerian orbit onto the target's tangent plane.

    Give ``t`` and ``tperi`` in days from the same origin, the orbital
    ``period`` in days and the eccentricity ``ecc``. Use ``R, north, east``
    from :func:`prepare_projection_basis`.

    Return a ``(2, N)`` array in AU with north in the first row and east
    in the second. A scalar time gives one column.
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
    """Prepare a Keplerian Earth orbit for :func:`compute_parallax`.

    Give ``tref``, perihelion and the vernal equinox in JD minus 2450000.
    If either ``tperi`` or ``tvernal`` is zero, :func:`peri_vernal` chooses
    both dates. Use degrees for the ICRS coordinates ``RA, Dec`` and
    obliquity ``rotaxis_deg``. Use Earth's eccentricity for ``ecc`` and
    its orbital period in days for ``period``.

    Return ``(qne0, vne0, R, north, east, tref, tperi, period, ecc)``.
    The first two entries give projected position (AU) and velocity
    (AU/day) at ``tref``. A centred difference at ``tref ± dt`` days
    estimates the velocity.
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
    """Compute annual parallax offsets from the Keplerian Earth orbit.

    Pass ``t`` in JD minus 2450000, the north and east components
    ``piEN, piEE`` of the microlens parallax vector and the tuple from
    :func:`set_parallax`. Subtracting the reference position and linear
    motion gives the geocentric offsets ``(delta_tau, delta_beta)``.
    Each is a vector with one entry per time, even for scalar ``t``.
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

AU_C_DAY = 0.005775518331436995  # AU/c in days


def load_horizons_vectors_file(path: str) -> np.ndarray:
    """Read a comma-separated JPL Horizons Cartesian state table.

    Return a NumPy array of shape ``(N, 7)`` with columns
    ``[JD_TDB, x, y, z, vx, vy, vz]``. Use a table in AU and AU/day.
    The parser reads the block between ``$$SOE`` and ``$$EOE``, skips the
    calendar date field and ignores columns after velocity. It preserves
    the input units and reference frame.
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
    """Earth state vectors sampled at uniform intervals.

    Store absolute Julian dates (TDB) in ``t`` of shape ``(N,)`` and Cartesian
    positions ``r`` (AU) and velocities ``v`` (AU/day) of shape ``(N, 3)``.
    The origin follows the input table. The bundled vectors use the
    Solar System barycentre.
    """
    def __init__(self, t: jnp.ndarray, r: jnp.ndarray, v: jnp.ndarray):
        """Store the dates, positions and velocities in the supplied order."""
        self.t = t
        self.r = r
        self.v = v

    def tree_flatten(self):
        """Expose dates, positions and velocities as JAX pytree leaves."""
        return (self.t, self.r, self.v), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        """Restore the ephemeris from its three arrays."""
        return cls(*children)

    @staticmethod
    def from_horizons_vectors_table(table_np: np.ndarray) -> "HeliocentricEphemeris":
        """Sort the table from :func:`load_horizons_vectors_file` by date.

        The resulting ephemeris keeps the original sampling intervals.
        The projector assumes that these intervals are equal.
        """
        tab = jnp.asarray(table_np)
        t = tab[:, 0]
        r = tab[:, 1:4]
        v = tab[:, 4:7]
        order = jnp.argsort(t)
        return HeliocentricEphemeris(t[order], r[order], v[order])


def interp_uniform_linear(xq, x0, dt, y):
    """Interpolate rows of ``y`` at query points ``xq`` on a uniform grid.

    Row ``i`` corresponds to ``x0 + i * dt``. For queries outside the grid,
    extrapolate linearly from the first or last pair of samples.
    """
    xq = jnp.atleast_1d(xq)
    u = (xq - x0) / dt
    i0 = jnp.floor(u).astype(jnp.int32)
    i0 = jnp.clip(i0, 0, y.shape[0] - 2)
    w = u - i0.astype(u.dtype)
    y0 = y[i0]
    y1 = y[i0 + 1]
    return y0 + (y1 - y0) * (w[:, None] if y.ndim == 2 else w)


def get_north_east(RA_deg, Dec_deg):
    """Return ``(north, east)`` unit vectors at ICRS coordinates in degrees."""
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
    """Return the ICRS line of sight for an event at RA and Dec in degrees."""
    ra = jnp.deg2rad(jnp.asarray(RA_deg, dtype=dtype))
    dec = jnp.deg2rad(jnp.asarray(Dec_deg, dtype=dtype))
    cd, sd = jnp.cos(dec), jnp.sin(dec)
    ca, sa = jnp.cos(ra), jnp.sin(ra)
    return jnp.array([cd * ca, cd * sa, sd], dtype=dtype)


def light_time_corrected_time(t, t0, dt, rv, n_hat, au_c_day: float = AU_C_DAY, n_iter: int = 5):
    """Recover the dates at which to interpolate the observer's position.

    For a vector of corrected dates ``t``, solve
    ``t_eval = t - dot(r(t_eval), n_hat) * au_c_day`` in ``n_iter`` steps.
    The first three columns of ``rv`` give positions in AU on the grid
    starting at ``t0`` with spacing ``dt`` days. The unit vector ``n_hat``
    points towards the event.
    """
    t = jnp.asarray(t)
    t_emit = t

    def body(_, t_emit_curr):
        """Update the light travel time at the current date estimate."""
        rv_curr = interp_uniform_linear(t_emit_curr, t0, dt, rv)
        r_curr = rv_curr[..., :3]
        lt = jnp.sum(r_curr * n_hat, axis=-1) * au_c_day
        return t - lt

    return lax.fori_loop(0, n_iter, body, t_emit)


@jax.tree_util.register_pytree_node_class
class EarthOrbitalParallaxProjector:
    """Cache the sky projection and reference motion for one event.

    Pass an evenly sampled ephemeris, ICRS coordinates in degrees and
    a full Julian date for ``tref``. With ``use_HJD=True``, the projector
    removes the projected light travel time from each input date before
    interpolating the ephemeris. The correction uses the table's origin.

    The reference position and velocity use the negative of Earth's
    projected state in east, north order. Keep the dates within the table
    range to avoid linear extrapolation.
    """
    def __init__(self, eph: HeliocentricEphemeris, RA_deg, Dec_deg, tref, *,
                 use_HJD: bool = True, light_time_iters: int = 5, au_c_day: float = AU_C_DAY):
        """Project the reference state with light travel in days per AU."""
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
        """Keep the light-time flag and iteration count static in JAX."""
        children = (
            self.t0, self.dt, self.tref, self.au_c_day,
            self.sky_north, self.sky_east, self.n_hat,
            self.rv, self.E_ref, self.V_ref
        )
        aux = (self.use_HJD, self.light_time_iters)
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        """Restore the cached projection without repeating interpolation."""
        obj = object.__new__(cls)
        (
            obj.t0, obj.dt, obj.tref, obj.au_c_day,
            obj.sky_north, obj.sky_east, obj.n_hat,
            obj.rv, obj.E_ref, obj.V_ref
        ) = children
        (obj.use_HJD, obj.light_time_iters) = aux
        return obj


def earth_orbital_parallax_offsets(t, piEN, piEE, P: EarthOrbitalParallaxProjector):
    """Compute geocentric offsets for a vector of full Julian dates ``t``.

    The projector ``P`` removes the reference position and linear motion.
    For the remaining displacement ``(dN, dE)`` in AU, the two outputs are
    ``delta_tau = piEN * dN + piEE * dE`` and
    ``delta_beta = piEN * dE - piEE * dN``. Both have the shape of ``t``.
    """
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
    """Load daily JPL Horizons Earth states from 2000 through 2050.

    The bundled DE441 table gives ICRF positions and velocities relative
    to the Solar System barycentre at 00:00 TDB each day.
    """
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
    """Prepare an Earth ephemeris projector for :func:`compute_parallax_ephem`.

    Give ``tref`` in JD minus 2450000 and ICRS ``RA, Dec`` in degrees.
    Supply an evenly sampled ``eph`` or use the bundled Earth ephemeris.
    For light-time corrected dates, the default ``use_HJD=True`` recovers
    observation times in ``light_time_iters`` iterations. Set it to
    ``False`` if the dates are already observation times.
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
    """Return along-track and transverse offsets ``(delta_tau, delta_beta)``.

    Pass a one-dimensional array of times ``t`` in JD minus 2450000, the
    north and east microlens parallax components ``piEN, piEE`` and the
    projector from :func:`set_parallax_ephem`. Set ``times_are_absolute=True``
    for full Julian dates. Add the two output arrays to ``(t - t0) / tE``
    and ``u0``, respectively, before rotating into the lens frame.
    """
    t_eval = jnp.asarray(t, dtype=projector.tref.dtype)
    if not times_are_absolute:
        t_eval = t_eval + 2_450_000.0
    d_tau, d_beta = earth_orbital_parallax_offsets_jit(t_eval, piEN, piEE, projector)
    return d_tau, d_beta
