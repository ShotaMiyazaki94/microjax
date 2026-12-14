"""Calculate finite-source magnification at source positions or observation times.

The factories bind the backend and numerical settings once. A light curve
maps event parameters to complex positions and passes them to the same
solver used for a custom source trajectory.
"""

from collections.abc import Mapping
from functools import partial

import jax.numpy as jnp

from microjax.lens_geometry import LightCurveGeometry
from microjax.point_source import critical_and_caustic_curves
from microjax.trajectory import (
    circular_orbital_motion,
    keplerian_orbital_motion,
    linear_orbital_motion,
    parallax_offsets,
    source_trajectory,
    xallarap_offsets,
)

from .cpu import lightcurve as cpu
from .gpu import lightcurve as gpu
from .gpu.config import DEFAULT_BINARY_CONFIG, DEFAULT_TRIPLE_CONFIG

_BINARY = ("t0", "tE", "u0", "q", "s", "alpha", "rho")
_TRIPLE = _BINARY + ("q3", "s3", "psi")
_PARALLAX = ("piEN", "piEE")
_XALLARAP = ("xi", "period", "inclination", "phase", "node", "ecc", "omega")


def _split_parameters(parameters, names):
    """Separate optional motions from the fixed-order lens and track parameters."""
    lens = "triple" if names == _TRIPLE else "binary"
    if isinstance(parameters, Mapping):
        if lens == "triple" and "r3" in parameters:
            raise ValueError(
                "Use s3 and psi measured from lens 1. Convert midpoint fits with "
                "microjax.lens_geometry.third_lens_from_midpoint(s, r3, psi_old)."
            )
        if "q_source" in parameters:
            raise ValueError("For two luminous sources, use xallarap_offsets with q_source and evaluate each star.")
        parallax_params = {key: parameters[key] for key in _PARALLAX if key in parameters}
        source_orbit = {key: parameters[key] for key in _XALLARAP if key in parameters}
        missing = [name for name in names if name not in parameters]
        allowed = names + _PARALLAX + _XALLARAP
        extra = [name for name in parameters if name not in allowed]
        problems = []
        if missing:
            problems.append(f"missing {missing}")
        if extra:
            problems.append(f"unexpected {extra}")
        if problems:
            raise ValueError(f"Invalid {lens} parameters: {', '.join(problems)}. Expected {names}")
        return tuple(parameters[name] for name in names), parallax_params, source_orbit
    if len(parameters) != len(names):
        raise ValueError(f"Expected {len(names)} {lens} parameters {names}, got {len(parameters)}")
    return tuple(parameters), {}, {}


def _check_offsets(name, offsets, times, hint):
    """Catch physical parameters that would broadcast as a constant shift."""
    shape = jnp.shape(times)
    if isinstance(offsets, (tuple, list)):
        valid = len(offsets) == 2 and all(getattr(component, "shape", None) == shape for component in offsets)
    else:
        valid = jnp.shape(offsets) == (2, *shape)
    if not valid or len(shape) != 1:
        raise ValueError(
            f"{name} expects two offset arrays (delta_tau, delta_beta), each with the shape of times {shape}. {hint}"
        )


def _lightcurve_inputs(parameters, times, names, tref, observer, parallax, xallarap):
    """Resolve each motion once, keeping the observer's reference epoch fixed."""
    values, parallax_params, source_orbit = _split_parameters(parameters, names)
    if tref is None:
        tref = values[0]  # t0

    if parallax_params or observer is not None:
        if parallax is not None:
            raise ValueError("Pass either piEN, piEE and observer or precomputed parallax offsets.")
        if len(parallax_params) != len(_PARALLAX) or observer is None:
            raise ValueError("Annual parallax requires piEN and piEE in the parameter dictionary and an observer.")
        parallax = parallax_offsets(times, projector=observer, **parallax_params)
    elif parallax is not None:
        _check_offsets(
            "parallax", parallax, times, "Put piEN and piEE in the parameter dictionary and pass an observer."
        )

    if source_orbit:
        if xallarap is not None:
            raise ValueError("Pass either source orbit parameters or precomputed xallarap offsets.")
        if "xi" not in source_orbit or "period" not in source_orbit:
            raise ValueError("Xallarap requires xi and period in the parameter dictionary.")
        xallarap = xallarap_offsets(times, tref=tref, **source_orbit)
    elif xallarap is not None:
        _check_offsets("xallarap", xallarap, times, "Put xi and period in the parameter dictionary.")

    return values, tref, parallax, xallarap


def _make_geometry(names, orbit=None):
    """Use the same track and lens model as the light curve, without integrating images."""

    def geometry(parameters, times, *, epoch=None, tref=None, observer=None, parallax=None, xallarap=None, npts=500):
        """Return the full source track and the lens geometry at one epoch.

        Supply the light curve's parameters, times and motion options. The
        fixed x axis points from lens 1 to lens 2 at tref (default t0).
        For a moving binary, epoch selects the lens snapshot (default tref).
        Use npts samples per critical-curve branch. Call .plot(ax) on the
        result to draw the caustics, source track and lens positions.
        """
        values, tref, parallax, xallarap = _lightcurve_inputs(
            parameters, times, names, tref, observer, parallax, xallarap
        )
        t0, tE, u0, q, s, alpha, _, *extra = values
        source = source_trajectory(times, t0, tE, u0, alpha, parallax=parallax, xallarap=xallarap)
        if epoch is None:
            epoch = tref
        if jnp.ndim(epoch) != 0:
            raise ValueError("Choose one scalar epoch for the lens snapshot.")

        # The solver places the binary on the real axis. Rotate its snapshot
        # back to the fixed axes, leaving the apparent source track unchanged.
        rotation = 1.0 + 0.0j
        if orbit is not None:
            s, angle, *_ = orbit(epoch, s, 0.0, *extra, tref=tref)
            rotation = jnp.exp(1j * angle)
        z1 = -s * q / (1 + q)
        lenses = [z1, z1 + s]
        lens = dict(s=s, q=q)
        if names == _TRIPLE:
            q3, s3, psi = extra
            lenses.append(z1 + s3 * jnp.exp(1j * psi))
            lens.update(q3=q3, s3=s3, psi=psi)
        critical, caustics = critical_and_caustic_curves(npts=npts, nlenses=len(lenses), **lens)
        return LightCurveGeometry(
            source, jnp.asarray(lenses) * rotation, critical * rotation, caustics * rotation, epoch
        )

    return geometry


def _bind_solver(backend, config, return_info, cpu, gpu, default_config):
    """Choose a solver and fix its return type before JAX traces the model.

    The CPU solver returns values and status flags. Expose only the values
    unless ``return_info`` is set. The GPU solver takes a static configuration
    and returns the values directly.
    """
    if backend == "cpu":
        if config is not None:
            raise ValueError("config applies only to backend='gpu'")
        if return_info:
            return cpu

        def magnification(*args, **kwargs):
            """Extract the magnification array from the CPU result."""
            return cpu(*args, **kwargs).magnification

        return magnification
    if backend != "gpu":
        raise ValueError("backend must be 'cpu' or 'gpu'")
    if return_info:
        raise ValueError("return_info is available only for backend='cpu'")
    return partial(gpu, config=default_config if config is None else config)


def make_mag_binary(*, backend="cpu", config=None, return_info=False):
    """Create a function ``mag(w_points, rho, *, s, q, u1=0.0)`` for a binary lens.

    The arguments follow :func:`mag_binary`. With ``backend="cpu"``, set
    ``return_info=True`` to receive a :class:`~microjax.CpuMagnificationResult`
    with a status flag for each position. The default is an array of values.

    With ``backend="gpu"``, ``config`` may be a :class:`~microjax.BinaryMagConfig`.
    The GPU function returns an array and treats ``u1`` as a compile-time
    constant. Both backends support ``jax.jit`` and forward differentiation
    with respect to the lens and source parameters.
    """
    solve = _bind_solver(
        backend,
        config,
        return_info,
        cpu.mag_binary,
        gpu.mag_binary,
        DEFAULT_BINARY_CONFIG,
    )

    def mag_binary(w_points, rho, *, s, q, u1=0.0):
        """Calculate finite-source magnification at each binary-lens source position.

        Pass a one-dimensional complex array ``w_points = x + 1j*y`` relative to
        the binary centre of mass. Positions, source radius ``rho`` and separation
        ``s`` are in units of the angular Einstein radius. Pass a fixed ``s`` or
        a vector matching ``w_points`` for a moving lens. The secondary lies
        on the positive real axis and ``q = m2/m1``.

        ``u1`` is the linear limb-darkening coefficient. Zero gives a uniform disk.
        The default CPU function returns an array shaped like ``w_points``.
        Use :func:`make_mag_binary` to request status flags or select the GPU.
        """
        return solve(w_points, rho, s=s, q=q, u1=u1)

    return mag_binary


def make_mag_triple(*, backend="cpu", config=None, return_info=False):
    """Create a function ``mag(w_points, rho, *, s, q, q3, s3, psi, u1=0.0)``.

    The arguments follow :func:`mag_triple`. The CPU function returns one
    value per position or, with ``return_info=True``, a
    :class:`~microjax.CpuMagnificationResult`. For ``backend="gpu"`` use
    a :class:`~microjax.TripleMagConfig` or keep the default settings.
    As for :func:`make_mag_binary`, the GPU requires a fixed ``u1``.
    """
    solve = _bind_solver(
        backend,
        config,
        return_info,
        cpu.mag_triple,
        gpu.mag_triple,
        DEFAULT_TRIPLE_CONFIG,
    )

    def mag_triple(w_points, rho, *, s, q, q3, s3, psi, u1=0.0):
        """Calculate finite-source magnification at each triple-lens source position.

        Use the conventions of :func:`mag_binary` for ``w_points``, ``rho``, ``s``,
        ``q`` and ``u1``. Distances use the Einstein radius of all three masses.
        The source origin stays at the centre of mass of lenses 1 and 2.

        The third lens has mass ratio ``q3 = m3/m1`` and separation ``s3`` from
        lens 1. Measure ``psi`` counterclockwise from the lens 1 to lens 2
        direction in radians, so ``z3 - z1 = s3 * exp(1j*psi)``.
        The default result has the shape of ``w_points``. Use
        :func:`make_mag_triple` to request CPU status flags or select the GPU.
        """
        return solve(w_points, rho, s=s, q=q, q3=q3, s3=s3, psi=psi, u1=u1)

    return mag_triple


def _binary_lightcurve(name, orbit, extra_names, backend, config, return_info):
    """Bind one binary orbit and solver, keeping all event parameters dynamic."""
    mag = make_mag_binary(backend=backend, config=config, return_info=return_info)
    names = _BINARY + extra_names

    def lightcurve(parameters, times, *, u1=0.0, tref=None, observer=None, parallax=None, xallarap=None):
        """Return the binary magnification at each observation time.

        Pass a dictionary or a vector ordered as {parameters}.
        Use radians for alpha. Set u1 for linear limb darkening.

        For annual parallax, add piEN and piEE to the dictionary and pass
        observer=earth_observer(...). For source motion, add xi and period,
        optionally inclination, phase, node, ecc and omega. Lens and source
        orbits use tref (default t0). The observer has its own fixed epoch.
        For precomputed parallax or xallarap, pass (delta_tau, delta_beta)
        arrays matching times.

        Use .geometry(parameters, times, ...) for the source track and caustics.
        """
        values, tref, parallax, xallarap = _lightcurve_inputs(
            parameters, times, names, tref, observer, parallax, xallarap
        )
        t0, tE, u0, q, s, alpha, rho, *orbit_params = values
        lens_angle = 0.0
        if orbit is not None:
            # Set the lens axis to zero at tref so lens_angle is its rotation since then.
            s, lens_angle, *_ = orbit(times, s, 0.0, *orbit_params, tref=tref)
        w = source_trajectory(times, t0, tE, u0, alpha, parallax=parallax, xallarap=xallarap, lens_angle=lens_angle)
        return mag(w, rho, s=s, q=q, u1=u1)

    lightcurve.__name__ = name
    if lightcurve.__doc__:
        lightcurve.__doc__ = lightcurve.__doc__.format(parameters=", ".join(names))
    lightcurve.parameter_names = names
    lightcurve.geometry = _make_geometry(names, orbit)
    return lightcurve


def make_binary_lightcurve(*, backend="cpu", config=None, return_info=False):
    """Create a light curve for a binary lens with fixed separation and orientation.

    Pass a dictionary or a vector ordered as ``[t0, tE, u0, q, s, alpha, rho]``.
    Use the same time unit for ``t0``, ``tE`` and the one-dimensional
    array ``times``.
    The signed impact parameter ``u0`` and angle ``alpha`` in radians
    set the track in the binary centre-of-mass frame. Without offsets the position is
    ``w = ((times - t0) / tE + 1j*u0) * exp(1j*alpha)``.

    All models accept annual parallax and source motion as in
    :func:`~microjax.binary_lightcurve`. Both shift the source along
    and across the track before rotation.

    The lens parameters and linear limb-darkening coefficient ``u1`` follow
    :func:`mag_binary`. Backend and status options follow :func:`make_mag_binary`.
    There is one magnification per time. With a parameter vector the forward
    Jacobian has shape ``(len(times), 7)``. A dictionary gives derivatives
    keyed by the same names.

    .. code-block:: python

        lightcurve = microjax.make_binary_lightcurve()
        A = lightcurve(parameters, times, u1=0.5)
        dA = jax.jacfwd(lightcurve)(parameters, times, u1=0.5)
    """
    return _binary_lightcurve("binary_lightcurve", None, (), backend, config, return_info)


def make_linear_binary_lightcurve(*, backend="cpu", config=None, return_info=False):
    """Create a binary light curve with constant rates of separation and rotation.

    Append ``[ds_dt, dtheta_dt]`` to the seven :func:`make_binary_lightcurve`
    parameters. The two rates are in Einstein radii and radians per unit
    time. Positive ``dtheta_dt`` rotates the lens counterclockwise, reducing
    the angle of the track in the lens frame. Keep the separation positive.

    Call the result with the same options as the static curve. Use
    ``tref`` (default ``t0``) for the epoch of ``s`` and ``alpha``.
    """
    return _binary_lightcurve(
        "linear_binary_lightcurve", linear_orbital_motion, ("ds_dt", "dtheta_dt"), backend, config, return_info
    )


def make_circular_binary_lightcurve(*, backend="cpu", config=None, return_info=False):
    """Create a binary light curve for a projected circular orbit.

    Append ``[w1, w2, w3]`` to the seven :func:`make_binary_lightcurve`
    parameters. Use the instantaneous rates from
    :func:`~microjax.trajectory.circular_orbital_motion`. The returned
    function accepts the static curve's options and a lens reference
    epoch ``tref`` (default ``t0``) for the separation, angle and rates.
    """
    return _binary_lightcurve(
        "circular_binary_lightcurve", circular_orbital_motion, ("w1", "w2", "w3"), backend, config, return_info
    )


def make_keplerian_binary_lightcurve(*, backend="cpu", config=None, return_info=False):
    """Create a binary light curve for a bound Keplerian orbit.

    Append ``[w1, w2, w3, szs, ar]`` to the seven :func:`make_binary_lightcurve`
    parameters. Use the rates and separation ratios from
    :func:`~microjax.trajectory.keplerian_orbital_motion`. The returned
    function accepts the static curve's options and a lens reference
    epoch ``tref`` (default ``t0``) for all orbital quantities and ``alpha``.
    """
    return _binary_lightcurve(
        "keplerian_binary_lightcurve",
        keplerian_orbital_motion,
        ("w1", "w2", "w3", "szs", "ar"),
        backend,
        config,
        return_info,
    )


def make_triple_lightcurve(*, backend="cpu", config=None, return_info=False):
    """Create a light curve for a static triple with optional parallax and xallarap.

    Pass a dictionary or a vector ordered as
    ``[t0, tE, u0, q, s, alpha, rho, q3, s3, psi]``. The trajectory
    and time units follow :func:`make_binary_lightcurve`. The last three
    parameters place the extra mass relative to lens 1 as in
    :func:`mag_triple`. Its presence leaves the trajectory origin fixed.

    The default result has one value per time. The forward Jacobian follows
    the input dictionary keys or vector order. Backend and status options follow
    :func:`make_mag_triple`.
    """
    mag = make_mag_triple(backend=backend, config=config, return_info=return_info)

    def triple_lightcurve(parameters, times, *, u1=0.0, tref=None, observer=None, parallax=None, xallarap=None):
        """Evaluate a static triple at the observation times.

        Pass a dictionary or a vector in the order
        ``[t0, tE, u0, q, s, alpha, rho, q3, s3, psi]``. Both angles are in
        radians. Measure s3 and psi from lens 1. Each time gives one
        magnification and, if requested at creation, a CPU status flag.

        Add piEN and piEE with an observer for annual parallax, or xi and
        period for source motion at tref (default t0). All optional source
        orbit parameters and offset pairs follow ``binary_lightcurve``.
        Use .geometry(parameters, times, ...) for the source track and caustics.
        """
        values, _, parallax, xallarap = _lightcurve_inputs(
            parameters, times, _TRIPLE, tref, observer, parallax, xallarap
        )
        t0, tE, u0, q, s, alpha, rho, q3, s3, psi = values
        return mag(
            source_trajectory(times, t0, tE, u0, alpha, parallax=parallax, xallarap=xallarap),
            rho,
            s=s,
            q=q,
            q3=q3,
            s3=s3,
            psi=psi,
            u1=u1,
        )

    triple_lightcurve.parameter_names = _TRIPLE
    triple_lightcurve.geometry = _make_geometry(_TRIPLE)
    return triple_lightcurve


mag_binary = make_mag_binary()
mag_triple = make_mag_triple()
binary_lightcurve = make_binary_lightcurve()
linear_binary_lightcurve = make_linear_binary_lightcurve()
circular_binary_lightcurve = make_circular_binary_lightcurve()
keplerian_binary_lightcurve = make_keplerian_binary_lightcurve()
triple_lightcurve = make_triple_lightcurve()
