"""Build finite-source magnification functions for positions or observation times.

The factories bind the backend and numerical settings once. A light curve
maps event parameters to complex positions and passes them to the same
solver used for a custom source trajectory.
"""

from functools import partial

import jax.numpy as jnp

from .cpu import lightcurve as cpu
from .gpu import lightcurve as gpu
from .gpu.config import DEFAULT_BINARY_CONFIG, DEFAULT_TRIPLE_CONFIG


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
        ``s`` are in units of the angular Einstein radius. The secondary lies
        on the positive real axis and ``q = m2/m1``.

        ``u1`` is the linear limb-darkening coefficient. Zero gives a uniform disk.
        The default CPU function returns an array shaped like ``w_points``.
        Use :func:`make_mag_binary` to request status flags or select the GPU.
        """
        return solve(w_points, rho, s=s, q=q, u1=u1)

    return mag_binary


def make_mag_triple(*, backend="cpu", config=None, return_info=False):
    """Create a function ``mag(w_points, rho, *, s, q, q3, r3, psi, u1=0.0)``.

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

    def mag_triple(w_points, rho, *, s, q, q3, r3, psi, u1=0.0):
        """Calculate finite-source magnification at each triple-lens source position.

        Use the conventions of :func:`mag_binary` for ``w_points``, ``rho``, ``s``,
        ``q`` and ``u1``. Distances use the Einstein radius of all three masses.
        The source origin stays at the centre of mass of lenses 1 and 2.

        The third lens has mass ratio ``q3 = m3/m1``. Its displacement from the
        **midpoint** of lenses 1 and 2 is ``r3 * exp(1j*psi)``, with ``psi`` in
        radians. The default result has the shape of ``w_points``. Use
        :func:`make_mag_triple` to request CPU status flags or select the GPU.
        """
        return solve(w_points, rho, s=s, q=q, q3=q3, r3=r3, psi=psi, u1=u1)

    return mag_triple


def _trajectory(times, t0, tE, u0, alpha):
    """Return positions on a straight track in the binary centre-of-mass frame.

    Before rotation, the source passes ``1j*u0`` at ``t0`` and travels
    one Einstein radius per ``tE``. Rotate the track by ``alpha`` radians.
    """
    tau = (jnp.asarray(times) - t0) / tE
    return (tau + 1j * u0) * jnp.exp(1j * alpha)


def make_binary_lightcurve(*, backend="cpu", config=None, return_info=False):
    """Create ``lightcurve(parameters, times, *, u1=0.0)`` for a static binary.

    Supply ``[t0, tE, u0, q, s, alpha, rho]`` in this order. Use the same
    time unit for ``t0``, ``tE`` and the one-dimensional array ``times``.
    The signed impact parameter ``u0`` and angle ``alpha`` in radians
    set the track in the binary centre-of-mass frame. The position is
    ``w = ((times - t0) / tE + 1j*u0) * exp(1j*alpha)``.

    The lens parameters and linear limb-darkening coefficient ``u1`` follow
    :func:`mag_binary`. Backend and status options follow :func:`make_mag_binary`.
    By default there is one magnification per time and the forward Jacobian
    has shape ``(len(times), 7)``.

    .. code-block:: python

        lightcurve = microjax.make_binary_lightcurve()
        A = lightcurve(parameters, times, u1=0.5)
        dA = jax.jacfwd(lightcurve)(parameters, times, u1=0.5)
    """
    mag = make_mag_binary(backend=backend, config=config, return_info=return_info)

    def lightcurve(parameters, times, *, u1=0.0):
        """Evaluate a static binary at the observation times.

        Pass ``[t0, tE, u0, q, s, alpha, rho]`` and a one-dimensional time array.
        The trajectory angle is in radians. Each time gives one magnification
        and, if requested at creation, a CPU status flag.
        """
        t0, tE, u0, q, s, alpha, rho = parameters
        return mag(_trajectory(times, t0, tE, u0, alpha), rho, s=s, q=q, u1=u1)

    return lightcurve


def make_triple_lightcurve(*, backend="cpu", config=None, return_info=False):
    """Create ``lightcurve(parameters, times, *, u1=0.0)`` for a static triple.

    Pass ``[t0, tE, u0, q, s, alpha, rho, q3, r3, psi]``. The trajectory
    and time units follow :func:`make_binary_lightcurve`. The last three
    parameters place the extra mass relative to the binary midpoint as in
    :func:`mag_triple`. Its presence leaves the trajectory origin fixed.

    The default result has one value per time and its forward Jacobian has
    ten columns in parameter order. Backend and status options follow
    :func:`make_mag_triple`.
    """
    mag = make_mag_triple(backend=backend, config=config, return_info=return_info)

    def lightcurve(parameters, times, *, u1=0.0):
        """Evaluate a static triple at the observation times.

        Pass ``[t0, tE, u0, q, s, alpha, rho, q3, r3, psi]`` and a one-dimensional
        time array. Both angles are in radians. Each time gives one magnification
        and, if requested at creation, a CPU status flag.
        """
        t0, tE, u0, q, s, alpha, rho, q3, r3, psi = parameters
        return mag(
            _trajectory(times, t0, tE, u0, alpha),
            rho,
            s=s,
            q=q,
            q3=q3,
            r3=r3,
            psi=psi,
            u1=u1,
        )

    return lightcurve


mag_binary = make_mag_binary()
mag_triple = make_mag_triple()
