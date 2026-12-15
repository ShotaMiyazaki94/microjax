Trajectories
============

.. py:module:: microjax.trajectory

For binary and triple lenses, annual parallax and xallarap add offsets
along and perpendicular to the unperturbed source trajectory. Binary
lens orbital motion changes the projected separation :math:`s(t)` and
the position angle of the lens axis :math:`\theta_L(t)`.

See :doc:`../coordinates` for the sign of ``u0``, the definition of
``alpha`` and the :ref:`conversion to VBMicrolensing <vbm-coordinates>`.

A Keplerian binary
------------------

This example uses the :ref:`binary event <binary-motion-example>`
with lens orbital motion alone. The reference epoch ``tref`` is set
to ``t0``, the time of closest approach on the unperturbed trajectory.
At ``tref``, the projected separation is ``s`` and the source trajectory
makes an angle ``alpha`` with the lens axis. Dates are in HJD − 2450000,
angles in radians and :ref:`orbital rates <lens-orbit-rates>`
(``w1, w2, w3``) in inverse days.

.. code-block:: python

   import jax
   jax.config.update("jax_enable_x64", True)

   import jax.numpy as jnp
   import microjax as mj
   from microjax import trajectory as tr

   tref = 8400.0
   times = tref + jnp.linspace(-80.0, 80.0, 801)
   track = dict(t0=tref, tE=100.0, u0=0.28, alpha=1.6)
   orbit = dict(w1=0.001, w2=0.002, w3=0.001, szs=0.3, ar=1.1)
   parameters = dict(**track, **orbit, q=0.3, s=1.2, rho=0.003)
   curve = mj.keplerian_binary_lightcurve
   A_lens_only = curve(parameters, times, u1=0.5, tref=tref)

.. _a-moving-binary-with-parallax-and-xallarap:

Adding parallax and xallarap
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

All five :doc:`light-curve functions <magnification>` accept the same
parallax and xallarap parameters. For annual parallax, prepare the
observer once per event using the ICRS coordinates ``RA, Dec`` in degrees.
The dictionary entries ``piEN`` and ``piEE`` are the north and east
components of :math:`\boldsymbol{\pi}_E`, respectively.

.. code-block:: python

   observer = mj.earth_observer(RA=270.0, Dec=-30.0, tref=tref)
   sky = dict(parameters, piEN=0.15, piEE=0.22)
   A = curve(sky, times, u1=0.5, observer=observer, tref=tref)

.. _circular-xallarap-parameters:

.. list-table:: Xallarap parameters for a circular source orbit
   :header-rows: 1
   :widths: 24 76

   * - Parameter
     - Definition
   * - ``xi``
     - Semimajor axis of the primary's orbit about the source barycentre
       in units of :math:`\theta_E`.
   * - ``period``
     - Orbital period in days.
   * - ``inclination``
     - Inclination to the sky plane. Zero is face-on.
   * - ``phase``
     - Orbital phase at ``tref``, measured from the ascending node in
       the orbital plane.
   * - ``node``
     - Angle of the ascending node in the trajectory frame, measured
       from :math:`+\tau` towards :math:`+\beta`.

Only ``xi`` and ``period`` are required. The three angles are in
radians and default to zero. For an eccentric orbit, add ``ecc``
and the argument of periastron ``omega`` in radians. In this case
``phase`` is the mean anomaly at ``tref``. See :func:`xallarap_offsets`.

.. code-block:: python

   source = dict(xi=0.012, period=90.0, inclination=0.4, phase=1.1, node=0.0)
   both = dict(sky, **source)
   A_both = curve(both, times, u1=0.5, observer=observer, tref=tref)

   # The same source orbit without annual parallax
   A_xal = curve(dict(parameters, **source), times, u1=0.5, tref=tref)

.. _xallarap-vector-components:

Xallarap vector components
~~~~~~~~~~~~~~~~~~~~~~~~~~

For a fit that reports the north and east components ``xiEN`` and
``xiEE``, use the magnitude of the xallarap vector for ``xi``,

.. math::

   \texttt{xi} = \xi_{\rm E}
   = \sqrt{\xi_{\rm E,N}^2 + \xi_{\rm E,E}^2}.

For nonzero ``xi``, ``atan2(xiEE, xiEN)`` gives the position angle
of that vector east of north. Its physical meaning depends on the
convention. In `Sumi et al. (2016, Section 4.3)
<https://arxiv.org/pdf/1512.00134#page=12>`_ the vector points along
the lens–source relative motion, so its components alone do not
determine the ascending node.

To obtain ``node``, project the direction of the ascending node onto
the :doc:`trajectory axes <../coordinates>`. If the resulting
components are :math:`n_\tau` and :math:`n_\beta`, then

.. math::

   \texttt{node} = \operatorname{atan2}(n_\beta,n_\tau).

In the example above :math:`(n_\tau,n_\beta)=(1,0)`, so ``node=0.0``.
Pass ``xi`` and ``node`` to the light-curve function. The keys
``xiEN`` and ``xiEE`` are not accepted.

.. _fitting-motion-parameters:

Fitting a subset of parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The parallax reference epoch is fixed when the observer is created.
When fitting ``t0``, pass the same ``tref`` to the light-curve function
to keep the orbital reference epoch fixed as well. Otherwise both
orbits use the current value of ``t0``.

For derivatives by name, differentiate the full dictionary.

.. code-block:: python

   jac = jax.jacfwd(curve)(both, times, u1=0.5, observer=observer, tref=tref)
   dA_dpiEN = jac["piEN"]
   dA_dxi = jac["xi"]
   dA_dnode = jac["node"]

For a fit with five free parameters, ``model(x)`` updates only the entries
listed in ``free``. All other parameters retain their values in ``both``.

.. code-block:: python

   free = ("t0", "piEN", "piEE", "xi", "period")
   x0 = jnp.array([both[key] for key in free])

   def model(x):
       params = both.copy()
       params.update(zip(free, x))
       return curve(params, times, u1=0.5, observer=observer, tref=tref)

   J = jax.jacfwd(model)(x0)  # (801, 5)

The :ref:`Jacobian <parameter-derivatives>` has one row per observation.
The columns follow ``free``. For example, ``J[:, 1]`` gives the
same derivative as ``jac["piEN"]``.

From offsets to source positions
---------------------------------

Let :math:`(\Delta\tau,\Delta\beta)` be the sum of the parallax and
xallarap offsets in the trajectory frame. A counterclockwise rotation
:math:`\theta_L(t)` of the lens axis reduces the trajectory angle in
the :ref:`lens frame <rotating-lens-coordinates>` by the same amount.
The source position in this frame is

.. math::

   w(t) = \left[\frac{t-t_0}{t_E}+\Delta\tau(t)
          + i\bigl(u_0+\Delta\beta(t)\bigr)\right]
          e^{i[\alpha-\theta_L(t)]}.

For precomputed offsets, pass ``parallax=(delta_tau, delta_beta)`` or
``xallarap=(delta_tau, delta_beta)`` with each array shaped like ``times``.
Omit the corresponding motion parameters and, for precomputed parallax,
the observer.

The following calculation reproduces ``A_lens_only`` with
:math:`\Delta\tau=\Delta\beta=0`. Setting the initial lens-axis angle
``alpha0`` to zero gives ``lens_angle`` equal to :math:`\theta_L(t)`.
``mag_binary`` then evaluates :math:`A(w(t),\rho,s(t),q,u_1)` at each epoch.

.. code-block:: python

   s, lens_angle, sz = tr.keplerian_orbital_motion(
       times, parameters["s"], 0.0, **orbit, tref=tref,
   )
   w = tr.source_trajectory(times, **track, lens_angle=lens_angle)
   A_direct = mj.mag_binary(
       w, parameters["rho"], s=s, q=parameters["q"], u1=0.5,
   )

The orbit calculation also returns the line-of-sight separation ``sz``.
The lens equation uses only the projected separation ``s``.

.. autofunction:: source_trajectory

.. autofunction:: to_rotating_lens_frame

.. _lens-orbit-rates:

Lens orbital motion
-------------------

Let :math:`s_0=s(t_{\rm ref})` be the projected separation at the
reference epoch. With the :math:`x` axis along the binary at that epoch,
the relative position and velocity for a circular or Keplerian orbit are

.. math::

   \boldsymbol r_0 = s_0(1,0,s_z/s_0),\qquad
   \boldsymbol v_0 = s_0(w_1,w_2,w_3).

At ``tref``, ``w1`` is :math:`\dot s/s_0`, ``w2`` is
:math:`\dot\theta_L` and ``w3`` is :math:`\dot s_z/s_0`.
Positive ``w2`` rotates the lens axis counterclockwise.

* For a circular orbit, :math:`\boldsymbol r_0\cdot\boldsymbol v_0=0`
  gives :math:`s_z/s_0=-w_1/w_3` for :math:`w_3\ne 0`.
* For a Keplerian orbit, specify ``szs`` as :math:`s_z/s_0` and
  ``ar`` as :math:`a/|\boldsymbol r_0|`, where :math:`a` is the
  semimajor axis and :math:`|\boldsymbol r_0|` is the 3D separation.

Both models propagate the position and velocity vectors directly,
so the circular limit requires no periastron direction.

.. autofunction:: linear_orbital_motion

.. autofunction:: circular_orbital_motion

.. autofunction:: keplerian_orbital_motion

Source orbital motion
---------------------

The straight track already accounts for the primary's position and
velocity at the reference epoch. For its projected barycentric orbit
:math:`\boldsymbol r_1(t)`, the extra displacement is

.. math::

   \Delta\boldsymbol u_1(t) =
   \boldsymbol r_1(t)-\boldsymbol r_1(t_\mathrm{ref})
   -(t-t_\mathrm{ref})\dot{\boldsymbol r}_1(t_\mathrm{ref}).

The code solves :math:`E-e\sin E=M` and uses
:math:`\dot E=(2\pi/P)/(1-e\cos E)` for the reference velocity.

.. autofunction:: xallarap_offsets

Two luminous sources
~~~~~~~~~~~~~~~~~~~~

Pass the source mass ratio ``q_source`` to ``xallarap_offsets`` and
evaluate one light curve per star. Both offsets are relative to the
primary's unperturbed trajectory. At ``tref`` the primary's offset is
zero and the secondary's offset is its projected separation from the
primary. The unlensed flux ratio ``flux_ratio`` in the observed passband
sets the relative weights of the two magnifications.

.. code-block:: python

   first, second = tr.xallarap_offsets(
       times, **source, tref=tref, q_source=0.6,
   )
   primary = curve(
       sky, times, u1=0.5, observer=observer, xallarap=first, tref=tref,
   )
   secondary = curve(
       dict(sky, rho=0.002), times, u1=0.6, observer=observer,
       xallarap=second, tref=tref,
   )
   flux_ratio = 0.2  # unlensed F2 / F1
   A_total = (primary + flux_ratio * secondary) / (1 + flux_ratio)

Annual parallax
---------------

.. py:function:: earth_observer
   :module: microjax
   :no-typesetting:

``mj.earth_observer`` is an alias for :func:`set_parallax_ephem`.
With the default ``use_HJD=True``, supply ``tref``, ``t0`` and ``times``
in HJD − 2450000. For uncorrected observation times in JD − 2450000,
set ``use_HJD=False``.

.. autofunction:: set_parallax_ephem

.. autofunction:: parallax_offsets

Keep the reference date and all observation dates within the bundled
ephemeris (2000–2050). Preparing the observer checks a fixed ``tref``.
The light curve does not check each observation date. For a custom
table or a Keplerian approximation to Earth's orbit, see :doc:`ephemeris`.
