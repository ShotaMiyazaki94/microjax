Trajectories
============

.. py:module:: microjax.trajectory

Three motions enter a binary light curve. Earth's motion (parallax) and
the source's orbit (xallarap) shift the source along and across its track.
The lens orbit changes the separation and turns the lens axis. See
:doc:`../coordinates` for the sign of ``u0``, the definition of ``alpha``
and the :ref:`conversion to VBMicrolensing <vbm-coordinates>`.

A moving binary with parallax and xallarap
------------------------------------------

For a Keplerian lens, append five orbital parameters to the seven
:doc:`binary parameters <magnification>`. The separation and lens
orientation refer to ``tref``. Times are in days relative to JD 2450000.

.. code-block:: python

   import jax
   jax.config.update("jax_enable_x64", True)

   import jax.numpy as jnp
   import microjax as mj
   from microjax import trajectory as tr

   tref = 8400.0
   times = tref + jnp.linspace(-45.0, 45.0, 181)
   parameters = jnp.array([
       8400.0, 45.0, 0.1, 0.15, 1.15, 0.2, 0.005,  # t0, tE, u0, q, s, alpha, rho
       0.01, 0.02, 0.01, 0.25, 0.9,                 # w1, w2, w3, szs, ar
   ])
   lightcurve = mj.make_keplerian_binary_lightcurve(return_info=True)
   projector = tr.set_parallax_ephem(tref, RA=270.0, Dec=-30.0)

   @jax.jit
   def model(parameters, times, piEN, piEE, xi):
       parallax = tr.parallax_offsets(times, piEN, piEE, projector)
       xallarap = tr.xallarap_offsets(
           times, xi=xi, period=65.0, tref=tref, inclination=0.4, phase=1.1,
       )
       return lightcurve(
           parameters, times, tref=tref, u1=0.5,
           parallax=parallax, xallarap=xallarap,
       )

   result = model(parameters, times, piEN=0.11, piEE=-0.05, xi=0.023)
   A = result.magnification
   flagged_times = times[result.status != 0]

Build the projector once per event. Keeping the offsets inside ``model``
lets JAX differentiate the magnification with respect to the parallax
components and source orbit. Omit either keyword from ``lightcurve`` to leave
out that motion. The same two keywords work for a static, linear or
circular binary.

The CPU solver retains its estimate when it flags an epoch. Inspect
``flagged_times`` before using the curve in a fit. See
:ref:`CPU result and status <cpu-status>` for the meaning of these flags.

From offsets to source positions
---------------------------------

Write the sum of the two offsets as :math:`(\Delta\tau, \Delta\beta)`.
The :ref:`lens-frame diagram <rotating-lens-coordinates>` shows why the
lens rotation :math:`\theta_L(t)` is subtracted from the track angle.

.. math::

   w(t) = \left[\frac{t-t_0}{t_E}+\Delta\tau(t)
          + i\bigl(u_0+\Delta\beta(t)\bigr)\right]
          e^{i[\alpha-\theta_L(t)]}.

The light curve evaluates :math:`A(w(t),\rho,s(t),q,u_1)` at each epoch.
To inspect the geometry directly, set the initial lens-axis angle
``alpha0`` to zero. The orbital function then returns the rotation
relative to that axis.

.. code-block:: python

   t0, tE, u0, q, s0, alpha, rho, *orbit_params = parameters
   s, lens_angle, sz = tr.keplerian_orbital_motion(
       times, s0, 0.0, *orbit_params, tref=tref,
   )
   w = tr.source_trajectory(times, t0, tE, u0, alpha, lens_angle=lens_angle)
   A_lens_only = mj.mag_binary(w, rho, s=s, q=q, u1=0.5)

This last calculation includes only lens motion. The line-of-sight
separation ``sz`` helps describe the orbit. Only the projected separation
``s`` enters the lens equation.

.. autofunction:: source_trajectory

.. autofunction:: to_rotating_lens_frame

Lens orbital motion
-------------------

The three rates in a circular or Keplerian orbit give the relative
velocity at the reference epoch. In coordinates aligned with the initial
binary, the separation and velocity are

.. math::

   \boldsymbol r_0 = s_0(1,0,s_z/s_0),\qquad
   \boldsymbol v_0 = s_0(w_1,w_2,w_3).

For a circular orbit :math:`\boldsymbol r_0\cdot\boldsymbol v_0=0`
fixes the line-of-sight separation when :math:`w_3\ne 0`. A Keplerian
orbit takes this separation and the semimajor axis ratio as inputs.
Both models propagate the vectors from the reference epoch, so the
circular limit needs no choice of periastron direction.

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

Both stars share the primary's reference track. At the reference epoch
the primary has zero offset and the secondary retains its separation
from the primary. The mass ratio sets the two orbital radii. The flux
ratio sets the weight of each light curve in the observed passband.

.. code-block:: python

   primary_offset, secondary_offset = tr.xallarap_offsets(
       times, xi=0.023, period=65.0, tref=tref, inclination=0.4,
       phase=1.1, q_source=0.6,
   )
   parallax = tr.parallax_offsets(times, 0.11, -0.05, projector)
   secondary_params = parameters.at[6].set(0.003)  # rho of the secondary
   primary = lightcurve(
       parameters, times, tref=tref, u1=0.5,
       parallax=parallax, xallarap=primary_offset,
   )
   secondary = lightcurve(
       secondary_params, times, tref=tref, u1=0.6,
       parallax=parallax, xallarap=secondary_offset,
   )
   flux_ratio = 0.2  # unlensed F2 / F1
   A1, A2 = primary.magnification, secondary.magnification
   A_total = (A1 + flux_ratio * A2) / (1 + flux_ratio)
   flagged_times = times[(primary.status | secondary.status) != 0]

Annual parallax
---------------

.. autofunction:: set_parallax_ephem

.. autofunction:: parallax_offsets

Ephemerides and projection
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: load_builtin_earth_ephemeris

.. autofunction:: load_horizons_vectors_file

.. autoclass:: HeliocentricEphemeris
   :members: from_horizons_vectors_table

.. autoclass:: EarthOrbitalParallaxProjector
   :no-members:

.. autofunction:: earth_orbital_parallax_offsets

Keplerian approximation for Earth
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: set_parallax

.. autofunction:: compute_parallax

.. autofunction:: peri_vernal

.. autofunction:: getpsi

.. autofunction:: prepare_projection_basis

.. autofunction:: project_earth_position
