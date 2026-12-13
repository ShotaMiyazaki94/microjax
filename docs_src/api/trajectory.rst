Trajectories
============

.. py:module:: microjax.trajectory

Three motions enter a binary light curve. Earth's motion (parallax) and
the source's orbit (xallarap) shift the source along and across its track.
The lens orbit changes the separation and turns the lens axis. See
:doc:`../coordinates` for the sign of ``u0``, the definition of ``alpha``
and the :ref:`conversion to VBMicrolensing <vbm-coordinates>`.

A Keplerian binary
------------------

For a Keplerian lens, add five orbital parameters to the seven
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
   track = dict(t0=tref, tE=45.0, u0=0.1, alpha=0.2)
   orbit = dict(w1=0.01, w2=0.02, w3=0.01, szs=0.25, ar=0.9)
   parameters = dict(**track, **orbit, q=0.15, s=1.15, rho=0.005)
   A_lens_only = mj.keplerian_binary_lightcurve(parameters, times, u1=0.5)

.. _a-moving-binary-with-parallax-and-xallarap:

Adding parallax and xallarap
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Build the Earth projection once per event. Compute the two offsets
inside the model so that JAX can differentiate with respect to the
parallax components and source orbit.

.. code-block:: python

   projector = tr.set_parallax_ephem(tref, RA=270.0, Dec=-30.0)

   @jax.jit
   def model(parameters, times, piEN, piEE, xi):
       parallax = tr.parallax_offsets(times, piEN, piEE, projector)
       xallarap = tr.xallarap_offsets(
           times, xi=xi, period=65.0, tref=tref, inclination=0.4, phase=1.1,
       )
       return mj.keplerian_binary_lightcurve(
           parameters, times, tref=tref, u1=0.5,
           parallax=parallax, xallarap=xallarap,
       )

   A = model(parameters, times, piEN=0.11, piEE=-0.05, xi=0.023)

All four binary models accept ``parallax`` and ``xallarap`` independently.
For numerical diagnostics see :ref:`CPU result and status <cpu-status>`.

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

   s, lens_angle, sz = tr.keplerian_orbital_motion(
       times, parameters["s"], 0.0, **orbit, tref=tref,
   )
   w = tr.source_trajectory(times, **track, lens_angle=lens_angle)
   A_direct = mj.mag_binary(
       w, parameters["rho"], s=s, q=parameters["q"], u1=0.5,
   )

This gives the same curve as ``A_lens_only``. The line-of-sight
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
   secondary_params = dict(parameters, rho=0.003)
   primary = mj.keplerian_binary_lightcurve(
       parameters, times, tref=tref, u1=0.5,
       parallax=parallax, xallarap=primary_offset,
   )
   secondary = mj.keplerian_binary_lightcurve(
       secondary_params, times, tref=tref, u1=0.6,
       parallax=parallax, xallarap=secondary_offset,
   )
   flux_ratio = 0.2  # unlensed F2 / F1
   A_total = (primary + flux_ratio * secondary) / (1 + flux_ratio)

Annual parallax
---------------

.. autofunction:: set_parallax_ephem

.. autofunction:: parallax_offsets

The bundled ephemeris covers 2000–2050. For a custom table or a
Keplerian approximation to Earth's orbit, see :doc:`ephemeris`.
