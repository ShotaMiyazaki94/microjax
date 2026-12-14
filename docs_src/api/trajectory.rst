Trajectories
============

.. py:module:: microjax.trajectory

Earth's motion (parallax) and the source's orbit (xallarap) shift the
source along and across its track for both binary and triple lenses.
In a moving binary, the lens orbit also changes the separation and
turns the lens axis. See
:doc:`../coordinates` for the sign of ``u0``, the definition of ``alpha``
and the :ref:`conversion to VBMicrolensing <vbm-coordinates>`.

A Keplerian binary
------------------

Start with the :ref:`longer binary event <binary-motion-example>`
and include only the lens orbit. Here ``t0`` is the time of closest
approach on the unperturbed track. We choose the same date for
``tref``, when the binary has separation ``s`` and the track makes
an angle ``alpha`` with the lens axis. All dates are in HJD − 2450000.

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

All five :doc:`light curves <magnification>` accept the same motion
parameters. For **annual parallax**, prepare the observer once per
event using the sky coordinates in degrees. Add the north and east
components of the microlens parallax vector to the dictionary.

.. code-block:: python

   observer = mj.earth_observer(RA=270.0, Dec=-30.0, tref=tref)
   sky = dict(parameters, piEN=0.15, piEE=0.22)
   A = curve(sky, times, u1=0.5, observer=observer, tref=tref)

For **xallarap**, add the source's barycentric semimajor axis ``xi``
in Einstein radii and its ``period`` in days. By default the orbit
is circular and face-on. The optional angles ``inclination``, ``phase``,
``node`` and ``omega`` are in radians. Set ``ecc`` for an eccentric
orbit. See :func:`xallarap_offsets` for the angle conventions.

.. code-block:: python

   source = dict(xi=0.012, period=90.0, inclination=0.4, phase=1.1)
   both = dict(sky, **source)
   A_both = curve(both, times, u1=0.5, observer=observer, tref=tref)

   # The same source orbit without annual parallax
   A_xal = curve(dict(parameters, **source), times, u1=0.5, tref=tref)

.. _fitting-motion-parameters:

Fitting a subset of parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

As ``t0`` varies, the observer keeps the parallax reference date fixed.
Pass ``tref`` to the light curve to keep both orbits referenced to
that same date. Without ``tref``, the orbits use the current ``t0``.

For derivatives by name, differentiate the full dictionary.

.. code-block:: python

   jac = jax.jacfwd(curve)(both, times, u1=0.5, observer=observer, tref=tref)
   dA_dpiEN = jac["piEN"]
   dA_dxi = jac["xi"]

For a fitter that takes a vector, list the parameters it can vary.
Here the lens orbit and the orientation of the source orbit stay fixed.

.. code-block:: python

   free = ("t0", "piEN", "piEE", "xi", "period")
   x0 = jnp.array([both[key] for key in free])

   def model(x):
       params = both.copy()
       params.update(zip(free, x))
       return curve(params, times, u1=0.5, observer=observer, tref=tref)

   J = jax.jacfwd(model)(x0)  # (801, 5)

The :doc:`Jacobian <../autodiff>` has one row per observation.
The columns follow ``free``. For example, ``J[:, 1]`` gives the
same derivative as ``jac["piEN"]``.

From offsets to source positions
---------------------------------

For a custom trajectory, supply precomputed ``parallax=`` or
``xallarap=`` offsets as two arrays matching ``times``. Omit the
corresponding motion parameters and, for precomputed parallax, the
observer. Write the sum of the offsets as :math:`(\Delta\tau, \Delta\beta)`.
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

For two luminous sources, calculate the two offset pairs explicitly.
Both stars share the primary's reference track. At the reference epoch
the primary has zero offset and the secondary retains its separation
from the primary. The mass ratio sets the two orbital radii. The flux
ratio sets the weight of each light curve in the observed passband.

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

``mj.earth_observer`` is the public shortcut for
:func:`set_parallax_ephem`. Both return the same type of projector.

.. autofunction:: set_parallax_ephem

.. autofunction:: parallax_offsets

Keep the reference date and all observation dates within the bundled
ephemeris (2000–2050). Preparing the observer checks a fixed ``tref``.
The light curve does not check each observation date. For a custom
table or a Keplerian approximation to Earth's orbit, see :doc:`ephemeris`.
