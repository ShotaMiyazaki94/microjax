Finite-source magnification
===========================

For observation times :math:`t`, the :ref:`light-curve functions
<event-light-curves>` return :math:`A(t)`. For known source positions
:math:`w`, use :ref:`mag_binary or mag_triple <source-position-api>`
to calculate :math:`A(w)`.

.. _event-light-curves:

Light curves from parameters
----------------------------

Pass the event parameters as a dictionary or a :ref:`parameter vector
<lightcurve-vectors>`. The magnification array has the same shape as
the one-dimensional array ``times``. Pass the linear limb-darkening
coefficient ``u1`` separately. The default ``u1=0`` gives a uniform disk.

.. code-block:: python

   import jax
   jax.config.update("jax_enable_x64", True)

   import jax.numpy as jnp
   import microjax as mj

   times = jnp.linspace(-5.0, 10.0, 500)
   parameters = dict(t0=0.0, tE=10.0, u0=0.1, q=0.001, s=1.0,
                     alpha=jnp.deg2rad(50.0), rho=0.005)
   A = mj.binary_lightcurve(parameters, times, u1=0.5)

.. py:function:: microjax.binary_lightcurve
                 microjax.linear_binary_lightcurve
                 microjax.circular_binary_lightcurve
                 microjax.keplerian_binary_lightcurve
                 microjax.triple_lightcurve
   :no-typesetting:

All models use the following seven parameters. The origin is the centre
of mass of lenses 1 and 2. The angular Einstein radius :math:`\theta_E`
corresponds to the total lens mass, including lens 3 for a triple.
The reference epoch ``tref`` defaults to ``t0``.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Parameter
     - Definition
   * - ``t0``
     - Time of closest approach to the origin on the unperturbed trajectory.
   * - ``tE``
     - Einstein radius crossing time, in the same units as ``times`` and ``t0``.
   * - ``u0``
     - :doc:`Signed impact parameter <../coordinates>` of the unperturbed
       trajectory, in units of :math:`\theta_E`.
   * - ``q``
     - Mass ratio :math:`m_2/m_1`.
   * - ``s``
     - Projected separation of lenses 1 and 2 at ``tref``, in units of
       :math:`\theta_E`.
   * - ``alpha``
     - Angle in radians, measured counterclockwise from the binary axis
       at ``tref`` to the direction of unperturbed source motion.
   * - ``rho``
     - Angular source radius :math:`\theta_*/\theta_E`.

The additional parameters for each lens model are listed in vector order.

.. list-table::
   :header-rows: 1
   :widths: 19 47 34

   * - Lens model
     - Function
     - Extra parameters
   * - Static binary
     - ``binary_lightcurve``
     - None
   * - :func:`Linear <microjax.trajectory.linear_orbital_motion>`
     - ``linear_binary_lightcurve``
     - ``ds_dt, dtheta_dt``
   * - :func:`Circular <microjax.trajectory.circular_orbital_motion>`
     - ``circular_binary_lightcurve``
     - ``w1, w2, w3``
   * - :func:`Keplerian <microjax.trajectory.keplerian_orbital_motion>`
     - ``keplerian_binary_lightcurve``
     - ``w1, w2, w3, szs, ar``
   * - :ref:`Static triple <third-lens-coordinates>`
     - ``triple_lightcurve``
     - ``q3, s3, psi``

For a triple, measure ``s3`` and ``psi`` from lens 1.
:ref:`Convert saved midpoint fits <triple-midpoint-migration>` before use.

All five models accept :ref:`parallax and xallarap
<a-moving-binary-with-parallax-and-xallarap>`, together or separately.

* For annual parallax, add ``piEN`` and ``piEE`` to the dictionary and pass
  the result of :func:`~microjax.earth_observer` as ``observer``.
  The observer sets the parallax reference epoch.
* For xallarap, specify ``xi`` and ``period``. The three angles of a
  :ref:`circular source orbit <circular-xallarap-parameters>` are
  ``inclination``, ``phase`` and ``node``. The source and lens orbits
  use the light curve's ``tref`` (default ``t0``).

When porting a VBMicrolensing fit, convert logarithms to physical
values and check the :ref:`parameter order and angle <vbm-coordinates>`.

.. _light-curve-geometry:

Source tracks and caustics
~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``.geometry()`` method takes the same event parameters, observation
times and motion options as the light-curve function. Omit ``u1`` because
the method does not evaluate the magnification integral.

.. code-block:: python

   import matplotlib.pyplot as plt

   geom = mj.binary_lightcurve.geometry(parameters, times)
   fig, ax = plt.subplots()
   geom.plot(ax)
   plt.show()

``geom.source`` contains the source positions at all observation times.
``geom.lenses``, ``geom.critical`` and ``geom.caustics`` describe the lens at
one ``epoch`` (default ``tref``).

All four arrays use fixed sky coordinates. The positive :math:`x` axis
points from lens 1 to lens 2 at ``tref``. In the :ref:`binary motion
example <binary-motion-example>`, changing ``epoch`` changes the caustic
and leaves ``geom.source`` unchanged. The magnification calculation uses
the :ref:`instantaneous lens frame <rotating-lens-coordinates>`.

Set ``npts`` (default 500) to change the number of samples per branch
of :func:`~microjax.point_source.critical_and_caustic_curves`.

.. autoclass:: microjax.lens_geometry.LightCurveGeometry
   :members: plot

.. _lightcurve-vectors:

Parameter vectors and derivatives
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each light-curve function has a ``parameter_names`` attribute giving
the vector order. The first seven entries are
``t0, tE, u0, q, s, alpha, rho``, followed by the additional parameters
in the model table. The columns of the :ref:`Jacobian
<parameter-derivatives>` follow the same order.

For a dictionary, ``jax.jacfwd`` returns derivatives by name, e.g.
``jacobian["rho"]``. Use a dictionary to fit parallax or xallarap
parameters, which are absent from ``parameter_names``. See
:ref:`fitting-motion-parameters` for an example.

Both input formats accept precomputed offsets via ``parallax=`` and
``xallarap=``. Each takes a pair ``(delta_tau, delta_beta)`` of arrays
matching ``times``. Omit the corresponding parameters and, for precomputed
parallax, the observer.

.. _source-position-api:

Source-position functions
-------------------------

Supply a one-dimensional complex array ``w = x + 1j*y`` in the
:ref:`lens frame <lens-coordinates>`. For a moving binary, rotate each
source position into the instantaneous lens frame and pass the
corresponding array of separations ``s``. For a static binary or triple,
``s`` is a scalar.

.. code-block:: python

   import jax
   jax.config.update("jax_enable_x64", True)

   import jax.numpy as jnp
   import microjax as mj

   w = jnp.array([1.0 + 1.0j, -0.06 + 0.04j])
   A = mj.mag_binary(w, rho=0.05, s=1.0, q=0.3, u1=0.5)

.. autofunction:: microjax.mag_binary

.. autofunction:: microjax.mag_triple

.. _lens-coordinates:

Coordinates and source profile
------------------------------

Lengths are in angular Einstein-radius units for the total lens mass.
The source coordinate is ``w = x + 1j*y``. The origin is the centre of mass
of lenses 1 and 2, whose positions on the real axis are

.. math::

   z_1 = -\frac{q}{1+q}s, \qquad z_2 = \frac{s}{1+q}.

Here :math:`s` is the projected binary separation and :math:`q=m_2/m_1`.
For a :ref:`triple lens <third-lens-coordinates>`, ``q3`` is the mass
ratio :math:`m_3/m_1` and ``s3`` is the separation of lenses 1 and 3.
The angle ``psi`` is measured at lens 1, counterclockwise from the
positive real axis in radians. The position of lens 3 is

.. math::

   z_3 = z_1 + s_3 e^{i\psi}.

Use distinct lens positions and positive values of ``rho``, ``s``, ``s3`` and the
mass ratios. For a point source use :func:`~microjax.point_source.mag_point_source`.

For source radius ``rho`` and linear limb-darkening coefficient ``u1``,
the surface brightness at distance :math:`r` from the source centre is

.. math::

   I(r) \propto 1-u_1+u_1\sqrt{1-(r/\rho)^2},
   \qquad 0 \le r \le \rho.

Its disk-average brightness is proportional to :math:`1-u_1/3`, which is
included in the magnification normalization.

.. _configured-magnification:

Configuring a solver
--------------------

.. py:function:: microjax.make_binary_lightcurve
                 microjax.make_linear_binary_lightcurve
                 microjax.make_circular_binary_lightcurve
                 microjax.make_keplerian_binary_lightcurve
                 microjax.make_triple_lightcurve
                 microjax.make_mag_binary
                 microjax.make_mag_triple
   :no-typesetting:

Prefix any of the seven function names with ``make_`` to choose the
solver once, before compiling with JAX. All accept the keyword options
``backend="cpu"``, ``config=None`` and ``return_info=False``. The resulting
function takes the same arguments as the original.

.. code-block:: python

   model = mj.make_binary_lightcurve(return_info=True)
   result = model(parameters, times, u1=0.5)
   flagged_times = times[result.status != 0]

.. _cpu-status:

CPU result and status
~~~~~~~~~~~~~~~~~~~~~

Set ``return_info=True`` when creating a CPU function. Inspect
``result.status != 0`` to find observations where the solver detected
a problem with image geometry, root finding, integration limits or a
non-finite value. The solver retains its estimate. A zero status gives
no bound on the magnification error.

.. autoclass:: microjax.CpuMagnificationResult
   :members: magnification, status

.. _gpu-configuration:

GPU configuration
~~~~~~~~~~~~~~~~~

With ``backend="gpu"``, optionally pass the matching configuration as ``config``.
The GPU returns ``NaN`` for detected failures. Only the CPU supports
``return_info=True``.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Setting
     - Effect
   * - ``n_limb``
     - Sets the resolution of the limb trace. The
       :ref:`quadrature order per interval <cpu-gpu-rules>` stays fixed.
   * - ``source_tile_size``
     - Number of full finite-source positions evaluated together.
   * - ``radial_chunk_size``
     - Number of radial image regions evaluated together within each position.

The two batch sizes control memory use and throughput. JAX compiles a
separate GPU calculation for each configuration and fixed value of ``u1``.
See :doc:`../working_with_jax` for an example.

.. autoclass:: microjax.BinaryMagConfig
   :no-members:

.. autoclass:: microjax.TripleMagConfig
   :no-members:
