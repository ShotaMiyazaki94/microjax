Finite-source magnification
===========================

With observation times, choose a light curve below. With a custom
trajectory, pass :ref:`source positions <source-position-api>`.
Both return one magnification per input. Use a :ref:`configured
function <configured-magnification>` for GPU evaluation or CPU warnings.

.. _event-light-curves:

Light curves from parameters
----------------------------

Pass a dictionary of physical parameters or a :ref:`vector <lightcurve-vectors>`
and a one-dimensional array of observation times. The default solver
uses the CPU algorithm. The linear limb-darkening coefficient ``u1``
defaults to zero.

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

.. list-table::
   :header-rows: 1
   :widths: 19 47 34

   * - Lens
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
   * - :ref:`Triple <third-lens-coordinates>`
     - ``triple_lightcurve``
     - ``q3, s3, psi``

All five models accept :ref:`parallax and xallarap
<a-moving-binary-with-parallax-and-xallarap>`, together or separately.
For annual parallax, add ``piEN`` and ``piEE`` to the dictionary and
pass an :func:`observer <microjax.earth_observer>`. For xallarap,
add ``xi`` and ``period``. The lens and source orbits use ``tref``
(default ``t0``) as their reference epoch.

For a triple, measure ``s3`` and ``psi`` from lens 1.
:ref:`Convert saved midpoint fits <triple-midpoint-migration>` before use.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Track parameter
     - Meaning
   * - ``t0``
     - Time of closest approach to the centre of mass of lenses 1 and 2 on the unperturbed track.
   * - ``tE``
     - Time to move one Einstein radius, in the same units as ``times`` and ``t0``.
   * - ``u0``
     - Signed closest separation from the binary centre of mass, in Einstein radii.
   * - ``alpha``
     - Trajectory angle from the binary axis at ``tref`` (default ``t0``), in radians.

.. _lightcurve-vectors:

Parameter vectors and derivatives
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For an array, use the order in ``parameter_names``. Every model
starts with ``t0, tE, u0, q, s, alpha, rho`` and appends the extra
parameters in the table above. This fixed order excludes parallax
and xallarap. Keep the dictionary when fitting those parameters.

.. code-block:: python

   names = mj.binary_lightcurve.parameter_names
   vector = jnp.array([parameters[key] for key in names])
   A = mj.binary_lightcurve(vector, times, u1=0.5)

With either input format, you can supply precomputed offsets through
``parallax=`` or ``xallarap=``. Supply each effect only once.

Use floating-point values for every parameter you differentiate.
With a vector, :doc:`jax.jacfwd <../autodiff>` gives one column per
parameter in that order. With a dictionary, use ``jacobian["rho"]``
for the source-radius derivative.

When porting a VBMicrolensing fit, convert logarithms to physical
values and check the :ref:`parameter order and angle <vbm-coordinates>`.

.. _light-curve-geometry:

Source tracks and caustics
~~~~~~~~~~~~~~~~~~~~~~~~~~

Each light curve has a ``.geometry()`` method. Give it the same
parameters, times and motion options as the light curve. Limb darkening
does not enter the geometry. No magnification integral is evaluated.

.. code-block:: python

   import matplotlib.pyplot as plt

   geom = mj.binary_lightcurve.geometry(parameters, times)
   fig, ax = plt.subplots()
   geom.plot(ax)
   plt.show()

For a moving binary, ``epoch`` selects one lens configuration and
defaults to ``tref``. The source track covers all observation times.
The :ref:`three-model comparison <binary-motion-example>` uses the
same fixed axes for every snapshot. The positive :math:`x` axis points
from lens 1 to lens 2 at ``tref``. The solver rotates the source into
the :ref:`instantaneous lens frame <rotating-lens-coordinates>`,
whereas the plot rotates each caustic back into the fixed frame.

Set ``npts`` (default 500) to change the number of samples per branch
of :func:`~microjax.point_source.critical_and_caustic_curves`.

.. autoclass:: microjax.lens_geometry.LightCurveGeometry
   :members: plot

.. _source-position-api:

Source-position functions
-------------------------

Supply a one-dimensional complex array ``w = x + 1j*y``. For a binary,
``s`` can be a scalar or a vector with one separation per position.
For a triple, keep all lens parameters fixed.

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

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Parameter
     - Meaning
   * - ``s``
     - Separation of lenses 1 and 2.
   * - ``q``
     - Mass ratio :math:`m_2/m_1`.
   * - ``rho``
     - Angular source radius :math:`\theta_*/\theta_E`.
   * - ``u1``
     - Linear limb-darkening coefficient.
   * - ``q3``
     - Third-lens mass ratio :math:`m_3/m_1`.
   * - ``s3``
     - Separation of lenses 1 and 3.
   * - ``psi``
     - Angle at lens 1, measured counterclockwise from lens 2 to lens 3 in radians.

For a triple lens, the :ref:`third-lens diagram <third-lens-coordinates>`
shows where to measure ``s3`` and ``psi``. In the same frame as the binary,

.. math::

   z_3 = z_1 + s_3 e^{i\psi}.

Use distinct lens positions and positive values of ``rho``, ``s``, ``s3`` and the
mass ratios. For a point source use :func:`~microjax.point_source.mag_point_source`.

The source brightness follows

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
