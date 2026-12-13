Finite-source magnification
===========================

Use observation times for a model below or
:ref:`source positions <source-position-api>` for a custom trajectory.
The default is ``backend="cpu"``. See :doc:`../usage` for a binary event,
:doc:`../coordinates` for the VBMicrolensing conventions and
:doc:`../finite_source_cpu` for the image integration.

.. _event-light-curves:

Light curves from parameters
----------------------------

Each function below creates a ``lightcurve(parameters, times, u1=0.0)``.
For every binary lens, ``parameters`` starts with ``[t0, tE, u0, q, s, alpha, rho]``.
For a moving lens, append the orbital parameters in the order shown.

.. list-table::
   :header-rows: 1
   :widths: 17 50 33

   * - Lens
     - Light curve
     - Extra parameters
   * - Static
     - :func:`~microjax.make_binary_lightcurve`
     - None
   * - Linear
     - :func:`~microjax.make_linear_binary_lightcurve`
     - ``ds_dt, dtheta_dt``
   * - Circular
     - :func:`~microjax.make_circular_binary_lightcurve`
     - ``w1, w2, w3``
   * - Keplerian
     - :func:`~microjax.make_keplerian_binary_lightcurve`
     - ``w1, w2, w3, szs, ar``

The linear model describes a short arc when the data constrain only the
instantaneous changes in separation and angle. A circular orbit imposes
constant three-dimensional separation. Use the Keplerian model to allow
eccentricity. See :doc:`trajectory` for a worked example with annual parallax
and source orbital motion (xallarap).

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Track parameter
     - Meaning
   * - ``t0``
     - Closest approach of the unperturbed track to the centre of mass of lenses 1 and 2.
   * - ``tE``
     - Time to move one Einstein radius, in the same units as ``times`` and ``t0``.
   * - ``u0``
     - Signed closest separation from the binary centre of mass, in Einstein radii.
   * - ``alpha``
     - Trajectory angle from the binary axis at ``tref`` (default ``t0``), in radians.

Pass the linear limb-darkening coefficient ``u1`` separately. In the
:doc:`Jacobian <../autodiff>`, each row corresponds to one observation
and the columns follow the order of ``parameters``.

.. autofunction:: microjax.make_binary_lightcurve

.. autofunction:: microjax.make_linear_binary_lightcurve

.. autofunction:: microjax.make_circular_binary_lightcurve

.. autofunction:: microjax.make_keplerian_binary_lightcurve

.. autofunction:: microjax.make_triple_lightcurve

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

.. autofunction:: microjax.make_mag_binary

.. autofunction:: microjax.make_mag_triple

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

.. _cpu-status:

CPU result and status
---------------------

Set ``return_info=True`` when creating a CPU function. Inspect
``result.status != 0`` to find observations where the solver detected
a problem with image geometry, root finding, integration limits or a
non-finite value. The solver retains its estimate. A zero status gives
no bound on the magnification error.

.. autoclass:: microjax.CpuMagnificationResult
   :members: magnification, status

.. _gpu-configuration:

GPU configuration
-----------------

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
       :ref:`quadrature order per interval <finite-source-gpu>` stays fixed.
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
