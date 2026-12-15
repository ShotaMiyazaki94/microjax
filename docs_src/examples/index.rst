.. _binary-and-triple-examples:
.. _triple-example:

Triple lens
===========

.. _binary-lens:

A static triple lens adds three parameters to the :doc:`binary lens
<../usage>`. The mass ratio is :math:`q_3=m_3/m_1`. The separation
:math:`s_3` and angle :math:`\psi` specify the
:ref:`position of lens 3 relative to lens 1 <third-lens-coordinates>`,

.. math::

   z_3-z_1=s_3 e^{i\psi}=0.85+1.2i.

The source trajectory is measured from the centre of mass of lenses
1 and 2. All angular distances are in units of the Einstein radius
for the total mass of the three lenses.

Light curve
-----------

We calculate the magnification at 5,001 times from day −5 to day 10
with a fixed limb-darkening coefficient :math:`u_1=0.5`. The angle
``psi`` is in radians, measured counterclockwise from the binary axis.

.. code-block:: python

   import jax
   jax.config.update("jax_enable_x64", True)

   import jax.numpy as jnp
   import microjax as mj

   times = jnp.linspace(-5.0, 10.0, 5001)
   base = dict(
       t0=0.0, tE=10.0, u0=0.1, alpha=jnp.deg2rad(50.0),
       q=0.1, s=1.1, rho=0.01,
   )
   d13 = 0.85 + 1.2j
   third = dict(q3=0.01, s3=abs(d13), psi=jnp.angle(d13))
   parameters = {**base, **third}

   A = mj.triple_lightcurve(parameters, times, u1=0.5)
   print(f"{A.max():.2f}")  # 27.44

Jacobian for all ten parameters
-------------------------------

We evaluate the :ref:`Jacobian <parameter-derivatives>`
at 1,000 observation times. With a
:ref:`parameter vector <lightcurve-vectors>` as input, each row of
``J`` contains the ten derivatives at one epoch.

.. code-block:: python

   obs_times = jnp.linspace(-5.0, 10.0, 1000)
   names = mj.triple_lightcurve.parameter_names
   p = jnp.array([parameters[name] for name in names])
   J = jax.jacfwd(mj.triple_lightcurve)(p, obs_times, u1=0.5)
   print(J.shape)  # (1000, 10)

.. include:: ../_includes/jacobian_plot.inc

.. figure:: ../../example/cpu/triple_jacobian.png
   :alt: Triple-lens light curve with lens geometry and ten derivatives. The last three panels show the response to q3, s3 and psi.
   :width: 100%

   The light curve peaks on day 0.36. The ten panels below it show
   the columns of ``J``. The derivatives with respect to :math:`q_3`,
   :math:`s_3` and :math:`\psi` reach their largest absolute values on
   day 7.87. The inset shows the source disks (blue),
   caustics (red), critical curves (green) and lenses (crosses).

Derivatives for the third lens
------------------------------

For a fit with only ``q3``, ``s3`` and ``psi`` free, differentiate
with respect to ``third`` alone. The seven entries in ``base`` remain fixed.

.. code-block:: python

   def model(third):
       return mj.triple_lightcurve({**base, **third}, obs_times, u1=0.5)

   jac3 = jax.jacfwd(model)(third)
   dA_dq3 = jac3["q3"]    # J[:, 7]
   dA_ds3 = jac3["s3"]    # J[:, 8]
   dA_dpsi = jac3["psi"]  # J[:, 9]

.. _saved-results:
.. _running-on-a-gpu:

Reproducing the figure
----------------------

Run the :download:`CPU script <../../example/cpu/lightcurve.py>` from
a :ref:`local checkout <installing-from-source>` to compute all ten
derivatives.

.. code-block:: sh

   python example/cpu/lightcurve.py --lens triple

The script saves ``lightcurve.png``, ``lightcurve.csv`` (time and
magnification) and ``jacobian_forward.npy`` (shape ``(1000, 10)``) in
``results/cpu/example/triple/``. The :ref:`GPU example
<gpu-jacobian-examples>` uses the same event. See
:ref:`numerical-accuracy` for checks near caustics.

.. _parallax-lens-orbital-motion-and-xallarap:

For the binary example with parallax and orbital motion, see
:ref:`binary-motion-example`.
