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

We calculate the magnification at 1,000 epochs from day −5 to day 10
with a fixed limb-darkening coefficient :math:`u_1=0.5`. The angle
``psi`` is in radians, measured counterclockwise from the binary axis.

.. code-block:: python

   import jax
   jax.config.update("jax_enable_x64", True)

   import jax.numpy as jnp
   import microjax as mj

   times = jnp.linspace(-5.0, 10.0, 1000)
   base = dict(
       t0=0.0, tE=10.0, u0=0.1, alpha=jnp.deg2rad(50.0),
       q=0.1, s=1.1, rho=0.01,
   )
   d13 = 0.85 + 1.2j
   third = dict(q3=0.01, s3=abs(d13), psi=jnp.angle(d13))

   def model(third):
       return mj.triple_lightcurve({**base, **third}, times, u1=0.5)

   A = model(third)
   print(f"{A.max():.2f}")  # 27.44

Derivatives for the third lens
------------------------------

To vary only the third lens, pass ``third`` to ``jax.jacfwd(model)``.
The seven parameters in ``base`` remain fixed.

.. code-block:: python

   jac3 = jax.jacfwd(model)(third)
   dA_dq3 = jac3["q3"]
   dA_ds3 = jac3["s3"]
   dA_dpsi = jac3["psi"]

Each array has one entry per epoch. These three derivatives are the
last three columns of the full :ref:`Jacobian <parameter-derivatives>`
in :ref:`parameter vector order <lightcurve-vectors>`.

.. figure:: ../../example/cpu/triple_jacobian.png
   :alt: Triple-lens light curve with lens geometry and ten derivatives. The last three panels show the response to q3, s3 and psi.
   :width: 100%

   On this time grid the magnification peaks on day 0.36. All three
   derivatives in the bottom panels reach their largest absolute
   values on day 7.87. The inset shows the source disks (blue),
   caustics (red), critical curves (green) and lenses (crosses).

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
