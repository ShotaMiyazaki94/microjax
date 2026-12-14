Binary and triple examples
==========================

Run the commands from the root of a
:ref:`local checkout <installing-from-source>`. The
:download:`CPU script <../../example/cpu/lightcurve.py>` computes
the magnification and its :doc:`Jacobian <../autodiff>` at fixed
``u1=0.5``. The inputs are ``params`` and ``times`` in ``main()``.

Binary lens
-----------

.. code-block:: sh

   python example/cpu/lightcurve.py

The Jacobian has 500 rows (epochs) and seven columns in
:ref:`parameter vector order <lightcurve-vectors>`,
``t0, tE, u0, q, s, alpha, rho``.

.. figure:: ../../example/cpu/lightcurve.png
   :alt: Binary light curve, lens geometry and seven derivative curves.
   :width: 100%

   In the :ref:`static binary example <setting-up-the-event>`, the blue
   circles show the source disk at successive epochs. The caustic is red,
   the critical curves are green and the crosses mark the lenses.

Each lower panel shows one column of the Jacobian. Changing ``t0``
shifts the light curve in time. The
:ref:`derivative with respect to the source radius <looking-at-one-derivative>`
is largest in absolute value during the steep rise before the peak.

Parallax, lens orbital motion and xallarap
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: sh

   python example/cpu/binary_motion.py

.. figure:: ../_static/binary_motion.png
   :alt: Four light curves and three source trajectories with the caustic at each of the three peaks of the full model.
   :width: 100%

   Keplerian :ref:`lens orbital motion (LOM) <binary-motion-example>`
   changes the caustic but leaves the source trajectory unchanged in
   fixed sky coordinates. The markers on the red trajectory indicate
   the source positions at the three peaks of the model with xallarap.

The :download:`comparison script <../../example/cpu/binary_motion.py>`
writes ``results/cpu/example/binary_motion.png``.

.. _triple-example:

Triple lens
-----------

.. code-block:: sh

   python example/cpu/lightcurve.py --lens triple

The triple-lens Jacobian has 1,000 rows and ten columns. The last
three columns correspond to ``q3, s3, psi``.
The :ref:`position of lens 3 relative to lens 1 <third-lens-coordinates>`
is :math:`z_3-z_1=0.85+1.2i`. Its modulus gives ``s3`` and its argument
gives ``psi`` in radians.

.. code-block:: python

   import jax
   jax.config.update("jax_enable_x64", True)

   import jax.numpy as jnp
   import microjax as mj

   d13 = 0.85 + 1.2j  # from lens 1 to lens 3
   parameters = dict(
       t0=0.0, tE=10.0, u0=0.1, alpha=jnp.deg2rad(50.0),
       q=0.1, s=1.1, rho=0.01,
       q3=0.01, s3=abs(d13), psi=jnp.angle(d13),
   )
   times = jnp.linspace(-5.0, 10.0, 1000)
   A = mj.triple_lightcurve(parameters, times, u1=0.5)

.. figure:: ../../example/cpu/triple_jacobian.png
   :alt: Triple light curve, lens geometry and ten derivative curves.
   :width: 100%

   The last three panels show the sensitivity to the third lens's
   mass ratio, distance from lens 1 and position angle.

Running on a GPU
----------------

With GPU-enabled JAX, the following scripts use the same events and times.

.. code-block:: sh

   python example/gpu/jacobian-binary/code/jacobian.py
   python example/gpu/jacobian-triple/code/jacobian.py

Saved results
-------------

The CPU script saves ``lightcurve.png``, ``lightcurve.csv`` (time and
magnification) and ``jacobian_forward.npy``. The output directories are

* ``results/cpu/example/`` for the binary lens,
* ``results/cpu/example/triple/`` for the triple lens.

Each GPU example has its own ``outputs/`` directory.
