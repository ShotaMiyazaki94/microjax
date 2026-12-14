Binary and triple examples
==========================

Run these commands from a :doc:`local checkout <../getting_started>`.
The :download:`CPU script <../../example/cpu/lightcurve.py>` computes
the light curve and its :doc:`Jacobian <../autodiff>` together, with
``u1=0.5`` fixed. Edit ``params`` and ``times`` in ``main()`` to change the event.

Binary lens
-----------

.. code-block:: sh

   python example/cpu/lightcurve.py

.. figure:: ../../example/cpu/lightcurve.png
   :alt: Binary light curve, lens geometry and seven derivative curves.
   :width: 100%

   In the :doc:`binary tutorial <../usage>`, the source (blue) passes
   close to the caustic (red). Green curves mark the critical curves
   and crosses mark the lenses.

Read down the panels at the short feature before the peak. Changing
``t0`` shifts the feature in time, while changing ``rho`` alters its width
and height. Each lower panel shows one column of the Jacobian.

Parallax, lens orbital motion and xallarap
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: sh

   python example/cpu/binary_motion.py

.. figure:: ../_static/binary_motion.png
   :alt: Four light curves and three source tracks with the caustic at each of the three peaks of the full model.
   :width: 100%

   The :ref:`four light curves <binary-motion-example>` share three
   source tracks. The parallax track stays fixed when Keplerian lens
   orbital motion (LOM) is added. The red track includes xallarap.
   Its three markers locate the source at the peaks of the red curve.

The :download:`comparison script <../../example/cpu/binary_motion.py>`
writes ``results/cpu/example/binary_motion.png``.

.. _triple-example:

Triple lens
-----------

.. code-block:: sh

   python example/cpu/lightcurve.py --lens triple

The triple model appends ``q3, s3, psi`` to the seven binary parameters.
Here the third lens is at ``0.85 + 1.2j`` relative to **lens 1**.
The :ref:`third-lens diagram <third-lens-coordinates>` shows how to
measure both separations and the angle between them.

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

The CPU script writes ``lightcurve.png``, ``lightcurve.csv`` and
``jacobian_forward.npy`` under ``results/cpu/example/`` for the binary
and its ``triple/`` subdirectory for the triple. Each GPU example has
its own ``outputs/`` directory.
