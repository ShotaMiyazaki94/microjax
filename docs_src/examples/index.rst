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

.. _triple-example:

Triple lens
-----------

.. code-block:: sh

   python example/cpu/lightcurve.py --lens triple

The triple model appends ``q3, r3, psi`` to the seven binary parameters.
Here the third lens is at ``0.3 + 1.2j`` relative to the **binary midpoint**.
The :ref:`third-lens diagram <third-lens-coordinates>` shows how this
offset relates to the binary centre of mass used for the source trajectory.

.. code-block:: python

   import jax
   jax.config.update("jax_enable_x64", True)

   import jax.numpy as jnp
   import microjax as mj

   d3 = 0.3 + 1.2j  # from the midpoint of lenses 1 and 2
   # t0, tE, u0, q, s, alpha, rho, q3, r3, psi
   parameters = jnp.array([
       0.0, 10.0, 0.1, 0.1, 1.1, jnp.deg2rad(50.0), 0.01,
       0.01, abs(d3), jnp.angle(d3),
   ])
   times = jnp.linspace(-5.0, 10.0, 1000)
   lightcurve = mj.make_triple_lightcurve(backend="cpu")
   A = lightcurve(parameters, times, u1=0.5)

.. figure:: ../../example/cpu/triple_jacobian.png
   :alt: Triple light curve, lens geometry and ten derivative curves.
   :width: 100%

   The last three panels show the sensitivity to the third lens's
   mass ratio, distance from the midpoint and position angle.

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
