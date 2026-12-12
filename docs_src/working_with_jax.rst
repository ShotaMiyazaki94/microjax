Working with JAX
================

Enable double precision before creating arrays. Use ``jax.numpy`` for
operations inside the model.

.. code-block:: python

   import jax
   jax.config.update("jax_enable_x64", True)

   import microjax as mj

CPU and GPU
-----------

The ``backend`` argument chooses the integration algorithm. JAX chooses
the device separately. The default algorithm is CPU.

.. code-block:: python

   lightcurve = mj.make_binary_lightcurve(backend="cpu")

On a GPU machine, use ``JAX_PLATFORMS=cpu python example/cpu/lightcurve.py``
to restrict JAX to the CPU. For GPU evaluation, install
:doc:`GPU-enabled JAX <getting_started>` and use ``backend="gpu"``.
If memory is tight, reduce the number of sources processed together.

.. code-block:: python

   gpu_lightcurve = mj.make_binary_lightcurve(
       backend="gpu",
       config=mj.BinaryMagConfig(source_tile_size=256),
   )

See :ref:`GPU configuration <gpu-configuration>` for the distinction
between batch size and integration resolution.

.. _precision-and-compilation:

Compiling and timing a model
----------------------------

For repeated fits, compile the model once. This example uses
``parameters`` and ``times`` from :doc:`usage`. Keeping ``u1`` fixed inside
the function works with either backend. The GPU requires a static
limb-darkening coefficient.

.. code-block:: python

   @jax.jit
   def model(parameters, times):
       return lightcurve(parameters, times, u1=0.5)

   A = model(parameters, times)

The first call includes compilation. Changing parameter values reuses
the compiled function. Changing array shapes or dtypes can trigger
recompilation, so keep the number of times per batch fixed when possible.

JAX may return before the device finishes. To time one evaluation,
wait for both the initial and timed calls to finish.

.. code-block:: python

   import time

   A.block_until_ready()
   start = time.perf_counter()
   A = model(parameters, times).block_until_ready()
   print(f"{1e3 * (time.perf_counter() - start):.2f} ms")

Numerical accuracy
------------------

Near a caustic, derivatives can be more sensitive to integration
resolution than magnifications. Check both at a few representative
times against an independent calculation. Neither backend accepts a
target relative error. Inspect :ref:`CPU status flags <cpu-status>`
or look for ``NaN`` on GPU.
