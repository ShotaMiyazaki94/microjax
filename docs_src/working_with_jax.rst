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

The ``backend`` argument selects the
:ref:`integration algorithm <cpu-gpu-rules>`. JAX selects the
device independently.

* ``mj.binary_lightcurve`` uses the CPU algorithm. To run the example
  on the CPU even when a GPU is available, use
  ``JAX_PLATFORMS=cpu python example/cpu/lightcurve.py``.
* For the GPU algorithm, install :doc:`GPU-enabled JAX <getting_started>`
  and create the light-curve function with ``backend="gpu"``.

.. code-block:: python

   gpu_lightcurve = mj.make_binary_lightcurve(
       backend="gpu",
       config=mj.BinaryMagConfig(source_tile_size=256),
   )

Here ``source_tile_size=256`` reduces the binary-lens batch size from
512 to 256 source positions to limit memory use. The
:ref:`limb sampling and quadrature orders <gpu-configuration>` are unchanged.

.. _gpu-jacobian-examples:

GPU examples
~~~~~~~~~~~~

With GPU-enabled JAX, run the :download:`binary
<../example/gpu/jacobian-binary/code/jacobian.py>` or
:download:`triple <../example/gpu/jacobian-triple/code/jacobian.py>`
script from the repository root.

.. code-block:: sh

   python example/gpu/jacobian-binary/code/jacobian.py
   python example/gpu/jacobian-triple/code/jacobian.py

Each script saves the light curve, Jacobian and figures in the
corresponding ``outputs/`` directory.

.. _precision-and-compilation:

Compiling and timing a model
----------------------------

The timing example uses the CPU algorithm and the 5,001 model times
in the :ref:`static binary example <setting-up-the-event>`. For the GPU,
replace ``mj.binary_lightcurve`` with ``gpu_lightcurve`` in ``model``.
The GPU algorithm requires a fixed limb-darkening coefficient
at compilation.

.. code-block:: python

   @jax.jit
   def model(parameters, times):
       return mj.binary_lightcurve(parameters, times, u1=0.5)

   A = model(parameters, times)

The first call includes compilation. The same compiled function can
be used throughout a fit if the input shapes and dtypes remain fixed.
JAX dispatches work asynchronously. Calling ``block_until_ready()``
before and after the timed evaluation excludes compilation and
measures the full evaluation time.

.. code-block:: python

   import time

   A.block_until_ready()
   start = time.perf_counter()
   A = model(parameters, times).block_until_ready()
   print(f"{1e3 * (time.perf_counter() - start):.2f} ms")

.. _numerical-accuracy:

Numerical accuracy
------------------

Near a caustic, derivatives can be more sensitive to integration
resolution than magnifications. Compare both with an independent
calculation at representative epochs, including the caustic approach
or crossing. See :ref:`cpu-crossing-derivatives` for the effect of
moving integration limits on the CPU.

Neither backend accepts a target relative error. Inspect
:ref:`CPU status flags <cpu-status>` or look for ``NaN`` on GPU.
