Installation
============

Install ``microjaxx`` and use ``import microjax`` in Python. Version 0.2.0
requires Python 3.9 or later and JAX 0.4.30 or later. The CPU integrator
is the default. The examples also use Matplotlib.

To install the wheel from the
`v0.2.0 release <https://github.com/ShotaMiyazaki94/microjax/releases/tag/v0.2.0>`_,
run

.. code-block:: sh

   python -m pip install https://github.com/ShotaMiyazaki94/microjax/releases/download/v0.2.0/microjaxx-0.2.0-py3-none-any.whl matplotlib

To install the same version directly from the Git tag, run

.. code-block:: sh

   python -m pip install git+https://github.com/ShotaMiyazaki94/microjax.git@v0.2.0 matplotlib

For GPU calculations, follow the
`JAX installation guide <https://docs.jax.dev/en/latest/installation.html>`_
for your hardware. See :doc:`working_with_jax` for algorithm selection
and :ref:`derivative accuracy <numerical-accuracy>`.

Upgrading from 0.1.1
--------------------

The :ref:`light-curve functions <event-light-curves>` and
:ref:`source-position functions <source-position-api>` replace the
``microjax.inverse_ray`` API. To reproduce the :doc:`methods paper
<citing>`, install ``microjaxx==0.1.1``.

For triple lenses, ``s3`` and ``psi`` now specify the position of lens 3
relative to lens 1. :ref:`Convert saved midpoint coordinates
<triple-midpoint-migration>` before reusing a fit. Both conventions
use ten parameters, so the array length cannot identify the convention.

.. _installing-from-source:

Local installation for the example scripts
------------------------------------------

To run the scripts for the :doc:`binary lens <usage>` and
:doc:`triple lens <examples/index>` or edit microJAX, install a local
checkout.

.. code-block:: sh

   git clone --branch v0.2.0 https://github.com/ShotaMiyazaki94/microjax.git
   cd microjax
   python -m pip install -e . matplotlib

Run the scripts from this directory. The :doc:`HMC example <inference>`
lists its additional dependencies.
