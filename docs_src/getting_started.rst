Installation
============

The examples use the ``develop`` branch of microJAX and Matplotlib.
For CPU calculations, install both with the following command
(requires Git).

.. code-block:: sh

   python -m pip install \
       git+https://github.com/ShotaMiyazaki94/microjax.git@develop \
       matplotlib

The PyPI release is available with ``python -m pip install microjaxx``.
Its API may differ from the ``develop`` branch. Both versions use
``import microjax`` in Python.

For GPU calculations, follow the
`JAX installation guide <https://docs.jax.dev/en/latest/installation.html>`_
for your hardware and select ``backend="gpu"`` as shown in :doc:`working_with_jax`.

.. _installing-from-source:

Local installation for the example scripts
------------------------------------------

To run the scripts for the :doc:`binary lens <usage>` and
:doc:`triple lens <examples/index>` or edit microJAX, install a local
checkout.

.. code-block:: sh

   git clone --branch develop https://github.com/ShotaMiyazaki94/microjax.git
   cd microjax
   python -m pip install -e . matplotlib

Run the scripts from this directory. The :doc:`HMC example <inference>`
lists its additional dependencies.

The Python snippets in both guides run with either installation
of the ``develop`` branch.
