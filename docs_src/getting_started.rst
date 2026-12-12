Installation
============

The tutorials use the ``develop`` branch and Matplotlib. With Git installed,
run the following command for CPU calculations.

.. code-block:: sh

   python -m pip install \
       git+https://github.com/ShotaMiyazaki94/microjax.git@develop \
       matplotlib

The package is named ``microjaxx`` on pip. In Python, use ``import microjax``.
For the published release, use ``python -m pip install microjaxx``.
It may differ from the examples here.

For GPU calculations, follow the
`JAX installation guide <https://docs.jax.dev/en/latest/installation.html>`_
for your hardware and select ``backend="gpu"`` as shown in :doc:`working_with_jax`.

Installing from source
----------------------

To run the :doc:`example scripts <examples/index>` or edit microJAX,
install a local checkout instead.

.. code-block:: sh

   git clone --branch develop https://github.com/ShotaMiyazaki94/microjax.git
   cd microjax
   python -m pip install -e . matplotlib

Run the scripts from this directory. The :doc:`HMC example <inference>`
lists its additional dependencies.

With either installation, start with :doc:`usage`.
