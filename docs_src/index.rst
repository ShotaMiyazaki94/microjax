microJAX
========

microJAX computes microlensing light curves and their parameter derivatives
for binary and triple lenses. It supports finite sources with linear limb
darkening on CPU and GPU.

The :doc:`binary-lens example <usage>` below uses the
:doc:`development version <getting_started>` of microJAX.

.. figure:: _static/binary_lightcurve.png
   :alt: Binary light curve and source trajectory. Two dots identify the peak and the source position at that time.
   :width: 100%
   :target: usage.html

   Light curve and source trajectory for a binary lens with
   :math:`q=10^{-3}` and :math:`s=1`. The source passes outside the
   caustic. The dots mark the peak of the light curve and the source
   position at the same epoch.

* The :ref:`Jacobian <parameter-derivatives>` and :doc:`HMC <inference>`
  examples use the binary event shown above.
* The :doc:`triple-lens example <examples/index>` varies the mass ratio
  and position of the third lens.
* See :doc:`coordinates` for the sign of :math:`u_0`, the definition
  of :math:`\alpha` and the :ref:`conversion to VBMicrolensing <vbm-coordinates>`.
* The :doc:`finite-source algorithm <finite_source_cpu>` and
  :doc:`benchmarks <benchmarks>` describe the CPU integration and its accuracy.

.. toctree::
   :hidden:
   :caption: Getting started
   :maxdepth: 1

   getting_started
   usage
   examples/index
   coordinates
   inference

.. toctree::
   :hidden:
   :caption: Numerical methods
   :maxdepth: 1

   Finite-source algorithm <finite_source_cpu>
   Implementation details <finite_source_implementation>
   benchmarks

.. toctree::
   :hidden:
   :caption: Reference
   :maxdepth: 1

   working_with_jax
   modules
   citing
