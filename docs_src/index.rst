microJAX
========

microJAX computes microlensing light curves and their parameter derivatives
for binary and triple lenses. It supports finite sources with linear limb
darkening on CPU and GPU.

:doc:`Install microJAX <getting_started>` and
:doc:`calculate a binary light curve <usage>` like the one below.

.. figure:: _static/binary_lightcurve.png
   :alt: Binary light curve and source trajectory. Two dots identify the peak and the source position at that time.
   :width: 100%
   :target: usage.html

   The source passes close to a caustic just before the peak.
   :doc:`Differentiate the light curve <autodiff>` to see how the
   feature depends on the source radius.

For a fit to simulated photometry, see :doc:`inference`.
For the calculation behind each point, see
:doc:`how the CPU integrates the images <finite_source_cpu>`.

.. toctree::
   :hidden:
   :caption: Getting started
   :maxdepth: 1

   getting_started
   usage
   coordinates
   autodiff
   inference
   examples/index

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
