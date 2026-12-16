microJAX
========

microJAX computes binary- and triple-lens microlensing light curves and
their parameter derivatives. The default :doc:`CPU integrator
<finite_source_cpu>` supports finite sources with linear limb darkening.
The :ref:`GPU integrator <gpu-configuration>` is optional.

For single-lens microlensing (1L1S), including finite-source
magnification and astrometric centroid shifts, see
`singlens <https://singlens.readthedocs.io/en/latest/>`_,
a complementary JAX package.

See :doc:`getting_started` for the 0.2.0 API and changes from 0.1.1.
The :doc:`binary-lens example <usage>` reproduces the figure below.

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
