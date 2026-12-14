Benchmarks
==========

We compared the :doc:`CPU finite-source integral <finite_source_cpu>`
with reference magnifications near binary-lens caustics for
:math:`u_1=0.5`. Each timing is for one source position. We disabled
the multipole approximation in microJAX, so the runtime ratio for
a full light curve can differ from the values below.

The benchmark used microJAX
`998c548 <https://github.com/ShotaMiyazaki94/microjax/commit/998c548>`_
on 6 November 2026. To check a newer version, :ref:`run the bundled cases
<running-a-comparison>`.

Overall accuracy and speed
--------------------------

* **Accuracy.** At 99.5% of the 12,244 positions with a saved reference,
  the relative difference :math:`|A/A_{\rm ref}-1|` was below :math:`10^{-4}`.
  The median was :math:`2.24\times10^{-5}` and the largest difference was
  :math:`6.19\times10^{-4}`.
* **Speed.** Across 12,236 paired timings with VBMicrolensing (VBM),
  the median runtime ratio :math:`t_{\rm VBM}/t_{\rm microJAX}` was 1.20
  (95% bootstrap interval 1.17–1.22). A ratio above one indicates a
  shorter runtime for microJAX.

.. raw:: html

   <p class="benchmark-selector">
     <label for="benchmark-group">Group by</label>
     <select id="benchmark-group"
       onchange="const figure = document.getElementById('cpu-overview'); figure.querySelector('img').src = this.value; figure.querySelector('a').href = this.value;">
       <option value="_static/cpu_overview.png">Source radius (ρ)</option>
       <option value="_static/cpu_overview_q.png">Mass ratio (q)</option>
       <option value="_static/cpu_overview_magnification.png">Magnification (Aref)</option>
     </select>
   </p>

.. figure:: _static/cpu_overview.png
   :name: cpu-overview
   :alt: Cumulative distributions of the relative difference from the reference and the ratio of VBM to microJAX runtime.
   :width: 100%
   :target: _static/cpu_overview.png

   Cumulative distributions of relative error (left) and runtime ratio
   (right). The dashed black curves include all groups. The dots mark
   the 99th percentile of the relative error and the median runtime
   ratio. For the full sample these are :math:`7.51\times10^{-5}` and
   1.20, respectively.

Variation across the parameter range
------------------------------------

The runtime ratio depends on the source radius. In the lowest mass-ratio
bin (left column of panel a), microJAX was faster for the two smallest
source-radius bins and VBM was faster for the three larger bins.

.. figure:: _static/cpu_parameter_maps_ld.png
   :alt: Median speed ratios and 99th-percentile errors grouped by mass ratio, source radius and reference magnification.
   :width: 100%
   :target: _static/cpu_parameter_maps_ld.png

   The top row shows median runtime ratios. The bottom row shows the
   99th-percentile relative error in units of :math:`10^{-5}`, so a cell
   labelled 10 corresponds to :math:`10^{-4}`. Grey cells have fewer
   than 15 timing pairs (top) or 50 reference positions (bottom).

The `regional intervals <_static/cpu_regional_intervals_ld.png>`_ show how
the estimates vary across 4,000 bootstrap samples drawn within
:math:`(q,\rho)` bins. Thick and thin bars span 68% and 95% intervals.
These intervals exclude uncertainty in the reference values.

.. _what-was-compared:

Benchmark conditions
--------------------

**Sample.** Each of 12,325 configurations contributed one source position
near a caustic. The grid covered :math:`10^{-6}\le q\le1`,
:math:`0.5\le s\le1.5` and :math:`3\times10^{-5}\le\rho\le1`.
The selection balanced magnification bins within each :math:`(q,\rho)`
bin.

**Reference.** The accuracy comparison used saved VBBinaryLensing values
with selected cases rechecked using VBM at ``Tol=RelTol=1e-8``.
It excluded 81 positions without a reference and retained 1,154 positions
where microJAX flagged uncertain image geometry.

**Timing.** VBM used ``BinaryMag2`` with ``Tol=RelTol=1e-4`` and
``a1=0.5``. At each position we used the median of three synchronised
calls per code after warm-up. Eight timed VBM values differed from the
reference by more than 0.1%, so those pairs were excluded. The run
used JAX and jaxlib 0.8.0 in double precision and VBM 5.3.5 on an
arm64 CPU running macOS 26.5.

.. _running-a-comparison:

Running a comparison
--------------------

From the repository root, run the smaller benchmark of the public CPU functions.

.. code-block:: sh

   python tools/cpu_benchmark.py --output results/cpu-benchmark.json

The report gives timings after compilation and maximum relative differences
from saved values for the bundled
`binary <https://github.com/ShotaMiyazaki94/microjax/blob/develop/tools/cpu_benchmark_cases.json>`_
and `triple <https://github.com/ShotaMiyazaki94/microjax/blob/develop/tools/cpu_triple_cases.json>`_
cases. The script also times one Jacobian per lens model and checks
that its entries are finite. It does not measure derivative accuracy.

.. _recreating-the-maps:

Recreating the maps with the
`grid benchmark <https://github.com/ShotaMiyazaki94/microjax/blob/develop/tools/cpu_benchmark_grid.py>`_
and `plotting script <https://github.com/ShotaMiyazaki94/microjax/blob/develop/tools/plot_cpu_benchmark.py>`_
requires a dense reference CSV and matching JSON metadata. The repository
does not include these inputs.
