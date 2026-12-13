Finite-source implementation details
====================================

The :doc:`finite-source algorithm <finite_source_cpu>` follows a
binary lens at two epochs. This page gives the tests, equations and
quadrature weights behind that example. Unless otherwise indicated,
the files are in ``src/microjax/_magnification/cpu/``.

.. _cpu-multipole-test:

Which epochs need integration?
-------------------------------

The function built by :func:`~microjax.make_binary_lightcurve` calls
:func:`~microjax.trajectory.source_trajectory` to compute the source
centres. For a moving binary the solver receives both the position
in the :doc:`rotating frame <coordinates>` and the separation
:math:`s(t)` at each epoch.

The CPU tests the multipole approximation for the whole array.
A pair of images can appear near the limb while the correction at
the centre stays small. The tests in ``_magnification/selection.py``
look for nearby cusps and for rejected roots close to becoming physical.
For a low-mass binary companion they also check the distance to the
planetary caustic.

Let :math:`a_i` be the signed point-source magnification of image
:math:`i` and :math:`\delta_{2,i}` and :math:`\delta_{4,i}` its
quadrupole and hexadecapole corrections. The additional test in
``lightcurve.py`` sums their magnitudes over the physical images,

.. math::

   \frac{\sum_i (|\delta_{2,i}|+|\delta_{4,i}|)}
        {\max\!\left(1,\sum_i|a_i+\delta_{2,i}+\delta_{4,i}|\right)}
   \leq 10^{-3}.

The tests use a uniform disk so the choice of epochs is independent
of limb darkening. The returned magnification on either path uses the
requested brightness profile. The ratio measures the size of the
corrections and provides no bound on the remaining error.

.. _cpu-limb-trace:

Tracking the roots
------------------

In ``support.py``, ``_trace_images`` solves a polynomial of degree five
for a binary or ten for a triple at each of 112 source phases.
The algebraic roots at one phase initialise the next solve. After
refinement, each row holds the positions of one candidate around
the limb. A separate mask records where it is a physical image, as
in the :ref:`fold example <finite-source-tracks>`.

The binary solver keeps the three roots with the smallest
lens-equation residuals and any others within tolerance. The triple
solver rejects large residuals and checks for duplicate roots.

After a full turn the roots can return in a different order.
``tracked_limb_neighbors`` matches the last phase to the first by
minimising the sum of squared distances between paired roots in the
image plane. This assignment is needed only at the join.

.. _cpu-coordinate-rule:

Cartesian strips or polar rays?
--------------------------------

In ``one_shot.py``, ``_select_chart`` measures motion between
neighbouring physical points only when the image count stays the
same. For each such step, :math:`\bar r_i` is the mean radius of
the endpoints about the binary centre of mass. With source phase
step :math:`\Delta\phi=2\pi/112`, the code computes

.. math::

   R=\frac{\sum_i\bar r_i\,|\Delta\theta_i|}{\sum_i|\Delta r_i|},
   \qquad P=R\,\frac{\max_i|\Delta\theta_i|}{\Delta\phi}.

:math:`R` measures how strongly tangential motion dominates across
all images. :math:`P` also accounts for how far the image angle
can advance in one source step. The Cartesian gaps :math:`g_x` and
:math:`g_y` are the largest absolute steps in each coordinate divided
by the full span of all physical samples on that axis. At day
:math:`-0.6`, :math:`R=6.46` and :math:`P=4.88`. The latter exceeds
:math:`\max(g_x,g_y)=0.0215`, so the CPU selects polar rays.

* **Constant image count.** The CPU favours polar rays when
  :math:`P>\max(g_x,g_y)`, when a projected turn may have been
  missed or when the image geometry is uncertain. If only the
  minimum number of images is present, the geometry is reliable
  and both gaps are at most :math:`4\times10^{-4}`, the CPU keeps
  Cartesian strips.
* **Changing image count.** Polar rays require a change between
  three and five images for a binary or four and six for a triple,
  with :math:`R>1` and :math:`P>g_x`.

Both cases require :math:`\max|\Delta\theta|>0.004\,\Delta\phi` for
polar rays. For triples, the list of candidate angular limits must
also fit in the allocated array. These thresholds are heuristics.
The CPU integrates once in the selected coordinates.

For Cartesian strips the CPU normally fixes :math:`x`. With only
the minimum number of images it compares the turns in both
projections. It prefers an even count, then the count closer to
two turns per image. Ties keep :math:`x`.

.. _cpu-boundary-roots:

From a cut to a polynomial
--------------------------

In ``line_roots.py``, write :math:`z(\ell)=z_0+\ell\,v` with signed
distance :math:`\ell` along a line in the image plane. A vertical
strip has :math:`v=i` and a polar ray has :math:`v=e^{i\theta}`.
The CPU shifts the origin :math:`z_0` along the line before forming
the coefficients to reduce cancellation. Define

.. math::

   D(\ell)=\prod_j \overline{z(\ell)-z_j},\qquad
   B(\ell)=D(\ell)\,[\mathcal L(z(\ell))-w_c].

Each denominator in the lens equation cancels one factor of :math:`D`.
The boundary equation :math:`|B(\ell)|^2-\rho^2|D(\ell)|^2=0` is a real
polynomial of degree :math:`2N+2` (six or eight). The CPU converts
the roots back to the original line coordinate and refines real
crossings against the lens map.

``paired_intervals`` sorts the real crossings along the full line
and pairs consecutive roots. On a polar ray, ``_radial_intervals``
in ``polar.py`` then clips each pair to :math:`r\geq0`. Pairing first
preserves segments that straddle the origin. In the
:ref:`two-image cut <finite-source-segments>`, clipping removes the
left arc on the negative half of the line. A midpoint test rejects
segments that map outside the disk when roots nearly coincide.

Finding occupied intervals
~~~~~~~~~~~~~~~~~~~~~~~~~~~

At a tangent ray, the boundary function from
:ref:`step 4 <cpu-fixed-angle>` satisfies :math:`H_\theta=0` and
:math:`\partial H_\theta/\partial r=0`. At a fold, ``support_events.py``
uses changes in image count to locate the extra pair. It also checks
rejected roots for pairs that appear and disappear between limb samples.

The tangent and fold coordinates partition the outer integral.
Both ``polar.py`` and ``cartesian.py`` retain intervals containing a
traced image point, even if a central cut would miss a thin image.
They test the remaining intervals with a cut through the middle.

.. _cpu-quadrature-nodes:

Quadrature along a segment
---------------------------

In ``projection_moments.py``, ``integrate_segments`` uses the midpoint
:math:`m` and half-width :math:`h` of an illuminated segment. The
12-point Gauss–Jacobi rule was chosen because eight points can
undersample the brightness profile of thin images. For
:math:`k=1,\ldots,12` the nodes and effective weights for
integrating :math:`\mu` directly are

.. math::

   \gamma_k=\frac{k\pi}{13},\qquad
   \ell_k=m+h\cos\gamma_k,\qquad
   W_k=\frac{\pi h}{13}\sin\gamma_k.

For a polar ray, :math:`\ell_k=r_k`. The weighted area per radian
is the sum over the :ref:`blue dots on one segment <cpu-brightness-samples>`,

.. math::

   \int_{r_{\rm in}}^{r_{\rm out}}\mu(w_\theta(r))\,r\,dr
   \;\simeq\;\sum_{k=1}^{12} W_k\,r_k\,\mu(w_\theta(r_k)).

For a Cartesian strip, omit the radial factor :math:`r_k`.

.. _cpu-quadrature-panels:

Adaptive quadrature across cuts
--------------------------------

``integrate_adaptive_moments`` maps the unit interval to each
occupied interval :math:`[a,b]` by
:math:`x=a+(b-a)\sin^2(\pi u/2)`. It subdivides in :math:`u` and
includes :math:`dx/du` in the weights. This concentrates cuts near
the ends where two crossings can merge.

Each interval starts with two panels. The solver estimates the
discrepancy on each panel separately for the area and the
limb-darkening moment.

* On a five-point Gauss panel it compares the integral with a
  coarser estimate from the first, third and fifth samples.
* On an eleven-point Kronrod panel it compares the new integral with
  the original five-point estimate.

The solver adds the two absolute discrepancies and refines the panel
with the largest sum that fits the remaining budget. Upgrading a
Gauss panel costs six new cuts. Splitting a Kronrod panel costs ten.

At day :math:`-0.6`, ten occupied intervals required 100 initial
rays. Fourteen panels needed six more rays each, giving
:math:`100+14\times6=184` rays. No panel needed a split.

.. _cpu-convergence:

Stopping rule
~~~~~~~~~~~~~

For each moment the CPU sums the absolute panel discrepancies and
compares the sum with :math:`10^{-4}` times the moment's absolute value.
Both moments must pass twice in succession with no invalid roots.
The CPU also stops when no further refinement fits the shared budget
of :math:`84\,N_{\rm intervals}` cuts, where :math:`N_{\rm intervals}`
counts occupied intervals. Reaching the budget alone sets no status
flag. A zero :ref:`status <cpu-status>` gives no error bound and
does not identify which path ran. See :doc:`benchmarks` for measured
errors and :ref:`how the image boundaries move <cpu-crossing-derivatives>`
for the effect on derivatives.

.. _cpu-gpu-rules:

CPU and GPU quadrature
----------------------

Only the CPU applies the additional 0.1% test, so the two backends
can integrate different subsets of the same times. The CPU's polar
cuts hold :math:`\theta` fixed. The GPU holds :math:`r` fixed and
integrates over illuminated arcs.

.. list-table:: Default rules for a limb-darkened source
   :header-rows: 1
   :widths: 24 38 38

   * - Stage
     - CPU
     - GPU
   * - Trace the limb
     - 112 source phases
     - 127 samples for a binary, 128 for a triple
   * - Outer integral
     - Adaptive rays or strips, 5 or 11 points per panel
     - 19 Gauss points per radial interval for a binary, 31 Kronrod points for a triple
   * - Inner integral
     - 12 Gauss–Jacobi points per image segment
     - 31 Kronrod points per illuminated arc

The GPU concentrates nodes near the ends of radial intervals and
angular arcs. Its public functions use a fixed order even when the
embedded error estimate is large.

The :ref:`GPU setting <gpu-configuration>` ``n_limb`` controls the
**boundary trace**. A binary uses ``2 * n_limb - 1`` samples and a
triple uses ``n_limb``. Both counts include the repeated endpoint.
Increasing this setting can move integration limits without increasing
the number of points per interval.
