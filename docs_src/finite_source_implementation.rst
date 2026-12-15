Finite-source implementation details
====================================

This section describes the numerical tests and quadrature rules
used in the :doc:`binary-lens example <finite_source_cpu>`.
Unless otherwise indicated, the files are in
``src/microjax/_magnification/cpu/``.

.. _cpu-multipole-test:
.. _which-epochs-need-integration:

Selection of epochs for numerical integration
---------------------------------------------

:func:`~microjax.binary_lightcurve` calls
:func:`~microjax.trajectory.source_trajectory` to compute the source
position :math:`w_c(t)`. For a moving binary, each epoch has its own
position in the :ref:`rotating lens frame <rotating-lens-coordinates>`
and projected separation :math:`s(t)`.

The CPU evaluates the multipole approximation for all epochs in one
batch. It performs image-plane integration at each epoch that fails
any of the following checks.

* ``_magnification/selection.py`` checks for nearby cusps and for
  nonphysical roots that could become physical within the source
  disk. For a binary with :math:`q<0.01`, it also checks the distance
  to the planetary caustic.
* For a triple lens, ``lightcurve.py`` requires an even number of
  physical images at the source centre, with a minimum of four.
* For both lens models, ``lightcurve.py`` requires a relative
  multipole correction of at most 0.1%.

For image :math:`i`, let :math:`a_i` be the signed point-source
magnification and :math:`\delta_{2,i}` and :math:`\delta_{4,i}` the
quadrupole and hexadecapole corrections. The last check sums the
absolute corrections over the physical images,

.. math::

   \frac{\sum_i (|\delta_{2,i}|+|\delta_{4,i}|)}
        {\max\!\left(1,\sum_i|a_i+\delta_{2,i}+\delta_{4,i}|\right)}
   \leq 10^{-3}.

This ratio measures the size of the corrections and gives no bound
on the remaining error. The checks use a uniform disk, so changing
:math:`u_1` does not affect the selection of epochs. Both methods
return the magnification for the specified brightness profile.

.. _cpu-limb-trace:

Tracking the roots
------------------

For each of 112 angles :math:`\phi` around the source limb,
``_trace_images`` in ``support.py`` solves a polynomial of degree
five for a binary or ten for a triple. The roots at one angle
initialise the next solve. Each row of the resulting array tracks
one root around the limb. A mask records where the root is a
physical image, as in the :ref:`fold example <finite-source-tracks>`.

The binary solver keeps the three roots with the smallest
lens-equation residuals and any others within tolerance. The triple
solver rejects large residuals and checks for duplicate roots.

The order of the roots can change over one circuit of the limb.
To match the last sample to the first, ``tracked_limb_neighbors``
minimises the sum of squared distances between paired roots in the
image plane. This assignment is needed only at the join.

.. _cpu-coordinate-rule:
.. _cartesian-strips-or-polar-rays:

Choice of integration coordinates
---------------------------------

In ``one_shot.py``, ``_select_chart`` chooses between Cartesian strips
and polar rays using the displacements of the images as the source
limb angle increases by :math:`\Delta\phi=2\pi/112`. A step contributes
only if both endpoints are physical and the image count is unchanged.

For step :math:`i`, let :math:`\Delta r_i` and :math:`\Delta\theta_i`
be the changes in image radius and angle about the binary centre of
mass. With :math:`\bar r_i` the mean radius of the two endpoints,
the solver computes

.. math::

   R=\frac{\sum_i\bar r_i\,|\Delta\theta_i|}{\sum_i|\Delta r_i|},
   \qquad P=R\,\frac{\max_i|\Delta\theta_i|}{\Delta\phi}.

:math:`R` is the ratio of total tangential to radial displacement
over all images. :math:`P` also accounts for the largest change in
image angle per step. The Cartesian gaps :math:`g_x` and :math:`g_y`
are the largest absolute steps along each axis divided by the full
span of the physical samples along that axis.

* **Constant image count.** The solver favours polar rays when
  :math:`P>\max(g_x,g_y)`, when a projected extremum may have been
  missed or when the image geometry is uncertain. It retains
  Cartesian strips if the image count is minimal (three for a
  binary or four for a triple), the geometry is reliable and both
  gaps are at most :math:`4\times10^{-4}`.
* **Changing image count.** Polar rays require a change between
  three and five images for a binary or four and six for a triple,
  with :math:`R>1` and :math:`P>g_x`.

Both cases require :math:`\max|\Delta\theta|>0.004\,\Delta\phi` for
polar rays. For triples, the list of candidate angular limits must
also fit in the allocated array. These thresholds are heuristics.
The CPU integrates once in the selected coordinates.

On day −0.6 of the binary example, all limb points have five images.
Here :math:`R=6.46` and :math:`P=4.88`. Since :math:`P` exceeds
:math:`\max(g_x,g_y)=0.0215`, the solver selects polar rays.

For Cartesian strips the solver normally fixes :math:`x`. If all
limb points have the minimum image count, it counts the extrema of
the image boundaries projected onto each axis. It prefers an even
count, then the count closer to two extrema per image. Ties keep
:math:`x` fixed.

.. _cpu-boundary-roots:
.. _from-a-cut-to-a-polynomial:

Polynomial for image boundaries
-------------------------------

In ``line_roots.py``, a line in the image plane is parametrised as
:math:`z(\ell)=z_0+\ell\,v`, where :math:`\ell` is the signed
distance from :math:`z_0` along the line. A vertical
strip has :math:`v=i` and a polar ray has :math:`v=e^{i\theta}`.
The CPU shifts the origin :math:`z_0` along the line before forming
the coefficients to reduce cancellation. Define

.. math::

   D(\ell)=\prod_j \overline{z(\ell)-z_j},\qquad
   B(\ell)=D(\ell)\,[\mathcal L(z(\ell))-w_c].

Each denominator in the lens equation cancels one factor of :math:`D`.
The boundary equation :math:`|B(\ell)|^2-\rho^2|D(\ell)|^2=0` is a real
polynomial of degree :math:`2N+2` for :math:`N` lenses (six for a
binary and eight for a triple). The solver converts
the roots back to the original line coordinate and refines real
crossings against the lens map.

``paired_intervals`` sorts the real crossings along the full line
and pairs consecutive roots. On a polar ray, ``_radial_intervals``
in ``polar.py`` then clips each pair to :math:`r\geq0`. Pairing first
preserves segments that straddle the origin. In the
:ref:`two-image cut <finite-source-segments>`, clipping removes the
left arc on the negative half of the line. A midpoint test rejects
segments that map outside the disk when roots nearly coincide.

.. _cpu-polar-tangencies:

Tangent rays
~~~~~~~~~~~~

Let :math:`Z_j` be the image position on one track at source limb
angle :math:`\phi_j=2\pi j/112`. In ``polar_tangency.py``,
``angular_candidates`` computes the signed angular steps on either
side of :math:`Z_j`,

.. math::

   \Delta\theta_-=\arg(Z_j\overline{Z_{j-1}}), \qquad
   \Delta\theta_+=\arg(Z_{j+1}\overline{Z_j}).

These products avoid a spurious :math:`2\pi` jump when the image
angle wraps. A change of sign or a zero step marks a candidate
extremum (:math:`\Delta\theta_-\Delta\theta_+\leq 0`). The solver
also selects the ends of physical image tracks.

Starting at :math:`(r,\theta)=(|Z_j|,\arg Z_j)`, the solver takes
six damped Newton steps for the :ref:`tangency conditions
<cpu-angular-limits>`. It divides both :math:`H` and
:math:`\partial H/\partial r` by :math:`\rho^2`. It accepts a
solution if both scaled residuals are finite and at most
:math:`10^{-7}` in absolute value, :math:`r>0` and the angle differs
from the starting angle by at most 0.35 rad.

If the Newton solve fails, the solver uses a three-point parabolic
fit to :math:`\theta(\phi)` on the same track. At a track end or
across a change in image count, it retains the sampled angle.
The solver sets the ``ANGULAR_MOMENT_SUPPORT`` :ref:`warning
<cpu-status>` for a failed solve unless three finite samples
bracket the extremum on a continuous track. Both steps must then
satisfy :math:`|\Delta\theta|\leq 0.5` rad and
:math:`|\Delta Z|\leq (1+|Z_j|)/2`.

Finding occupied intervals
~~~~~~~~~~~~~~~~~~~~~~~~~~~

At a :ref:`fold crossing <finite-source-fold>`, two images meet on
the critical curve. The solver locates this point separately from
the tangent rays by solving

.. math::

   |\mathcal L(z_f)-w_c|^2=\rho^2, \qquad \det D\mathcal L(z_f)=0.

In ``support_events.py``, the ends of the extra image tracks give
the initial positions when the image count changes. The solver also
uses rejected roots with small residuals to search for crossings
between consecutive limb samples.

In ``polar.py``, the solver sorts the tangent angles, the angles
:math:`\arg z_f` and the quadrant boundaries, then removes duplicate
angles. Each pair of successive angles defines an integration
interval. Both ``polar.py`` and ``cartesian.py`` retain intervals
containing a traced image point, even if a central cut would miss a
thin image. They test the remaining intervals with a cut through
the middle.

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
is estimated from the :ref:`quadrature points <cpu-brightness-samples>`
on each segment,

.. math::

   \int_{r_{\rm in}}^{r_{\rm out}}\mu(w_\theta(r))\,r\,dr
   \;\simeq\;\sum_{k=1}^{12} W_k\,r_k\,\mu(w_\theta(r_k)).

For a Cartesian strip, omit the radial factor :math:`r_k`.

.. _cpu-quadrature-panels:

Adaptive quadrature across cuts
--------------------------------

Let :math:`x` denote the outer integration variable (the ray angle
:math:`\theta` for polar integration or the strip position for
Cartesian integration). For each occupied interval :math:`[a,b]`,
``integrate_adaptive_moments`` uses
:math:`x=a+(b-a)\sin^2(\pi u/2)` with :math:`0\le u\le 1`.
It subdivides in :math:`u` and includes :math:`dx/du` in the weights.
This concentrates cuts near the ends where two crossings can merge.

Each interval starts with two panels. On each panel the solver
compares two quadrature rules for each of the
:ref:`image moments <cpu-image-moments>`, the area :math:`M_0` and
the limb-darkening moment :math:`M_1`.

* On a five-point Gauss panel it compares the integral with a
  coarser estimate from the first, third and fifth samples.
* On an eleven-point Kronrod panel it compares the new integral with
  the original five-point estimate.

Refining a Gauss panel requires six additional cuts and splitting
a Kronrod panel requires ten. Among the panels that can be refined
within the remaining budget, the solver selects the one with the
largest sum of absolute discrepancies.

At day :math:`-0.6`, ten occupied intervals required 100 initial
rays. Fourteen panels needed six more rays each, giving
:math:`100+14\times6=184` rays. No panel needed a split.

.. _cpu-convergence:

Stopping rule
~~~~~~~~~~~~~

For each moment :math:`M_i`, the sum of the absolute panel
discrepancies must be at most :math:`10^{-4}|M_i|`. Both moments
must meet this condition twice in succession with no invalid roots.

The solver also stops if no further refinement fits within the
limit of :math:`84\,N_{\rm intervals}` cuts, where
:math:`N_{\rm intervals}` is the number of occupied intervals.
Reaching this limit alone sets no status flag.

A zero :ref:`status <cpu-status>` gives no error bound and does
not indicate which method was used. See :doc:`benchmarks` for
measured magnification errors.

.. _cpu-crossing-derivatives:
.. _how-the-image-boundaries-move:

Derivatives of image boundary positions
---------------------------------------

The integration limits along a :ref:`line or ray <cpu-boundary-roots>`
depend on the event parameters. Let :math:`\ell` be the coordinate
along the line and :math:`p` a parameter such as :math:`\rho`.
At each crossing of the image boundary,

.. math::

   H(\ell,p)=|\mathcal L(z(\ell))-w_c|^2-\rho^2=0.

For a simple root, ``real_crossings`` in ``line_roots.py`` computes
the motion of the crossing by implicit differentiation,

.. math::

   \frac{d\ell}{dp}=-\frac{\partial H/\partial p}{\partial H/\partial \ell}.

The numerator is evaluated at fixed :math:`\ell`. At a tangency,
two roots merge and the denominator vanishes. For a polar ray,
the solver locates the :ref:`tangency <cpu-polar-tangencies>` by
solving for both :math:`r` and :math:`\theta`.

The :ref:`Jacobian <parameter-derivatives>` uses the cuts and panels
selected for the current parameters. A small change in a parameter
can change that selection. Convergence of the two image moments
alone does not establish :ref:`derivative accuracy <numerical-accuracy>`.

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
     - 112 angles around the source limb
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
sampling of the source limb. A binary uses ``2 * n_limb - 1`` samples
and a triple uses ``n_limb``. Both counts include the repeated endpoint.
Increasing this setting can move integration limits without increasing
the number of points per interval.
