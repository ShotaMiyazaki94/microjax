How the CPU computes finite-source magnification
================================================

At each observation time :math:`t`, microJAX estimates the magnification
:math:`A(t)` from the images of the star's centre. If the estimate
fails a check on caustic proximity or the size of the finite-source
corrections, the CPU integrates the light across all the images.

.. figure:: _static/finite_source_flow.svg
   :alt: If the multipole checks pass, return the approximate magnification. Otherwise find both image coordinates for each sampled limb point. Choose Cartesian or polar cuts and solve for one real coordinate along each cut to find its boundary crossings. Integrate the light along and across the cuts and divide by the unlensed flux.
   :width: 550px

   The two paths through the calculation for a binary or triple lens.
   The :ref:`GPU solver <finite-source-gpu>` uses different integration rules.

From an observation time to a source disk
-----------------------------------------

Take a static binary with separation :math:`s=1` and mass ratio
:math:`q=0.3`. The source moves to the right with :math:`u_0=0.04`,
:math:`t_0=0` and :math:`t_E=10` days. Its radius is :math:`\rho=0.05`
and its linear limb-darkening coefficient is :math:`u_1=0.5`.
With :math:`\alpha=0`, its centre follows

.. math::

   w_c(t) = \frac{t-t_0}{t_E} + i u_0.

At day :math:`-0.6` the centre is at :math:`-0.06+0.04i`. This is the
disk in the figures below. At day 10 it has moved to :math:`1+0.04i`.
These two times take different paths through the flowchart.

The function built by :func:`~microjax.make_binary_lightcurve` calls
:func:`~microjax.trajectory.source_trajectory` to get these positions,
then passes them to the magnification solver. For a moving binary,
the :doc:`trajectory <coordinates>` is expressed in the rotating lens
frame and the solver also receives the separation :math:`s(t)`.

The lens equation and the flux ratio
------------------------------------

An image position :math:`z=x+iy` maps to a source position :math:`w`
through the lens equation

.. math::

   w=\mathcal L(z)=z-\sum_{j=1}^{N}\frac{\epsilon_j}{\bar z-\bar z_j}.

Lens :math:`j` has position :math:`z_j` and mass fraction :math:`\epsilon_j`.
The bar denotes complex conjugation. Coordinates are in units of the
angular Einstein radius of the total mass, measured from the centre of
mass of the first two lenses.

At a source position :math:`w`, each image contributes the inverse
absolute Jacobian determinant. Summing over the physical solutions
:math:`z_i` gives the point-source magnification
:math:`A_{\rm ps}(w)=\sum_i 1/|\det D\mathcal L(z_i)|`.

For an extended star, let :math:`S` be the source disk, :math:`I(w)`
its surface brightness and :math:`F_{\rm source}=\int_S I(w)\,d^2w`
its unlensed flux. Surface brightness is conserved, so we can integrate
either over the disk or over all its images :math:`\Omega`.

.. math::

   \begin{aligned}
   A &= \frac{\displaystyle\int_S A_{\rm ps}(w)\,I(w)\,d^2w}{F_{\rm source}}
        && \text{(source plane)} \\[4pt]
     &= \frac{\displaystyle\int_\Omega I(\mathcal L(z))\,d^2z}{F_{\rm source}}
        && \text{(image plane)} .
   \end{aligned}

In the image plane, the area element :math:`d^2z` already accounts
for the stretching. Multiplying by :math:`A_{\rm ps}` again would
count that stretching twice. Images of either parity add positive flux.

1. Test the multipole approximation
-----------------------------------

The CPU solves the lens equation at :math:`w_c`. Derivatives of the
lens map at those images give the leading finite-source corrections
to :math:`A_{\rm ps}(w_c)`, the quadrupole and hexadecapole terms of
orders :math:`\rho^2` and :math:`\rho^4`.

A small correction at the centre can miss a pair of images that exists
only near the edge of the disk. The CPU checks for nearby cusps and
for rejected polynomial roots that could become physical images.
For a low-mass binary companion it also checks the distance to the
planetary caustic.

The CPU measures the size of the corrections using a uniform disk.
It divides the sum of their absolute magnitudes by
:math:`\max(1,|A_{\rm approx}|)`. The ratio must be at most 0.1%
and the geometry checks must pass. This ratio measures the size of
the correction, so it cannot bound the error in the approximation.
Both paths use the requested limb darkening for the final magnification.

* **Day 10.** At :math:`1+0.04i` the ratio is about 0.025%. The checks
  pass and the CPU returns :math:`A\simeq1.45` without tracing the limb.
* **Day −0.6.** At :math:`-0.06+0.04i` the ratio is about 6.7%.
  The CPU sets aside the estimate of 10.05 and continues below.

2. Trace the source limb
------------------------

The CPU samples 112 equally spaced phases :math:`\phi` around the
source limb. For each known source point, it solves for **both
image coordinates**. The blue point on the right edge of the star
has five images. Following each one as :math:`\phi` changes traces
an image outline.

.. math::

   \mathcal L(z)=w_c+\rho e^{i\phi}.

.. figure:: _static/finite_source_images.png
   :alt: The source disk lies just inside a caustic. One blue point on its rim maps to five blue points in the image plane. Open circles along the source rim and the long left arc show corresponding limb samples.
   :width: 100%

   The open circles show a subset of the sampled limb points and their
   images on the left arc. Both planes use the same brightness scale.
   The two smallest images are enlarged in the insets.

The roots at one phase serve as starting guesses at the next. The
CPU refines each candidate and checks how closely it maps back to
the given limb point. Here all five roots give physical images
throughout the turn.

After one turn the roots can come back in a different order. To join
the last phase to the first, the CPU pairs their roots to minimise
the sum of squared distances in the image plane. If the number of
images changes along the limb, the ends of the extra tracks help
locate :ref:`where the pair meets <finite-source-fold>`.

These local connections tell us how the outlines bend and where to
look for their limits. **The integral does not require a closed
outline for each image.** The lens equation tells us which parts of
each cut lie inside the images, even when :ref:`one ray crosses
several images <finite-source-segments>`.

3. Choose how to slice the images
---------------------------------

Fixing one image coordinate leaves **one real unknown**.
A vertical strip fixes :math:`x` and solves for heights :math:`y` that
map to the stellar limb. A ray fixes :math:`\theta` and solves for
radii :math:`r`.

.. figure:: _static/finite_source_slices.png
   :alt: A vertical line at fixed x and a ray at 200 degrees cut the same arc. Open circles delimit the part inside the image. Two dashed rays touch the ends of the arc.
   :width: 100%

   The solid segment between the circles lies inside the image.
   The dashed rays just graze the two ends of the arc. Image angles are
   measured counterclockwise from the positive real axis.

The CPU chooses **one coordinate system for all images at this epoch**.
Parallel strips work well for compact images. A long arc can turn
back on itself in :math:`x` or :math:`y`. A polar ray cuts across its
narrow dimension while varying :math:`\theta` sweeps along its length.

As the source phase advances around the limb, the images in this
example travel 6.46 times as far tangentially as they do radially.
The angular steps are also large enough for the
:ref:`coordinate selection rule <finite-source-chart>` to choose
polar rays. Very small angular steps favour Cartesian strips.

.. _locate-the-limits-of-each-image:

4. Find the integration limits
------------------------------

Which directions intersect an image? Along each of those directions,
which ranges of radius contain light?

Angular limits of the arc
~~~~~~~~~~~~~~~~~~~~~~~~~

The arc tips can fall between sampled limb points. Starting near
each tip, the solver finds the tangent ray where entry and exit
coincide. For the long left arc these angles are about
:math:`175.55^\circ` and :math:`225.88^\circ`.

The CPU collects the tangent angles of **all** images into one sorted
list. It also splits the range at quadrant boundaries and at any
fold crossings. The long arc straddles :math:`180^\circ`, so it
contributes to two angular intervals.

If a traced image point falls in an angular interval, the CPU keeps
that interval even if its central ray would miss a thin image.
For the remaining intervals, the CPU tests the central ray and
keeps the interval if the ray intersects an image.

Intersections on one ray
~~~~~~~~~~~~~~~~~~~~~~~~

Take :math:`\theta=200^\circ` **in the image plane**. This example
ray lies between two of the rays sampled in step 5. As :math:`r`
varies, the lens equation maps the ray to a path in the source plane.

.. math::

   w_\theta(r)=\mathcal L(r e^{i\theta})
     = r e^{i\theta} -
       \sum_{j=1}^N\frac{\epsilon_j}{r e^{-i\theta}-\bar z_j}.

During the limb trace the source phase :math:`\phi` was given. Here
the ray can meet the image of *any* limb point. Taking the squared
modulus of :math:`w_\theta(r)-w_c=\rho e^{i\phi}` eliminates
:math:`\phi` and gives one real equation for :math:`r`.

.. math::

   H_\theta(r)=|w_\theta(r)-w_c|^2-\rho^2=0.

Where :math:`H_\theta(r)<0` the ray maps inside the star. The
:math:`200^\circ` ray enters the arc at :math:`r_{\rm in}\simeq 1.044`
and leaves it at :math:`r_{\rm out}\simeq 1.091`.

.. _finite-source-segments:

When one ray crosses two images
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ray at :math:`\theta=0^\circ` passes through both small images
to the right of the origin. This direction is an interval boundary,
so we use it here as a test cut.

.. figure:: _static/finite_source_segments.png
   :alt: A horizontal ray crosses two images. Four blue circles mark the endpoints of two disjoint blue segments. The break in the horizontal axis omits most of the empty space between the images.
   :width: 100%

   The red circles come from the limb trace. The four blue circles
   mark roots of the boundary equation. Here :math:`x=r`. The axis
   break shortens the empty gap between the images.

Starting outside the images, ordinary crossings alternate between
entry and exit. The solver sorts the real roots on the **full line**
and pairs consecutive roots before clipping to :math:`r\geq0`. This
preserves any segment that straddles the origin. In this example,
clipping removes the left arc at negative radii and leaves two
segments on the positive ray,

.. math::

   [r_1,r_2]\simeq[0.42238,0.43499],\qquad
   [r_3,r_4]\simeq[1.12532,1.14443].

The CPU checks that each segment's midpoint maps inside the disk.
This helps reject spurious segments when roots nearly coincide.
The solver sums the light from both blue segments. It never needs
to decide which image each segment belongs to.

5. Integrate area and brightness
--------------------------------

Where the quadrature points go
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The **outer quadrature** chooses rays in each occupied angular
interval. The **inner quadrature** places 12 points inside each
illuminated segment. A ray crossing two segments therefore needs
24 brightness samples. Return now to the long left arc.

.. figure:: _static/finite_source_nodes.png
   :alt: Open circles trace the outline of the long left arc. A magnified patch shows five sampled rays, each with twelve filled blue points between the two boundaries.
   :width: 100%

   Open circles are images of sampled points on the stellar limb.
   Only a subset is shown on the left. The enlargement shows five
   actual rays. Their endpoints generally fall between the open
   circles. Each blue dot requires one evaluation of the lens map.

Along one cut
~~~~~~~~~~~~~

At each interior point the lens map gives the distance from the
source centre. For a linear limb-darkening coefficient :math:`u_1`
and central brightness :math:`I_c`, the surface brightness is

.. math::

   \frac{I(w)}{I_c}=(1-u_1)+u_1\mu(w), \qquad
   \mu(w)=\sqrt{1-\frac{|w-w_c|^2}{\rho^2}}.

.. figure:: _static/finite_source_fixed_ray.png
   :alt: Two panels share the radial axis of the 200-degree cut. Where the mapped distance falls below one source radius in the upper panel, the lower panel shows the stellar brightness and the interior samples used to integrate it.
   :width: 510px

   The open circles mark the crossings where
   :math:`d(r)=|w_\theta(r)-w_c|=\rho`. At both radii the lower panel
   shows the limb brightness, :math:`I_c/2`. The filled circles mark the
   12 nodes the rule would use on this cut.

Two rays separated by :math:`d\theta` are a distance :math:`r\,d\theta`
apart at radius :math:`r`. The CPU therefore accumulates two quantities
per radian for each segment.

.. math::

   \begin{aligned}
   \text{Area}\qquad
   &\int_{r_{\rm in}}^{r_{\rm out}} r\,dr
       = \tfrac12 (r_{\rm out}^2-r_{\rm in}^2),\\[4pt]
   \text{Weighted area}\qquad
   &\int_{r_{\rm in}}^{r_{\rm out}} \mu(w_\theta(r))\,r\,dr .
   \end{aligned}

The endpoints give the area exactly. Only the second integral needs
the 12 samples. Their spacing narrows near the limb, where :math:`\mu`
approaches zero like the square root of the distance to an ordinary
crossing. A Gauss–Jacobi rule accounts for this square-root behaviour
at both ends. The CPU uses 12 points because eight can undersample
the brightness profile of a thin image.

At :math:`200^\circ` the two contributions
are about 0.0500 and 0.0390 per radian. For :math:`u_1=0.5` they have
equal weight, giving a flux per radian of 0.0445 in units of :math:`I_c`.

Across cuts
~~~~~~~~~~~

Now vary :math:`\theta`. The entry and exit radii move along the arc,
changing the flux per radian. Integrating over angle and including
every illuminated segment :math:`k` gives the total lensed flux.

.. math::

   F_{\rm images}=\int_0^{2\pi}
     \left[\sum_k\int_{r_{k,\rm in}}^{r_{k,\rm out}}
        I(\mathcal L(r e^{i\theta}))\,r\,dr\right]d\theta.

.. figure:: _static/finite_source_arc.png
   :alt: As angle varies, the arc's entry and exit radii meet at its two ends. The shaded area under the limb-darkened flux per radian is the light from this arc. Ticks mark angles sampled by the integrator.
   :width: 100%

   The dotted line picks out the same :math:`200^\circ` cut in both
   panels. The dashed curve is the area per radian. The solid curve
   gives the flux per radian for :math:`u_1=0.5` and :math:`I_c=1`.
   The shaded area under it, integrated in radians, is the flux from
   this arc.

The ticks mark the sampled rays. A sine-squared change of variable
places more rays near the ends of each interval, where the length
of a cut can change rapidly.

For Cartesian cuts, the same procedure chooses strip positions
along one axis and integrates along the perpendicular direction.
For a vertical strip, the area element is :math:`dy\,dx`.

When to add rays
~~~~~~~~~~~~~~~~

In the transformed coordinate, the CPU divides each occupied interval
into two halves called *panels*. On each panel it compares a five-point
Gauss integral with a coarser estimate from three of the same samples.
It adds the absolute differences for area and weighted area to decide
which panel to refine first.

.. figure:: _static/finite_source_refinement.svg
   :alt: Five Gauss points are retained when six new points form an eleven-point Kronrod rule. If the same panel still needs refinement it is replaced by two new five-point panels.
   :width: 100%

   The six diamonds show the new rays. The dashed lines show which
   samples the eleven-point rule reuses.

The panel with the largest discrepancy gets six more rays. The CPU
compares the resulting eleven-point Kronrod estimate with the original
five-point estimate. If the same panel is selected again, the CPU
splits it in half and starts each half with five new samples. Refinement
ends when both integrals pass the :ref:`convergence checks <finite-source-stopping>`
or the remaining budget cannot cover another refinement.

In the plot above, the left arc spans two intervals. All four panels
reached eleven points, giving **44 rays across the arc**. Across all
five images, ten occupied intervals required 100 initial rays.
Fourteen panels needed six more rays each, for **184 rays in total**.
No panel needed a further split. The 112 limb samples in step 2 served
only to locate the images.

6. Normalize the flux
---------------------

Summing over all images gives the total image area
:math:`M_0=\int_\Omega d^2z` and the limb-darkening moment
:math:`M_1=\int_\Omega\mu(\mathcal L(z))\,d^2z`. The same two
integrals apply at any :math:`u_1` for this lens and source disk.
Changing :math:`u_1` alone leaves the CPU quadrature points unchanged.
The unlensed star has mean brightness :math:`I_c(1-u_1/3)`, so its
magnification is

.. math::

   A(u_1)=\frac{(1-u_1)M_0+u_1M_1}{\pi\rho^2(1-u_1/3)}.

For our example, :math:`M_0=0.08024` and :math:`M_1=0.05244`.
With :math:`u_1=0.5` and :math:`I_c=1`, the five images give a flux
of :math:`0.06634`, about two fifths of it from the left arc.
Dividing by the unlensed flux :math:`0.006545` gives
**a magnification of 10.14** at day −0.6.

.. _reproduce-the-binary-example:

Reproduce both epochs
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import jax
   jax.config.update("jax_enable_x64", True)

   import jax.numpy as jnp
   import microjax as mj

   # t0, tE, u0, q, s, alpha, rho
   parameters = jnp.array([0.0, 10.0, 0.04, 0.3, 1.0, 0.0, 0.05])
   times = jnp.array([-0.6, 10.0])
   lightcurve = mj.make_binary_lightcurve(return_info=True)
   result = lightcurve(parameters, times, u1=0.5)
   print(result.magnification)  # [10.13621968  1.44960321]
   print(result.status)         # [0 0]

The CPU evaluates the approximation for the whole array, integrates
only the positions that need it, then puts the results back in time
array order. A nonzero :ref:`status <cpu-status>` flags an estimate
to inspect. A zero status gives neither an error bound nor a record
of which branch ran. To compare with photometry, use
:math:`F(t)=F_s A(t)+F_b` as in :doc:`usage`.

.. _when-the-limb-crosses-a-fold:
.. _finite-source-fold:

Splitting the angular integral at a fold
----------------------------------------

For a separate test, move the star to :math:`w_c=-0.172-0.0528i`.
Only a sliver of the disk lies inside the caustic. As the limb crosses
the fold at A and B, the image count changes from three to five and
back to three.

.. figure:: _static/finite_source_fold.png
   :alt: Open circles mark source-limb samples with five images between caustic crossings A and B. On the plot of image radius against ray angle, the corresponding critical points are on the outline of the extra pair. Vertical dotted lines pass through the shaded images at those angles.
   :width: 100%

   Open circles mark a subset of the limb points with five images. Each
   dotted line on the right represents a ray through the critical
   point corresponding to A or B.

.. _finite-source-tracks:

Each column below shows the five roots of the binary lens
polynomial at one phase :math:`\phi_j=2\pi j/112`. Reading down
a column gives the physical image count. Reading across a row
shows how the solver follows one root around the limb.

.. figure:: _static/finite_source_tracks.png
   :alt: Five rows of polynomial roots at successive source limb samples. Three rows stay physical throughout. The other two are physical only at samples 7 through 19. Lines stop on all five rows when the image count changes.
   :width: 100%

   A short stretch of the 112 samples, numbered from zero. The limb
   crosses the caustic between samples 6 and 7 at A, then between
   19 and 20 at B. All five roots are physical at samples 7 to 19.

The CPU measures motion only between physical neighbours with
the same image count at both phases. The gaps in the top three
rows mark the two steps excluded from this measurement. Those
three images persist across the fold.

The extra images meet on the critical curve. Starting from the ends
of their tracks, the CPU refines each meeting point :math:`z_f` by
solving two equations together.

.. math::

   \det D\mathcal L(z_f)=0,\qquad |\mathcal L(z_f)-w_c|=\rho.

In the radius–angle plot, the two dotted rays pass through the
meeting points. Their angles :math:`\arg z_f` split the angular
integral **inside** the limits set by the tangent rays.
The CPU integrates the narrow pieces beyond A and B separately. Both
images contribute positive flux. Including the three persistent images
gives **a magnification of 6.25**. To try this point directly, supply
its complex coordinate instead of constructing a new trajectory.

.. code-block:: python

   w = jnp.array([-0.172 - 0.0528j])
   A = mj.mag_binary(w, rho=0.05, s=1.0, q=0.3, u1=0.5)
   print(A)  # [6.24844557]

.. _finite-source-gpu:

CPU and GPU quadrature
----------------------

The extra 0.1% check in step 1 applies only on the CPU, so the two
backends can select different times for full integration. When both
use polar coordinates, their cuts run in different directions.
The CPU example fixes
:math:`\theta` and solves for radii. The GPU fixes :math:`r` and solves
for the angles where each ring enters or leaves an image.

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

The GPU concentrates points near the ends of both radial intervals
and angular arcs. The number of intervals depends on the geometry,
but the order of each rule is fixed. The public GPU functions do not
retry a panel when the embedded error estimate is large.

The :ref:`GPU setting <gpu-configuration>` ``n_limb`` controls the
**boundary trace**. A binary uses ``2 * n_limb - 1`` samples and a
triple uses ``n_limb``. Both counts include the repeated endpoint.
Increasing this setting can move integration limits without increasing
the number of points per interval.

Numerical details
-----------------

**Tracking the roots.** In ``support.py``, ``_trace_images`` solves
a complex polynomial of degree five for a binary or ten for a triple
at each source phase. The binary solver keeps the three roots with
the smallest lens-equation residuals and any others within tolerance.
The triple solver also checks for duplicate roots. A row in the
result tracks a polynomial root. Its physical status can change.
The matching in ``tracked_limb_neighbors`` applies only at the join
between the last and first phases.

.. _finite-source-chart:

**Choice of cuts.** In ``one_shot.py``, ``_select_chart`` uses only
steps between physical neighbours with unchanged image count, as
shown in the :ref:`root tracks <finite-source-tracks>`. For each
step, :math:`\bar r` is the mean radius of its endpoints, measured
from the binary centre of mass. With :math:`\Delta\phi=2\pi/112`,
the two quantities used to assess polar cuts are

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

**From a cut to a polynomial.** In ``line_roots.py`` both lens systems
use the same construction. Write :math:`z(\ell)=z_0+\ell\,v` with signed distance
:math:`\ell` along the line. A vertical cut has :math:`v=i` and a
polar cut has :math:`v=e^{i\theta}`.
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

**Integration limits.** At a tangent, :math:`H_\theta=0` and
:math:`\partial H_\theta/\partial r=0`. At a fold, ``support_events.py``
uses changes in image count to locate the extra pair. It also checks
rejected roots for pairs that appear and disappear between limb samples.

**Node placement.** In ``projection_moments.py``, ``integrate_segments``
uses the midpoint :math:`m` and half-width :math:`h` of each illuminated
segment. For :math:`k=1,\ldots,12` the nodes and effective weights for
integrating :math:`\mu` directly are

.. math::

   \gamma_k=\frac{k\pi}{13},\qquad
   \ell_k=m+h\cos\gamma_k,\qquad
   W_k=\frac{\pi h}{13}\sin\gamma_k.

For the polar cut in step 5, :math:`\ell_k=r_k`. The weighted area
per radian is the sum over the blue dots on one segment,

.. math::

   \int_{r_{\rm in}}^{r_{\rm out}}\mu(w_\theta(r))\,r\,dr
   \;\simeq\;\sum_{k=1}^{12} W_k\,r_k\,\mu(w_\theta(r_k)).

For a Cartesian strip, omit the radial factor :math:`r_k`.
Across cuts, ``integrate_adaptive_moments`` maps the unit interval to
each occupied interval :math:`[a,b]` by
:math:`x=a+(b-a)\sin^2(\pi u/2)`. It subdivides in :math:`u` and
includes :math:`dx/du` in the weights. This puts more cuts near the
ends where two crossings can merge.

.. _finite-source-stopping:

**Stopping rule.** For each moment, sum the absolute panel discrepancies
and compare with :math:`10^{-4}` times the absolute integrated moment.
Both moments must pass twice in succession with no invalid roots.
The CPU also stops when no further refinement fits the shared budget
of :math:`84\,N_{\rm intervals}` cuts, where :math:`N_{\rm intervals}`
counts occupied intervals. Reaching the budget alone sets no status
flag. Derivatives require a separate accuracy check. See
:doc:`benchmarks` for measured errors.

**Derivatives of the crossings.** As a model parameter :math:`p` changes,
the entry and exit coordinates move. Each satisfies
:math:`H(\ell,p)=|\mathcal L(z(\ell))-w_c|^2-\rho^2=0`. For a simple crossing,
``real_crossings`` in ``line_roots.py`` differentiates this equation
implicitly.

.. math::

   \frac{d\ell}{dp}=-\frac{\partial H/\partial p}{\partial H/\partial \ell}.

At a tangency the denominator vanishes as the roots merge. The
CPU differentiates through the selected cuts and panels. A small
change in a parameter can change that selection, so check derivatives
near a caustic against an independent calculation. See :doc:`autodiff`
for a light-curve example.
