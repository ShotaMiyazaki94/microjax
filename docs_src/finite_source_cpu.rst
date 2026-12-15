.. _how-the-cpu-computes-finite-source-magnification:

Finite-source magnification on the CPU
======================================

At each epoch, microJAX estimates the magnification :math:`A(t)` from
a multipole expansion about the source centre. If the correction is
too large or a caustic is nearby, the solver integrates the surface
brightness over the images.

.. figure:: _static/finite_source_flow.svg
   :alt: If the multipole checks pass, return the approximate magnification. Otherwise find both image coordinates for each sampled limb point. Choose Cartesian or polar cuts and solve for one real coordinate along each cut to find its boundary crossings. Integrate the light along and across the cuts and divide by the unlensed flux.
   :width: 550px

   Both binary and triple lenses follow these steps. The
   :doc:`implementation details <finite_source_implementation>` give
   the numerical tests and quadrature rules.

.. _from-an-observation-time-to-a-source-disk:

Binary lens and source trajectory
---------------------------------

Consider a static binary with separation :math:`s=1` and mass ratio
:math:`q=0.3`. The star has radius :math:`\rho=0.05` and linear
limb-darkening coefficient :math:`u_1=0.5`. Its centre moves parallel
to the binary axis (:math:`\alpha=0`),

.. math::

   w_c(t) = \frac{t-t_0}{t_E} + i u_0.

Here :math:`t_0=0`, :math:`t_E=10` days and :math:`u_0=0.04`.
The :ref:`example code <reproduce-the-binary-example>` evaluates this
:doc:`trajectory <coordinates>` at two epochs. The solver uses the
multipole approximation on day 10 and image-plane integration on
day −0.6.

The lens equation and the flux ratio
------------------------------------

An image position :math:`z=x+iy` maps to a source position :math:`w`
through the lens equation

.. math::

   w=\mathcal L(z)=z-\sum_{j=1}^{N}\frac{\epsilon_j}{\bar z-\bar z_j}.

Here :math:`z_j` and :math:`\epsilon_j` are the position and mass
fraction of lens :math:`j` among :math:`N` lenses. The bar denotes
complex conjugation. Positions are measured
from the centre of mass of the first two lenses in units of the
Einstein radius of the total mass.

For a point source, summing over the physical images gives
:math:`A_{\rm ps}(w)=\sum_i 1/|\det D\mathcal L(z_i)|`.
Let :math:`S` be the source disk and :math:`\Omega` the union of its
images. For surface brightness :math:`I(w)`, the unlensed flux is
:math:`F_{\rm source}=\int_S I(w)\,d^2w`. Conservation of surface
brightness gives

.. math::

   \begin{aligned}
   A &= \frac{\displaystyle\int_S A_{\rm ps}(w)\,I(w)\,d^2w}{F_{\rm source}}
        && \text{(source plane)} \\[4pt]
     &= \frac{\displaystyle\int_\Omega I(\mathcal L(z))\,d^2z}{F_{\rm source}}
        && \text{(image plane)} .
   \end{aligned}

The solver uses the second expression. The image area already
accounts for the local magnification. Images of either parity
contribute positive flux.

1. Test the multipole approximation
-----------------------------------

Derivatives of the lens map at the images of the source centre
:math:`w_c` give the quadrupole (:math:`\rho^2`) and hexadecapole
(:math:`\rho^4`) corrections to :math:`A_{\rm ps}(w_c)`. Even when
these corrections are small, part of the source can cross a caustic
and produce two additional images.

The solver checks both the :ref:`relative correction and proximity
to caustics <cpu-multipole-test>`. The checks assume a uniform disk.
The magnifications below include limb darkening (:math:`u_1=0.5`).

* **Day 10.** At :math:`w_c=1+0.04i` the correction is about 0.025%.
  The multipole estimate :math:`A\simeq1.45` passes both checks.
* **Day −0.6.** At :math:`w_c=-0.06+0.04i` the correction is about
  6.7%, above the 0.1% threshold. The solver rejects the multipole
  estimate of 10.05. Steps 2–6 give :math:`A\simeq10.14` by
  image-plane integration.

2. Trace the source limb
------------------------

For the source on day −0.6, the solver samples 112 equally spaced
angles :math:`\phi` around the source limb. At each angle it solves
for the image positions :math:`z=x+iy` that satisfy

.. math::

   \mathcal L(z)=w_c+\rho e^{i\phi}.

.. figure:: _static/finite_source_images.png
   :alt: The source disk lies just inside a caustic. One blue point on its rim maps to five blue points in the image plane. Open circles along the source rim and the long left arc show corresponding limb samples.
   :width: 100%

   The blue point on the limb has five images. Open circles show
   selected limb points and their images on the left arc. The insets
   enlarge the two smallest images.

To :ref:`track the roots <cpu-limb-trace>`, the solver uses the roots
at one limb angle as initial values for the next. Physical roots map
back to the sampled limb point. In this example, each limb point has
five images. A change in image count helps locate
:ref:`fold crossings <finite-source-fold>`.

.. _choose-how-to-slice-the-images:

3. Select the integration coordinates
-------------------------------------

The solver uses the sampled image positions to choose between
parallel lines and radial rays. On each cut it finds the segments
that lie inside the images.

* **Cartesian cut (left).** At fixed :math:`x`, solve for the
  values of :math:`y` that map to the source limb.
* **Polar cut (right).** At fixed image-plane angle :math:`\theta`,
  solve for the radii :math:`r` that map to the limb.

.. figure:: _static/finite_source_slices.png
   :alt: A vertical line at fixed x and a ray at 200 degrees cut the same arc. Open circles delimit the part inside the image. Two dashed rays touch the ends of the arc.
   :width: 100%

   The blue segments lie inside the same image. The dashed rays
   are tangent to the ends of the arc. The ray angle :math:`\theta`
   is measured counterclockwise from the positive real axis.

.. _finite-source-chart:

The solver uses :ref:`one coordinate system <cpu-coordinate-rule>`
for all images at a given epoch. Cartesian strips are suitable for
compact images. Here the total tangential displacement along the
sampled image boundaries is 6.46 times the radial displacement.
The solver selects polar rays, which cross the width of the arc.

.. _locate-the-limits-of-each-image:

4. Find the integration limits
------------------------------

The solver estimates the angular limits of each arc from the
112 limb samples in step 2. After refinement, the
:ref:`outer quadrature <cpu-quadrature-panels>` selects the ray
angles :math:`\theta` within each interval.

.. _cpu-angular-limits:

Angular limits of the arc
~~~~~~~~~~~~~~~~~~~~~~~~~

As the source limb angle :math:`\phi` increases, the solver looks
for local minima and maxima of :math:`\theta=\arg z` along each
image track. The tips of the left arc lie between successive limb
samples. At each tip a ray from the origin is tangent to the image
boundary.

On a ray at angle :math:`\theta`, the lens equation gives

.. math::

   w_\theta(r)=\mathcal L(r e^{i\theta})
     = r e^{i\theta} -
       \sum_{j=1}^N\frac{\epsilon_j}{r e^{-i\theta}-\bar z_j}.

At a boundary crossing, :math:`w_\theta(r)-w_c=\rho e^{i\phi}`.
Taking the squared modulus eliminates the unknown :math:`\phi`.
The boundary is therefore given by

.. math::

   H(r,\theta) = |w_\theta(r)-w_c|^2-\rho^2 = 0.

On a tangent ray the entry and exit radii coincide, giving a double
root in :math:`r`. Starting from the sampled image position at each
candidate extremum, the solver uses
:ref:`Newton's method <cpu-polar-tangencies>` to solve the two
equations for :math:`r` and :math:`\theta`,

.. math::

   H(r,\theta)=0, \qquad \frac{\partial H}{\partial r}(r,\theta)=0.

.. list-table:: Angular limits of the left arc on day −0.6
   :header-rows: 1

   * - Limit
     - From the limb samples
     - After Newton refinement
   * - Minimum
     - :math:`175.5557^\circ`
     - :math:`175.5528^\circ`
   * - Maximum
     - :math:`225.8821^\circ`
     - :math:`225.8833^\circ`

The solver divides the angular range at the tangent rays of all
images and at the quadrant boundaries. The left arc therefore spans
two intervals separated at :math:`180^\circ`. At a
:ref:`fold crossing <finite-source-fold>`, the ray through the
intersection of the image boundary and the critical curve gives
an additional division.

An interval contributes if it contains a sampled image point or
if its central ray intersects an image.

.. _cpu-fixed-angle:

Intersections on one ray
~~~~~~~~~~~~~~~~~~~~~~~~

At fixed :math:`\theta`, the :ref:`real roots <cpu-boundary-roots>`
of :math:`H(r,\theta)=0` give the boundary crossings along the ray.
The solver pairs these crossings and integrates over the segments
where :math:`H(r,\theta)<0`. Since each ray gives its own radial
limits, the solver can sum the flux without matching segments on
adjacent rays or joining the image tracks into closed contours.

The example ray at :math:`\theta=200^\circ` lies between two
quadrature rays. It enters the arc at :math:`r_{\rm in}\simeq 1.044`
and leaves it at :math:`r_{\rm out}\simeq 1.091`.

.. _finite-source-segments:
.. _when-one-ray-crosses-two-images:

Intersections with two images
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ray at :math:`\theta=0^\circ` passes through both small images
to the right of the origin. This ray lies on an interval boundary
and is used here as a test cut.

.. figure:: _static/finite_source_segments.png
   :alt: A horizontal ray crosses two images. Four blue circles mark the endpoints of two disjoint blue segments. The break in the horizontal axis omits most of the empty space between the images.
   :width: 100%

   The red circles come from the limb trace. The four blue circles
   mark roots of the boundary equation. Here :math:`x=r`. The axis
   break shortens the empty gap between the images.

Moving outwards, the ray alternately enters and leaves an image.
Pairing consecutive crossings gives two illuminated segments,

.. math::

   [r_1,r_2]\simeq[0.42238,0.43499],\qquad
   [r_3,r_4]\simeq[1.12532,1.14443].

The solver sums the fluxes of the two segments without assigning
them to individual images.

5. Integrate area and brightness
--------------------------------

.. _cpu-brightness-samples:
.. _where-the-quadrature-points-go:

Quadrature points
~~~~~~~~~~~~~~~~~

The outer integral over :math:`\theta` samples rays in each occupied
angular interval. Along each ray, the inner integral over :math:`r`
uses 12 points per illuminated segment, or 24 points for a ray
crossing two segments.

.. figure:: _static/finite_source_nodes.png
   :alt: Open circles trace the outline of the long left arc. A magnified patch shows five sampled rays, each with twelve filled blue points between the two boundaries.
   :width: 100%

   The five rays intersect the boundary of the left arc between
   traced limb points (open circles). Blue dots indicate the points
   mapped to the source plane for the brightness calculation.

Along one cut
~~~~~~~~~~~~~

For central brightness :math:`I_c` and linear limb darkening, the
brightness depends on distance from the source centre,

.. math::

   \frac{I(w)}{I_c}=(1-u_1)+u_1\mu(w), \qquad
   \mu(w)=\sqrt{1-\frac{|w-w_c|^2}{\rho^2}}.

.. figure:: _static/finite_source_fixed_ray.png
   :alt: Two panels share the radial axis of the 200-degree cut. Where the mapped distance falls below one source radius in the upper panel, the lower panel shows the stellar brightness and the interior samples used to integrate it.
   :width: 510px

   At both crossings on the :math:`200^\circ` ray, the distance
   :math:`d(r)=|w_\theta(r)-w_c|` equals :math:`\rho`. The brightness
   falls to :math:`I_c/2` there. Filled circles show the 12 nodes.

In polar coordinates the area element is :math:`r\,dr\,d\theta`.
The two terms in the limb-darkening law give two integrals per
radian for each segment,

.. math::

   \begin{aligned}
   \text{Area}\qquad
   &\int_{r_{\rm in}}^{r_{\rm out}} r\,dr
       = \tfrac12 (r_{\rm out}^2-r_{\rm in}^2),\\[4pt]
   \text{Weighted area}\qquad
   &\int_{r_{\rm in}}^{r_{\rm out}} \mu(w_\theta(r))\,r\,dr .
   \end{aligned}

The endpoints give the area exactly. For the weighted area,
:ref:`Gauss–Jacobi nodes <cpu-quadrature-nodes>` cluster near the
limb, where :math:`\mu` falls to zero like the square root of the
distance to the crossing.

At :math:`200^\circ` the two integrals give 0.0500 and 0.0390 per
radian. With :math:`u_1=0.5` they have equal weight, giving a flux
of :math:`0.0445\,I_c` per radian.

Across cuts
~~~~~~~~~~~

The entry and exit radii depend on :math:`\theta`. Integrating over
angle and summing over all illuminated segments :math:`k` gives the
total lensed flux.

.. math::

   F_{\rm images}=\int_0^{2\pi}
     \left[\sum_k\int_{r_{k,\rm in}}^{r_{k,\rm out}}
        I(\mathcal L(r e^{i\theta}))\,r\,dr\right]d\theta.

.. figure:: _static/finite_source_arc.png
   :alt: As angle varies, the arc's entry and exit radii meet at its two ends. The shaded area under the limb-darkened flux per radian is the light from this arc. Ticks mark angles sampled by the integrator.
   :width: 100%

   The dotted line marks the example cut at :math:`200^\circ`.
   The nearest quadrature rays are at :math:`198.54^\circ` and
   :math:`201.25^\circ` (blue ticks). The dashed curve gives area
   per radian and the solid curve gives flux per radian
   for :math:`u_1=0.5` and :math:`I_c=1`. The shaded area, integrated
   in radians, is the light from the left arc.

The ticks mark sampled rays. They cluster near the ends of each
interval, where the length of a cut can change rapidly. For vertical
Cartesian strips, the area element is :math:`dy\,dx`.

.. _when-to-add-rays:

Adaptive refinement
~~~~~~~~~~~~~~~~~~~

Each occupied interval is divided into two panels. On each panel,
the solver compares a five-point Gauss estimate with a three-point
estimate for both the area and the weighted area. It refines the
panel with the largest sum of absolute differences.

.. figure:: _static/finite_source_refinement.svg
   :alt: Five Gauss points are retained when six new points form an eleven-point Kronrod rule. If the same panel still needs refinement it is replaced by two new five-point panels.
   :width: 100%

   Adding six rays (diamonds) gives an eleven-point Kronrod rule.
   Further refinement splits the panel into two halves with five
   points each.

.. _finite-source-stopping:

Refinement stops when both integrals pass the
:ref:`convergence checks <cpu-convergence>` or no panel can be
refined within the limit on the number of cuts.

On day −0.6 the left arc required 44 rays (11 points on each of four
panels). The :ref:`adaptive integral <cpu-quadrature-panels>` used 184
rays in total for the five images. The 112 limb samples in step 2
determine the image geometry and are excluded from this count.

.. _cpu-image-moments:

6. Normalize the flux
---------------------

Integrating the area and weighted area from step 5 over all angles
gives the two image moments
:math:`M_0=\int_\Omega d^2z` and
:math:`M_1=\int_\Omega\mu(\mathcal L(z))\,d^2z`.
Both moments and the quadrature points are independent of :math:`u_1`.

The unlensed flux is :math:`\pi\rho^2 I_c(1-u_1/3)`. Dividing the
lensed flux by this value gives

.. math::

   A(u_1)=\frac{(1-u_1)M_0+u_1M_1}{\pi\rho^2(1-u_1/3)}.

At day −0.6, :math:`M_0=0.08024` and :math:`M_1=0.05244`.
With :math:`u_1=0.5` and :math:`I_c=1`, the five images give a flux
of :math:`0.06634`, about two fifths of it from the left arc.
Dividing by the unlensed flux :math:`0.006545` gives
:math:`A\simeq10.14`.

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

The first value is the image-plane integral on day −0.6 and the
second is the multipole estimate on day 10, in the order of ``times``.
A nonzero :ref:`status <cpu-status>` flags a potential numerical
problem. To compare with photometry, use :math:`F(t)=F_s A(t)+F_b`
as in :doc:`usage`.

.. _when-the-limb-crosses-a-fold:
.. _finite-source-fold:

Splitting the angular integral at a fold
----------------------------------------

For the same binary and source radius, consider a different source
position, :math:`w_c=-0.172-0.0528i`. A small part of the disk lies
inside the caustic. As :math:`\phi` increases, the limb crosses the
fold at A and B. The image count changes from three to five at A
and back to three at B.

.. figure:: _static/finite_source_fold.png
   :alt: Open circles mark source-limb samples with five images between caustic crossings A and B. On the plot of image radius against ray angle, the corresponding critical points are on the outline of the extra pair. Vertical dotted lines pass through the shaded images at those angles.
   :width: 100%

   Open circles mark a subset of the limb points with five images. Each
   dotted line on the right represents a ray through the critical
   point corresponding to A or B.

.. _finite-source-tracks:

Each column below shows the five polynomial roots at one limb
angle :math:`\phi_j=2\pi j/112`. Each row tracks one root around
the limb.

.. figure:: _static/finite_source_tracks.png
   :alt: Five rows of polynomial roots at successive source limb samples. Three rows stay physical throughout. The other two are physical only at samples 7 through 19. Lines stop on all five rows when the image count changes.
   :width: 100%

   The extra pair exists for :math:`j=7,\ldots,19`, counting from zero.
   The :ref:`coordinate selection <cpu-coordinate-rule>` excludes
   steps across A and B when measuring image displacements, even
   for the three persistent images.

The ends of the extra tracks give starting guesses for the points
:math:`z_f` where the images meet. Each lies on the critical curve
and maps to the stellar limb,

.. math::

   \det D\mathcal L(z_f)=0,\qquad |\mathcal L(z_f)-w_c|=\rho.

The rays through these points subdivide the angular interval between
the tangent rays. The CPU integrates the narrow intervals beyond A
and B separately. Including the three persistent images gives
:math:`A\simeq6.25`.

.. code-block:: python

   w = jnp.array([-0.172 - 0.0528j])
   A = mj.mag_binary(w, rho=0.05, s=1.0, q=0.3, u1=0.5)
   print(A)  # [6.24844557]

.. _numerical-details:
.. _finite-source-gpu:

CPU and GPU quadrature
----------------------

The CPU's polar rays hold :math:`\theta` fixed and integrate along
:math:`r`. The GPU holds :math:`r` fixed and integrates along circular
arcs. Its :ref:`quadrature orders <cpu-gpu-rules>` are fixed for each
lens model.
