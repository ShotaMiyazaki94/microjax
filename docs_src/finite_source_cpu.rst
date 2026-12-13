How the CPU computes finite-source magnification
================================================

At each observation time the CPU estimates the magnification
:math:`A(t)` from the images of the star's centre. If that estimate
fails the checks in step 1, it integrates the light across all the images.

.. figure:: _static/finite_source_flow.svg
   :alt: If the multipole checks pass, return the approximate magnification. Otherwise find both image coordinates for each sampled limb point. Choose Cartesian or polar cuts and solve for one real coordinate along each cut to find its boundary crossings. Integrate the light along and across the cuts and divide by the unlensed flux.
   :width: 550px

   Both binary and triple lenses follow these steps. The
   :doc:`implementation details <finite_source_implementation>` give
   the numerical tests and quadrature rules.

From an observation time to a source disk
-----------------------------------------

Consider a static binary with separation :math:`s=1` and mass ratio
:math:`q=0.3`. The star has radius :math:`\rho=0.05` and linear
limb-darkening coefficient :math:`u_1=0.5`. Its centre moves parallel
to the binary axis (:math:`\alpha=0`),

.. math::

   w_c(t) = \frac{t-t_0}{t_E} + i u_0.

Here :math:`t_0=0`, :math:`t_E=10` days and :math:`u_0=0.04`.
Two times along this :doc:`trajectory <coordinates>` illustrate
the two paths through the flowchart.

The lens equation and the flux ratio
------------------------------------

An image position :math:`z=x+iy` maps to a source position :math:`w`
through the lens equation

.. math::

   w=\mathcal L(z)=z-\sum_{j=1}^{N}\frac{\epsilon_j}{\bar z-\bar z_j}.

Here :math:`z_j` and :math:`\epsilon_j` are lens positions and mass
fractions. The bar denotes complex conjugation. Positions are measured
from the centre of mass of the first two lenses in units of the
Einstein radius of the total mass.

For a point source, summing over the physical images gives
:math:`A_{\rm ps}(w)=\sum_i 1/|\det D\mathcal L(z_i)|`.
For a disk :math:`S` of surface brightness :math:`I(w)`, the unlensed
flux is :math:`F_{\rm source}=\int_S I(w)\,d^2w`. Conservation of
surface brightness gives two equivalent expressions for magnification,

.. math::

   \begin{aligned}
   A &= \frac{\displaystyle\int_S A_{\rm ps}(w)\,I(w)\,d^2w}{F_{\rm source}}
        && \text{(source plane)} \\[4pt]
     &= \frac{\displaystyle\int_\Omega I(\mathcal L(z))\,d^2z}{F_{\rm source}}
        && \text{(image plane)} .
   \end{aligned}

The CPU integrates over the images :math:`\Omega`. Their area already
accounts for the stretching, so no further magnification factor is
needed. Images of either parity contribute positive flux.

1. Test the multipole approximation
-----------------------------------

The CPU solves the lens equation at :math:`w_c`. Derivatives of the
lens map at the resulting images give the quadrupole and hexadecapole
corrections to :math:`A_{\rm ps}`, of orders :math:`\rho^2` and
:math:`\rho^4`. Even when the corrections are small, a pair of images
can appear near the limb. The CPU therefore checks the correction
size and :ref:`proximity to caustics <cpu-multipole-test>`.

* **Day 10.** At :math:`w_c=1+0.04i` the correction is about 0.025%.
  The checks pass and the CPU returns :math:`A\simeq1.45`.
* **Day −0.6.** At :math:`w_c=-0.06+0.04i` the correction is about
  6.7%, well above the 0.1% threshold. The CPU sets aside the estimate
  of 10.05 and integrates the images shown below.

2. Trace the source limb
------------------------

At 112 equally spaced phases :math:`\phi` around the source limb,
the CPU solves for **both image coordinates** :math:`x` and :math:`y`
in the lens equation

.. math::

   \mathcal L(z)=w_c+\rho e^{i\phi}.

.. figure:: _static/finite_source_images.png
   :alt: The source disk lies just inside a caustic. One blue point on its rim maps to five blue points in the image plane. Open circles along the source rim and the long left arc show corresponding limb samples.
   :width: 100%

   The blue point on the limb has five images. Open circles show
   selected limb points and their images on the left arc. The insets
   enlarge the two smallest images.

The CPU :ref:`tracks the roots <cpu-limb-trace>` by using each
phase's solutions as starting guesses for the next. It checks which
roots map back to the given limb point. Here all five images
persist for a full turn. If the count changes, the extra
tracks help locate :ref:`where the images meet <finite-source-fold>`.

The trace guides the choice of cuts and their limits. The solver
can find the illuminated segments on each cut **without constructing
a closed outline for each image**.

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

.. _finite-source-chart:

The CPU chooses :ref:`one coordinate system <cpu-coordinate-rule>` for
all images at this epoch. Parallel strips work well for compact images.
Here the limb images travel about six times as far tangentially as
radially, favouring polar rays. Each ray crosses the narrow width of
the arc while :math:`\theta` sweeps along its length.

.. _locate-the-limits-of-each-image:

4. Find the integration limits
------------------------------

Angular limits of the arc
~~~~~~~~~~~~~~~~~~~~~~~~~

The tips of the left arc fall between sampled limb points. Near each
tip, the solver finds the tangent ray where entry and exit coincide,
at :math:`175.55^\circ` and :math:`225.88^\circ`.

The CPU splits the angular range at tangent rays from all images,
quadrant boundaries and fold crossings. The left arc straddles
:math:`180^\circ`, so it spans two intervals. The CPU keeps an
interval if it contains a traced image point or if its central ray
cuts through an image.

.. _cpu-fixed-angle:

Intersections on one ray
~~~~~~~~~~~~~~~~~~~~~~~~

Take the :math:`200^\circ` ray in the figure, between two of the
rays sampled in step 5. Fixing :math:`\theta` in the image plane
gives a path through the source plane,

.. math::

   w_\theta(r)=\mathcal L(r e^{i\theta})
     = r e^{i\theta} -
       \sum_{j=1}^N\frac{\epsilon_j}{r e^{-i\theta}-\bar z_j}.

In step 2 we knew the source phase :math:`\phi`. This ray can meet
the image of *any* limb point. Taking the squared modulus of
:math:`w_\theta(r)-w_c=\rho e^{i\phi}` eliminates :math:`\phi`,
leaving :ref:`one real equation <cpu-boundary-roots>` for :math:`r`,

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

Moving outwards, the ray alternately enters and leaves an image.
Pairing consecutive crossings gives two illuminated segments,

.. math::

   [r_1,r_2]\simeq[0.42238,0.43499],\qquad
   [r_3,r_4]\simeq[1.12532,1.14443].

The solver sums the light from both blue segments. It never needs
to decide which image each segment belongs to.

5. Integrate area and brightness
--------------------------------

.. _cpu-brightness-samples:

Where the quadrature points go
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The **outer quadrature** chooses rays in each occupied angular
interval. The **inner quadrature** places 12 points per illuminated
segment, so a ray like the one above needs 24 brightness samples.

.. figure:: _static/finite_source_nodes.png
   :alt: Open circles trace the outline of the long left arc. A magnified patch shows five sampled rays, each with twelve filled blue points between the two boundaries.
   :width: 100%

   A close-up of the left arc. The five rays cut the boundary
   between traced limb points (open circles). At each blue dot the
   CPU maps the image point back to the star to find its brightness.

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

The endpoints give the area exactly. For the weighted area,
:ref:`Gauss–Jacobi nodes <cpu-quadrature-nodes>` cluster near the
limb, where :math:`\mu` falls to zero like the square root of the
distance to the crossing.

At :math:`200^\circ` the two integrals give 0.0500 and 0.0390 per
radian. With :math:`u_1=0.5` they have equal weight, giving a flux
of :math:`0.0445\,I_c` per radian.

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

   The dotted line marks the :math:`200^\circ` cut. The dashed curve
   gives area per radian and the solid curve gives flux per radian
   for :math:`u_1=0.5` and :math:`I_c=1`. The shaded area, integrated
   in radians, is the light from the left arc.

The ticks mark sampled rays. They cluster near the ends of each
interval, where the length of a cut can change rapidly. Cartesian
strips work the same way, with :math:`dy\,dx` for a vertical strip.

When to add rays
~~~~~~~~~~~~~~~~

The CPU divides each occupied interval into two panels. On each
panel it compares a five-point Gauss estimate with a coarser one.
It refines the panel where the estimates disagree most, taking
both area and weighted area into account.

.. figure:: _static/finite_source_refinement.svg
   :alt: Five Gauss points are retained when six new points form an eleven-point Kronrod rule. If the same panel still needs refinement it is replaced by two new five-point panels.
   :width: 100%

   Adding six rays (diamonds) gives an eleven-point Kronrod rule.
   If the panel needs further refinement, the CPU splits it and
   starts each half with five points.

.. _finite-source-stopping:

Refinement ends when both integrals pass the
:ref:`convergence checks <cpu-convergence>` or the budget runs out.
Here all four panels on the left arc reached eleven points, giving
**44 rays across the arc**. Across all five images the
:ref:`adaptive integral <cpu-quadrature-panels>` used **184 rays**.
The 112 limb samples in step 2 served only to locate the images.

6. Normalize the flux
---------------------

Summing over all images gives the total image area
:math:`M_0=\int_\Omega d^2z` and the limb-darkening moment
:math:`M_1=\int_\Omega\mu(\mathcal L(z))\,d^2z`. Changing :math:`u_1`
alone leaves both integrals and the CPU quadrature points unchanged.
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

Results follow the input time order. A nonzero
:ref:`status <cpu-status>` flags an estimate to inspect. To compare
with photometry, use :math:`F(t)=F_s A(t)+F_b` as in :doc:`usage`.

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

Each column below shows the five polynomial roots at one limb
phase :math:`\phi_j=2\pi j/112`. Read down to count physical images
and across to follow one root.

.. figure:: _static/finite_source_tracks.png
   :alt: Five rows of polynomial roots at successive source limb samples. Three rows stay physical throughout. The other two are physical only at samples 7 through 19. Lines stop on all five rows when the image count changes.
   :width: 100%

   The extra pair exists at samples 7 to 19, counting from zero.
   At A and B the image count changes, so the CPU omits those
   steps when measuring motion, even for the three persistent images.

The ends of the extra tracks give starting guesses for the points
:math:`z_f` where the images meet. Each lies on the critical curve
and maps to the stellar limb,

.. math::

   \det D\mathcal L(z_f)=0,\qquad |\mathcal L(z_f)-w_c|=\rho.

The rays through these points split the integral **inside** the
tangent limits. The CPU integrates the narrow pieces beyond A and B
separately. Including the three persistent images gives
**a magnification of 6.25**.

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
