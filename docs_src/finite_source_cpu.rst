How the CPU computes finite-source magnification
================================================

The magnification of a star is the total flux in its images divided by its
unlensed flux. Where the point-source magnification varies smoothly across
the star, the CPU can approximate this ratio with a multipole expansion.
Near a caustic it may need the full integral. It then traces the images
of the stellar limb, cuts the images into strips, and adds up the light
in those strips.

.. figure:: _static/finite_source_flow.svg
   :alt: If the multipole checks pass, return the approximate magnification. Otherwise find both image coordinates for each sampled limb point. Choose Cartesian or polar cuts and solve for one real coordinate along each cut to find its boundary crossings. Integrate the light along and across the cuts and divide by the unlensed flux.
   :width: 550px

   The CPU makes this decision at each source position. The example on
   the downward branch follows one long arc from its outline to its
   contribution to the flux of all five images.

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

Let :math:`S` be the stellar disk, with centre :math:`w_c`, radius
:math:`\rho`, surface brightness :math:`I(w)`, and unlensed flux
:math:`F_{\rm source}=\int_S I(w)\,d^2w`. In the source plane each
point contributes its brightness times its total unsigned point-source
magnification :math:`A_{\rm ps}(w)`. In the image plane, surface
brightness is conserved. Integrating over all image regions
:math:`\Omega` therefore gives the same magnification.

.. math::

   \begin{aligned}
   A &= \frac{\displaystyle\int_S A_{\rm ps}(w)\,I(w)\,d^2w}{F_{\rm source}}
        && \text{(source plane)} \\[4pt]
     &= \frac{\displaystyle\int_\Omega I(\mathcal L(z))\,d^2z}{F_{\rm source}}
        && \text{(image plane)} .
   \end{aligned}

The multipole expansion approximates the first integral. The full solver
evaluates the second. For a uniform star this is simply the combined
area of the images divided by :math:`\pi\rho^2`.

1. Test the multipole approximation
-----------------------------------

The CPU solves for the images of the source centre and evaluates the
quadrupole and hexadecapole corrections there. For a uniform disk it
sums their absolute contributions and divides by the approximate
magnification (with a denominator of at least one). It accepts the
approximation when this ratio is at most 0.1% and the caustic proximity
checks pass. The returned value includes the requested limb darkening.

Consider a binary with separation :math:`s=1`, mass ratio :math:`q=0.3`,
and a star of radius :math:`\rho=0.05`. Far from the caustic the
approximation passes. Close to a fold the correction ratio reaches
about 7%, so the CPU takes the full integration path. We follow the
star at this position below.

2. Trace the source limb
------------------------

Start at the blue point on the right-hand edge of the star. Its five
images are the five blue points in the image plane. Moving around the
stellar limb through a phase :math:`\phi` moves each image point
along its own outline. At each phase the solver knows the source point
and solves for **both image coordinates**.

.. math::

   \mathcal L(z)=w_c+\rho e^{i\phi}.

.. figure:: _static/finite_source_images.png
   :alt: The source disk lies just inside a caustic. One blue point on its rim maps to five blue points in the image plane. Open circles along the source rim and the long left arc show corresponding limb samples.
   :width: 100%

   The open circles show a subset of the sampled limb points and their
   images on the left arc. Both planes use the same brightness scale.
   The two smallest images are enlarged in the insets.

Here all five images persist for a full turn around the limb. A change
in image count during the trace supplies :ref:`additional integration
limits at a fold <finite-source-fold>`.

3. Choose how to slice the images
---------------------------------

Choosing a cut fixes one of the two image coordinates. On a vertical
line at fixed :math:`x`, the CPU solves for the heights :math:`y` that
map to the stellar limb. On a ray at fixed :math:`\theta`, it solves
for the radii :math:`r` that do so. In either case the boundary solve
has **one real unknown**.

.. figure:: _static/finite_source_slices.png
   :alt: A vertical line at fixed x and a ray at 200 degrees cut the same arc. Open circles delimit the part inside the image. Two dashed rays touch the ends of the arc.
   :width: 100%

   The solid segment between the circles lies inside the image.
   The dashed rays just graze the two ends of the arc. Image angles are
   measured counterclockwise from the positive real axis.

The CPU chooses one coordinate system for all the images at a given
source position. Cartesian strips are the default. Along each outline,
the solver compares the tangential distance between successive points
with their change in radius. It also checks how well the trace resolves
the points where an outline turns back in :math:`x` or :math:`y`.
Here the motion is mainly tangential.
The CPU chooses polar cuts, so each ray crosses the narrow dimension
of the arc and the angle varies along its length.

4. Locate the limits of each image
----------------------------------

Angular limits of the arc
~~~~~~~~~~~~~~~~~~~~~~~~~

The dashed tangent rays bracket the angles that reach the arc. Near
each end the limb trace supplies a starting point. At the limiting
angle the ray's entry and exit coincide. The solver uses this condition
to refine each tangent. An arc tip can fall between sampled limb points,
and its refined angle tells the integrator where to start or stop
placing rays.

.. _when-the-limb-crosses-a-fold:
.. _finite-source-fold:

Splitting the angular integral at a fold
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Move the same star until a small part of its disk lies on the
five-image side of a fold. The CPU now records a change from three
images to five and back as it traces the limb. At each change,
the ends of the extra two tracks give starting positions for a solve
in the image plane. The solver finds the point :math:`z_f` on the
critical curve (:math:`\det D\mathcal L(z_f)=0`) that maps to the
stellar limb (:math:`|\mathcal L(z_f)-w_c|=\rho`).

.. figure:: _static/finite_source_fold.png
   :alt: Open circles mark source-limb samples with five images between caustic crossings A and B. On the plot of image radius against ray angle, the corresponding critical points are on the outline of the extra pair. Vertical dotted lines pass through the shaded images at those angles.
   :width: 100%

   Open circles show sampled limb points with five images. A and B
   mark the refined crossings in both planes. On the right, a vertical
   line is one ray at fixed :math:`\theta`. Its length inside the
   shaded region gives the radial thickness of the fold images.

The CPU selects polar cuts for this source. It adds the image angles
:math:`\theta_f=\arg z_f` of A and B to the tangent angles that
divide the outer integral. Both dotted
lines pass through illuminated area. Within each occupied angular
interval the CPU finds the illuminated radial segments on each ray.
Both images of the pair contribute positive area to the same brightness
integral as the three persistent images.

Intersections on one ray
~~~~~~~~~~~~~~~~~~~~~~~~

Return to the :math:`200^\circ` cut of the original five-image example.
Hold :math:`\theta` fixed **in the image plane** and vary
:math:`r\geq 0`. Substitution in the lens equation gives the path of
that ray in the source plane.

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

The entry and exit radii generally map to different points on the
stellar limb. To pair them, the CPU first extends the ray to a full
line. Both ends lie outside the images, so successive crossings alternate
between entry and exit. The CPU pairs the sorted real roots, then keeps
the part of each segment with :math:`r\geq 0`. An image that straddles the
origin therefore contributes from zero to its exit radius.

For each segment the CPU checks that its midpoint maps inside the
star (:math:`H_\theta\leq 0`). This rejects spurious segments that
can arise when two roots nearly coincide.

5. Integrate area and brightness
--------------------------------

Along one cut
~~~~~~~~~~~~~

For a limb-darkened star, the brightness rises as this ray maps
further into the stellar disk. At the far edge of the image it falls
back to the limb value. The linear law relates brightness to distance
from the source centre through

.. math::

   \frac{I(w)}{I_c}=(1-u_1)+u_1\mu(w), \qquad
   \mu(w)=\sqrt{1-\frac{|w-w_c|^2}{\rho^2}}.

Here :math:`I_c` is the central brightness and :math:`u_1` is the
linear limb-darkening coefficient.

.. figure:: _static/finite_source_fixed_ray.png
   :alt: Two panels share the radial axis of the 200-degree cut. Where the mapped distance falls below one source radius in the upper panel, the lower panel shows the stellar brightness and the interior samples used to integrate it.
   :width: 510px

   Read down at the same radius on the :math:`200^\circ` cut. At either
   crossing the mapped distance :math:`d(r)=|w_\theta(r)-w_c|` equals
   :math:`\rho`, and the brightness is :math:`I_c/2` for :math:`u_1=0.5`.
   Each filled blue point samples the brightness *between* the crossings.

Two rays separated by :math:`d\theta` are a distance :math:`r\,d\theta`
apart at radius :math:`r`, so the area element is :math:`r\,dr\,d\theta`.
The area per radian between the two crossings is exactly
:math:`(r_{\rm out}^2-r_{\rm in}^2)/2`. For the limb-darkening term,
the CPU maps each interior sample back to the star and integrates
:math:`\mu\,r\,dr` over the same interval.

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

   The dashed curve gives the arc's area per radian. At :math:`u_1=0.5`
   the solid curve combines equal weights of area and :math:`\mu`-weighted
   area (:math:`I_c=1`). Integrating this curve over angle in radians
   gives the flux from the arc. Ticks mark the rays used for quadrature.
   The dotted line marks the illustrative cut.

The CPU places rays more closely near the ends of an angular interval
and refines the integral where coarse and fine estimates disagree.
The area and the limb-darkening term share those rays. A Cartesian
cut works the same way, with :math:`dy` along a vertical strip and
:math:`dx` across strips.

6. Normalize the flux
---------------------

Summing over all images gives the total image area
:math:`M_0=\int_\Omega d^2z` and the limb-darkening moment
:math:`M_1=\int_\Omega\mu(\mathcal L(z))\,d^2z`. The same two
integrals apply at any :math:`u_1` for this lens and source disk.
The unlensed star has mean brightness :math:`I_c(1-u_1/3)`, so its
magnification is

.. math::

   A(u_1)=\frac{(1-u_1)M_0+u_1M_1}{\pi\rho^2(1-u_1/3)}.

At :math:`u_1=0.5` the left arc supplies about two fifths of the lensed
light. Adding all five images gives a flux of :math:`0.06634` in the
plotted units. Dividing by the unlensed flux of :math:`0.006545` gives
**a magnification of 10.14**. A uniform star at the same position
gives **10.22**. Here the lens preferentially magnifies the outer
part of the star, where limb darkening reduces the brightness.

Numerical details
-----------------

**Limb trace and roots.** The CPU samples 112 equally spaced source
phases. For each, it solves a complex polynomial (degree five for a
binary, ten for a triple). All its roots seed the next solve. The
polished solutions are checked against the lens equation to identify
the physical images. On a fixed polar ray, clearing
denominators in :math:`H_\theta=0` instead gives a *real* polynomial
(degree six or eight). The solver refines real candidates against
the lens map. At an ordinary ray tangency the two equations are
:math:`H_\theta=0` and :math:`\partial H_\theta/\partial r=0`.

**Following a fold in the code.** In ``support_events.py``,
``_observed_critical_events`` refines the critical positions seeded by
the trace. A separate probe uses rejected roots to look for a pair
between sampled phases. In ``polar.py``, ``_angular_support_cells_from_events``
turns the event positions into angular intervals. An interval containing
a traced limb point is kept. Otherwise the CPU tests its midpoint ray
for an illuminated segment. With Cartesian cuts the corresponding
boundary is the projection of :math:`z_f` onto the outer strip axis.

**Choice of cuts.** For closed outlines the CPU checks for poorly
sampled turns and gaps in the Cartesian projections. When only the
minimum number of images is present, it can swap the Cartesian axes
to use the better-resolved projection. When one extra pair appears
at a fold, polar cuts require predominantly tangential motion and an
appreciable angular step relative to the gaps in the Cartesian trace.
In a triple lens, a faint image can switch between polynomial roots
and produce many apparent branch ends. If the list of angular turns
and ends would overflow, the CPU uses Cartesian cuts from the outset.

**Quadrature.** The radial brightness integral uses 12 interior
Gauss–Jacobi nodes to account for the square-root behaviour of
:math:`\mu` at the limb. Across cuts, the CPU starts with two panels
per occupied interval. A sine-squared change of variable concentrates
nodes near its ends. A five-point Gauss rule extends to an eleven-point
Kronrod rule on the panel selected for refinement. A further refinement
bisects the panel. Refinement stops when the estimated relative
discrepancy for each moment is at most :math:`10^{-4}` on two successive
checks or the remaining budget cannot cover another refinement.

Reproduce the binary example
----------------------------

The three positions use the same lens, stellar radius, and brightness
profile.

.. code-block:: python

   import jax
   jax.config.update("jax_enable_x64", True)

   import jax.numpy as jnp
   import microjax as mj

   mag = mj.make_mag_binary(backend="cpu")
   w = jnp.array([
       1.0 + 1.0j,          # Multipole approximation
       -0.06 + 0.04j,       # Five images around the entire limb
       -0.172 - 0.0528j,    # Two limb crossings of a fold
   ])
   A = mag(w, rho=0.05, s=1.0, q=0.3, u1=0.5)
   print([round(float(a), 2) for a in A])  # [1.13, 10.14, 6.25]

See the :ref:`lens coordinate convention <lens-coordinates>` for the
triple-lens parameters and :doc:`benchmarks` for accuracy and timing
comparisons.
