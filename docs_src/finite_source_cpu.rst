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
quadrupole and hexadecapole corrections. It uses the same test for
every brightness profile. For the test it sets :math:`u_1=0`, sums the
absolute corrections and divides by the approximate magnification
(with a denominator of at least one). If the ratio is at most 0.1%
and the caustic proximity checks pass, the CPU returns the multipole
estimate with the requested limb darkening.

Take a binary with :math:`s=1` and :math:`q=0.3`, and a star with
:math:`\rho=0.05` and :math:`u_1=0.5`. At :math:`w_c=1+i` the
approximation passes. Move the centre to :math:`w_c=-0.06+0.04i`,
just inside a fold, and the ratio rises to about 7%. We follow this
second position through the full calculation.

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
source position. It starts with Cartesian strips and checks how well
the trace resolves turns and gaps in the projected outlines.
Here the images move much farther along the tangential direction than
in radius as the source point travels around the limb. The CPU chooses
polar cuts. Each ray crosses the narrow dimension of the arc, and
varying :math:`\theta` sweeps along its length.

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

Intersections on one ray
~~~~~~~~~~~~~~~~~~~~~~~~

Consider the :math:`200^\circ` ray in the right panel.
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

The CPU solves this equation on the full line through the origin.
Starting far outside the images, each ordinary crossing takes the line
into or out of an image. A tangent just touches the boundary. The CPU
pairs the sorted real roots and then keeps the part of each segment
with :math:`r\geq 0`. Pairing first preserves a segment that straddles
the origin.

The :math:`200^\circ` ray enters the arc at :math:`r_{\rm in}\simeq 1.044`
and leaves it at :math:`r_{\rm out}\simeq 1.091`. The CPU checks
whether the midpoint maps inside the star. This helps reject spurious
segments when two roots nearly coincide.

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

   The open circles mark the crossings where
   :math:`d(r)=|w_\theta(r)-w_c|=\rho`. At both radii the lower panel
   shows the limb brightness, :math:`I_c/2`. The filled circles mark the
   12 interior points used for quadrature.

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
the 12 interior samples. At :math:`200^\circ` the two contributions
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

The ticks show where the CPU actually samples the arc. It places
rays close together near the ends of each angular interval and adds
rays where coarse and fine estimates disagree. Both integrals guide
this refinement and share the same rays. A vertical Cartesian strip
uses :math:`dy` along the cut and :math:`dx` across strips.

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

The left arc supplies about two fifths of the lensed light. With
:math:`I_c=1`, all five images together give :math:`F_{\rm images}=0.06634`.
The unlensed flux is :math:`0.006545`, giving **a magnification of 10.14**.

.. _when-the-limb-crosses-a-fold:
.. _finite-source-fold:

Splitting the angular integral at a fold
----------------------------------------

Now move the same star to :math:`w_c=-0.172-0.0528i`. Only a sliver
of the disk lies on the five-image side of the caustic. The limb
crosses the fold at A and B. The sampled image count rises from
three to five and then falls back to three.

.. figure:: _static/finite_source_fold.png
   :alt: Open circles mark source-limb samples with five images between caustic crossings A and B. On the plot of image radius against ray angle, the corresponding critical points are on the outline of the extra pair. Vertical dotted lines pass through the shaded images at those angles.
   :width: 100%

   The open circles show a subset of the five-image limb samples.
   Each dotted line on the right is a ray through the point on the
   critical curve corresponding to A or B. Both rays cut through
   illuminated area.

The extra images meet on the critical curve. Starting from the ends
of their tracks, the CPU refines each meeting point :math:`z_f` by
solving two equations together.

.. math::

   \det D\mathcal L(z_f)=0,\qquad |\mathcal L(z_f)-w_c|=\rho.

The angles :math:`\arg z_f` split the outer integral **inside** the
angular range of the pair. The tangent rays still set the two outer
limits. The CPU integrates each subinterval separately, so it can
resolve the narrow pieces beyond A and B. Both images contribute
positive flux. Including the three persistent images gives
**a magnification of 6.25**.

Numerical details
-----------------

**From the lens equation to a polynomial.** For each of 112 source
phases, the limb trace solves a complex polynomial of degree five
for a binary or ten for a triple. Its roots seed the next phase.
The solver checks the polished roots against the lens equation.

For a cut, ``line_roots.py`` uses the same construction for both lens
systems. Write :math:`z(t)=z_0+t\,v` with real :math:`t`. A vertical
cut has :math:`v=i` and a polar cut has :math:`v=e^{i\theta}`.
The CPU shifts the origin :math:`z_0` along the line before forming
the coefficients to reduce cancellation. Define

.. math::

   D(t)=\prod_j \overline{z(t)-z_j},\qquad
   B(t)=D(t)\,[\mathcal L(z(t))-w_c].

Each denominator in the lens equation cancels one factor of :math:`D`.
The boundary equation :math:`|B(t)|^2-\rho^2|D(t)|^2=0` is a real
polynomial of degree :math:`2N+2` (six or eight). The CPU converts
the roots back to the original line coordinate and refines real
crossings against the lens map.

**Choice of cuts.** In ``one_shot.py``, ``_select_chart`` checks the
turns and gaps in both Cartesian projections. If the image count
stays at its minimum throughout the trace, the choice of Cartesian
axis favours an even number of turns, then the count closest to two
per image. For closed loops, a missed turn or a large angular step
along an arc can favour polar cuts.

When the image count changes, the CPU considers polar cuts only for
a transition between three and five images in a binary, or four and
six in a triple. Tangential motion must dominate, and the angular
steps must be large enough relative to the gaps in the :math:`x`
projection. A faint image near a third lens can appear under different
root indices at successive phases. If the resulting apparent branch
ends would overflow the angular list, the CPU uses Cartesian cuts.

**Finding the integration limits.** At an ordinary ray tangency
:math:`H_\theta=0` and :math:`\partial H_\theta/\partial r=0`.
In ``support_events.py``, ``_observed_critical_events`` uses changes
in image count to locate fold crossings. A pair can appear and
disappear between adjacent samples. A separate probe uses rejected
roots to look for such a pair. In ``polar.py`` the CPU keeps an angular
interval if it contains a traced limb point or its midpoint ray
intersects an image.

**Quadrature.** In ``projection_moments.py``, ``integrate_segments``
uses the same 12-point Gauss–Jacobi rule on a strip or a ray.
The weights include the correction for the square-root behaviour of
:math:`\mu` at the limb. Only the polar area element introduces a factor
of :math:`r`.

Across cuts, ``integrate_adaptive_moments`` starts with two panels per
occupied interval. A sine-squared change of variable concentrates
nodes near the ends. The CPU extends a
five-point Gauss rule to an eleven-point Kronrod rule on the selected
panel. A further refinement bisects the panel. It stops after two
successive checks pass for both moments, or when the remaining budget
cannot cover another refinement. The relative discrepancy threshold
of :math:`10^{-4}` is an internal stopping criterion. See the
:doc:`benchmarks` for measured errors.

**Derivatives of the crossings.** As a model parameter :math:`p` changes,
the entry and exit coordinates move. Each satisfies
:math:`H(t,p)=|\mathcal L(z(t))-w_c|^2-\rho^2=0`. For a simple crossing,
``real_crossings`` in ``line_roots.py`` differentiates this equation
implicitly.

.. math::

   \frac{dt}{dp}=-\frac{\partial H/\partial p}{\partial H/\partial t}.

Only real crossings supply integration limits. At a tangency the
denominator vanishes, so this formula applies only away from the
point where the two roots merge. See :doc:`autodiff` for a light-curve
example.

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

The :ref:`lens coordinate convention <lens-coordinates>` gives the
corresponding positions and mass ratios for a triple lens.
