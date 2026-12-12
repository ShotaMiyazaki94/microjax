How the CPU computes finite-source magnification
================================================

Magnification is the flux of all images divided by the unlensed
stellar flux. At each source position, microJAX tests whether a
multipole expansion suffices. Near a caustic it may need to integrate
the surface brightness over the images.

.. figure:: _static/finite_source_flow.svg
   :alt: If the multipole checks pass, return the approximate magnification. Otherwise find both image coordinates for each sampled limb point. Choose Cartesian or polar cuts and solve for one real coordinate along each cut to find its boundary crossings. Integrate the light along and across the cuts and divide by the unlensed flux.
   :width: 550px

   Follow the downward branch for a binary lens. One long arc
   illustrates how the CPU finds the image boundaries and integrates
   the light between them.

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

The source disk :math:`S` has centre :math:`w_c`, radius :math:`\rho`,
surface brightness :math:`I(w)` and unlensed flux
:math:`F_{\rm source}=\int_S I(w)\,d^2w`.
In the source plane, weight each point by its unsigned point-source
magnification :math:`A_{\rm ps}`. Lensing conserves surface brightness,
so integrating over the images :math:`\Omega` gives the same result.

.. math::

   \begin{aligned}
   A &= \frac{\displaystyle\int_S A_{\rm ps}(w)\,I(w)\,d^2w}{F_{\rm source}}
        && \text{(source plane)} \\[4pt]
     &= \frac{\displaystyle\int_\Omega I(\mathcal L(z))\,d^2z}{F_{\rm source}}
        && \text{(image plane)} .
   \end{aligned}

The multipole expansion approximates the first integral.
The full solver evaluates the second.

1. Test the multipole approximation
-----------------------------------

Consider a binary with :math:`s=1`, :math:`q=0.3` and a source with
:math:`\rho=0.05` and linear limb darkening :math:`u_1=0.5`.
The CPU finds the images of the source centre and computes the
quadrupole and hexadecapole corrections.

For the test, the CPU sets :math:`u_1=0` and divides the sum of the
absolute corrections by :math:`\max(1,|A_{\rm approx}|)`. If this ratio
is at most 0.1% and the caustic proximity checks pass, the CPU returns
the multipole estimate with the requested limb darkening.

At :math:`w_c=1+i` the test passes. At :math:`w_c=-0.06+0.04i`,
just inside a fold, the ratio reaches about 7%. We follow this
second position through the full calculation.

2. Trace the source limb
------------------------

The blue point on the right edge of the star has five images.
As the source phase :math:`\phi` runs around the limb, each blue image
traces an outline. For each known limb point, the CPU solves for
**both image coordinates**.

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

The CPU chooses one coordinate system for all images at this source
position. Cartesian strips are the default. Here the limb images move
much farther tangentially than radially, favouring polar cuts. Each ray
crosses the narrow dimension of the arc and varying :math:`\theta`
sweeps along its length.

4. Locate the limits of each image
----------------------------------

Angular limits of the arc
~~~~~~~~~~~~~~~~~~~~~~~~~

The arc tips can fall between sampled limb points. Starting from the
trace near each tip, the solver finds the tangent ray where entry and
exit coincide. These two angles delimit the integral along the arc.

Intersections on one ray
~~~~~~~~~~~~~~~~~~~~~~~~

Fix :math:`\theta=200^\circ` **in the image plane**. As :math:`r` varies,
the lens equation maps the ray to a path in the source plane.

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

The solver extends the ray to the full line. Starting outside the
images, ordinary crossings alternate between entry and exit. Pairing
the sorted real roots before clipping each segment to :math:`r\geq0`
preserves a segment that straddles the origin.

The :math:`200^\circ` ray enters the arc at :math:`r_{\rm in}\simeq 1.044`
and leaves it at :math:`r_{\rm out}\simeq 1.091`. The CPU checks
whether the midpoint maps inside the star. This helps reject spurious
segments when two roots nearly coincide.

5. Integrate area and brightness
--------------------------------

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

The ticks mark the sampled rays. They cluster near interval ends
and wherever coarse and fine estimates disagree for either integral.
In Cartesian coordinates, the same calculation uses :math:`dy` along
a vertical strip and :math:`dx` across strips.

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

Move the star to :math:`w_c=-0.172-0.0528i`. Only a sliver of the disk
lies inside the caustic. As the limb crosses the fold at A and B, the
image count changes from three to five and back to three.

.. figure:: _static/finite_source_fold.png
   :alt: Open circles mark source-limb samples with five images between caustic crossings A and B. On the plot of image radius against ray angle, the corresponding critical points are on the outline of the extra pair. Vertical dotted lines pass through the shaded images at those angles.
   :width: 100%

   Open circles mark sampled limb points with five images. Each
   dotted line on the right represents a ray through the critical
   point corresponding to A or B.

The extra images meet on the critical curve. Starting from the ends
of their tracks, the CPU refines each meeting point :math:`z_f` by
solving two equations together.

.. math::

   \det D\mathcal L(z_f)=0,\qquad |\mathcal L(z_f)-w_c|=\rho.

Both dotted rays cut through the image. Their angles :math:`\arg z_f`
split the angular integral **inside** the limits set by the tangent rays.
The CPU integrates the narrow pieces beyond A and B separately. Both
images contribute positive flux. Including the three persistent images
gives **a magnification of 6.25**.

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

**Choice of cuts.** In ``one_shot.py``, ``_select_chart`` checks turns
and gaps in the Cartesian projections. On closed loops, a missed
turn or a large angular step can favour polar cuts. When the image
count changes, polar cuts require a single extra pair (three to five
images for a binary, four to six for a triple), predominantly tangential
motion and angular steps large enough relative to the gaps in :math:`x`.

**Integration limits.** At a tangent, :math:`H_\theta=0` and
:math:`\partial H_\theta/\partial r=0`. At a fold, ``support_events.py``
uses changes in image count to locate the extra pair. It also checks
rejected roots for pairs that appear and disappear between limb samples.

**Quadrature.** In ``projection_moments.py``, ``integrate_segments``
uses a 12-point Gauss–Jacobi rule along each cut to resolve the square
root in :math:`\mu` at the limb. Only polar cuts carry a factor of
:math:`r` in the area element.

Across cuts, ``integrate_adaptive_moments`` concentrates nodes near
interval ends with a sine-squared substitution. It refines a panel
by extending a five-point Gauss rule to an eleven-point Kronrod rule,
then bisecting if needed. Refinement stops after both moments pass
two successive checks or the evaluation budget runs out. The relative
threshold of :math:`10^{-4}` controls refinement. See :doc:`benchmarks`
for measured errors.

**Derivatives of the crossings.** As a model parameter :math:`p` changes,
the entry and exit coordinates move. Each satisfies
:math:`H(t,p)=|\mathcal L(z(t))-w_c|^2-\rho^2=0`. For a simple crossing,
``real_crossings`` in ``line_roots.py`` differentiates this equation
implicitly.

.. math::

   \frac{dt}{dp}=-\frac{\partial H/\partial p}{\partial H/\partial t}.

At a tangency the denominator vanishes as the roots merge.
See :doc:`autodiff` for a light-curve example.

Reproduce the binary example
----------------------------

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
