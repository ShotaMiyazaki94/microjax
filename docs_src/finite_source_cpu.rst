How the CPU computes finite-source magnification
================================================

The magnification :math:`A` is the **total flux in all the images divided
by the flux of the unlensed star**. Lensing preserves surface brightness,
so for a uniform star this is simply an area ratio. For a limb-darkened
star, image patches that map to its bright centre contribute more flux per
unit area.

.. figure:: _static/finite_source_flow.svg
   :alt: Test a multipole approximation at the source centre. If it passes, return its magnification. Otherwise trace the source limb, choose Cartesian strips or polar rays, locate the image boundaries, integrate area and brightness, and normalize the flux.
   :width: 620px

   The CPU makes this decision separately for each position along a light
   curve. Both binary and triple lenses follow this flow.

1. Test the multipole approximation
-----------------------------------

If magnification varies smoothly across the star, the CPU can estimate its
disk average from the point-source images at the centre. It includes the
leading corrections for the source radius :math:`\rho`, of orders
:math:`\rho^2` and :math:`\rho^4` (quadrupole and hexadecapole). Near a
caustic, moving a point source even a short distance can create or destroy
a pair of images. An expansion at the centre can then miss flux elsewhere
in the disk.

The CPU checks for proximity to a caustic and measures the size of the two
corrections. It sums their absolute contributions over the images and
divides by :math:`\max(1, |A_{\rm approx}|)`, using a uniform source for
this decision. If the ratio is at most 0.1% and the geometry checks pass,
it returns the approximation for the requested limb-darkening coefficient
:math:`u_1`.

For example, take a binary with separation :math:`s=1`, mass ratio
:math:`q=0.3` and source radius :math:`\rho=0.05`. Moving only the source
centre :math:`w_c` gives two different routes.

.. list-table::
   :header-rows: 1
   :widths: 26 26 48

   * - Source centre
     - Correction ratio
     - CPU calculation
   * - :math:`1+i`
     - 0.00987%
     - Return the approximation (:math:`A=1.12853` at :math:`u_1=0.5`).
   * - :math:`-0.06+0.04i`
     - 6.74%
     - Trace and integrate the images below.

2. Trace the source limb
------------------------

Let :math:`w` be a point on the source and :math:`z` an image position.
The lens map :math:`\mathcal L` takes an image point back to its source,
:math:`w=\mathcal L(z)`. To trace the outlines, the CPU uses the map in
reverse. It places 112 equally spaced points on the circular limb,
:math:`w(\phi)=w_c+\rho e^{i\phi}`. For each known :math:`w(\phi)` it
solves for **all physical images** :math:`z`.

.. figure:: _static/finite_source_images.png
   :alt: An orange point on the right edge of the source maps to five orange points on separate images around the two lenses. The long image on the left curves around the origin.
   :width: 100%

   The orange point at :math:`\phi=0` lies at :math:`w=-0.01+0.04i`.
   Its five images are marked on the right. The source panel is enlarged.
   Lighter teal indicates higher surface brightness (:math:`u_1=0.5`).
   Distances are in Einstein radii of the total lens mass.

Roots from one limb point seed the solve at the next. The CPU checks
candidate images against the lens equation and tracks neighbouring points
on each outline. In this example all five images persist around the limb.
If the limb crosses a fold of a caustic, the image count changes by two.
The solver marks the break so it can locate where the two branches meet.

3. Choose how to slice the images
---------------------------------

The trace tells the CPU how the images are shaped. It chooses one
coordinate system for **all images of this source position**. The
choice fixes which coordinate is held constant and which one is solved for
on each cut.

.. figure:: _static/finite_source_slices.png
   :alt: A vertical line cuts a schematic arc between two heights. A ray from the origin cuts the same arc between two radii. Dashed tangent rays mark the arc's angular limits.
   :width: 100%

   Two ways to measure the same arc. The orange segment lies inside the
   image. The image-plane angle :math:`\theta` is measured counterclockwise
   from the positive real axis about the origin. The source-limb phase
   :math:`\phi` in step 2 goes around the star.

* **Cartesian strips.** Usually fix :math:`x` and solve for the heights
  :math:`y` where the strip crosses an outline. Each entry and exit gives a
  width :math:`y_+-y_-`. When the minimum number of images persists, the
  CPU can swap the axes if the turning points are better accounted for in
  the :math:`y` projection.
* **Polar rays.** Fix :math:`\theta` and solve for the radii :math:`r` at
  which the ray enters and leaves an image. On a long arc that wraps around
  the origin, these intersections measure the thin radial width directly.
  The angular spacing of the rays can then adapt along the length of the arc.

When the image angles barely change, the CPU keeps Cartesian strips. For
closed outlines it checks for missed turns and compares the angular motion
with gaps between traced points in both Cartesian projections. At a fold
where an extra pair appears above the minimum image count, the CPU compares
the angular motion with the spacing of the points in :math:`x`. It considers
polar rays only if the angular step is appreciable and the motion is
predominantly tangential. In the example, the tangential distance between
neighbouring samples, summed over the five outlines, is about 6.5 times the
radial distance. The CPU selects polar rays.

4. Locate the limits of each image
----------------------------------

Consider the long image on the left of the first image-plane plot. Before
placing rays, the CPU needs to know **which angles reach the arc**. The
trace shows where its image angle stops increasing and turns back. Starting
from those points, the solver refines the two tangent rays. At either end a
ray just touches the image, so its entry and exit radii coincide. Here the
arc spans :math:`175.55^\circ` to :math:`225.88^\circ`.

The solver uses these turning points to divide the angle range. At a fold
it also finds where branches meet on the critical curve of the lens.
A traced image point identifies an occupied range. For a range with no
such point, the CPU tests a ray at its midpoint. Locating the ends first
lets the integrator place rays even in a narrow arc that could fall between
evenly spaced rays. A branch that appears and disappears between two limb
samples can still escape detection.

Within an occupied range, the question becomes **which radii on this ray
are inside an image**. For fixed :math:`\theta` set
:math:`z=r e^{i\theta}` and solve the source-boundary equation

.. math::

   H(z) = |\mathcal L(z)-w_c|^2-\rho^2 = 0.

The CPU sorts the nonnegative boundary roots and tests between neighbours.
Where :math:`H<0` the ray maps inside the source disk. One ray may pass
through several images, in which case every occupied interval contributes.
Cartesian strips use the same boundary equation along a straight line.

5. Integrate area and brightness
--------------------------------

.. figure:: _static/finite_source_arc.png
   :alt: Entry and exit radii meet at both angular ends of the arc. Between them the radial interval has positive area per radian. The orange line marks the cut at 200 degrees.
   :width: 100%

   At :math:`\theta=200^\circ` the ray enters the left-hand image at
   :math:`r_{\rm in}=1.04366` and exits at :math:`r_{\rm out}=1.09056`.
   The orange point below gives this interval's contribution per radian.

Integrating the polar area element :math:`r\,dr` between those two
radii gives :math:`(r_{\rm out}^2-r_{\rm in}^2)/2\simeq 0.05005` square Einstein
radii per radian. Integrating the lower curve over angle **in radians**
gives the area of this one image. Summing over every image gives the total
area :math:`M_0`. For Cartesian strips the corresponding operation is to
integrate the summed widths over the fixed coordinate.

On the same cuts the CPU also accumulates a brightness-weighted area
:math:`M_1=\int_{\rm images}\mu\,dA`. At 12 interior points per occupied
interval, it maps the image point back to the star and evaluates
:math:`\mu=\sqrt{1-|\mathcal L(z)-w_c|^2/\rho^2}`. The weight is one at
the source centre and falls to zero at the limb.

Across cuts, each occupied range starts with two panels of five cuts each.
The CPU compares coarse and fine area estimates for both moments. Where
they disagree most, it adds six cuts to a panel, reusing the original
five. If that panel needs further refinement, it splits it in two. It
stops when both moments meet the internal relative tolerance of
:math:`10^{-4}` on two successive checks, or when the shared budget allows
no further refinement.

6. Normalize the flux
---------------------

In units of the central surface brightness, the linear limb-darkening law
is :math:`I=(1-u_1)+u_1\mu`. The lensed flux is therefore
:math:`(1-u_1)M_0+u_1M_1`. The unlensed disk has area :math:`\pi\rho^2`
and mean brightness :math:`1-u_1/3`, giving

.. math::

   A(u_1)=\frac{(1-u_1)M_0+u_1M_1}{\pi\rho^2(1-u_1/3)}.

For the five images above, :math:`M_0=0.08023814` and
:math:`M_1=0.05244466`. At :math:`u_1=0.5` the two moments have equal
weight. The image flux is :math:`0.0663414` and the unlensed flux is
:math:`0.00654498`, giving **a magnification of 10.1362**. For a uniform
star (:math:`u_1=0`), the same outlines give
:math:`M_0/(\pi\rho^2)=10.2162`.

To reproduce both routes in the table, pass both source positions to the
same CPU function.

.. code-block:: python

   import jax
   jax.config.update("jax_enable_x64", True)

   import jax.numpy as jnp
   import microjax as mj

   mag = mj.make_mag_binary(backend="cpu")
   w = jnp.array([1.0 + 1.0j, -0.06 + 0.04j])
   A = mag(w, rho=0.05, s=1.0, q=0.3, u1=0.5)
   print([round(float(a), 4) for a in A])  # [1.1285, 10.1362]

For the lens coordinate convention and triple-lens parameters, see
:ref:`lens-coordinates`. For accuracy and timing comparisons, see
:doc:`benchmarks`.
