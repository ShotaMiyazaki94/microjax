How the CPU computes finite-source magnification
================================================

The finite-source magnification :math:`A` is the combined flux of all
images divided by the unlensed stellar flux. Where the magnification
varies smoothly across the source, the CPU can use a hexadecapole
expansion about its centre. When a full calculation is needed, the CPU
traces the images of the stellar limb to locate the image regions. It
then integrates surface brightness across their interiors, one strip or
ray at a time.

.. figure:: _static/finite_source_flow.svg
   :alt: A multipole test either returns an approximate magnification or sends the source to a full integration. The full calculation traces the limb images, chooses Cartesian or polar cuts, finds their boundaries, integrates two brightness moments and returns the flux ratio.
   :width: 550px

   The CPU makes this decision for each position along a light curve.
   The binary example below follows one of five images through the
   integration shown on the downward branch.

The lens equation and the flux ratio
------------------------------------

Let :math:`z=x+iy` be a position in the image plane. The corresponding
source coordinate :math:`w` follows from the lens equation

.. math::

   w=\mathcal L(z)=z-\sum_{j=1}^{N}\frac{\epsilon_j}{\bar z-\bar z_j}.

Each of the :math:`N` lenses has position :math:`z_j` and mass fraction
:math:`\epsilon_j`. A bar denotes complex conjugation. Positions in both
planes are in units of the angular Einstein radius of the total mass.
The origin is the centre of mass of the first two lenses.

Suppose the star occupies a disk :math:`S` of radius :math:`\rho`
centred on :math:`w_c`, with brightness :math:`I(w)` and unlensed flux
:math:`F_{\rm source}=\int_S I(w)\,d^2w`. In the source plane, the
finite-source magnification is the brightness-weighted mean of
:math:`A_{\rm ps}(w)`, the sum of the unsigned magnifications of the
images of a point source at :math:`w`. The lensed images occupy the
region :math:`\Omega` of the image plane where
:math:`|\mathcal L(z)-w_c|\leq\rho`. Conservation of surface brightness
gives two equivalent expressions for the magnification.

.. math::

   \begin{aligned}
   A &= \frac{\displaystyle\int_S A_{\rm ps}(w)\,I(w)\,d^2w}{F_{\rm source}}
        && \text{(source plane)} \\[4pt]
     &= \frac{\displaystyle\int_\Omega I(\mathcal L(z))\,d^2z}{F_{\rm source}}
        && \text{(image plane)} .
   \end{aligned}

The multipole expansion approximates the first integral. The full solver
evaluates the second. For a uniform star this reduces to adding the
image areas and dividing by the area of the source, :math:`\pi\rho^2`.

1. Test the multipole approximation
-----------------------------------

When the point-source magnification varies smoothly across the star,
a few derivatives at its centre suffice to approximate its
brightness-weighted average. The CPU evaluates the point-source images
there and includes the quadrupole and hexadecapole corrections, of order
:math:`\rho^2` and :math:`\rho^4`. This can break down near a caustic.
For instance, if a fold crosses the disk, part of the star has two more
images than the rest.

To decide whether to use the approximation, the CPU sums the absolute
quadrupole and hexadecapole contributions over the images. It divides
this sum by :math:`\max(1,|A_{\rm approx}|)`, with all terms evaluated
for a uniform disk. A ratio of at most 0.1% and a pass on the caustic
proximity checks allow the approximation. The value returned includes
the requested limb darkening.

Take a binary with separation :math:`s=1` and mass ratio
:math:`q=\epsilon_2/\epsilon_1=0.3`. The table shows the same star at
two positions, with radius :math:`\rho=0.05` and linear limb-darkening
coefficient :math:`u_1=0.5`.

.. list-table::
   :header-rows: 1
   :widths: 26 26 48

   * - Source centre :math:`w_c`
     - Correction ratio
     - Calculation
   * - :math:`1+i`
     - 0.00987%
     - Multipole approximation, :math:`A=1.12853`
   * - :math:`-0.06+0.04i`
     - 6.74%
     - Integrate the five images shown below

2. Trace the source limb
------------------------

At the second position in the table, start on the right-hand edge of the
star. The source coordinate there is :math:`w_c+\rho=-0.01+0.04i`.
The five filled blue points in the image plane all map back to it.
The whole disk lies on the five-image side of the caustic, but its
nearest limb is only :math:`0.13\,\rho` from the fold.

.. figure:: _static/finite_source_images.png
   :alt: A caustic passes just outside the source disk. Open circles mark sampled points on the limb and their images along the left arc. A filled point on the limb has five marked images. Insets enlarge the two smallest images.
   :width: 100%

   The circles on the source rim and the left arc show every fourteenth
   point of the 112-point limb trace. The filled blue marker picks out
   :math:`\phi=0` and all five of its images. Both panels use the same
   brightness scale. The source panel is enlarged, and the insets show
   the two smallest images at four times the image panel's scale.

The crosses mark lenses at :math:`-3/13` and :math:`10/13` with mass
fractions :math:`10/13` and :math:`3/13`, respectively. Keeping the
lenses fixed, the solver takes 112 equally spaced phases :math:`\phi`
around the source limb. At each phase it solves

.. math::

   \mathcal L(z)=w_c+\rho e^{i\phi}.

Both coordinates of :math:`z` are unknown in the limb solve.
Eliminating :math:`\bar z`
gives a polynomial of degree five for a binary or ten for a triple.
The solver checks the roots against the original lens equation and uses
the roots at one phase as starting values at the next. All five images
in the figure persist for a full turn around the limb. When a star
straddles a fold of a binary-lens caustic, some limb points have three
images and others have five. At each crossing the solver uses the break
in the trace to locate the critical point where the extra pair meets.

3. Choose how to slice the images
---------------------------------

The long arc on the left provides a choice. A vertical line measures its
height at a given :math:`x`. A ray from the origin measures its radial
thickness at a given angle :math:`\theta`. The figure shows both cuts
through the same computed outline.

.. figure:: _static/finite_source_slices.png
   :alt: Two cuts through the left-hand binary image. The vertical line at x = −1 crosses between two heights. The ray at 200 degrees crosses between two radii, and two dashed rays just touch the ends of the arc.
   :width: 100%

   At :math:`x=-1` the image extends from :math:`y=-0.42291` to
   :math:`-0.31062`. In the right panel :math:`\theta` is measured
   counterclockwise from the positive real axis about the image-plane
   origin. The dashed rays just touch the ends of the arc.

The CPU chooses one set of cuts for all the images at a source position.
Small changes in image angle favour Cartesian strips. In this example,
the tangential distances between successive limb points, summed over all
five outlines, are about 6.5 times the radial distances. The CPU selects
polar rays. Each ray measures the thin dimension of the long arc, while
changing :math:`\theta` takes the integral along its length.

For closed outlines, the choice depends on how well the limb samples
resolve angular motion and turning points in the Cartesian projections.
The usual Cartesian cut fixes :math:`x`. When the minimum image count
persists (three for a binary, four for a triple), the CPU can swap the
axes. It favours the projection with an even number of turns, then the
count closest to two per image. A fold where one extra pair appears above
the minimum count has a separate test. Polar cuts require predominantly
tangential motion, an appreciable angular step, and sufficient angular
motion relative to the gaps in the :math:`x` projection.

4. Locate the limits of each image
----------------------------------

Intersections on one ray
~~~~~~~~~~~~~~~~~~~~~~~~

Take the :math:`200^\circ` ray in the preceding figure. Its angle
:math:`\theta` is fixed in the **image plane**. As the radius :math:`r`
increases, the image position :math:`z=r e^{i\theta}` moves along a
straight line. Substituting this position into the lens equation gives
the curve traced by the point in the **source plane**.

.. math::

   w_\theta(r)=\mathcal L(r e^{i\theta})
     = r e^{i\theta} -
       \sum_{j=1}^N\frac{\epsilon_j}{r e^{-i\theta}-\bar z_j}.

The ray enters or leaves an image where that curve crosses the stellar
limb. Each crossing can have its own source phase :math:`\phi`, but all
limb points satisfy :math:`|w-w_c|=\rho`. The only unknown in the
boundary equation is the **radius** :math:`r\geq0`.

.. math::

   H_\theta(r)=|w_\theta(r)-w_c|^2-\rho^2=0.

Writing :math:`w_\theta(r)-w_c=P(r)/D(r)` with a common denominator, the
CPU forms the real polynomial :math:`|P(r)|^2-\rho^2|D(r)|^2`. It has
degree six for a binary and eight for a triple. The solver obtains the
roots from the eigenvalues of the polynomial's companion matrix and
refines real candidates using the lens map. It sorts the finite,
nonnegative real radii along the ray. A segment lies inside the image
if :math:`H_\theta` is negative at its midpoint.

.. figure:: _static/finite_source_fixed_ray.png
   :alt: On the 200-degree ray the mapped distance from the source centre falls below one source radius at r = 1.04366 and rises above it at r = 1.09056. The interval between these crossings is inside the image.
   :width: 520px

   The curve gives the distance :math:`d(r)=|w_\theta(r)-w_c|` in units
   of :math:`\rho`. Below the dashed line the ray maps inside the star.
   The two crossings are at different phases on the source limb,
   :math:`\phi=32.55^\circ` on entry and :math:`196.91^\circ` on exit.
   Both fall between the original limb samples. The solver obtains each
   crossing from the boundary equation on this ray.

Here the two roots are :math:`r_{\rm in}=1.04366` and
:math:`r_{\rm out}=1.09056`. Their midpoint, :math:`r=1.06711`, maps
just :math:`0.00672` from the source centre, about :math:`0.134` of the
stellar radius. This ray contributes one interval to the flux integral.
A ray that cuts several images can contribute several intervals.

Angular limits of the arc
~~~~~~~~~~~~~~~~~~~~~~~~~

Before placing the integration rays, the CPU uses the limb trace to find
which angles reach the arc. At a tangent the entry and exit radii
coincide. Both :math:`H_\theta(r)=0` and
:math:`\partial H_\theta(r)/\partial r=0` hold there, allowing the solver
to refine both :math:`r` and :math:`\theta`. The two tangent directions
for this arc are :math:`175.55^\circ` and :math:`225.88^\circ`.

The solver divides the angular range at tangencies and, when the source
limb crosses a caustic, at the directions where image branches meet. It
keeps intervals containing a traced point and tests the others with a ray
at their midpoint. A pair of images that appears and disappears between
two samples of the source limb can still escape detection.

5. Integrate area and brightness
--------------------------------

Let :math:`r_k^-(\theta)` and :math:`r_k^+(\theta)` be the entry and
exit radii of segment :math:`k` on a ray. Integrating the surface
brightness along these segments and then over angle gives the lensed flux

.. math::

   F_{\rm images}=\int_0^{2\pi}
     \left[\sum_k\int_{r_k^-(\theta)}^{r_k^+(\theta)}
        I(\mathcal L(r e^{i\theta}))\,r\,dr\right]d\theta.

Along one cut
~~~~~~~~~~~~~

At a fixed angle the CPU evaluates the two terms of the linear
limb-darkening law. The surface brightness at :math:`w`, in units of the
central brightness :math:`I_c`, is

.. math::

   \frac{I(w)}{I_c}=(1-u_1)+u_1\mu(w), \qquad
   \mu(w)=\sqrt{1-\frac{|w-w_c|^2}{\rho^2}}.

For a uniform disk the radial integral follows directly from the
boundary radii. On the :math:`200^\circ` cut it gives
:math:`(r_{\rm out}^2-r_{\rm in}^2)/2\simeq 0.05005` square Einstein radii
per radian.

For the second term the CPU integrates :math:`\mu(w_\theta(r))\,r\,dr`
over the same interval. It maps 12 interior radii to the source plane,
evaluates :math:`\mu` at each mapped position, and combines the values
with a Gauss–Jacobi quadrature rule. The rule accounts for the
square-root behaviour of :math:`\mu` at an ordinary limb crossing.

.. figure:: _static/finite_source_limb_darkening.png
   :alt: Brightness along the 200-degree image cut. Open circles mark the two limb crossings at half the central brightness. Twelve filled points sample the brighter stellar interior between them.
   :width: 520px

   The open circles mark the two limb crossings. At :math:`u_1=0.5`
   their brightness is half the central value. The curve peaks just
   below :math:`I_c` because this ray misses the centre of the star.
   The 12 filled points sample radius within the image. The 112 limb
   points in step 2 sample phase around the edge of the source.

For this ray the :math:`\mu`-weighted area per radian is :math:`0.03895`.
At :math:`u_1=0.5` the two terms have equal weight, giving a flux per
radian of :math:`(0.05005+0.03895)/2=0.04450` in units of :math:`I_c`.
For a vertical Cartesian cut the same calculation uses the width
:math:`y_+-y_-` and the integral of :math:`\mu(\mathcal L(x+iy))\,dy`
over that width.

Across cuts
~~~~~~~~~~~

Integrating the two contributions over :math:`\theta` in radians gives
the total image area :math:`M_0=\int_\Omega d^2z` and the weighted area
:math:`M_1=\int_\Omega\mu(\mathcal L(z))\,d^2z`. For vertical Cartesian
cuts the outer variable is :math:`x`.

.. figure:: _static/finite_source_arc.png
   :alt: Entry and exit radii meet at the two tangent angles. The lower panel shows the arc's flux per radian for a uniform star and a limb-darkened star with the same central brightness. At 200 degrees the two curves give 0.05005 and 0.04450.
   :width: 100%

   The top panel follows the two boundary radii of the left arc. Below,
   each curve gives the arc's flux per radian at the same central
   brightness :math:`I_c=1`. Integrating the uniform curve gives the
   arc's area, :math:`0.03338` square Einstein radii, about 42% of the
   combined area of the five images.

Adaptive Gauss–Kronrod quadrature gives the outer integral as a weighted
sum over cuts. The solver splits each occupied angular interval into two
panels and samples five Gauss–Legendre nodes per panel. A sine-squared
change of variable places rays closer
to the ends of the interval, where image boundaries can meet. Where
coarse and fine estimates disagree most, the solver adds six rays to
form an eleven-point Kronrod estimate. If that panel needs further
refinement, the solver bisects it. Both moments share the rays.
Refinement stops when each moment's estimated relative discrepancy
is at most :math:`10^{-4}` on two successive checks, or the remaining
budget cannot cover another refinement.

6. Normalize the flux
---------------------

For a given lens and source disk, the same two moments apply at every
:math:`u_1`. The integrated image flux is
:math:`F_{\rm images}/I_c=(1-u_1)M_0+u_1M_1`. On the unlensed disk the
mean of :math:`\mu` is :math:`2/3`, so the mean brightness in units of
:math:`I_c` is :math:`1-u_1/3`.
Combining the two image integrals and dividing by the unlensed flux gives

.. math::

   A(u_1)=\frac{(1-u_1)M_0+u_1M_1}{\pi\rho^2(1-u_1/3)}.

The five images have :math:`M_0=0.08023814` and :math:`M_1=0.05244466`.
At :math:`u_1=0.5` their combined flux is :math:`(M_0+M_1)/2=0.0663414`.
The unlensed flux is :math:`0.00654498`, giving **a magnification of
10.1362**. A direct brightness-weighted average of :math:`A_{\rm ps}`
over the source disk gives the same value to the digits shown.

A uniform star with the same radius and position gives
:math:`10.2162`. The image-area average :math:`M_1/M_0=0.6536` is slightly
below the unlensed value of :math:`2/3`. For this source position the lens
gives extra weight to the outer part of the star, where limb darkening
reduces the brightness.

The two rows of the table can be reproduced in one call.

.. code-block:: python

   import jax
   jax.config.update("jax_enable_x64", True)

   import jax.numpy as jnp
   import microjax as mj

   mag = mj.make_mag_binary(backend="cpu")
   w = jnp.array([1.0 + 1.0j, -0.06 + 0.04j])
   A = mag(w, rho=0.05, s=1.0, q=0.3, u1=0.5)
   print([round(float(a), 4) for a in A])  # [1.1285, 10.1362]

The :ref:`lens coordinate convention <lens-coordinates>` gives the
triple-lens parameters. Numerical accuracy and timing comparisons are
reported in :doc:`benchmarks`.
