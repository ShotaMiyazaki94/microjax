How the CPU computes finite-source magnification
================================================

A lens preserves surface brightness. If a uniformly bright star forms five
images, add their areas and divide by the area of the unlensed star. For a
limb-darkened star, weight each patch of image area by the brightness of the
source point that produced it.

The CPU first checks whether a multipole approximation is adequate at the
requested source position. When that check calls for full integration,
binary and triple lenses use the same procedure. The binary example below
follows one such position through to its magnification.

From one source disk to five images
-----------------------------------

.. figure:: _static/finite_source_images.png
   :alt: An orange point on the right limb of a circular star maps to five points on separate images around two lenses. One long image curves to the left of the origin.
   :width: 100%

   The orange point on the source limb maps to all five orange points on
   the right. Lighter teal indicates higher surface brightness in both
   planes (:math:`u_1=0.5`). The source panel is enlarged. All coordinates
   are in Einstein radii of the total lens mass.

Here the binary has separation :math:`s=1` and mass ratio :math:`q=0.3`.
The source is centred at :math:`w_c=-0.06+0.04i` and has radius :math:`\rho=0.05`.
The solver samples 112 positions around its limb,
:math:`w(\phi)=w_c+\rho e^{i\phi}`. At each position it solves the lens
equation for the images :math:`z` and tracks the physical roots from one
position to the next. This gives the outlines in the image plane.
Writing :math:`w=\mathcal L(z)` for the lens map, every point on an outline
satisfies :math:`|\mathcal L(z)-w_c|=\rho`.

Two angles enter this construction. The phase :math:`\phi` takes a point
around the **source**. The polar angle :math:`\theta` locates the resulting
**image** point, measured counterclockwise from the positive real axis
about the origin. As :math:`\phi` goes around the star, :math:`\theta` can
advance, stop and turn back.

Two ways to slice an image
--------------------------

.. figure:: _static/finite_source_slices.png
   :alt: A vertical line cuts a schematic arc between two heights. A ray from the origin cuts the same arc between two radii. Dashed tangent rays mark the arc's angular limits.
   :width: 100%

   Two cuts through the same schematic arc. The orange segment is the part
   of the line or ray that lies inside the image.

**Cartesian strips.** Fix :math:`x` and solve the boundary equation for
:math:`y`. The two intersections shown give an image width
:math:`y_+-y_-`. Integrating that width over :math:`x` gives area. The
solver can also fix :math:`y` and solve for :math:`x`.

**Polar rays.** Fix :math:`\theta` and solve for the entry and exit radii.
For one occupied interval the image area per radian is
:math:`(r_{\rm out}^2-r_{\rm in}^2)/2`, from the polar area element
:math:`r\,dr\,d\theta`. If a cut crosses several images, the solver adds
the contribution from every occupied interval.

The CPU chooses one coordinate system for all images of a given source
position. It keeps Cartesian strips when the image angles barely change.
For closed contours it checks how well both projections sample the
outlines, including whether a turning point may have been missed. At a fold
where an extra image pair appears above the minimum count, it compares the
angular motion of the images with the spacing of points in their :math:`x`
projection. A large angular step and predominantly tangential motion favour
polar rays. In this example all five images persist around the source limb,
and the CPU selects polar rays.

Why locate the ends of an arc first?
------------------------------------

Follow the long left-hand image in the first figure. Its polar angle
reverses at each end of its angular range. The trace supplies candidate
endpoints, and the solver refines ordinary tangencies where a ray just
touches the outline. Here the entry and exit radii meet. When the image
count changes along the limb, the solver also looks for the critical points
where branches meet.

.. figure:: _static/finite_source_arc.png
   :alt: Over the left-hand image's angular range, the inner and outer radius curves separate and meet again. The area per ray falls to zero at both ends and peaks inside.
   :width: 100%

   The left-hand image of the binary, sampled across angle. At
   :math:`\theta=200^\circ`, the ray enters at :math:`r=1.04366` and exits
   at :math:`r=1.09056`, contributing about 0.0500 square Einstein radii
   per radian. The lower panel shows this one image's contribution.

The dashed lines delimit the angle range to integrate. A thin image can
occupy a range that falls between trial rays. Finding its ends from the
limb trace gives the integrator an interval in which to place rays. Within
that interval the CPU adds quadrature points or subdivides a panel according
to the estimated integration error. If a whole branch forms and disappears
between neighbouring limb samples, the trace can still miss it.

From image area to magnification
--------------------------------

On each occupied interval the solver accumulates two quantities over the
images. The first, :math:`M_0`, is their total area. For the second,
:math:`M_1`, it maps each brightness sample back to the source plane and
weights its area by :math:`\mu=\sqrt{1-|\mathcal L(z)-w_c|^2/\rho^2}`.
This weight runs from one at the source centre to zero at the limb. Both
quantities use the same slices. With linear limb-darkening coefficient
:math:`u_1`, the magnification is

.. math::

   A(u_1)=\frac{(1-u_1)M_0+u_1M_1}{\pi\rho^2(1-u_1/3)}.

The denominator is the unlensed flux in units of the central surface
brightness. Setting :math:`u_1=0` recovers the area ratio. For the binary
above, the same image outlines give :math:`A=10.2162` for a uniform source
and :math:`A=10.1362` at :math:`u_1=0.5`.

.. code-block:: python

   import jax
   jax.config.update("jax_enable_x64", True)

   import jax.numpy as jnp
   import microjax as mj

   mag = mj.make_mag_binary(backend="cpu")
   w = jnp.array([-0.06 + 0.04j])
   for u1 in (0.0, 0.5):
       A = mag(w, rho=0.05, s=1.0, q=0.3, u1=u1)
       print(f"{float(A[0]):.4f}")

For the lens coordinate convention and the triple-lens arguments, see
:ref:`lens-coordinates`. For comparisons with independent numerical
references, see :doc:`benchmarks`.
