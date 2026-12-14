A binary light curve
====================

A low-mass companion produces a short dip and a sharp rise near the
peak of this event. How does the size of the source affect that feature?

.. _setting-up-the-event:

Calculating the magnification
-----------------------------

Enable double precision before creating any arrays. The first example
uses days relative to closest approach.

.. code-block:: python

   import jax
   jax.config.update("jax_enable_x64", True)

   import jax.numpy as jnp
   import microjax as mj

   times = jnp.linspace(-5.0, 10.0, 500)
   parameters = dict(
       t0=0.0, tE=10.0, u0=0.1, alpha=jnp.deg2rad(50.0),
       q=0.001, s=1.0, rho=0.005,
   )
   A = mj.binary_lightcurve(parameters, times, u1=0.5)
   print(f"{A.max():.2f}")  # 10.48

:func:`~microjax.binary_lightcurve` returns one magnification for each
of the 500 times. Pass the linear limb-darkening coefficient ``u1``
separately from the event parameters.

At closest approach on day zero (``t0``), the source is 0.1 Einstein
radii (``u0``) from the binary centre of mass. It travels one Einstein radius
in 10 days (``tE``) at an angle of 50° to the binary axis. Pass
``alpha`` in radians. The :doc:`trajectory diagram <coordinates>` shows
which side of the origin corresponds to positive ``u0``.

The companion has one thousandth of the primary's mass (``q``).
The lens separation (``s``) and source radius (``rho``) are both in
Einstein radii.

Plotting the event (optional)
-----------------------------

Where is the source relative to the caustic at the peak? Pass the same
parameters and times to ``.geometry()``. The index ``i`` picks out the
same observation on the light curve and the source track.

.. code-block:: python

   import matplotlib.pyplot as plt

   geom = mj.binary_lightcurve.geometry(parameters, times)
   i = A.argmax()
   w = geom.source[i]

   fig, (ax, plane) = plt.subplots(
       1, 2, figsize=(8, 3.2), width_ratios=[1.45, 1], layout="constrained"
   )
   red = "#942942"
   ax.plot(times, A, color=red)
   ax.plot(times[i], A[i], "o", color=red)
   ax.set(xlabel="Time (days)", ylabel="Magnification")

   geom.plot(plane)
   plane.plot(w.real, w.imag, "o", color=red)
   plane.set(xlim=(-0.18, 0.18), ylim=(-0.16, 0.16), xlabel="x", ylabel="y")
   plt.show()

.. figure:: _static/binary_lightcurve.png
   :alt: The light curve and the corresponding source track near the caustic. The two dots mark the same peak just before day zero.
   :width: 100%

   The dots mark the peak magnification of 10.48 on day −0.55.
   The right panel shows the source moving up and to the
   right past the caustic. The cross marks lens 1. Lens 2 lies outside
   the view. Both axes are in Einstein radii.

A larger source averages the magnification over a wider area, smoothing
the sharp rise. Double the radius in a copy of the dictionary and
compare the curves over the two days around the peak.

.. code-block:: python

   larger = dict(parameters, rho=0.01)
   A_larger = mj.binary_lightcurve(larger, times, u1=0.5)

   fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
   ax.plot(times, A, label="ρ = 0.005")
   ax.plot(times, A_larger, label="ρ = 0.010")
   ax.set(xlim=(-1.5, 0.5), xlabel="Time (days)", ylabel="Magnification")
   ax.legend()
   plt.show()

:doc:`autodiff` shows how to measure this sensitivity to source radius
at each time.

Magnification to observed flux
------------------------------

For source flux :math:`F_s` and blend flux :math:`F_b`, the model
photometry is

.. math::

   F(t) = F_s A(t) + F_b.

At baseline :math:`A=1`, so the flux is :math:`F_s+F_b`. For multiple
data sets, use :doc:`linear_chi2 <api/likelihood>` to fit a separate
pair of fluxes to each one.

.. _binary-motion-example:

Annual parallax and lens orbital motion
---------------------------------------

In a longer event, Earth's motion can bend the apparent source
track and the lens orbit can shift the caustics. For a second binary
with an Einstein time of 100 days, we add one effect at a time.

Annual parallax depends on Earth's position on each observing date.
Here ``times``, ``t0`` and ``tref`` are in HJD − 2450000. The plot shows
days relative to ``tref = 8400.0``, so day zero is HJD 2458400.

.. figure:: _static/binary_motion.png
   :width: 100%
   :alt: The late peaks of three light curves are matched to their source positions in three panels below. Insets enlarge the upper left cusp of each caustic.

   Each dot on the light curve marks the source position shown below.
   The right peak falls near day 39 for the static binary. Annual
   parallax broadens the peak and shifts it to day 37. Adding
   Keplerian lens orbital motion (LOM) sharpens it near day 32.

Read the lower panels from left to right. The arrows show the
direction of motion and the crosses locate the lenses. The insets
enlarge the same patch of sky around the upper left cusp.

* **Static to parallax.** The caustic stays fixed. Annual parallax
  bends the source track away from the cusp.
* **Parallax to parallax + LOM.** The apparent track stays the same.
  The binary turns and its separation changes, moving the cusp.
  The right panel shows the caustic at the marked epoch only.

The source passes outside the caustic in each model. The dots mark
source centres and exaggerate the source size.

Here ``tref`` is the reference date for both annual parallax and the
lens orbit. The binary axis at that date defines the fixed
:math:`x` axis in all three panels.

.. literalinclude:: ../example/cpu/binary_motion.py
   :language: python
   :start-at: tref = 8400.0
   :end-before: days = np.asarray
   :dedent: 4

To draw the caustic 32.2 days later, set ``epoch=tref + 32.2``.
Changing ``epoch`` updates the lens positions and caustic while
keeping the full source track.

.. code-block:: python

   import matplotlib.pyplot as plt

   geom = mj.keplerian_binary_lightcurve.geometry(
       moving, times, observer=observer, tref=tref, epoch=tref + 32.2
   )
   fig, ax = plt.subplots()
   geom.plot(ax)
   plt.show()

The :download:`complete script <../example/cpu/binary_motion.py>`
plots all three curves and their :ref:`geometries <light-curve-geometry>`.
To add motion of the source itself, see
:ref:`parallax and xallarap <a-moving-binary-with-parallax-and-xallarap>`.
