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

Parallax, lens orbital motion and xallarap
------------------------------------------

For a longer event with ``tE = 100`` days, add one effect at a time.
Annual parallax bends the apparent source track as Earth moves.
Keplerian lens orbital motion (LOM) rotates and reshapes the caustic.
Xallarap adds the orbital motion of the source itself.

Why do **four light curves** give **three source tracks**? In fixed
sky coordinates, the source follows the same path for Parallax and
Parallax + LOM. Only the lens configuration changes between them.

.. figure:: _static/binary_motion.png
   :width: 100%
   :alt: Four light curves on the left and three source tracks on the right. The peaks of the red curve match the source positions and caustics at days −36.8, +0.8 and +30.6.

   Match each peak on the left to the source centre on the right
   using the circle, square and triangle. The source moves upwards
   along the red track. The line sample beside each date identifies
   the caustic at that peak.

The source passes close to three cusps in succession. To isolate
xallarap, compare the dotted orange curve with the solid red curve.
The lens orbit is identical in both. The source's 90-day orbit
brings it closer to the lower and upper cusps in this example,
raising both outer peaks. The middle peak barely changes because
the source tracks share the same position and velocity at day zero.

Annual parallax requires observing dates. Give ``times``, ``t0`` and
``tref`` in HJD − 2450000. Here day zero is HJD 2458400. We use
that date for parallax and both orbits. For xallarap, ``xi`` is the
source's orbital semimajor axis in Einstein radii and ``period``
is in days.

.. literalinclude:: ../example/cpu/binary_motion.py
   :language: python
   :start-at: tref = 8400.0
   :end-before: days = np.asarray
   :dedent: 4

Use :ref:`the geometry <light-curve-geometry>` to draw each distinct
track once. The positive :math:`x` axis points from lens 1 to lens 2
at ``tref``. Changing ``epoch`` selects the caustic at each peak
of ``A_full`` while keeping the source track fixed.

.. code-block:: python

   import matplotlib.pyplot as plt

   geometry = mj.binary_lightcurve.geometry
   static = geometry(base, times).source
   parallax = geometry(sky, times, observer=observer).source

   peak_times = tref + jnp.array([-36.8, 0.8, 30.6])
   snapshots = [
       curve.geometry(full, times, observer=observer, tref=tref, epoch=t)
       for t in peak_times
   ]
   with_xallarap = snapshots[0].source

   fig, (ax, plane) = plt.subplots(
       1, 2, figsize=(8.6, 4.5), width_ratios=[1.27, 1], layout="constrained"
   )
   days = times - tref
   ax.plot(days, A_static, "--", color="#515b67", label="Static")
   ax.plot(days, A_parallax, "-.", color="#087e98", label="Parallax")
   ax.plot(days, A_lom, ":", color="#b87329", label="Parallax + LOM")
   ax.plot(days, A_full, color="#942942", label="Parallax + LOM + xallarap")
   ax.set(xlabel="Days from the reference epoch", ylabel="Magnification")

   plane.plot(static.real, static.imag, "--", color="#515b67", label="Static")
   plane.plot(parallax.real, parallax.imag, "-.", color="#087e98",
              label="Parallax")
   plane.plot(with_xallarap.real, with_xallarap.imag, color="#942942",
              label="Parallax + xallarap")
   for snapshot, style in zip(snapshots, ("--", "-", ":")):
       c = snapshot.caustics
       plane.plot(c.real.T, c.imag.T, style, color="#24374a")
   plane.set(aspect="equal", xlabel="x", ylabel="y")
   for panel in (ax, plane):
       panel.legend(loc="lower center", bbox_to_anchor=(0.5, 1),
                    ncol=2, frameon=False, columnspacing=1)
   plt.show()

The :download:`complete script <../example/cpu/binary_motion.py>`
finds the peaks on the observing grid and marks them in both panels.
See :ref:`fitting-motion-parameters` to vary the parallax and source
orbit in a fit.
