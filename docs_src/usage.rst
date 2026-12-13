A binary light curve
====================

A low-mass companion produces a short dip and a sharp rise near the
peak of this event. We will calculate the magnification at 500 times
and see how the size of the source changes that feature.

Setting up the event
--------------------

Enable double precision before creating any arrays.

.. code-block:: python

   import jax
   jax.config.update("jax_enable_x64", True)

   import jax.numpy as jnp
   import matplotlib.pyplot as plt
   import microjax as mj

   times = jnp.linspace(-5.0, 10.0, 500)  # days
   parameters = dict(
       t0=0.0, tE=10.0, u0=0.1, alpha=jnp.deg2rad(50.0),
       q=0.001, s=1.0, rho=0.005,
   )

At closest approach on day zero (``t0``), the source is 0.1 Einstein
radii (``u0``) from the binary centre of mass. It travels one Einstein radius
in 10 days (``tE``) at an angle of 50° to the binary axis. Pass
``alpha`` in radians. The :doc:`trajectory diagram <coordinates>` shows
which side of the origin corresponds to positive ``u0``.

The companion has one thousandth of the primary's mass (``q``).
The lens separation (``s``) and source radius (``rho``) are both in
Einstein radii.

Calculating the magnification
-----------------------------

Pass the linear limb-darkening coefficient ``u1`` separately.
:func:`~microjax.binary_lightcurve` returns one magnification per time.

.. code-block:: python

   A = mj.binary_lightcurve(parameters, times, u1=0.5)

   fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
   ax.plot(times, A, color="C0")
   ax.set(xlabel="Time (days)", ylabel="Magnification")
   plt.show()

.. figure:: _static/binary_lightcurve.png
   :alt: The magnification dips and rises sharply just before day zero.
   :width: 100%

   The source passes near a caustic. On this time grid the highest
   magnification is about 10.48 at day −0.55, before closest approach.

A larger source averages the magnification over a wider area, smoothing
the sharp rise. To compare the two curves, double the radius and plot
both over the same two days.

.. code-block:: python

   larger = dict(parameters, rho=0.01)
   A_larger = mj.binary_lightcurve(larger, times, u1=0.5)

   fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
   ax.plot(times, A, label="ρ = 0.005")
   ax.plot(times, A_larger, label="ρ = 0.010")
   ax.set(xlim=(-1.5, 0.5), xlabel="Time (days)", ylabel="Magnification")
   ax.legend()
   plt.show()

The original dictionary is unchanged. :doc:`autodiff` shows
how to measure this sensitivity to source radius at each time.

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

Over a longer event, Earth's motion can bend the apparent source
track and the lens orbit can shift the caustics. For a second binary
with an Einstein time of 100 days, we add one effect at a time and
keep the other parameters fixed.

.. figure:: _static/binary_motion.png
   :width: 100%
   :alt: The three models coincide near day zero. Parallax lowers the two outer peaks. Adding lens orbital motion sharpens them and moves the right peak earlier.

   The models share the same source position and lens geometry at
   day zero. The right peak falls near day 39 for the static binary.
   Annual parallax broadens the peak and shifts it to day 37. Adding
   Keplerian lens orbital motion (LOM) sharpens it near day 32.

The binary separation and orientation stay fixed for the first two
curves. To include annual parallax, add ``piEN`` and ``piEE`` to the
dictionary and pass the observer with the event's sky coordinates
and reference date. For the third curve we keep the parallax
parameters and add the lens orbit.

.. literalinclude:: ../example/cpu/binary_motion.py
   :language: python
   :start-at: tref = 8400.0
   :end-before: days = times
   :dedent: 4

The :download:`complete script <../example/cpu/binary_motion.py>`
plots all three curves. To add motion of the source itself, see
:ref:`parallax and xallarap <a-moving-binary-with-parallax-and-xallarap>`.
