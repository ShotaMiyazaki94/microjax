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
   # t0, tE, u0, q, s, alpha, rho
   parameters = jnp.array([
       0.0, 10.0, 0.1, 0.001, 1.0, jnp.deg2rad(50.0), 0.005,
   ])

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

Create the light-curve function once. Pass the linear limb-darkening
coefficient ``u1`` separately from the seven event parameters.

.. code-block:: python

   lightcurve = mj.make_binary_lightcurve(backend="cpu")
   A = lightcurve(parameters, times, u1=0.5)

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

   larger = parameters.at[6].set(0.01)
   A_larger = lightcurve(larger, times, u1=0.5)

   fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
   ax.plot(times, A, label="ρ = 0.005")
   ax.plot(times, A_larger, label="ρ = 0.010")
   ax.set(xlim=(-1.5, 0.5), xlabel="Time (days)", ylabel="Magnification")
   ax.legend()
   plt.show()

The original ``parameters`` array is unchanged. :doc:`autodiff` shows
how to measure this sensitivity to source radius at each time.
For a moving binary or an orbiting source, see :doc:`api/trajectory`.

Magnification to observed flux
------------------------------

For source flux :math:`F_s` and blend flux :math:`F_b`, the model
photometry is

.. math::

   F(t) = F_s A(t) + F_b.

At baseline :math:`A=1`, so the flux is :math:`F_s+F_b`. For multiple
data sets, use :doc:`linear_chi2 <api/likelihood>` to fit a separate
pair of fluxes to each one.
