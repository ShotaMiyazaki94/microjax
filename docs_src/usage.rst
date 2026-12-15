.. _a-binary-light-curve:

Binary lens
===========

We calculate the light curve and :ref:`parameter derivatives
<parameter-derivatives>` for a static binary with :math:`q=10^{-3}`
and :math:`s=1`. A :ref:`second example <binary-motion-example>`
includes annual parallax and orbital motion of the lens and source.

.. _setting-up-the-event:

Calculating the magnification
-----------------------------

Time is measured in days from closest approach to the binary centre
of mass (:math:`t_0=0`). The Einstein timescale is :math:`t_E=10` days.
Enable double precision before creating JAX arrays.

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

:func:`~microjax.binary_lightcurve` returns :math:`A(t)` at the 500
input times. The linear limb-darkening coefficient ``u1`` is a separate
argument.

The mass ratio is :math:`q=m_2/m_1`. The projected separation ``s``,
impact parameter ``u0`` and source radius ``rho`` are in units of the
angular Einstein radius :math:`\theta_E` for the total lens mass.
The :doc:`trajectory angle <coordinates>` is measured counterclockwise
from the axis pointing from lens 1 to lens 2. Pass ``alpha`` in radians.

.. _plotting-the-event-optional:

Light curve and source trajectory
---------------------------------

.. figure:: _static/binary_lightcurve.png
   :alt: The red trajectory passes outside the caustic. The dots mark the sampled peak and the source position at that time.
   :width: 100%

   The maximum sampled magnification is 10.48 on day −0.55, before
   closest approach to the centre of mass. The dots mark the same
   epoch in both panels. The source moves towards the upper right
   along the red line and remains outside the caustic (dark curve).
   The cross marks lens 1. Lens 2 lies outside the plotted region.
   Both spatial coordinates are in units of :math:`\theta_E`.

The :ref:`geometry method <light-curve-geometry>` uses the same
parameters and observation times as the light curve. The index
``i = A.argmax()`` gives the peak time ``times[i]`` and the corresponding
source position ``geom.source[i]``.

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

.. _source-radius-comparison:

Effect of the source radius
---------------------------

Increasing :math:`\rho` from 0.005 to 0.01 smooths the sharp rise
after the dip. With the other parameters fixed, the maximum sampled
magnification decreases from 10.48 to 10.28.

.. code-block:: python

   larger = dict(parameters, rho=0.01)
   A_larger = mj.binary_lightcurve(larger, times, u1=0.5)

   fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
   ax.plot(times, A, label="ρ = 0.005")
   ax.plot(times, A_larger, label="ρ = 0.010")
   ax.set(xlim=(-1.5, 0.5), xlabel="Time (days)", ylabel="Magnification")
   ax.legend()
   plt.show()

.. _parameter-derivatives:

Parameter derivatives
---------------------

The adaptive CPU integrator requires forward-mode differentiation.
By default, ``jax.jacfwd`` differentiates the first argument. Here it
computes the derivatives of :math:`A(t)` with respect to the seven
entries in ``parameters`` at :math:`\rho=0.005`, holding ``times`` and
``u1`` fixed.

.. code-block:: python

   jacobian = jax.jacfwd(mj.binary_lightcurve)(parameters, times, u1=0.5)
   dA_drho = jacobian["rho"]  # shape (500,)

For a dictionary input, ``jacobian["rho"][i]`` gives
:math:`\partial A(t_i)/\partial\rho`. For a :ref:`parameter vector
<lightcurve-vectors>`, the Jacobian has shape ``(500, 7)``, with one
row per epoch and columns in the order ``t0, tE, u0, q, s, alpha, rho``.
Use floating-point values for all parameters.

.. figure:: ../example/cpu/lightcurve.png
   :alt: Binary light curve with the lens geometry and seven partial derivatives. The derivative with respect to source radius changes sign on the rise to the peak.
   :width: 100%

   The lower panels show the derivatives in parameter vector order.
   In the inset, blue circles mark the source disk at successive epochs,
   red curves show the caustics, green curves show the critical curves
   and crosses mark the lenses.

In the last panel, :math:`\partial A/\partial\rho` changes sign
during the steep rise to the peak. The :ref:`HMC example
<looking-at-one-derivative>` compares the time between the two
extrema with the observing cadence.

.. _values-and-derivatives-in-one-call:

Magnification and derivatives in one call
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a fit that requires both :math:`A(t)` and its Jacobian, use
``has_aux=True``. JAX differentiates the first output of ``with_value``
and returns the second unchanged.

.. code-block:: python

   def with_value(parameters, times):
       A = mj.binary_lightcurve(parameters, times, u1=0.5)
       return A, A

   value_and_jacobian = jax.jit(jax.jacfwd(with_value, has_aux=True))
   jacobian, A = value_and_jacobian(parameters, times)

To reproduce the figure, run the :download:`CPU script
<../example/cpu/lightcurve.py>` from a :ref:`local checkout
<installing-from-source>`.

.. code-block:: sh

   python example/cpu/lightcurve.py

The script saves ``lightcurve.png``, ``lightcurve.csv`` (time and
magnification) and ``jacobian_forward.npy`` in ``results/cpu/example/``.
The :ref:`GPU example <gpu-jacobian-examples>` uses the same event.
See :ref:`numerical-accuracy` for checks near caustics.

Magnification to observed flux
------------------------------

For source flux :math:`F_s` and blend flux :math:`F_b`, the model flux is

.. math::

   F(t) = F_s A(t) + F_b.

For fixed :math:`F_s` and :math:`F_b`, the flux derivative is
:math:`\partial F/\partial\rho=F_s\,\partial A/\partial\rho`.
The baseline flux is :math:`F_s+F_b`. Use
:func:`~microjax.likelihood.linear_chi2` to fit :math:`F_s` and
:math:`F_b` for each photometric data set.

.. _binary-motion-example:

Parallax, lens orbital motion and xallarap
------------------------------------------

For a second binary event with :math:`t_E=100` days, we add
annual parallax, Keplerian lens orbital motion (LOM) and source
orbital motion (xallarap) in this order. The reference epoch for
all three effects is :math:`t_{\rm ref}=t_0` (HJD 2458400).

The right panel uses fixed sky coordinates. The positive :math:`x`
axis points from lens 1 to lens 2 at :math:`t_{\rm ref}`. The Parallax
and Parallax + LOM models have the same source trajectory (dash-dotted
line). Lens orbital motion changes the projected separation and position
angle of the binary, so the caustic varies with time.

.. figure:: _static/binary_motion.png
   :width: 100%
   :alt: Four light curves (left) and three source trajectories (right). The markers indicate the peaks of the red curve and the source positions at days −36.8, +0.8 and +30.6. The caustic is shown at each epoch.

   The circle, square and triangle mark the peaks of the red light
   curve and the corresponding positions on the red trajectory
   (Parallax + xallarap). The dashed, solid and dotted caustics are
   for days −36.8, +0.8 and +30.6 relative to :math:`t_{\rm ref}`,
   respectively.

Each peak corresponds to a cusp approach. The orange and red curves
use the same lens orbit. With xallarap (red), the 90-day source orbit
brings the source closer to the lower and upper cusps, increasing the
first and third peak magnifications. The second peak changes little
because the source position and velocity agree at :math:`t_{\rm ref}`.

The :download:`complete script <../example/cpu/binary_motion.py>`
identifies the peaks on the time grid and marks them in both panels.
Run it from the repository root to save ``results/cpu/example/binary_motion.png``.

.. code-block:: sh

   python example/cpu/binary_motion.py

Model parameters
~~~~~~~~~~~~~~~~

For annual parallax, specify ``times``, ``t0`` and ``tref`` in HJD − 2450000.
The components of the microlens parallax vector are ``piEN`` (north)
and ``piEE`` (east).

For the :ref:`circular source orbit <circular-xallarap-parameters>`,
``xi`` is the primary's barycentric semimajor axis in units of
:math:`\theta_E` and ``period`` is in days. The orbit is inclined
by 0.4 rad to the sky plane. At ``tref`` the orbital phase is
1.1 rad from the ascending node.

With ``node=0.0``, the ascending node lies along the unperturbed
source motion (:math:`+\tau`). The angle ``alpha=1.6`` gives the
direction of this motion relative to the binary axis at ``tref``.
For fits that report ``xiEN`` and ``xiEE``, see
:ref:`xallarap vector components <xallarap-vector-components>`.

.. literalinclude:: ../example/cpu/binary_motion.py
   :language: python
   :start-at: tref = 8400.0
   :end-before: days = np.asarray
   :dedent: 4

Caustics at the three peaks
~~~~~~~~~~~~~~~~~~~~~~~~~~~

In ``curve.geometry()``, ``times`` specifies the full source trajectory.
The argument ``epoch`` selects the lens positions and caustic at one
time. Here we use the three peak times of ``A_full``.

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

See :ref:`fitting-motion-parameters` to vary the parallax and source
orbit in a fit.
