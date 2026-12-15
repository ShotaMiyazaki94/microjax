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

   times = jnp.linspace(-5.0, 10.0, 5001)
   parameters = dict(
       t0=0.0, tE=10.0, u0=0.1, alpha=jnp.deg2rad(50.0),
       q=0.001, s=1.0, rho=0.005,
   )
   A = mj.binary_lightcurve(parameters, times, u1=0.5)
   print(f"{A.max():.2f}")  # 10.48

:func:`~microjax.binary_lightcurve` returns :math:`A(t)` at each input
time. We use 5,001 points to resolve the peaks in the figure. The
linear limb-darkening coefficient ``u1`` is a separate argument.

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

We compare two source radii on a finer grid around the dip and
the following peak. The time step is 0.001 day.

.. code-block:: python

   t_peak = jnp.linspace(-1.4, -0.2, 1201)
   larger = dict(parameters, rho=0.010)
   A_small = mj.binary_lightcurve(parameters, t_peak, u1=0.5)
   A_large = mj.binary_lightcurve(larger, t_peak, u1=0.5)

   fig, (ax, diff) = plt.subplots(
       2, 1, figsize=(7, 4.2), sharex=True, height_ratios=[2, 1],
       layout="constrained",
   )
   ax.plot(t_peak, A_small, color="#942942", label=r"$\rho=0.005$")
   ax.plot(t_peak, A_large, "--", color="#087e98", label=r"$\rho=0.010$")
   ax.set_ylabel("Magnification")
   ax.legend(frameon=False)
   diff.axhline(0, color="0.7", lw=0.8)
   diff.plot(t_peak, A_large - A_small, color="#24374a")
   diff.set(xlim=(-1.4, -0.2), xlabel="Time (days)", ylabel=r"$\Delta A$")
   plt.show()

.. figure:: _static/binary_source_radius.png
   :alt: The larger source gives a shallower dip and a lower peak. The magnification difference changes sign during the rise.
   :width: 100%

   Increasing :math:`\rho` from 0.005 (solid) to 0.010 (dashed)
   makes the dip shallower and reduces the peak magnification from
   10.48 to 10.29. The lower panel shows
   :math:`\Delta A=A(t;0.010)-A(t;0.005)`.

.. _parameter-derivatives:

Parameter derivatives
---------------------

The adaptive CPU integrator requires forward-mode differentiation.
By default, ``jax.jacfwd`` differentiates the first argument. Here it
computes the derivatives with respect to the seven entries in
``parameters`` at :math:`\rho=0.005`, holding the 500 observation
times and ``u1`` fixed.

.. code-block:: python

   obs_times = jnp.linspace(-5.0, 10.0, 500)
   jacobian = jax.jacfwd(mj.binary_lightcurve)(parameters, obs_times, u1=0.5)
   dA_drho = jacobian["rho"]  # shape (500,)

For a dictionary input, ``jacobian["rho"][i]`` gives
:math:`\partial A(t_i)/\partial\rho`. Use floating-point values for all
parameters. The :ref:`parameter vector <lightcurve-vectors>` and
the columns of the Jacobian follow ``parameter_names``.

.. code-block:: python

   names = mj.binary_lightcurve.parameter_names
   p = jnp.array([parameters[name] for name in names])
   J = jnp.column_stack([jacobian[name] for name in names])  # (500, 7)

.. include:: _includes/jacobian_plot.inc

.. figure:: ../example/cpu/lightcurve.png
   :alt: Binary light curve with the lens geometry and seven partial derivatives. The derivative with respect to source radius changes sign on the rise to the peak.
   :width: 100%

   The top panel shows the light curve on the 5,001-point grid.
   The lower panels show the seven columns of ``J`` at the 500
   observation times. In the inset, blue circles mark the source disk,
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
   jacobian, A_obs = value_and_jacobian(parameters, obs_times)

To reproduce the figure, run the :download:`CPU script
<../example/cpu/lightcurve.py>` from a :ref:`local checkout
<installing-from-source>`.

.. code-block:: sh

   python example/cpu/lightcurve.py

The script saves ``lightcurve.png``, ``lightcurve.csv`` and
``jacobian_forward.npy`` in ``results/cpu/example/``. The CSV and
Jacobian each have one row per observation.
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
all three effects is :math:`t_{\rm ref}=t_0` (HJD 2458400). We use a
time step of 0.02 day to resolve the first and third peaks.

The right panel uses fixed sky coordinates. The positive :math:`x`
axis points from lens 1 to lens 2 at :math:`t_{\rm ref}`. The Parallax
and Parallax + LOM models have the same source trajectory (dash-dotted
line). Lens orbital motion changes the projected separation and position
angle of the binary, so the caustic varies with time.

.. figure:: _static/binary_motion.png
   :width: 100%
   :alt: Four light curves (left) and three source trajectories (right). The markers indicate the peaks of the red curve and the source positions at days −36.90, +0.78 and +30.52. The caustic is shown at each epoch.

   The circle, square and triangle mark the peaks of the red light
   curve and the corresponding positions on the red trajectory
   (Parallax + xallarap). The dashed, solid and dotted caustics are
   for days −36.90, +0.78 and +30.52 relative to :math:`t_{\rm ref}`,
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
time. We locate the local maxima of the full model on the time
grid. Each index in ``peaks`` selects both the source position and the
epoch of the caustic.

.. literalinclude:: ../example/cpu/binary_motion.py
   :language: python
   :prepend: import numpy as np
   :start-at: days = np.asarray
   :end-before: fig, (ax, plane) = plt.subplots
   :dedent: 4

.. raw:: html

   <details><summary>Plotting code for the four light curves and the caustics at the three peaks</summary>

.. literalinclude:: ../example/cpu/binary_motion.py
   :language: python
   :prepend: import matplotlib.pyplot as plt
   :start-at: STATIC =
   :end-before: def main()

.. literalinclude:: ../example/cpu/binary_motion.py
   :language: python
   :start-at: fig, (ax, plane) = plt.subplots
   :end-before: output = Path
   :dedent: 4
   :append: plt.show()

.. raw:: html

   </details>

See :ref:`fitting-motion-parameters` to vary the parallax and source
orbit in a fit.
