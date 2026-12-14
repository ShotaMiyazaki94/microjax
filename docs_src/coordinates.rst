Lens and trajectory coordinates
===============================

The origin :math:`O` is the centre of mass of lenses 1 and 2. In the
lens frame, the positive :math:`x` axis points from lens 1 to lens 2.
The trajectory angle :math:`\alpha` increases counterclockwise from
this axis.
For a rectilinear trajectory with :math:`\alpha=0`, the source moves
in the positive :math:`x` direction at :math:`y=u_0`.

For VBMicrolensing fits, see :ref:`the angle conversion <vbm-coordinates>`.

.. figure:: _static/coordinates_binary.svg
   :width: 100%
   :alt: The source moves up and to the right at 30 degrees. The perpendicular from the origin O to the track points along positive beta.

   The maroon arrow indicates the direction of source motion
   (:math:`\alpha=30^\circ`). The circle marks the source at closest
   approach (:math:`u_0=0.4`). For :math:`s=1.2` and :math:`q=1/3`,
   the lenses lie at :math:`-0.3` and :math:`+0.9`.

The lens frame
--------------

Angular distances are in units of the Einstein radius for the total
lens mass. The real axis points right and the imaginary axis points
up. The frame rotates with the binary.

The separation :math:`s` and mass ratio :math:`q=m_2/m_1` fix the
positions of the two lenses.

.. math::

   z_1=-\frac{q\,s}{1+q},\qquad
   z_2=\frac{s}{1+q}.

The functions ``mag_binary``, ``mag_triple`` and ``mag_point_source`` take
the source position :math:`w=x+iy` relative to :math:`O`.
The critical curves and caustics returned by
``critical_and_caustic_curves`` use the same origin.

For the internal coordinates of ``lens_eq``, see :ref:`midpoint-frame`.

The source track
----------------

In the figure, :math:`+\tau` points along the unperturbed source
motion and :math:`+\beta` is :math:`90^\circ` counterclockwise from
:math:`+\tau`. The signed impact parameter :math:`u_0` is the
:math:`\beta` coordinate at closest approach. For a static binary
and rectilinear source motion,

.. math::

   \tau=\frac{t-t_0}{t_E},\qquad \beta=u_0,\qquad
   w(t)=(\tau+i\beta)e^{i\alpha}.

The code takes ``alpha`` in radians. At :math:`t_0` the source is at
:math:`w(t_0)=u_0(-\sin\alpha+i\cos\alpha)`.
In the figure, :math:`u_0=0.4` and :math:`\alpha=30^\circ` give
:math:`w(t_0)\simeq-0.20+0.346i`.

.. _rotating-lens-coordinates:
.. _when-the-lens-turns:

Rotating lens frame
-------------------

The fixed sky frame and the rotating lens frame coincide at ``tref``.
Let :math:`\theta_L(t)` be the counterclockwise rotation of the binary
axis since that epoch.

* In the fixed frame, :math:`w_{\rm ref}(t)` is the source position
  at time :math:`t` relative to the binary axis at ``tref``.
  The :ref:`geometry method <light-curve-geometry>` returns these
  positions in ``geom.source`` for all input times.
* In the instantaneous lens frame, the binary axis is the real axis
  at each epoch. The magnification calculation uses
  :math:`w(t)=w_{\rm ref}(t)\,e^{-i\theta_L(t)}` and the projected
  separation :math:`s(t)`.

.. figure:: _static/coordinates_rotation.svg
   :width: 100%
   :alt: The reference frame shows the track and lens axis both tilted by 30 degrees. Rotating the view clockwise by 30 degrees puts both directions parallel to the horizontal axis.

   The two panels show the reference frame and the lens frame at the
   same epoch. For :math:`\alpha=\theta_L=30^\circ`, the unperturbed
   source motion (maroon arrow) is parallel to the lens axis.

Annual parallax and xallarap add displacements along and perpendicular
to the unperturbed trajectory. The source coordinates in the two
frames are

.. math::

   \begin{aligned}
   \tau &= (t-t_0)/t_E + \Delta\tau_{\rm par} + \Delta\tau_{\rm xal},\\
   \beta &= u_0 + \Delta\beta_{\rm par} + \Delta\beta_{\rm xal},\\
   w_{\rm ref}(t) &= (\tau+i\beta)\,e^{i\alpha},\\
   w(t) &= (\tau+i\beta)\,e^{i[\alpha-\theta_L(t)]}.
   \end{aligned}

Here :math:`t_0` and :math:`u_0` refer to the unperturbed trajectory.
The time of closest approach can shift when parallax or xallarap is
included. The :ref:`binary example <binary-motion-example>` shows the
trajectories and caustics in the fixed frame.

In the :doc:`trajectory functions <api/trajectory>`, ``alpha0`` specifies
the initial orientation of the lens axis and ``alpha`` specifies the
direction of source motion relative to that axis. Set ``alpha0=0`` in
the orbital function to obtain :math:`\theta_L(t)`.

.. _vbm-coordinates:

Comparing with VBMicrolensing
-----------------------------

For a source position :math:`w`, use
``VBM.BinaryMag2(s, q, w.real, w.imag, rho)``.
The VBM `binary lens coordinates`_ and the microJAX lens frame agree.

For ``VBM.BinaryLightCurve``, keep :math:`u_0` and add :math:`\pi` to
the microJAX angle. The VBM `trajectory equations`_
give :math:`y_1+i y_2=-(\tau+i u_0)e^{i\alpha_{\rm VBM}}`.
The corresponding angle conversion is

.. math::

   \alpha_{\rm VBM}=(\alpha_{\rm microJAX}+\pi)\bmod 2\pi.

.. figure:: _static/coordinates_angles.svg
   :width: 100%
   :alt: At positive impact parameter and zero angle microJAX moves right above the binary. VBM moves left below it at zero angle and matches microJAX at pi.

   All three panels use the same positive :math:`u_0`. The trajectories
   for :math:`\alpha_{\rm microJAX}=0` (left) and
   :math:`\alpha_{\rm VBM}=\pi` (right) coincide. For
   :math:`\alpha_{\rm VBM}=0` (middle), both coordinates have the
   opposite signs.

For a static binary, changing :math:`(u_0,\alpha)` to
:math:`(-u_0,-\alpha)` reflects the rectilinear trajectory across
the binary axis and leaves the magnification unchanged. The following
example therefore compares both source coordinates at three epochs.

.. code-block:: python

   import jax
   jax.config.update("jax_enable_x64", True)
   import numpy as np
   import VBMicrolensing
   from microjax.trajectory import source_trajectory

   VBM = VBMicrolensing.VBMicrolensing()
   t0, tE, u0 = 8400.0, 20.0, 0.4
   q, s, alpha, rho = 1/3, 1.2, np.pi/6, 0.01
   times = t0 + tE * np.array([-0.5, 0., 0.5])
   w = source_trajectory(times, t0, tE, u0, alpha)

   alpha_vbm = (alpha + np.pi) % (2 * np.pi)
   vbm_params = [
       np.log(s), np.log(q), u0, alpha_vbm, np.log(rho), np.log(tE), t0,
   ]
   _, y1, y2 = VBM.BinaryLightCurve(vbm_params, times.tolist())
   w_vbm = np.asarray(y1) + 1j * np.asarray(y2)
   np.testing.assert_allclose(w_vbm, w, rtol=0, atol=1e-12)

VBM uses natural logarithms for four entries and a different parameter
order. This example uses the standard centre-of-mass trajectory.
``BinaryLightCurveW`` has a separate wide-binary reference point.

Orbital rates and parallax
~~~~~~~~~~~~~~~~~~~~~~~~~~

For ``BinaryLightCurveOrbital`` and ``BinaryLightCurveKepler``,
apply the same angle conversion at the reference epoch. The microJAX
rate ``w2`` describes the rotation of the binary axis in the fixed
frame. The `VBM rate`_ :math:`\gamma_2` describes the rotation of the
source trajectory in the lens frame, so :math:`\gamma_2=-w_2`.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Quantity
     - microJAX to VBM
   * - Projected rates
     - Use :math:`\gamma_1=w_1` and :math:`\gamma_2=-w_2`, in inverse days.
   * - Line-of-sight motion
     - Use :math:`\gamma_3=w_3` with the same choice of positive line of sight.
   * - Keplerian ratios
     - :math:`r_s` corresponds to ``szs`` and :math:`a_s` to ``ar``.
   * - Annual parallax
     - Keep ``piEN, piEE`` in that order for the `north–east basis`_
       (``VBM.parallaxsystem = 1``).

For a first comparison, set ``tref = t0_par = t0`` and both parallax
components to zero. Check the positions and separations. When adding
parallax, match the sky coordinates, time convention and ephemeris.

The following implementation details depend on the VBM version.

* **Reference epoch.** `VBM 5.3.5`_ evolves the orbit from ``t0_par``.
  The `VBM 5.7 implementation`_ uses ``t0``.
* **Circular orbits.** VBM 5.3.5 replaces negative :math:`\gamma_3`
  with a small positive value. For that version, use :math:`|w_3|`.
  Reflecting the orbit through the sky plane leaves its projection unchanged.
* **Keplerian orbits.** The `VBM Kepler solver`_ adds :math:`10^{-8}`
  to the semimajor axis ratio. Pass ``ar - 1e-8`` to compensate for this
  offset in versions that apply it.

.. _third-lens-coordinates:

Locating a third lens
---------------------

The separations :math:`s` and :math:`s_3` are measured from lens 1
to lenses 2 and 3, respectively. The angle :math:`\psi` is measured
counterclockwise from the positive :math:`x` axis towards lens 3.
The origin for the source trajectory is the centre of mass of lenses
1 and 2.

.. math::

   z_2-z_1=s,\qquad z_3-z_1=s_3\,e^{i\psi}.

.. figure:: _static/coordinates_triple.svg
   :width: 100%
   :alt: The two separations s and s3 start at lens 1. The angle psi opens from the horizontal binary axis toward lens 3. The source origin O lies between lenses 1 and 2.

   For :math:`z_1=-0.3` and :math:`z_3-z_1=0.9+0.6i`, the position of
   lens 3 is :math:`z_3=0.6+0.6i`.

microJAX and `VBM TripleLightCurve`_ use the same geometry. microJAX
appends :math:`(q_3,s_3,\psi)` with :math:`q_3=m_3/m_1`, while VBM
appends :math:`(\ln s_3,\ln q_3,\psi)`. Apply the
:ref:`angle conversion <vbm-coordinates>` for :math:`\alpha` only.

.. code-block:: python

   q3 = 0.02
   d13 = 0.9 + 0.6j  # from lens 1 to lens 3
   s3, psi = abs(d13), np.angle(d13)
   parameters = [t0, tE, u0, q, s, alpha, rho, q3, s3, psi]
   vbm_triple_params = vbm_params + [np.log(s3), np.log(q3), psi]

See the :ref:`triple-lens example <triple-example>` for a full light
curve and its derivatives.

.. _triple-midpoint-migration:

.. note::

   **Saved fits using the old midpoint convention.** Both parameter
   arrays have ten entries, so microJAX cannot tell them apart. Convert
   the final two entries together before reusing a fit. The other eight
   entries stay unchanged.

   .. code-block:: python

      from microjax.lens_geometry import third_lens_from_midpoint

      # The third lens in the figure lies 0.3 right and 0.6 above the midpoint.
      r3, psi_old = abs(0.3 + 0.6j), np.angle(0.3 + 0.6j)
      s3, psi = third_lens_from_midpoint(s, r3, psi_old)

.. _binary lens coordinates: https://github.com/valboz/VBMicrolensing/blob/main/docs/python/BinaryLenses.md
.. _trajectory equations: https://github.com/valboz/VBMicrolensing/blob/main/docs/python/LightCurves.md#binary-lens-light-curve
.. _VBM rate: https://github.com/valboz/VBMicrolensing/blob/main/docs/python/OrbitalMotion.md
.. _north–east basis: https://github.com/valboz/VBMicrolensing/blob/main/docs/python/Parallax.md#parallax-system
.. _VBM 5.3.5: https://pypi.org/project/VBMicrolensing/5.3.5/
.. _VBM 5.7 implementation: https://github.com/valboz/VBMicrolensing/blob/05e397968358ca38c87b268d7432f65cb7bc6786/VBMicrolensing/lib/VBMicrolensingLibrary.cpp#L5154-L5167
.. _VBM Kepler solver: https://github.com/valboz/VBMicrolensing/blob/05e397968358ca38c87b268d7432f65cb7bc6786/VBMicrolensing/lib/VBMicrolensingLibrary.cpp#L5181-L5184
.. _VBM TripleLightCurve: https://github.com/valboz/VBMicrolensing/blob/05e397968358ca38c87b268d7432f65cb7bc6786/VBMicrolensing/lib/VBMicrolensingLibrary.cpp#L6113-L6130
