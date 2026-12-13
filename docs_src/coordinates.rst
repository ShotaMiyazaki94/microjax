Lens and trajectory coordinates
===============================

The positive :math:`x` axis runs from lens 1 to lens 2. The origin :math:`O`
is their centre of mass. Face the direction of source motion (the maroon
arrow). For :math:`u_0>0`, the source passes to the left of :math:`O`.
For a fit made with VBMicrolensing, see :ref:`the angle conversion <vbm-coordinates>`.

.. figure:: _static/coordinates_binary.svg
   :width: 100%
   :alt: The source moves up and to the right at 30 degrees. The perpendicular from the origin O to the track points along positive beta.

   The maroon circle marks the source at closest approach to :math:`O`.
   With :math:`s=1.2` and :math:`q=1/3`, the two lenses lie at :math:`-0.3`
   and :math:`+0.9`.

The lens frame
--------------

Measure angular distances in units of the Einstein radius of the
**total lens mass**. The real axis points right and the imaginary axis
points up. Their orientation on the sky follows the binary.

The separation :math:`s` and mass ratio :math:`q=m_2/m_1` fix the
positions of the two lenses.

.. math::

   z_1=-\frac{q\,s}{1+q},\qquad
   z_2=\frac{s}{1+q}.

Use :math:`w=x+iy` measured from :math:`O` for ``mag_binary``,
``mag_triple`` and ``mag_point_source``. The critical curves and caustics
returned by ``critical_and_caustic_curves`` use the same origin. You can
plot the trajectory and the caustics together without a shift.

For the internal coordinates of ``lens_eq``, see :ref:`midpoint-frame`.

The source track
----------------

In the dashed coordinate frame above, :math:`+\tau` points along the
unperturbed motion. Turn left by :math:`90^\circ` to get :math:`+\beta`.
For a source moving right, a positive impact parameter :math:`u_0`
puts the track above the binary. A negative value puts it below.

Measure :math:`\alpha` counterclockwise from the positive binary axis
to :math:`+\tau`. Pass angles in **radians**. For a static binary and
straight track,

.. math::

   \tau=\frac{t-t_0}{t_E},\qquad \beta=u_0,\qquad
   w(t)=(\tau+i\beta)e^{i\alpha}.

At :math:`t_0` the source is at
:math:`w(t_0)=u_0(-\sin\alpha+i\cos\alpha)`.
In the figure, :math:`u_0=0.4` and :math:`\alpha=30^\circ` give
:math:`w(t_0)\simeq-0.20+0.346i`. After one Einstein time the source
has moved one unit along :math:`+\tau`.

.. _rotating-lens-coordinates:

When the lens turns
-------------------

Choose the binary axis at ``tref`` as the fixed reference direction.
Let :math:`\theta_L(t)` be the counterclockwise rotation of the binary
since that epoch. To express the same source in the instantaneous lens
frame, rotate its coordinates clockwise by that angle,
:math:`w=w_{\rm ref}\,e^{-i\theta_L(t)}`.

.. figure:: _static/coordinates_rotation.svg
   :width: 100%
   :alt: The reference frame shows the track and lens axis both tilted by 30 degrees. Rotating the view clockwise by 30 degrees puts both directions parallel to the horizontal axis.

   Two views of one epoch. The maroon arrow shows the original direction
   of travel. Here the lens has turned through :math:`30^\circ`, so the
   angle between that direction and the lens axis is zero.

Annual parallax and xallarap each supply an offset along and across
the track. Add these offsets before rotating into the lens frame.

.. math::

   \begin{aligned}
   \tau &= (t-t_0)/t_E + \Delta\tau_{\rm par} + \Delta\tau_{\rm xal},\\
   \beta &= u_0 + \Delta\beta_{\rm par} + \Delta\beta_{\rm xal},\\
   w(t) &= (\tau+i\beta)\,e^{i[\alpha-\theta_L(t)]}.
   \end{aligned}

Here :math:`t_0` and :math:`u_0` still describe the straight reference
track. The perturbed trajectory can reach its closest approach at a
different time. The :doc:`binary light curves <api/magnification>` pair
each :math:`w(t)` with its own projected separation :math:`s(t)`.

When constructing :doc:`trajectories by hand <api/trajectory>`, pass
``alpha0=0`` to the orbital function to get :math:`\theta_L(t)`.
Its ``alpha0`` specifies the initial **lens axis**. The trajectory angle
``alpha`` specifies the **source direction** relative to that axis.

.. _vbm-coordinates:

Comparing with VBMicrolensing
-----------------------------

**Given a source position** :math:`w`, use
``VBM.BinaryMag2(s, q, w.real, w.imag, rho)``.
The VBM `binary lens coordinates`_ and the microJAX lens frame agree.

**Given light-curve parameters**, keep :math:`u_0` and add :math:`\pi` to
the microJAX angle when calling ``VBM.BinaryLightCurve``. Its `trajectory equations`_
give :math:`y_1+i y_2=-(\tau+i u_0)e^{i\alpha_{\rm VBM}}`.
The extra half turn cancels that minus sign.

.. math::

   \alpha_{\rm VBM}=(\alpha_{\rm microJAX}+\pi)\bmod 2\pi.

.. figure:: _static/coordinates_angles.svg
   :width: 100%
   :alt: At positive impact parameter and zero angle microJAX moves right above the binary. VBM moves left below it at zero angle and matches microJAX at pi.

   All three panels use the same positive :math:`u_0`. The first and
   last give the same position at every time. The middle panel shows
   what happens if the numerical angle is copied unchanged.

A quick check is to compare both coordinates at several epochs.
A binary lens is symmetric across its axis, so a reflected track can
produce the same magnification.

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
rate ``w2`` turns the lens axis. The corresponding `VBM rate`_ turns the
track in the lens frame, so it has the opposite sign.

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

Three implementation details matter for close numerical comparisons.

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

Measure both separations from **lens 1**. The distance to lens 2 is
:math:`s`, and the distance to lens 3 is :math:`s_3`. Measure :math:`\psi`
counterclockwise from the positive :math:`x` axis towards lens 3.
The source track still uses the centre of mass of lenses 1 and 2.

.. math::

   z_2-z_1=s,\qquad z_3-z_1=s_3\,e^{i\psi}.

.. figure:: _static/coordinates_triple.svg
   :width: 100%
   :alt: The two separations s and s3 start at lens 1. The angle psi opens from the horizontal binary axis toward lens 3. The source origin O lies between lenses 1 and 2.

   Lens 1 is at :math:`-0.3`. Moving :math:`0.9` to the right and
   :math:`0.6` up from there puts lens 3 at :math:`0.6+0.6i`.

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
