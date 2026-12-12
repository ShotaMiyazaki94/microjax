Trajectories
============

.. py:module:: microjax.trajectory

Annual parallax
---------------

Use ``set_parallax_ephem`` once per event, then call ``compute_parallax_ephem``
for each trial pair ``(piEN, piEE)``. Add the returned offsets to the
along-track and transverse coordinates before rotating into the lens frame.

.. math::

   w(t) = \left[\frac{t-t_0}{t_E} + \Delta\tau(t)
          + i\bigl(u_0 + \Delta\beta(t)\bigr)\right] e^{i\alpha}.

Pass :math:`w(t)` to the :ref:`source-position functions <source-position-api>`.
Use floating-point times and keep them within the ephemeris range.

.. autofunction:: set_parallax_ephem

.. autofunction:: compute_parallax_ephem

Lens orbital motion
-------------------

Here ``alpha0`` is the angle of the **lens axis** in a fixed sky frame.
In the static light curve, ``alpha`` measures the **source trajectory**
from that axis. The ``_state`` functions rotate a sky trajectory into the
lens frame and return it alongside the orbital parameters. If the projected
separation varies, evaluate each source position with its own ``s_t``.

.. autofunction:: to_rotating_lens_frame

.. autofunction:: linear_orbital_motion

.. autofunction:: linear_orbital_motion_state

.. autofunction:: circular_orbital_motion_3d

.. autofunction:: circular_orbital_motion_3d_state

.. autofunction:: elliptic_orbital_motion_3d

.. autofunction:: elliptic_orbital_motion_3d_state

Ephemerides and projection
---------------------------

.. autofunction:: load_builtin_earth_ephemeris

.. autofunction:: load_horizons_vectors_file

.. autoclass:: HeliocentricEphemeris
   :members: from_horizons_vectors_table

.. autoclass:: EarthOrbitalParallaxProjector
   :no-members:

.. autofunction:: earth_orbital_parallax_offsets

Keplerian approximation for Earth
----------------------------------

The Keplerian approximation gives the same two types of offsets using
a fixed Earth orbit.

.. autofunction:: set_parallax

.. autofunction:: compute_parallax

.. autofunction:: peri_vernal

.. autofunction:: getpsi

.. autofunction:: prepare_projection_basis

.. autofunction:: project_earth_position

JIT aliases
-----------

These functions wrap the corresponding routines above in ``jax.jit`` and
accept the same arguments. For elliptic motion, ``kepler_newton_iter`` is static.

.. py:function:: earth_orbital_parallax_offsets_jit(...)
                 linear_orbital_motion_jit(...)
                 linear_orbital_motion_state_jit(...)
                 circular_orbital_motion_3d_jit(...)
                 circular_orbital_motion_3d_state_jit(...)
                 elliptic_orbital_motion_3d_jit(...)
                 elliptic_orbital_motion_3d_state_jit(...)
   :nocontentsentry:
