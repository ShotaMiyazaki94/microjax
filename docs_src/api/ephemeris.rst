Earth ephemerides
=================

.. currentmodule:: microjax.trajectory

The :ref:`binary example <a-moving-binary-with-parallax-and-xallarap>`
uses :func:`~microjax.earth_observer` with the bundled Earth ephemeris.
For a custom table, pass a ``HeliocentricEphemeris`` instance as ``eph``.

For annual parallax, ``earth_observer`` and the light-curve functions
use dates minus 2450000. The lower-level ``EarthOrbitalParallaxProjector`` and
``earth_orbital_parallax_offsets`` use full Julian dates.

Ephemerides and projection
--------------------------

.. autofunction:: load_builtin_earth_ephemeris

.. autofunction:: load_horizons_vectors_file

.. autoclass:: HeliocentricEphemeris
   :members: from_horizons_vectors_table

.. autoclass:: EarthOrbitalParallaxProjector
   :no-members:

.. autofunction:: earth_orbital_parallax_offsets

Keplerian approximation for Earth
---------------------------------

.. autofunction:: set_parallax

.. autofunction:: compute_parallax

.. autofunction:: peri_vernal

.. autofunction:: getpsi

.. autofunction:: prepare_projection_basis

.. autofunction:: project_earth_position
