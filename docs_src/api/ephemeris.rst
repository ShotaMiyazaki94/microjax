Earth ephemerides
=================

.. currentmodule:: microjax.trajectory

For annual parallax, start with :func:`set_parallax_ephem` and
:func:`parallax_offsets` as in the :ref:`binary example
<a-moving-binary-with-parallax-and-xallarap>`. The functions below
let you replace the bundled Earth orbit or inspect its projection.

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
