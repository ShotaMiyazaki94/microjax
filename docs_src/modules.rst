API reference
=============

With observation times, start with :func:`~microjax.binary_lightcurve`
or :func:`~microjax.triple_lightcurve`. For orbital motion, parallax
or xallarap, see :doc:`api/trajectory`. With known source positions,
use :func:`~microjax.mag_binary` or :func:`~microjax.mag_triple`.

.. toctree::
   :maxdepth: 1

   api/magnification
   api/point_source
   api/trajectory
   api/likelihood

Lower-level routines
--------------------

.. toctree::
   :maxdepth: 1

   api/ephemeris
   api/multipole
   api/poly_solver
