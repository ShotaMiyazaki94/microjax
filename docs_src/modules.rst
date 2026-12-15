API reference
=============

.. list-table:: Finite-source magnification
   :header-rows: 1

   * - Input
     - Binary lens
     - Triple lens
   * - Event parameters and times
     - :func:`~microjax.binary_lightcurve`
     - :func:`~microjax.triple_lightcurve`
   * - Source positions :math:`w=x+iy`
     - :func:`~microjax.mag_binary`
     - :func:`~microjax.mag_triple`

For a binary with lens orbital motion, see the
:ref:`light-curve functions <event-light-curves>`. Both binary and
triple light curves support :ref:`parallax and xallarap
<a-moving-binary-with-parallax-and-xallarap>`.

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
