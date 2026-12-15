Point sources and caustics
==========================

``mag_point_source`` and ``critical_and_caustic_curves`` use the
:ref:`same origin as the finite-source functions <lens-coordinates>`,
the centre of mass of lenses 1 and 2. See :doc:`../coordinates` for
the lens positions and source trajectory.

.. autofunction:: microjax.point_source.mag_point_source

.. autofunction:: microjax.point_source.critical_and_caustic_curves

.. _midpoint-frame:

Lens mapping
------------

``lens_eq`` and ``lens_eq_det_jac`` use the **midpoint** of lenses 1 and 2
as the origin. The primary is at ``-a`` and the secondary at ``+a``, with
``a = s/2``.

In the binary centre-of-mass frame, the midpoint is
:math:`M=s(1-q)/[2(1+q)]`. To check an image :math:`z` of a source
:math:`w`, pass :math:`z-M` to ``lens_eq`` and compare its output with
:math:`w-M`. For a triple lens, ``lens.shifted`` gives :math:`M` and
``lens.midpoint_params`` gives the lens parameters in the midpoint frame.

.. code-block:: python

   from microjax.lens_geometry import triple_lens_geometry
   from microjax.point_source import lens_eq

   lens = triple_lens_geometry(s, q, q3, s3, psi)
   w = lens_eq(z - lens.shifted, nlenses=3, **lens.midpoint_params) + lens.shifted

For saved fits with ``r3``, see :ref:`how to convert the third-lens
coordinates <triple-midpoint-migration>`.

.. autofunction:: microjax.point_source.lens_eq

.. autofunction:: microjax.point_source.lens_eq_det_jac

Tracking critical curves
------------------------

``critical_and_caustic_curves`` uses the following function to connect
roots at successive sampling angles.

.. py:module:: microjax.utils

.. autofunction:: match_points
