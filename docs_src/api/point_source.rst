Point sources and caustics
==========================

The first two functions use the :ref:`finite-source coordinates <lens-coordinates>`.
See :doc:`../coordinates` for the lens positions and source trajectory.

.. autofunction:: microjax.point_source.mag_point_source

.. autofunction:: microjax.point_source.critical_and_caustic_curves

.. _midpoint-frame:

Lens mapping
------------

These functions use the **midpoint** of lenses 1 and 2 as the origin.
Its position is :math:`M=s(1-q)/[2(1+q)]` in the binary centre-of-mass
frame. To check an image :math:`z` of a source :math:`w`, pass :math:`z-M`
to ``lens_eq`` and compare its output with :math:`w-M`.
The primary is at ``-a`` and the secondary at ``+a``, with ``a = s/2``.

For a triple lens, the same geometry supplies the shift and all
the mapping parameters.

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
