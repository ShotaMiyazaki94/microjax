Point sources and caustics
==========================

The first two functions use the :ref:`finite-source coordinates <lens-coordinates>`.
See :doc:`../coordinates` for the distinction between the centre of mass
and the midpoint.

.. autofunction:: microjax.point_source.mag_point_source

.. autofunction:: microjax.point_source.critical_and_caustic_curves

.. _midpoint-frame:

Lens mapping
------------

These functions use the **midpoint** of lenses 1 and 2 as the origin.
Subtract :math:`s(1-q)/[2(1+q)]` from a centre-of-mass coordinate to
convert it to this frame. The secondary is at ``+a`` and the primary at
``-a``, with ``a = s/2``.

.. autofunction:: microjax.point_source.lens_eq

.. autofunction:: microjax.point_source.lens_eq_det_jac

Tracking critical curves
------------------------

``critical_and_caustic_curves`` uses the following function to connect
roots at successive sampling angles.

.. py:module:: microjax.utils

.. autofunction:: match_points
