Multipole approximation
=======================

The :doc:`finite-source functions <magnification>` automatically test
the multipole approximation. To call ``mag_hexadecapole`` directly,
supply the point-source images of the source centre in the
:ref:`midpoint frame <midpoint-frame>`. Near a caustic, the size of
the corrections does not bound the error.

.. autofunction:: microjax.multipole.mag_hexadecapole
