"""Locate the image regions that contribute to a finite-source integral.

The limb solver maps source angles to image positions. Tracking those
images gives the radial intervals to integrate. For a nonuniform source,
the lens equation maps each quadrature node back to a source radius.
"""
