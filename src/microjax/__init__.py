# -*- coding: utf-8 -*-
"""Compute binary- and triple-lens microlensing magnifications with JAX.

Start with ``binary_lightcurve(parameters, times)`` or ``triple_lightcurve``.
Use ``earth_observer`` to include annual parallax in a light curve.
Use ``mag_binary`` or ``mag_triple`` if you already have source positions.
The ``make_*`` functions configure GPU evaluation or CPU status flags.
"""

from ._magnification.api import (
    binary_lightcurve,
    linear_binary_lightcurve,
    circular_binary_lightcurve,
    keplerian_binary_lightcurve,
    triple_lightcurve,
    mag_binary,
    mag_triple,
    make_mag_binary,
    make_mag_triple,
    make_binary_lightcurve,
    make_linear_binary_lightcurve,
    make_circular_binary_lightcurve,
    make_keplerian_binary_lightcurve,
    make_triple_lightcurve,
)
from ._magnification.gpu.config import BinaryMagConfig, TripleMagConfig
from ._magnification.cpu.result import CpuMagnificationResult
from .trajectory import set_parallax_ephem as earth_observer

__all__ = [
    "binary_lightcurve",
    "linear_binary_lightcurve",
    "circular_binary_lightcurve",
    "keplerian_binary_lightcurve",
    "triple_lightcurve",
    "earth_observer",
    "mag_binary",
    "mag_triple",
    "make_mag_binary",
    "make_mag_triple",
    "make_binary_lightcurve",
    "make_linear_binary_lightcurve",
    "make_circular_binary_lightcurve",
    "make_keplerian_binary_lightcurve",
    "make_triple_lightcurve",
    "BinaryMagConfig",
    "TripleMagConfig",
    "CpuMagnificationResult",
]

__version__ = "0.2.0"
__uri__ = ""
__author__ = "Shota Miyazaki and collaborators"
__email__ = "miyazaki@ir.isas.jaxa.jp"
__license__ = "MIT"
__description__ = "Auto-differentiable Microlensing Modeling Framework with JAX."
