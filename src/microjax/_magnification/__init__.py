"""Finite-source magnification for binary and triple lenses.

The public functions in ``microjax`` bind a CPU or GPU solver in ``api``.
Both solvers estimate the magnification from point-source images first
and integrate the extended images where that estimate is unreliable.
"""
