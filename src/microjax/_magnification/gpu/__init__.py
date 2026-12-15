"""Evaluate finite-source binary and triple microlensing light curves on the GPU.

The multipole approximation handles most source positions. For the rest,
the solver traces the source limb, finds the illuminated arcs on each
image-plane ring, and integrates their brightness over radius.
"""
