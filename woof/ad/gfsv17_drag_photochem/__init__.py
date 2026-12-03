# SPDX-License-Identifier: Apache-2.0
"""Tangent-linear and adjoint twins of GFS v17 schemes (suite gfs_v17): experimental, opt-in, off by default.

Nothing here is imported by a forecast; each twin differentiates the engine's own forward kernel, pinned by
sha256 in generated/MANIFEST.json (tests/test_ad_gfsv17_drag_photochem_pins.py).
"""
