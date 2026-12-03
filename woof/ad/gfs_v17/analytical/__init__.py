# SPDX-License-Identifier: Apache-2.0
"""Opt-in fast pure-FP32 generator-emitted GFS v17 AD twins (WOOF_GFS_V17_ANALYTICAL_AD=1)."""
from woof.ad.gfsv17_drag_photochem.drag_fast import UgwpAdFastTwin
from woof.ad.gfsv17.noahmp_fast import NoahmpAdFastTwin
__all__ = ["UgwpAdFastTwin", "NoahmpAdFastTwin"]


def __getattr__(name):
    # SatmedmfAnalyticalF32Twin needs woof hex, so it is imported on first use, not with this package.
    if name == "SatmedmfAnalyticalF32Twin":
        from .satmedmf_ad_fast import SatmedmfAnalyticalF32Twin
        return SatmedmfAnalyticalF32Twin
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
