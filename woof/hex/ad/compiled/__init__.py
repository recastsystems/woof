# SPDX-License-Identifier: Apache-2.0
"""EXPERIMENTAL compiled reverse of hex's dynamical core and physics parameter AD (opt-in, off by default).

Covers:
  - Dry v841 dynamical core step (single-rank and multi-rank via :mod:`woof.hex.ad.compiled.halo_ad` H^T);
  - Differentiable physics parameter tangent & reverse (:mod:`woof.hex.ad.compiled.param_ad`) on
    real scheme-source literals with zero global monkey-patching (NVRTC only);
  - ``--compiled-model regional-moist`` (:mod:`woof.hex.ad.compiled.regional`): the regional moist step (limited-area
    dynamics with the boundary zone held, TEMPO v3.2.5 with GFS v17 settings, lagged heating), binary32, one card.
Nothing in this package is imported by the forecast. See docs/differentiable/COMPILED-REVERSE.md.
"""
from __future__ import annotations

from .door import COVERS, REVERSE_CHOICES, REVERSE_DEFAULT, CompiledRefusal, refuse

_LAZY_HALO = {
    "HaloAdjointPlan",
    "SameHostHaloAdjointLink",
    "ProcessHaloAdjointLink",
    "NcclHaloAdjointLink",
    "ObservingHaloExchanger",
    "partition_mesh_gpmetis",
    "build_partitioned_dry_dycores",
    "run_multi_rank_halo_transpose_test",
    "run_multi_rank_dycore_tl",
    "run_multi_rank_dycore_adjoint",
}
_LAZY_REGIONAL = {"RegionalMoistCompiledModel"}
_LAZY_PARAM = {
    "ParamSpec",
    "PARAM_SPECS",
    "ParamTLContext",
    "MynnSurfaceParamAD",
    "UgwpOroParamAD",
    "GfsSasParamAD",
    "UgwpNgwParamAD",
    "run_rrtmgp_chunked",
}


def __getattr__(name: str):
    if name in _LAZY_HALO:
        from . import halo_ad
        return getattr(halo_ad, name)
    if name in _LAZY_REGIONAL:
        from . import regional
        return getattr(regional, name)
    if name in _LAZY_PARAM:
        from . import param_ad
        return getattr(param_ad, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "COVERS",
    "REVERSE_CHOICES",
    "REVERSE_DEFAULT",
    "CompiledRefusal",
    "refuse",
    *sorted(_LAZY_HALO),
    *sorted(_LAZY_PARAM),
    *sorted(_LAZY_REGIONAL),
]
