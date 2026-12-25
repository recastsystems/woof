"""RP3 on the RRFS suites: sea ice that covers part of a cell keeps its own skin temperature.

The stored skin temperature of such a cell is the mean of ice and water. The fork hands that mean back to the ice
(mpas_atmphys_lsm_shared.F:22-57) and to the surface layer's ice call (mpas_atmphys_driver_sfclayer.F:434-677), so half
ice at 250 K beside water at 271.4 K starts its next step from 260.7 K. The ice's own is what is left of the mean without
the water, whose temperature is the surface layer's; the two floors at low ice cover read the mean, as the fork's do.
seaice_v842.CORRECT_MODE_SOURCE is the same arithmetic on the MPAS suites. Exact mode never comes here.

SF2: MYNN-SFC works such a cell twice, as ice and as open water, and its driver takes the ice routine wherever the cell has
part ice. So the open water got the ice routine's fluxes too. ``open_water`` hands it the call without the ice.
"""
from functools import lru_cache

import numpy as np

from woof.backend import compilation_target as _compilation_target
from woof.hex import numerics as _hex_numerics

FINDING = "RP3"
OPEN_WATER = "SF2"
CUDA_SOURCE = """extern "C" __global__ void rrfs_part_ice_skin(const float *mean, const float *sst, const float *ice,
    float *own, float *water, float threshold, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !(ice[i] >= threshold) || ice[i] >= 1.0f) return;
    float t = mean[i], sea = fmaxf(sst[i], 271.4f);
    float skin = fmaxf(__fdiv_rn(__fsub_rn(t, __fmul_rn(__fsub_rn(1.0f, ice[i]), sea)), ice[i]), 221.4f);
    if (ice[i] < 0.2f && t < 253.15f) skin = 253.15f;
    if (ice[i] < 0.1f && t < 263.15f) skin = 263.15f;
    own[i] = skin;
    if (water) water[i] = sea;
}
"""
CUDA_OPTIONS = ("--std=c++17", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true")
FILENAME = "rrfs_part_ice_skin.cu"


@lru_cache(None)
def _module(device):
    import cupy as cp
    from ...cuda_backend.aot import direct_image
    from ..binary32_source import default_text
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(direct_image(default_text(CUDA_SOURCE), _hex_numerics.options(CUDA_OPTIONS),
                                 _compilation_target(device, xp=cp), filename=FILENAME))
    return module


def applies(call) -> bool:
    """Whether this run gives the ice its own skin temperature (correct mode, part ice on)."""
    return FINDING in getattr(call, "corrections", ()) and bool(call.options["config_frac_seaice"])


def open_water(sea, fields, corrections) -> None:
    """Take the ice out of the open water's own copy of MYNN-SFC's ``fields``: the call that follows is the water's alone.

    Only part-ice cells read that row on the way to the ice routine, so every other cell's answer keeps its bits."""
    if OPEN_WATER in corrections:
        sea[fields.index("xice")].fill(0)


def separate(mean, sst, ice, threshold, *, own, water=None):
    """Write the ice's own skin temperature to ``own`` (which may be ``mean``) and the water's to ``water``, on the cells
    partly under ice; every other cell is left as it is."""
    import cupy as cp
    n = mean.size
    for name, field in (("mean", mean), ("sst", sst), ("ice", ice), ("own", own), ("water", own if water is None else water)):
        # THE BREAKAGE THIS PREVENTS: a level-first or 64-bit view read as float32 cells gives the ice another cell's skin.
        if field.dtype != np.float32 or field.size != n or not field.flags.c_contiguous:
            raise ValueError(f"part ice: {name} must be {n} contiguous float32 cells, not {field.dtype} {field.shape}")
    if n:
        _module(int(cp.cuda.Device().id)).get_function("rrfs_part_ice_skin")(
            ((n + 127) // 128,), (128,),
            (mean, sst, ice, own, np.uintp(0) if water is None else water, np.float32(threshold), np.int32(n)))
