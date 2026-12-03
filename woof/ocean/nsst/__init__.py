"""GFS near-surface sea temperature (NSST) on the GPU: the diurnal warm layer and
the cool skin over open water, as GFS v17 runs it (nstf_name = 2,1,0,0,0).

A port of ccpp-physics sfc_nst_pre, sfc_nst and sfc_nst_post (Apache-2.0,
NOTICE-CCPP-NSST.txt) to one CUDA thread per surface point; one launch is one
pass of the GFS two-pass surface loop.  The column test
(tests/test_gfs_nsst_columns.py, tools/gfs_nsst_oracle/) holds the kernel to the
Fortran on real columns of the 60 km globe.

State.  The eighteen NSST prognostic fields GFS carries in its surface restart
(tref, xt, xs, xu, xv, xz, zm, xtts, xzts, dt_cool, z_c, c_0, c_d, w_0, w_d,
d_conv, ifd, qrain) plus the water skin temperature tsfco live in binary64
arrays named ``nsst_<name>`` in the physics driver's fields, so a checkpoint
carries them like every other field.

Start.  ``cold_start`` is GFS's NSST spin-up (nstf_name(2) = 1): no warm layer
and no cool skin (the scheme's own dtl_reset state: xt = xs = xu = xv = 0,
xz = z_w_max = 20 m, derivatives and coefficients zero, ifd = 0) and the
foundation temperature tref equal to the analysed sea surface temperature.

Numerics.  Strict numerics compile without contraction and with the WOOF
binary64 libm that equals glibc's exp, log and pow words; fast numerics use
CUDA's libm and contraction.  ``precision="f32"`` runs the same scheme in
binary32 arithmetic on the binary64 state (opt-in).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

INPUTS = ("ps", "u1", "v1", "t1", "q1", "cm", "ch", "fm", "fm10", "prsl1", "prslki", "prsik1",
          "prslk1", "stress", "sfcemis", "dlwflx", "sfcnsw", "rain", "wind", "tsfco", "xlon",
          "sinlat", "oceanfrac")
STATE = ("tsurf_wat", "tseal", "tsfc_wat", "tref", "xt", "xs", "xu", "xv", "xz", "zm", "xtts",
         "xzts", "dt_cool", "z_c", "c_0", "c_d", "w_0", "w_d", "d_conv", "ifd", "qrain", "qsurf",
         "gflux", "cmm", "chh", "evap", "hflx", "ep", "dtzm")
#: The fields GFS keeps in its surface restart (FV3GFS restart names), in that order.
PROGNOSTIC = ("tref", "z_c", "c_0", "c_d", "w_0", "w_d", "xt", "xs", "xu", "xv", "xz", "zm",
              "xtts", "xzts", "d_conv", "ifd", "dt_cool", "qrain")
#: History names and units (the GFS sfcf names where GFS writes one).
HISTORY = {"tref": ("tref", "K"), "dt_cool": ("dtcool", "K"), "z_c": ("zc", "m"),
           "xt": ("xt", "K m"), "xz": ("xz", "m"), "d_conv": ("dconv", "m"), "qrain": ("qrain", "W m-2"),
           "tsfco": ("tsea", "K"), "dt_warm": ("dtwarm", "K")}

FLAG_WET, FLAG_ITER, FLAG_GUESS, FLAG_LAKE = 1, 2, 4, 8

#: GFS v17 settings (UFS input.nml): nstf_name = 2,1,0,0,0; lseaspray; thsfc_loc default.
GFS_V17 = {"nstf_name1": 2, "nstf_name2": 1, "nstf_name4": 0, "nstf_name5": 0,
           "lseaspray": True, "thsfc_loc": True}

#: physcons constants as the GFS surface schemes receive them.
CON_HVAP, CON_CP, CON_RD, CON_RV = 2.5e6, 1004.6, 287.05, 461.5
CON_EPS = CON_RD / CON_RV
CON_EPSM1 = CON_RD / CON_RV - 1.0
CON_FVIRT = CON_RV / CON_RD - 1.0
CON_TICE, CON_SBC = 271.2, 5.6704e-8

_HERE = Path(__file__).resolve().parent


def module_source(fast: bool) -> str:
    kernels = _HERE.parent.parent / "core" / "kernels"
    return ("#define NSST_FAST %d\n" % int(bool(fast))
            + (kernels / "glibc_flt64.cuh").read_text(encoding="utf-8")
            + "\n" + (_HERE / "nsst.cu").read_text(encoding="utf-8"))


STRICT_OPTIONS = ("-std=c++17", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true")

_MODULES: dict = {}


def module():
    """The compiled unit for this process's numerics mode (one per device)."""
    import cupy as cp
    from woof import numerics
    from woof.certify.kernel_manifest import record_module
    fast = not numerics.is_strict()
    key = (int(cp.cuda.Device().id), fast)
    mod = _MODULES.get(key)
    if mod is None:
        source = module_source(fast)
        options = numerics.effective_options(STRICT_OPTIONS)
        mod = cp.RawModule(code=source, options=options)
        mod.get_function("gfs_nsst_pass_f64")
        record_module("gfs_nsst", source=source, options=options, module=mod)
        _MODULES[key] = mod
    return mod


def fpvs_table():
    """funcphys tbpvs (7501 binary64 words), the table the GFS surface schemes read."""
    from woof.core import satmedmf
    return satmedmf._table()


def cold_start(tsfco, *, xp=None):
    """NSST spin-up state (nstf_name(2) = 1) for skin temperatures ``tsfco``."""
    if xp is None:
        import cupy as xp
    t = xp.asarray(tsfco, dtype=xp.float64)
    state = {name: xp.zeros_like(t) for name in STATE}
    state["tref"][...] = t
    state["xz"][...] = 20.0
    state["tsfc_wat"][...] = t
    state["tsurf_wat"][...] = t
    state["tseal"][...] = t
    return state


def flags(wet, flag_iter, flag_guess, lake=None, *, xp=None):
    if xp is None:
        import cupy as xp
    f = (xp.asarray(wet, dtype=xp.uint8) * FLAG_WET
         + xp.asarray(flag_iter, dtype=xp.uint8) * FLAG_ITER
         + xp.asarray(flag_guess, dtype=xp.uint8) * FLAG_GUESS)
    if lake is not None:
        f = f + xp.asarray(lake, dtype=xp.uint8) * FLAG_LAKE
    return f.astype(xp.uint8)


def _pointer_table(arrays, names, n):
    import cupy as cp
    ptrs = []
    for name in names:
        a = arrays[name]
        if a.dtype != cp.float64 or a.size != n or not a.flags.c_contiguous:
            raise ValueError(f"NSST {name} must be a contiguous binary64 array of {n} points")
        ptrs.append(a.data.ptr)
    return cp.asarray(np.asarray(ptrs, dtype=np.uint64))


def run_pass(inputs: dict, state: dict, flag_bytes, *, timestep: float, kdt: int, solhr: float,
             nstf_name1: int = 2, nstf_name4: int = 0, nstf_name5: int = 0, lseaspray: bool = True,
             thsfc_loc: bool = True, precision: str = "f64", table=None):
    """One pass of the surface loop for NSST: sfc_nst_pre, sfc_nst, sfc_nst_post.

    ``inputs`` holds :data:`INPUTS` (rain is the liquid-water thickness on the
    step in metres, as GFS passes it); ``state`` holds :data:`STATE` and is
    updated in place.  Everything stays on the device.
    """
    import cupy as cp
    n = int(flag_bytes.size)
    if precision not in ("f64", "f32"):
        raise ValueError("NSST precision is f64 or f32")
    if not timestep > 0:
        raise ValueError("NSST timestep must be positive")
    if table is None:
        table = fpvs_table()
    pin = _pointer_table(inputs, INPUTS, n)
    pst = _pointer_table(state, STATE, n)
    fn = module().get_function("gfs_nsst_pass_" + precision)
    fn(((n + 127) // 128,), (128,),
       (pin, pst, flag_bytes, table, np.float64(timestep), np.float64(solhr), np.float64(CON_HVAP),
        np.float64(CON_CP), np.float64(CON_EPS), np.float64(CON_EPSM1), np.float64(CON_FVIRT),
        np.float64(CON_RD), np.float64(CON_TICE), np.float64(CON_SBC), np.int32(kdt),
        np.int32(nstf_name1), np.int32(nstf_name4), np.int32(nstf_name5), np.int32(bool(lseaspray)),
        np.int32(bool(thsfc_loc)), np.int32(n)))
    return state
