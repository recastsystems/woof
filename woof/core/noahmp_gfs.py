"""GFS v17 Noah-MP (lsm 2) on the GPU: ccpp-physics ``noahmpdrv_run``, one thread a column.

Experimental, opt-in: nothing in an existing suite calls this module.  It is the land piece of the gfs_v17 suite.

SOURCE AND LICENCE.  The kernel ``kernels/noahmp_gfs/noahmp_gfs_gen.cuh`` is a mechanical transcription
(tools/noahmp_gfs/f2cu_noahmp.py) of ufs-community/ccpp-physics 8b1a00854f
physics/SFC_Models/Land/Noahmp/{noahmpdrv.F90 (noahmpdrv_run, transfer_mp_parameters, penman),
module_sf_noahmplsm.F90, module_sf_noahmp_glacier.F90} and physics/SFC_Layer/UFS/sfc_diff.f (stability), all
in the Apache-2.0 ccpp-physics repository (NOTICE in kernels/noahmp_gfs).  This in-tree GFS Noah-MP is the
Noah-MP 4.x lineage NOAA carries in its physics; it is not the UCAR-licensed NCAR/noahmp v5, which this package
does not use and which was not read.  ``noahmptable.tbl`` is the same repository's table file.

WHAT RUNS.  ``noahmpdrv_run``'s column body for each column ``i`` with ``flag_iter(i) .and. dry(i)``: table
transfer, Noah-MP (``noahmp_sflx``) or the glacier model on the IGBP ice category, then the driver's GFS surface
stability (``gfs_stability``, iopt_sfc 3) that rewrites cm/ch/rb/fm/fh/ustar/stress/fm10/fh2 over land, the unit
changes and Penman potential evaporation.  Arguments keep noahmpdrv_run's names, units and Fortran layout
(``(im)`` and column-fastest ``(im, k)`` arrays; snow arrays ``(im, -2:0)``, snow+soil ``(im, -2:4)``).

OPTIONS.  The GFS v17 option set (the lsm 2 block of the CCPP SCM namelist input_GFS_v17_p8_ugwpv1_tempo.nml, NCAR/ccpp-scm 23afadd4) is compiled in as macros, so
the compiler drops every branch GFS does not take.  Only this verified set is accepted unless
``allow_unverified_options`` is given.

PRECISION.  ``"f64"`` (strict): binary64, no contraction, the engine's glibc-equal exp/log/pow
(glibc_flt64.cuh) and fdlibm log10 on it, so a call reproduces gfortran -O2 -fdefault-real-8 word for word on
99.5 % of words of 2,048 real columns and to <= 3e-13 relative on the rest.  ``"f64-fast"``: binary64 with FMA and
CUDA's libm.  ``"f32"``: binary32 with FMA and CUDA's libm; ``1 - exp(a)`` is evaluated as ``-expm1(a)`` there
(binary64 keeps the source form), because in binary32 GFS's canopy snow interception ``1-exp(-snow*dt/maxsno)``
cancels to 0 for drizzle-level snow and its ``canice > 0`` switch then picks the other wet-canopy branch.  Against
the binary64 Fortran: one call within 4.5e-4 K skin, 0.012 W m-2 fluxes; 240 free-running calls within 0.042 K
skin, 0.11 K soil, 0.74 W m-2 fluxes (2,048 columns).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from woof.core import noahmp_gfs_tables as _tables

KDIR = Path(__file__).resolve().parent / "kernels" / "noahmp_gfs"
GLIBC64 = Path(__file__).resolve().parent / "kernels" / "glibc_flt64.cuh"

#: GFS v17 Noah-MP option words (iopt_* in noahmpdrv_run; the last six are noahmpdrv_run's own fixed words).
GFS_V17_OPTIONS = {
    "DVEG": 4, "CRS": 2, "BTR": 1, "RUN": 1, "SFC": 3, "FRZ": 1, "INF": 1, "RAD": 3, "ALB": 1, "SNF": 4,
    "TBOT": 2, "STC": 3, "TRS": 2, "DIAG": 2,
    "RSF": 4, "SOIL": 1, "PEDO": 1, "CROP": 0, "GLA": 2, "Z0M": 1,
}

#: Layer set-up GFS v17 runs (noahmpdrv_run: zsoil -0.1,-0.4,-1.0,-2.0 m; 3 snow layers; lsnowl -2).
NSOIL, NSNOW, LSNOWL = 4, 3, -2
ZSOIL = (-0.1, -0.4, -1.0, -2.0)

#: Prognostic Noah-MP state carried step to step and through restart: (noahmpdrv_run name, extent of dim 2 or 0).
STATE_FIELDS = (
    ("weasd", 0), ("snwdph", 0), ("tskin", 0), ("tsurf", 0), ("canopy", 0), ("zorl", 0),
    ("smc", NSOIL), ("stc", NSOIL), ("slc", NSOIL),
    ("snowxy", 0), ("tvxy", 0), ("tgxy", 0), ("canicexy", 0), ("canliqxy", 0), ("eahxy", 0), ("tahxy", 0),
    ("cmxy", 0), ("chxy", 0), ("fwetxy", 0), ("sneqvoxy", 0), ("alboldxy", 0), ("qsnowxy", 0), ("wslakexy", 0),
    ("zwtxy", 0), ("waxy", 0), ("wtxy", 0), ("tsnoxy", NSNOW), ("zsnsoxy", NSNOW + NSOIL), ("snicexy", NSNOW),
    ("snliqxy", NSNOW), ("lfmassxy", 0), ("rtmassxy", 0), ("stmassxy", 0), ("woodxy", 0), ("stblcpxy", 0),
    ("fastcpxy", 0), ("xlaixy", 0), ("xsaixy", 0), ("taussxy", 0), ("smoiseq", NSOIL), ("smcwtdxy", 0),
    ("deeprechxy", 0), ("rechxy", 0),
)


class NoahmpGFS:
    """Compile once; ``bind`` device arrays by noahmpdrv_run argument name; ``launch`` once per surface pass."""

    def __init__(self, precision: str = "f64", options: dict | None = None, *, allow_unverified_options=False,
                 table_file: str | Path | None = None):
        import cupy as cp
        self.cp = cp
        if precision not in ("f64", "f64-fast", "f32"):
            raise ValueError(f"GFS Noah-MP precision {precision!r}: use 'f64', 'f64-fast' or 'f32'")
        self.rt = np.float32 if precision == "f32" else np.float64
        opts = dict(GFS_V17_OPTIONS)
        if options:
            opts.update({k.upper(): int(v) for k, v in options.items()})
        if opts != GFS_V17_OPTIONS and not allow_unverified_options:
            raise ValueError("only the GFS v17 Noah-MP option set is verified against the Fortran reference; "
                             f"asked {opts}")
        self.options = opts
        self.precision = precision
        self.layout = json.loads((KDIR / "noahmp_gfs_layout.json").read_text())
        tm = json.loads((KDIR / "noahmp_gfs_table_map.json").read_text())
        tabs = _tables.build_tables(table_file or (KDIR / "noahmptable.tbl"), self.layout, tm)
        rec = _tables.pack_tables(tabs, self.layout, fp32=(precision == "f32"))
        self.d_tables = cp.asarray(rec.view(np.uint8))
        self.d_fpvs = cp.asarray(_tables.fpvs_table().view(np.uint8))
        src = (KDIR / "noahmp_gfs_gen.cuh").read_text()
        if precision == "f64":
            src = GLIBC64.read_text() + "\n#define NMP_GLIBC64 1\n" + src
        flags = ["-std=c++17", "-diag-suppress=177,550,549"]
        flags.append("--fmad=false" if precision == "f64" else "--fmad=true")
        if precision == "f64-fast":
            flags.append("-DNMP_FAST")
        if precision == "f32":
            flags.append("-DNMP_FP32")
        flags += [f"-DNMP_OPT_{k}={v}" for k, v in sorted(opts.items())]
        self.source_sha256 = hashlib.sha256(src.encode()).hexdigest()
        from woof.certify.kernel_manifest import record_module
        self.module = cp.RawModule(code=src, options=tuple(flags), backend="nvrtc")
        record_module('gfs_v17:noahmp_gfs:__init__', source=src, options=tuple(flags), module=self.module)
        self.kernel = self.module.get_function("noahmpdrv_run_kernel")
        self._args = None
        self._ncol = 0

    # ---- argument table --------------------------------------------------------------------------
    def arg_specs(self):
        return list(self.layout["drv_args"])

    def bind(self, arrays: dict, scalars: dict, ncol: int):
        """arrays: noahmpdrv_run array argument -> cupy array (float64, or float32 for 'f32'; int32; bool;
        Fortran layout, contiguous);
        scalars: scalar argument -> value.  Optional outputs may be omitted (not written).  ``errflg`` is made
        here.  Packs the pointer table once (one small upload); ``launch`` then only launches."""
        cp = self.cp
        fields, keep = [], {}
        for f in self.layout["drv_args"]:
            nm = f["name"]
            if f["kind"] in ("array", "scalar_ptr"):
                fields.append((nm, np.uint64))
            else:
                fields.append((nm, {"real_t": self.rt, "double": np.float64, "int": np.int32,
                                    "bool": np.bool_}[f["ctype"]]))
        rec = np.zeros(1, np.dtype(fields, align=True))
        self._errflg = cp.zeros(1, cp.int32)
        for f in self.layout["drv_args"]:
            nm = f["name"]
            if f["kind"] == "array":
                a = arrays.get(nm)
                if a is None:
                    if not f.get("optional"):
                        raise KeyError(f"noahmpdrv_run array {nm} not given")
                    continue
                want = {"real_t": self.rt, "double": np.float64, "int": np.int32, "bool": np.bool_}[f["ctype"]]
                if a.dtype != want or not a.flags.c_contiguous:
                    raise TypeError(f"{nm}: need contiguous {np.dtype(want).name}, got {a.dtype}")
                rec[nm] = a.data.ptr
                keep[nm] = a
            elif f["kind"] == "scalar_ptr":
                rec[nm] = self._errflg.data.ptr
            else:
                if nm == "im":
                    rec[nm] = ncol
                elif nm == "lsnowl":
                    rec[nm] = scalars.get(nm, LSNOWL)
                elif nm == "km":
                    rec[nm] = scalars.get(nm, NSOIL)
                else:
                    rec[nm] = scalars[nm]
        self._keep = keep
        self._args = cp.asarray(rec.view(np.uint8))
        self._ncol = ncol

    def launch(self, stream=None, threads: int = 128):
        if self._args is None:
            raise RuntimeError("bind() first")
        blocks = (self._ncol + threads - 1) // threads
        if stream is None:
            self.kernel((blocks,), (threads,), (self.d_tables, self.d_fpvs, self._args))
        else:
            with stream:
                self.kernel((blocks,), (threads,), (self.d_tables, self.d_fpvs, self._args))
