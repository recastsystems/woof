"""Tangent-linear and adjoint of GFS v17 Noah-MP (woof.core.noahmp_gfs, ccpp-physics noahmpdrv_run, lsm 2).

Experimental, opt-in.  Nothing in a forecast imports this module; with it off every forward is the engine's own.

WHAT IS DIFFERENTIATED.  The real GPU kernel: ``kernels/noahmp_gfs/noahmp_gfs_gen.cuh`` with the option words this
process's forecast runs compiled in (``woof.core.noahmp_gfs.suite_options``, the land heat correction included), one thread a column, in binary64 with the strict build's flags (no contraction, the engine's
glibc-equal exp/log/pow).  The derivative files in this folder were generated from that exact text by the engine's
generator (tools/ad/gfsv17/noahmp_twin.py; tools/ad/cuda-ad-gen): ``noahmp_gfs_tl.cu`` (forward mode, ad::Dual)
and ``noahmp_gfs_ad.cu`` (reverse mode, ad::RevVar on a per-thread tape).  Each names the forward text's sha256;
tests/test_ad_gfsv17_noahmp_pins.py fails when the forward changes.

THE TRAJECTORY.  A call's trajectory is its inputs: every noahmpdrv_run argument before the call (the land state
and the atmosphere, radiation and precipitation handed to it).  The tangent-linear evaluates the forward on them
and carries the tangent alongside; the adjoint re-runs the forward on them onto its tape and sweeps it backwards.

SWITCHES ARE HELD.  Every branch (snow layer creation and combination, phase change, canopy interception, the
vegetation and stability regimes, the glacier test, table lookups, limiters, min and max) is decided on the
trajectory's values, so the derivative is the one of the branch the forward took (adjoint-guide
exact-against-held.md: "the derivative along the branches the forecast took").  The integer state (snow layer
count snowxy is carried as a real but used as an integer) has zero derivative.

ROLES.  Active inputs: every real_t argument of noahmpdrv_run.  ``intent(in)`` arrays are inputs only; every
other real_t array is in-out (a column the forward does not run keeps its words: derivative 1).  Integer and
logical arrays, scalars and the tables are passive.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from woof.ad.kernels import DerivativeKernels

HERE = Path(__file__).resolve().parent / "noahmp"
KERNEL = "noahmpdrv_run_flat"
STEM = "noahmp_gfs"


def manifest() -> dict:
    return json.loads((HERE / "MANIFEST.json").read_text(encoding="utf-8"))


def forward_source_matches() -> bool:
    """True when the forward kernel text is the one the derivative files were generated from."""
    from woof.core import noahmp_gfs as fwd
    text = (fwd.KDIR / "noahmp_gfs_gen.cuh").read_text(encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest() == manifest()["forward_sha256"]


class ForwardChanged(RuntimeError):
    pass


class NoahmpGFSTwin:
    """TL and AD of ``NoahmpGFS(precision='f64')`` (strict) with GFS v17 options.

    ``values``: every noahmpdrv_run array argument by name (device arrays in the forward's layout and dtype),
    ``scalars``: every scalar argument (as NoahmpGFS.bind takes them, ``im`` included).  Optional diagnostic
    outputs the caller does not give are made here (zeros) so every output has a derivative.
    """

    def __init__(self, precision: str = "float64", *, held_phase_change: bool = False):
        if precision != "float64":
            raise ValueError("the GFS Noah-MP twin is proven in binary64 only; a binary32 twin is not offered")
        if not forward_source_matches():
            from woof import __version__
            raise ForwardChanged("woof/core/kernels/noahmp_gfs/noahmp_gfs_gen.cuh changed after its tangent-linear "
                                 "and adjoint were generated: regenerate them in a source checkout of woof "
                                 f"{__version__} (the generator is not in the wheel or sdist): python "
                                 "tools/ad/gfsv17/noahmp_twin.py, then its tests")
        from woof.core import noahmp_gfs as fwd
        fwd.derivative_options()  # refuses, by name, a process whose forecast runs another option set
        self.fwd = fwd
        self.held_phase_change = bool(held_phase_change)
        self.layout = json.loads((fwd.KDIR / "noahmp_gfs_layout.json").read_text(encoding="utf-8"))
        opts = ["-std=c++17", "-diag-suppress=177,550,549", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1",
                f"--pre-include={fwd.GLIBC64}", "-DNMP_GLIBC64=1"]
        opts += [f"-DNMP_OPT_{k}={v}" for k, v in sorted(fwd.suite_options().items())]
        if self.held_phase_change:
            opts.append("-DNOAHMP_HELD_PHASE_CHANGE=1")
        self.options = tuple(opts)
        self.dk = DerivativeKernels(STEM, options=self.options, precision="float64", generated_dir=HERE,
                                    column_local=(KERNEL,), route="rawmodule")
        args = self.dk.args(KERNEL)
        self.active_in = [a["name"] for a in args if a["role"] == "in"]
        self.active_inout = [a["name"] for a in args if a["role"] == "inout"]
        self._tabs = None

    # ---- tables (the forward's own packing) -------------------------------------------------------------------
    def tables(self):
        if self._tabs is None:
            import cupy as cp
            from woof.core import noahmp_gfs_tables as _tables
            tm = json.loads((self.fwd.KDIR / "noahmp_gfs_table_map.json").read_text())
            tabs = _tables.build_tables(self.fwd.KDIR / "noahmptable.tbl", self.layout, tm)
            rec = _tables.pack_tables(_tables.land_tables(tabs, self.fwd.derivative_options()), self.layout,
                                      fp32=False)
            self._tabs = (cp.asarray(rec.view(np.uint8)), cp.asarray(_tables.fpvs_table().view(np.uint8)))
        return self._tabs

    def _values(self, values: dict, ncol: int) -> dict:
        import cupy as cp
        tb, fp = self.tables()
        v = {"tb": tb, "fp": fp, "errflg": cp.zeros(1, cp.int32)}
        for f in self.layout["drv_args"]:
            if f["kind"] != "array":
                continue
            nm = f["name"]
            if nm in values:
                v[nm] = values[nm]
            elif f.get("optional") or f["intent"] == "out":
                ext = dict(self.fwd.STATE_FIELDS, albedo_direct_snow_ccpp=2, albedo_diffuse_snow_ccpp=2)
                shape = (ncol,) if f["rank"] == 1 else (ext[nm], ncol)
                v[nm] = cp.zeros(shape, np.float64)
            else:
                raise KeyError(f"noahmpdrv_run array {nm} not given")
        return v

    def _scalars(self, scalars: dict, ncol: int) -> dict:
        s = dict(scalars)
        s["im"] = ncol
        s.setdefault("km", self.fwd.NSOIL)
        s.setdefault("lsnowl", self.fwd.LSNOWL)
        return s

    @staticmethod
    def _grid(ncol: int, threads: int = 64):
        return ((ncol + threads - 1) // threads,), (threads,)

    def tangent(self, values: dict, tangents: dict, scalars: dict, ncol: int):
        """(outputs, output tangents): the forward's outputs on ``values`` and the tangent-linear of ``tangents``."""
        g, b = self._grid(ncol)
        return self.dk.tangent(KERNEL, g, b, self._values(values, ncol), tangents, self._scalars(scalars, ncol))

    def adjoint(self, values: dict, seeds: dict, scalars: dict, ncol: int, *, max_nodes: int = 32_768,
                chunk: int = 1024):
        """(outputs, gradients, info): adjoint of the call at ``values`` applied to output adjoints ``seeds``.

        Columns are swept ``chunk`` at a time (the tape is per thread: ``max_nodes`` x 32 bytes each)."""
        import cupy as cp
        vals = self._values(values, ncol)
        sc = self._scalars(scalars, ncol)
        outs, grads, info = {}, {}, {"peak_nodes": 0, "chunks": 0}
        for c0 in range(0, ncol, chunk):
            c1 = min(ncol, c0 + chunk)
            n = c1 - c0
            sub = lambda a: cp.ascontiguousarray(a[..., c0:c1])
            v = {k: (sub(a) if (k not in ("tb", "fp", "errflg") and hasattr(a, "ndim")) else a)
                 for k, a in vals.items()}
            sd = {k: sub(a) for k, a in seeds.items()}
            s = dict(sc)
            s["im"] = n
            g, b = self._grid(n)
            o, gr, inf = self.dk.adjoint(KERNEL, g, b, v, sd, s, scatter="direct", max_nodes=max_nodes)
            for k, a in o.items():
                outs.setdefault(k, cp.empty(vals[k].shape, a.dtype))[..., c0:c1] = a
            for k, a in gr.items():
                grads.setdefault(k, cp.empty(vals[k].shape, a.dtype))[..., c0:c1] = a
            info["peak_nodes"] = max(info["peak_nodes"], inf["peak_nodes"])
            info["chunks"] += 1
        info["max_nodes"] = max_nodes
        return outs, grads, info
