# SPDX-License-Identifier: Apache-2.0
"""Tangent-linear and adjoint of GFS_photochemistry as gfs_v17 binds it (experimental, opt-in).

The forward is the ``gfs_photochem_d64`` launch of :meth:`woof.core.gfs_v17_bind.GfsV17Bindings.photochemistry`:
NRL 2015 prognostic ozone (six coefficients, overhead-column term) and NRL stratospheric water vapour, with the
forcing's time and latitude interpolation fused in.  The twins are that kernel's generated derivative kernels
(woof/ad/gfsv17_drag_photochem/generated, ``tools/ad/gfsv17_drag_photochem/gen.py``), one thread per column with its own tape.

Active inputs: air pressure (``prsl``, through log-pressure and the forcing's vertical bracket), layer pressure
thickness ``dp`` (the overhead ozone column), temperature, ozone and specific humidity.  Outputs: the ozone and
vapour tendencies.  Switches held along the trajectory: the forcing's vertical bracket and its two clamps
(``wk1`` outside the table), ``min(prod(2), 0)``, the h2o scheme's ``p < prsmax`` and ``pltc(2) /= 0`` tests.
``GFS_photochemistry_post`` (tend_opt_photochem 1, ``x += dtp * ten``) is generated from its bound forward
(woof.ad.gfs_v17.generated.interstitials_gen).
"""
from __future__ import annotations

import numpy as np

from woof.ad.gfsv17_drag_photochem import _launch as L_

STEM = "gfs_photochem"
KERNEL = "gfs_photochem_d64"
ACTIVE = ("p", "dp", "t", "oz", "q")
OUTPUTS = ("ten_oz", "ten_q")
_BLOCK = 128
_IN = {"p": "p", "dp": "dp", "t": "t", "oz_in": "oz", "q_in": "q"}
_OUT = {"ten_oz": "ten_oz", "ten_q": "ten_q"}


_FAST_MOD_CACHE = {}


def _fast_f32_mod(device: int):
    import cupy as cp
    if device not in _FAST_MOD_CACHE:
        src = (L_.GEN / "gfs_photochem_fast_f32.cu").read_text(encoding="utf-8")
        with cp.cuda.Device(device):
            mod = cp.RawModule(code=src, options=("-std=c++17", "--fmad=true"))
            mod.compile()
        _FAST_MOD_CACHE[device] = mod
    return _FAST_MOD_CACHE[device]


class GfsPhotochemTwin:
    """Twin of one :class:`woof.core.gfs_photochem.GfsPhotochemistry` (built ``precision="double"``)."""

    def __init__(self, photo):
        if photo.precision != "double":
            raise ValueError("the photochemistry twin differentiates the binary64 forward")
        self.pc = photo
        self.meta = next(k for k in L_.meta(STEM)["kernels"] if k["name"] == KERNEL)
        self.stats = {}
        self._dev_f32 = None

    @staticmethod
    def _prec():
        from woof.ad.gfs_v17.pool import default_ad_dtype
        return "float32" if np.dtype(default_ad_dtype()) == np.float32 else "float64"

    def _passive(self, ncol, nlev, dtp, elapsed, *, lat_slice=None, precision="float64"):
        from woof.core import gfs_photochem as G
        pc = self.pc
        (_, n1, n2, tx1, tx2), (_, m1, m2, hx1, hx2) = pc.clock(elapsed)
        d, h = pc._dev, pc.h2of
        sc = np.float32 if precision == "float32" else np.float64
        lat_arr = d["lat"] if lat_slice is None else d["lat"][lat_slice[0]:lat_slice[1]]
        return {"ncol": np.int32(ncol), "nlev": np.int32(nlev), "dt": sc(dtp),
                "con_1ovg": sc(1.0 / G.CON_G), "pmaxl": sc(G.H2O_PMAXL),
                "prsmax": sc(G.H2O_PRSMAX), "lat_deg": lat_arr, "do_oz": np.int32(1 if pc.ozone else 0),
                "oz_lat": d["oz_lat"], "oz_plog": d["oz_plog"], "oz_data": d["oz_data"],
                "oz_nlat": np.int32(pc.oz.nlat), "oz_nlev": np.int32(pc.oz.nlev), "oz_ncf": np.int32(pc.oz.ncf),
                "oz_n1": np.int32(n1), "oz_n2": np.int32(n2), "oz_tx1": sc(tx1), "oz_tx2": sc(tx2),
                "do_h2o": np.int32(1 if h is not None else 0), "h_lat": d.get("h_lat"), "h_plog": d.get("h_plog"),
                "h_data": d.get("h_data"), "h_nlat": np.int32(h.nlat if h else 0),
                "h_nlev": np.int32(h.nlev if h else 0), "h_ncf": np.int32(h.ncf if h else 0),
                "h_n1": np.int32(m1), "h_n2": np.int32(m2), "h_tx1": sc(hx1), "h_tx2": sc(hx2)}

    def _args(self, vals, tans, ov, od, passive):
        args = []
        for a in self.meta["args"]:
            n, role = a["name"], a["role"]
            if role == "in":
                args += [vals[n], tans[n]]
            elif role == "out":
                args += [ov[n], od[n]]
            elif role == "passive_ptr":
                p = passive.get(n)
                args.append(np.uintp(0) if p is None else p)
            elif role == "passive_scalar":
                args.append(passive[n])
            else:
                raise ValueError(f"{KERNEL}: role {role} of {n}")
        return args

    @staticmethod
    def _c(x, dt=None):
        import cupy as cp
        return cp.ascontiguousarray(cp.asarray(x, dtype=(cp.float64 if dt is None else dt)))

    def _f32_tables(self):
        import cupy as cp
        if self._dev_f32 is None:
            d = self.pc._dev
            self._dev_f32 = {
                k: (None if v is None else cp.ascontiguousarray(v, dtype=cp.float32))
                for k, v in d.items()
            }
        return self._dev_f32

    def _fast_f32_tail(self, dtp, elapsed):
        from woof.core import gfs_photochem as G
        pc = self.pc
        (_, n1, n2, tx1, tx2), (_, m1, m2, hx1, hx2) = pc.clock(elapsed)
        d = self._f32_tables()
        h = pc.h2of
        def ptr(arr):
            return np.uintp(0) if arr is None else arr
        head = (
            np.float32(dtp), np.float32(1.0 / G.CON_G),
            np.float32(G.H2O_PMAXL), np.float32(G.H2O_PRSMAX),
            d["lat"],
        )
        tail = (
            np.int32(1 if pc.ozone else 0),
            ptr(d["oz_lat"]), ptr(d["oz_plog"]), ptr(d["oz_data"]),
            np.int32(pc.oz.nlat), np.int32(pc.oz.nlev), np.int32(pc.oz.ncf),
            np.int32(n1), np.int32(n2), np.float32(tx1), np.float32(tx2),
            np.int32(1 if h is not None else 0),
            ptr(d.get("h_lat")), ptr(d.get("h_plog")), ptr(d.get("h_data")),
            np.int32(h.nlat if h else 0), np.int32(h.nlev if h else 0), np.int32(h.ncf if h else 0),
            np.int32(m1), np.int32(m2), np.float32(hx1), np.float32(hx2),
        )
        return head, tail

    def tl(self, x: dict, dtp: float, elapsed: float, dx: dict):
        import cupy as cp
        prec = self._prec()
        nlev, ncol = x["p"].shape
        if prec == "float32":
            vals = {k: self._c(x[v], cp.float32) for k, v in _IN.items()}
            tans = {k: (cp.zeros((nlev, ncol), dtype=cp.float32) if dx.get(v) is None else self._c(dx[v], cp.float32)) for k, v in _IN.items()}
            ov = {k: cp.zeros((nlev, ncol), dtype=cp.float32) for k in _OUT}
            od = {k: cp.zeros((nlev, ncol), dtype=cp.float32) for k in _OUT}
            head, tail = self._fast_f32_tail(dtp, elapsed)
            fn = _fast_f32_mod(cp.cuda.Device().id).get_function("gfs_photochem_fast_f32_tl")
            args = (
                np.int32(ncol), np.int32(nlev), *head,
                vals["p"], tans["p"], vals["dp"], tans["dp"], vals["t"], tans["t"],
                vals["oz_in"], tans["oz_in"], vals["q_in"], tans["q_in"],
                ov["ten_oz"], od["ten_oz"], ov["ten_q"], od["ten_q"],
                *tail,
            )
            fn(((ncol + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args)
            return {_OUT[k]: v for k, v in ov.items()}, {_OUT[k]: v for k, v in od.items()}
        vals = {k: self._c(x[v]) for k, v in _IN.items()}
        tans = {k: (cp.zeros((nlev, ncol)) if dx.get(v) is None else self._c(dx[v])) for k, v in _IN.items()}
        ov = {k: cp.zeros((nlev, ncol)) for k in _OUT}
        od = {k: cp.zeros((nlev, ncol)) for k in _OUT}
        args = self._args(vals, tans, ov, od, self._passive(ncol, nlev, dtp, elapsed))
        L_.function(STEM, KERNEL, "tl")(((ncol + _BLOCK - 1) // _BLOCK,), (_BLOCK,), tuple(args))
        return {_OUT[k]: v for k, v in ov.items()}, {_OUT[k]: v for k, v in od.items()}

    def ad(self, x: dict, dtp: float, elapsed: float, cot: dict):
        import cupy as cp
        prec = self._prec()
        nlev, ncol = x["p"].shape
        if prec == "float32":
            vals = {k: self._c(x[v], cp.float32) for k, v in _IN.items()}
            g = {k: cp.zeros((nlev, ncol), dtype=cp.float32) for k in _IN}
            gy = {k: (cp.zeros((nlev, ncol), dtype=cp.float32) if cot.get(v) is None else self._c(cot[v], cp.float32)) for k, v in _OUT.items()}
            head, tail = self._fast_f32_tail(dtp, elapsed)
            fn = _fast_f32_mod(cp.cuda.Device().id).get_function("gfs_photochem_fast_f32_ad")
            args = (
                np.int32(ncol), np.int32(nlev), *head,
                vals["p"], g["p"], vals["dp"], g["dp"], vals["t"], g["t"],
                vals["oz_in"], g["oz_in"], vals["q_in"], g["q_in"],
                gy["ten_oz"], gy["ten_q"],
                *tail,
            )
            fn(((ncol + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args)
            self.stats["tape"] = {"max_nodes": 0, "peak_nodes": 0, "tape_bytes": 0, "mode": "fast_f32_df"}
            return {_IN[k]: v for k, v in g.items()}
        vals = {k: self._c(x[v]) for k, v in _IN.items()}
        g = {k: cp.zeros((nlev, ncol)) for k in _IN}
        ov = {k: cp.zeros((nlev, ncol)) for k in _OUT}
        gy = {k: (cp.zeros((nlev, ncol)) if cot.get(v) is None else self._c(cot[v])) for k, v in _OUT.items()}
        args = self._args(vals, g, ov, gy, self._passive(ncol, nlev, dtp, elapsed))
        self.stats["tape"] = L_.TAPE.launch(L_.function(STEM, KERNEL, "ad"), "photochem",
                                            ((ncol + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args, ncol,
                                            zero_before=list(g.values()), start=8192)
        return {_IN[k]: v for k, v in g.items()}
