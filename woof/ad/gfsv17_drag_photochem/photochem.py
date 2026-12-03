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


class GfsPhotochemTwin:
    """Twin of one :class:`woof.core.gfs_photochem.GfsPhotochemistry` (built ``precision="double"``)."""

    def __init__(self, photo):
        if photo.precision != "double":
            raise ValueError("the photochemistry twin differentiates the binary64 forward")
        self.pc = photo
        self.meta = next(k for k in L_.meta(STEM)["kernels"] if k["name"] == KERNEL)
        self.stats = {}

    def _passive(self, ncol, nlev, dtp, elapsed):
        from woof.core import gfs_photochem as G
        pc = self.pc
        (_, n1, n2, tx1, tx2), (_, m1, m2, hx1, hx2) = pc.clock(elapsed)
        d, h = pc._dev, pc.h2of
        return {"ncol": np.int32(ncol), "nlev": np.int32(nlev), "dt": np.float64(dtp),
                "con_1ovg": np.float64(1.0 / G.CON_G), "pmaxl": np.float64(G.H2O_PMAXL),
                "prsmax": np.float64(G.H2O_PRSMAX), "lat_deg": d["lat"], "do_oz": np.int32(1 if pc.ozone else 0),
                "oz_lat": d["oz_lat"], "oz_plog": d["oz_plog"], "oz_data": d["oz_data"],
                "oz_nlat": np.int32(pc.oz.nlat), "oz_nlev": np.int32(pc.oz.nlev), "oz_ncf": np.int32(pc.oz.ncf),
                "oz_n1": np.int32(n1), "oz_n2": np.int32(n2), "oz_tx1": np.float64(tx1), "oz_tx2": np.float64(tx2),
                "do_h2o": np.int32(1 if h is not None else 0), "h_lat": d.get("h_lat"), "h_plog": d.get("h_plog"),
                "h_data": d.get("h_data"), "h_nlat": np.int32(h.nlat if h else 0),
                "h_nlev": np.int32(h.nlev if h else 0), "h_ncf": np.int32(h.ncf if h else 0),
                "h_n1": np.int32(m1), "h_n2": np.int32(m2), "h_tx1": np.float64(hx1), "h_tx2": np.float64(hx2)}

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
    def _c(x):
        import cupy as cp
        return cp.ascontiguousarray(cp.asarray(x, dtype=cp.float64))

    def tl(self, x: dict, dtp: float, elapsed: float, dx: dict):
        import cupy as cp
        nlev, ncol = x["p"].shape
        vals = {k: self._c(x[v]) for k, v in _IN.items()}
        tans = {k: (cp.zeros((nlev, ncol)) if dx.get(v) is None else self._c(dx[v])) for k, v in _IN.items()}
        ov = {k: cp.zeros((nlev, ncol)) for k in _OUT}
        od = {k: cp.zeros((nlev, ncol)) for k in _OUT}
        args = self._args(vals, tans, ov, od, self._passive(ncol, nlev, dtp, elapsed))
        L_.function(STEM, KERNEL, "tl")(((ncol + _BLOCK - 1) // _BLOCK,), (_BLOCK,), tuple(args))
        return {_OUT[k]: v for k, v in ov.items()}, {_OUT[k]: v for k, v in od.items()}

    def ad(self, x: dict, dtp: float, elapsed: float, cot: dict):
        import cupy as cp
        nlev, ncol = x["p"].shape
        vals = {k: self._c(x[v]) for k, v in _IN.items()}
        g = {k: cp.zeros((nlev, ncol)) for k in _IN}
        ov = {k: cp.zeros((nlev, ncol)) for k in _OUT}
        gy = {k: (cp.zeros((nlev, ncol)) if cot.get(v) is None else self._c(cot[v])) for k, v in _OUT.items()}
        args = self._args(vals, g, ov, gy, self._passive(ncol, nlev, dtp, elapsed))
        self.stats["tape"] = L_.TAPE.launch(L_.function(STEM, KERNEL, "ad"), "photochem",
                                            ((ncol + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args, ncol,
                                            zero_before=list(g.values()), start=8192)
        return {_IN[k]: v for k, v in g.items()}
