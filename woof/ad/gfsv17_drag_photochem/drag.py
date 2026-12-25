# SPDX-License-Identifier: Apache-2.0
"""Tangent-linear and adjoint of the GFS v17 drag, ugwpv1_gsldrag as gfs_v17 binds it (experimental, opt-in).

The forward is :class:`woof.core.ugwpv1_gsldrag.GfsV17Drag` in binary64 (the strict build): GSL large-scale
gravity-wave drag, blocking and turbulent orographic form drag (``gfs_drag_suite_psl``, small-scale off as in
GFS v17) and UGWP v1 non-stationary drag (``gfs_ugwpv1_ngw``, solver 2).  The twins are the generated derivative
kernels of those two kernels (woof/ad/gfsv17_drag_photochem/generated, ``tools/ad/gfsv17_drag_photochem/gen.py``), launched one thread per
column with the forward's own trajectory recomputed inside the derivative launch (the tangent carries value and
derivative together; the adjoint records each column's operations on its own tape and sweeps it back).

Switches are held along the trajectory, as every engine's adjoint here holds them (adjoint guide,
exact-against-held.md): the blocking level and dividing streamline (integer levels), the PBL-top level
(``kpbl``, an input), the wave-saturation and breaking tests of the non-stationary solver, ``min``/``max``
limiters and table bins.  The derivative is the one of the branch the forecast took.

Regularization option:
- ``held_orographic: bool = False`` (default ``False`` -> exact twin): when ``True``, forward primal outputs are
  unchanged (full nonlinear ``gfs_drag_suite_psl`` + ``gfs_ugwpv1_ngw``), while the tangent-linear and adjoint hold
  (zero the tangent/cotangent of) the unstable GSL orographic drag (``du_oro, dv_oro, dt_oro, dusfc, dvsfc``) and
  keep the exact UGWP v1 non-stationary gravity-wave drag (``gfs_ugwpv1_ngw``) tangent and adjoint.  This forms an
  exact transpose pair (``<TL dx, w> == <dx, AD w>`` to ``<= 1e-12``) and skips launching ``gfs_drag_suite_psl_ad``.

Active inputs: u, v, t, q, prsl, prslk, phil, prsi, phii, br1, hpbl, rain.  Outputs: the orographic and
non-orographic tendencies of u, v and T, the surface stresses, the NGW diffusivity and launch momentum flux.
The fixed fields (orographic statistics, grid length, latitude, land mask, vegetation type) are passive.
Nothing here runs unless called: the forward forecast never imports it.
"""
from __future__ import annotations

import copy
import functools
from dataclasses import replace

import numpy as np

from woof.ad.gfsv17_drag_photochem import _launch as L_

STEM = "ugwpv1_gsldrag"
ACTIVE_MASS = ("u", "v", "t", "q", "prsl", "prslk", "phil")
ACTIVE_IFACE = ("prsi", "phii")
ACTIVE_SURF = ("br1", "hpbl", "rain")
ACTIVE = ACTIVE_MASS + ACTIVE_IFACE + ACTIVE_SURF
OUT_MASS = ("du_oro", "dv_oro", "dt_oro", "du_ngw", "dv_ngw", "dt_ngw", "kdis_ngw")
OUT_SURF = ("dusfc", "dvsfc", "tau_ngw")
OUTPUTS = OUT_MASS + OUT_SURF
_BLOCK = 32


def _psl_names(c, s):
    """Forward argument name -> array/scalar of the drag_suite_psl launch (values only)."""
    return {"u1": c["u"], "v1": c["v"], "t1": c["t"], "q1": c["q"], "prsl": c["prsl"], "prslk": c["prslk"],
            "phil": c["phil"], "prsi": c["prsi"], "kpbl": c["kpbl"], "var": s["var"], "oc1": s["oc1"],
            "oa4": s["oa4"], "ol4": s["ol4"], "varss": s["varss"], "oc1ss": s["oc1ss"], "oa4ss": s["oa4ss"],
            "ol4ss": s["ol4ss"], "elvmax": s["elvmax"], "slmsk": c["slmsk"], "br1": c["br1"], "hpbl": c["hpbl"],
            "vtype": c["vtype"], "dx": c["dx"]}


_PSL_OUT = {"dudt": "du_oro", "dvdt": "dv_oro", "dtdt": "dt_oro", "dusfc": "dusfc", "dvsfc": "dvsfc"}
_NGW_OUT = {"pdudt": "du_ngw", "pdvdt": "dv_ngw", "pdtdt": "dt_ngw", "dked": "kdis_ngw", "tau_out": "tau_ngw"}
_PSL_IN = {"u1": "u", "v1": "v", "t1": "t", "q1": "q", "prsl": "prsl", "prslk": "prslk", "phil": "phil",
           "prsi": "prsi", "br1": "br1", "hpbl": "hpbl"}
_NGW_IN = {"um": "u", "vm": "v", "tm": "t", "qm": "q", "prsl": "prsl", "prslk": "prslk", "zmet": "zmet",
           "prsi": "prsi", "zmeti": "zmeti", "rain": "rain"}


def one_row(drag, tauamp: float, dx_factor: float):
    """``drag`` with one row of GFS's resolution ladder for every column (what the generated kernels take)."""
    import cupy as cp
    from woof.core.ugwpv1_gsldrag import NGW_CONST_NAMES
    view = copy.copy(drag)
    view.rows = None
    view.settings = replace(drag.settings, knob_ugwp_tauamp=float(tauamp), psl_gwd_dx_factor=float(dx_factor))
    constants = drag._dev["constants"].copy()
    constants[NGW_CONST_NAMES.index("tamp_mpa")] = float(tauamp)
    view._dev = {**drag._dev, "constants": cp.ascontiguousarray(constants)}
    return view


def by_rows(method):
    """A twin's ``tl`` or ``ad`` on a variable mesh, where the forward reads the ladder cell by cell (``drag.rows``):
    the columns of each row together, through the generated kernels with that row's two numbers."""
    @functools.wraps(method)
    def run(self, columns, statics, dtp, vector, **kw):
        import cupy as cp
        drag, rows = self.drag, getattr(self.drag, "rows", None)
        if rows is None:
            return method(self, columns, statics, dtp, vector, **kw)
        nc = int(rows.index.size)
        pairs, which = np.unique(np.stack([rows.tauamp, rows.dx_factor], axis=1), axis=0, return_inverse=True)
        which = np.asarray(which).reshape(-1)

        def take(group, idx):
            return {k: (cp.asarray(v)[..., idx] if getattr(v, "shape", ()) and v.shape[-1] == nc else v)
                    for k, v in (group or {}).items() if v is not None}
        whole, tables = None, getattr(self, "_dev_f32", None)
        try:
            for r, (tauamp, dx_factor) in enumerate(pairs):
                idx = cp.asarray(np.flatnonzero(which == r))
                self.drag, self._dev_f32 = one_row(drag, tauamp, dx_factor), None
                part = method(self, take(columns, idx), take(statics, idx), dtp, take(vector, idx), **kw)
                parts = part if isinstance(part, tuple) else (part,)
                if whole is None:
                    whole = tuple({k: cp.zeros(v.shape[:-1] + (nc,), dtype=v.dtype) for k, v in p.items()}
                                  for p in parts)
                for full, piece in zip(whole, parts):
                    for k, v in piece.items():
                        full[k][..., idx] = v
        finally:
            self.drag, self._dev_f32 = drag, tables
        return whole if len(whole) > 1 else whole[0]
    return run


class GfsV17DragTwin:
    """The tangent-linear and adjoint of one :class:`GfsV17Drag` (which must be ``precision="double"``)."""

    def __init__(self, drag, *, chunk: int = 4096, held_orographic: bool = False):
        if drag.precision != "double":
            raise ValueError("the drag twin differentiates the binary64 forward (GfsV17Drag precision='double')")
        self.drag = drag
        self.chunk = int(chunk)
        self.held_orographic = bool(held_orographic)
        self.meta = {k["name"]: k for k in L_.meta(STEM)["kernels"]}
        self.stats = {}
        self._ws_tl = None
        self._ws_ad = None

    # -- inputs --------------------------------------------------------------------------------------------------
    def _prep(self, columns, statics):
        import cupy as cp
        d = self.drag
        L = d.levels
        nc = int(cp.asarray(columns["u"]).shape[1])

        def arr(x, shape, dt=np.float64):
            a = cp.asarray(x, dtype=dt)
            if not a.flags.c_contiguous:
                a = cp.ascontiguousarray(a)
            if a.shape != shape:
                raise ValueError(f"expected {shape}, got {a.shape}")
            return a
        c = {n: arr(columns[n], (L, nc)) for n in ACTIVE_MASS}
        c.update({n: arr(columns[n], (L + 1, nc)) for n in ACTIVE_IFACE})
        c.update({n: arr(columns[n], (nc,)) for n in ACTIVE_SURF + ("slmsk", "dx", "xlat_d", "sinlat")})
        c["kpbl"] = arr(columns["kpbl"], (nc,), np.int32)
        c["vtype"] = arr(columns["vtype"], (nc,), np.int32)
        s = {n: arr(statics[n], (nc,)) for n in ("var", "oc1", "varss", "oc1ss", "elvmax")}
        s.update({n: arr(statics[n], (4, nc)) for n in ("oa4", "ol4", "oa4ss", "ol4ss")})
        return c, s, nc

    def _tan(self, dcol, nc):
        import cupy as cp
        L = self.drag.levels
        z = {}
        for n in ACTIVE:
            shape = (L, nc) if n in ACTIVE_MASS else (L + 1, nc) if n in ACTIVE_IFACE else (nc,)
            v = None if dcol is None else dcol.get(n)
            if v is None:
                z[n] = cp.zeros(shape)
            else:
                a = cp.asarray(v, dtype=cp.float64)
                z[n] = a if a.flags.c_contiguous else cp.ascontiguousarray(a)
        return z

    @staticmethod
    def _slice(a, lo, hi):
        import cupy as cp
        if lo == 0 and hi == a.shape[-1] and a.flags.c_contiguous:
            return a
        return cp.ascontiguousarray(a[..., lo:hi])

    def _chunks(self, nc):
        return [(lo, min(nc, lo + self.chunk)) for lo in range(0, nc, self.chunk)]

    def _scalars(self, dtp):
        from woof.core.ugwpv1_gsldrag import GFS_PHYSCONS as pc
        st = self.drag.settings
        return {"deltim": np.float64(dtp), "cst_g": np.float64(pc["g"]), "cst_cp": np.float64(pc["cp"]),
                "cst_rd": np.float64(pc["rd"]), "cst_fv": np.float64(pc["fvirt"]), "cst_pi": np.float64(pc["pi"]),
                "alpha_fd": np.float64(st.alpha_fd), "psl_gwd_dx_factor": np.float64(st.psl_gwd_dx_factor),
                "do_ls_bl": np.int32(st.do_gsl_drag_ls_bl), "do_ss": np.int32(st.do_gsl_drag_ss),
                "do_tofd": np.int32(st.do_gsl_drag_tofd), "dtp": np.float64(dtp)}

    def _workspace_tl(self, nthr: int):
        import cupy as cp
        from woof.core.ugwpv1_gsldrag import NGW_ARRAYS
        L = self.drag.levels
        lp = L + 2
        nwav, nazd = len(self.drag.tables.zci), len(self.drag.tables.zcosang)
        per = max(7 * lp, NGW_ARRAYS * lp + 4 * nazd * lp + 3 * nwav * nazd)
        need = per * nthr * L_.DUAL_BYTES
        if self._ws_tl is None or self._ws_tl.size < need:
            self._ws_tl = cp.empty(need, dtype=cp.uint8)
        return self._ws_tl

    def _workspace_ad(self, nthr: int):
        import cupy as cp
        L = self.drag.levels
        lp = L + 2
        nwav, nazd = len(self.drag.tables.zci), len(self.drag.tables.zcosang)
        # PSL uses 14 * lp RevVars; NGW uses (33*lp + 4*nazd*lp + nwav) RevVars + trailing double checkpoint buffer.
        ad_elems = 33 * lp + 4 * nazd * lp + nwav
        ck_doubles = lp * nazd * nwav + 11 * lp * nazd + nazd * nwav + 44 * lp + 64
        per_bytes = max(14 * lp * L_.REV_BYTES, ad_elems * L_.REV_BYTES + ck_doubles * 8)
        need = per_bytes * nthr
        if self._ws_ad is None or self._ws_ad.size < need:
            self._ws_ad = cp.empty(need, dtype=cp.uint8)
        return self._ws_ad

    def _args(self, kernel, mode, vals, tans, outs_v, outs_d, passive, ws):
        """Build the generated kernel's argument list from its meta (mode 'tl' or 'ad')."""
        args = []
        for a in self.meta[kernel]["args"]:
            n, role = a["name"], a["role"]
            if role == "in":
                args += [vals[n], tans[n]]
            elif role == "out":
                args += [outs_v.get(n, np.uintp(0)), outs_d.get(n, np.uintp(0))]
            elif role == "workspace":
                args.append(ws)
            elif role == "passive_ptr":
                p = passive.get(n)
                args.append(np.uintp(0) if p is None else p)
            elif role == "passive_scalar":
                args.append(passive[n])
            else:
                raise ValueError(f"{kernel}: role {role} of {n}")
        return args

    def _run_psl_primal(self, cc, ss, sc, ov, n, L):
        """Run the engine's nonlinear forward gfs_drag_suite_psl for primal values (used when held_orographic=True)."""
        import cupy as cp
        from woof.core import ugwpv1_gsldrag as m
        d = self.drag
        null = np.uintp(0)
        rdxzb = cp.empty((n,), dtype=np.float64)
        scr = d._scratch_for(n)
        grid = ((n + _BLOCK - 1) // _BLOCK,)
        m._kernel("gfs_drag_suite_psl", d.precision)(grid, (_BLOCK,), (
            np.int32(n), np.int32(L), np.int32(n),
            cc["u"], cc["v"], cc["t"], cc["q"], cc["prsl"], cc["prslk"], cc["phil"], cc["prsi"],
            cc["kpbl"], ss["var"], ss["oc1"], ss["oa4"], ss["ol4"], ss["varss"], ss["oc1ss"], ss["oa4ss"], ss["ol4ss"],
            ss["elvmax"], cc["slmsk"], cc["br1"], cc["hpbl"], cc["vtype"], cc["dx"],
            sc["deltim"], sc["cst_g"], sc["cst_cp"], sc["cst_rd"], sc["cst_fv"], sc["cst_pi"],
            sc["alpha_fd"], sc["psl_gwd_dx_factor"], sc["do_ls_bl"], sc["do_ss"], sc["do_tofd"],
            ov["du_oro"], ov["dv_oro"], ov["dt_oro"], ov["dusfc"], ov["dvsfc"], rdxzb,
            null, null, scr))

    # -- tangent-linear --------------------------------------------------------------------------------------------
    @by_rows
    def tl(self, columns, statics, dtp, dcolumns, *, held_orographic: bool | None = None):
        """(outputs, output tangents) for input tangents ``dcolumns`` (missing names are zero)."""
        import cupy as cp
        hold_oro = self.held_orographic if held_orographic is None else bool(held_orographic)
        d = self.drag
        L = d.levels
        c, s, nc = self._prep(columns, statics)
        dc = self._tan(dcolumns, nc)
        rgrav = float(d.tables.named["rgrav"])
        val = {n: cp.zeros((L, nc)) for n in OUT_MASS}
        val.update({n: cp.zeros((nc,)) for n in OUT_SURF})
        tan = {n: cp.zeros_like(v) for n, v in val.items()}
        sc = self._scalars(dtp)
        dev = d._dev
        for lo, hi in self._chunks(nc):
            n = hi - lo
            single = (lo == 0 and hi == nc)
            cc = {k: self._slice(v, lo, hi) for k, v in c.items()}
            ss = {k: self._slice(v, lo, hi) for k, v in s.items()}
            dd = {k: self._slice(v, lo, hi) for k, v in dc.items()}
            ov = val if single else {k: cp.zeros((L, n)) if k in OUT_MASS else cp.zeros((n,)) for k in OUTPUTS}
            od = tan if single else {k: cp.zeros_like(v) for k, v in ov.items()}
            grid = ((n + _BLOCK - 1) // _BLOCK,)
            ws = self._workspace_tl(n)
            # drag_suite_psl
            if hold_oro:
                # Forward primal unchanged; orographic tangents held at zero.
                self._run_psl_primal(cc, ss, sc, ov, n, L)
            else:
                pv = {**_psl_names(cc, ss), **sc, "nc": np.int32(n), "L": np.int32(L), "nthr": np.int32(n),
                      "rdxzb": cp.zeros((n,))}
                vals = {k: pv[k] for k in _PSL_IN}
                tans = {k: dd[v] for k, v in _PSL_IN.items()}
                args = self._args("gfs_drag_suite_psl", "tl", vals, tans,
                                  {**{k: ov[v] for k, v in _PSL_OUT.items()}, "rdxzb": cp.zeros((n,))},
                                  {**{k: od[v] for k, v in _PSL_OUT.items()}, "rdxzb": cp.zeros((n,))}, pv, ws)
                L_.function(STEM, "gfs_drag_suite_psl", "tl")(grid, (_BLOCK,), tuple(args))
            if d.settings.do_ugwp_v1:
                zmet, zmeti = cc["phil"] * rgrav, cc["phii"] * rgrav
                pn = {"nc": np.int32(n), "L": np.int32(L), "nthr": np.int32(n), "nwav": np.int32(len(d.tables.zci)),
                      "nazd": np.int32(len(d.tables.zcosang)), "xlatd": cc["xlat_d"], "sinlat": cc["sinlat"],
                      "zci": dev["zci"], "zdci": dev["zdci"], "zcosang": dev["zcosang"], "zsinang": dev["zsinang"],
                      "kvg": dev["kvg"], "kion": dev["kion"], "kc": dev["constants"], "dtp": sc["dtp"],
                      "zngw": cp.zeros((n,))}
                vals = {"um": cc["u"], "vm": cc["v"], "tm": cc["t"], "qm": cc["q"], "prsl": cc["prsl"],
                        "prslk": cc["prslk"], "zmet": zmet, "prsi": cc["prsi"], "zmeti": zmeti, "rain": cc["rain"]}
                tans = {"um": dd["u"], "vm": dd["v"], "tm": dd["t"], "qm": dd["q"], "prsl": dd["prsl"],
                        "prslk": dd["prslk"], "zmet": dd["phil"] * rgrav, "prsi": dd["prsi"],
                        "zmeti": dd["phii"] * rgrav, "rain": dd["rain"]}
                args = self._args("gfs_ugwpv1_ngw", "tl", vals, tans,
                                  {**{k: ov[v] for k, v in _NGW_OUT.items()}, "zngw": cp.zeros((n,))},
                                  {**{k: od[v] for k, v in _NGW_OUT.items()}, "zngw": cp.zeros((n,))}, pn, ws)
                L_.function(STEM, "gfs_ugwpv1_ngw", "tl")(grid, (_BLOCK,), tuple(args))
            if not single:
                for k in OUTPUTS:
                    val[k][..., lo:hi] = ov[k]
                    tan[k][..., lo:hi] = od[k]
        return val, tan

    # -- adjoint ---------------------------------------------------------------------------------------------------
    @by_rows
    def ad(self, columns, statics, dtp, cot, *, held_orographic: bool | None = None):
        """Input gradients for output cotangents ``cot`` (missing names are zero)."""
        import cupy as cp
        hold_oro = self.held_orographic if held_orographic is None else bool(held_orographic)
        d = self.drag
        L = d.levels
        c, s, nc = self._prep(columns, statics)
        rgrav = float(d.tables.named["rgrav"])
        gy = {}
        for k in OUTPUTS:
            shape = (L, nc) if k in OUT_MASS else (nc,)
            v = cot.get(k) if cot else None
            if v is None:
                gy[k] = cp.zeros(shape)
            else:
                a = cp.asarray(v, dtype=cp.float64)
                gy[k] = a if a.flags.c_contiguous else cp.ascontiguousarray(a)
        grad = self._tan(None, nc)
        sc = self._scalars(dtp)
        dev = d._dev
        for lo, hi in self._chunks(nc):
            n = hi - lo
            single = (lo == 0 and hi == nc)
            cc = {k: self._slice(v, lo, hi) for k, v in c.items()}
            ss = {k: self._slice(v, lo, hi) for k, v in s.items()}
            gg = {k: self._slice(v, lo, hi) for k, v in gy.items()}
            grid = ((n + _BLOCK - 1) // _BLOCK,)
            gacc = grad if single else {k: cp.zeros_like(self._slice(v, lo, hi)) for k, v in grad.items()}
            ws = self._workspace_ad(n)
            if d.settings.do_ugwp_v1:
                zmet, zmeti = cc["phil"] * rgrav, cc["phii"] * rgrav
                pn = {"nc": np.int32(n), "L": np.int32(L), "nthr": np.int32(n), "nwav": np.int32(len(d.tables.zci)),
                      "nazd": np.int32(len(d.tables.zcosang)), "xlatd": cc["xlat_d"], "sinlat": cc["sinlat"],
                      "zci": dev["zci"], "zdci": dev["zdci"], "zcosang": dev["zcosang"], "zsinang": dev["zsinang"],
                      "kvg": dev["kvg"], "kion": dev["kion"], "kc": dev["constants"], "dtp": sc["dtp"]}
                vals = {"um": cc["u"], "vm": cc["v"], "tm": cc["t"], "qm": cc["q"], "prsl": cc["prsl"],
                        "prslk": cc["prslk"], "zmet": zmet, "prsi": cc["prsi"], "zmeti": zmeti, "rain": cc["rain"]}
                g = {k: cp.empty_like(v) for k, v in vals.items()}
                # No primal output write needed in ad(); pass null pointers to skip unnecessary writes.
                outs_v = {}
                outs_d = {k: gg[v] for k, v in _NGW_OUT.items()}
                args = self._args("gfs_ugwpv1_ngw", "ad", vals, g, outs_v, outs_d, pn, ws)
                self.stats["ngw"] = L_.TAPE.launch(L_.function(STEM, "gfs_ugwpv1_ngw", "ad"), "ngw", grid, (_BLOCK,),
                                                   args, n, zero_before=list(g.values()), start=7680)
                for fk, ik in (("um", "u"), ("vm", "v"), ("tm", "t"), ("qm", "q"), ("prsl", "prsl"),
                               ("prslk", "prslk"), ("prsi", "prsi"), ("rain", "rain")):
                    gacc[ik] += g[fk]
                gacc["phil"] += g["zmet"] * rgrav
                gacc["phii"] += g["zmeti"] * rgrav
            if hold_oro:
                self.stats["psl"] = {"held_orographic": True, "max_nodes": 0, "peak_nodes": 0, "tape_bytes": 0}
            else:
                pv = {**_psl_names(cc, ss), **sc, "nc": np.int32(n), "L": np.int32(L), "nthr": np.int32(n)}
                vals = {k: pv[k] for k in _PSL_IN}
                g = {k: cp.empty_like(v) for k, v in vals.items()}
                outs_v = {}
                outs_d = {k: gg[v] for k, v in _PSL_OUT.items()}
                args = self._args("gfs_drag_suite_psl", "ad", vals, g, outs_v, outs_d, pv, ws)
                self.stats["psl"] = L_.TAPE.launch(L_.function(STEM, "gfs_drag_suite_psl", "ad"), "psl", grid, (_BLOCK,),
                                                   args, n, zero_before=list(g.values()), start=5632)
                for fk, ik in _PSL_IN.items():
                    gacc[ik] += g[fk]
            if not single:
                for k in ACTIVE:
                    grad[k][..., lo:hi] = gacc[k]
        return grad
