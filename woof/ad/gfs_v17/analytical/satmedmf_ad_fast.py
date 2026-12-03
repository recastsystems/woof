# SPDX-License-Identifier: Apache-2.0
"""Opt-in pure-FP32 zero-Wengert-tape S2S twin for GFS v17 ``satmedmfvdifq``.

Delegates 100% to generator-emitted pure-FP32 CUDA kernels in
``woof.hex.ad.livetape`` (generated from ``satmedmf_column_gfsv17.cuh`` and
pinned in ``woof/hex/ad/livetape/MANIFEST.json``; zero hand-written reverse CUDA,
zero ``.f64`` PTX instructions).
"""
from __future__ import annotations

from woof.core import gfs_v17_bind as B


class _SatmedmfAnalyticalF32Methods:
    """The tangent and adjoint of ``SatmedmfAnalyticalF32Twin``; the class itself is built on first use."""

    def tl(self, f, d):
        import cupy as cp
        from woof.hex.ad.gfs_v17_twins import FLUX, OUTS, TKEI, TVD, VD, _fit, _pack
        from woof.hex.ad.livetape import gfs_v17_pbl as P
        ntke = self._ntke(f)
        inp = _pack(lambda s: f[s])
        din = _pack(d)
        _, dout, _ = P.satmedmf_tangent_f32(inp, din, dt=float(B.scalar(f, "timestep_for_physics")))
        w_pbl = self._pbl_column_weight(f)
        if w_pbl is not None:
            w2 = w_pbl[:, None]
            for k, _ in OUTS:
                dout[k] = dout[k] * w2
            dout["rtg"] = dout["rtg"] * w_pbl[:, None, None]
            dout["hpbl"] = dout["hpbl"] * w_pbl
            dout["sflux"] = dout["sflux"] * w2
        for k, std in OUTS:
            cur = d(std)
            cur[...] = _fit(cur, dout[k].T)
        cur = d(TVD)
        cur[...] = _fit(cur, cp.ascontiguousarray(dout["rtg"].transpose(2, 1, 0)))
        d("atmosphere_boundary_layer_thickness")[...] = dout["hpbl"].reshape(-1)
        for j, std in enumerate(FLUX):
            d(std)[...] = dout["sflux"][:, j]
        tke = f[VD][ntke - 1]
        dtk = P.interface_tke_tangent(tke, d(VD)[ntke - 1])
        tk = d(TKEI)
        if tk.shape[0] != dtk.shape[0]:
            tk[: dtk.shape[0]] = dtk
        else:
            tk[...] = dtk

    def ad(self, f, a):
        import cupy as cp
        from woof.hex.ad.gfs_v17_twins import COLS, FLUX, OUTS, TKEI, TVD, VD, _pack, _sfc_order
        from woof.hex.ad.livetape import gfs_v17_pbl as P
        ntke = self._ntke(f)
        inp = _pack(lambda s: f[s])
        n, k, nt = inp["u"].shape[0], inp["u"].shape[1], inp["q"].shape[2]

        def take(std, full_rows):
            cur = a(std)
            g = cp.zeros((full_rows,) + cur.shape[1:], dtype=cp.float64)
            r = min(full_rows, cur.shape[0])
            g[:r] = cur[:r]
            cur[:r] = 0.0
            return g

        gy = {}
        for key, std in OUTS:
            gy[key] = take(std, k).T
        gy["rtg"] = cp.ascontiguousarray(take(TVD, nt).transpose(2, 1, 0))
        gy["hpbl"] = a("atmosphere_boundary_layer_thickness").reshape(n).copy()
        a("atmosphere_boundary_layer_thickness")[...] = 0.0
        sfl = cp.zeros((n, 4), dtype=cp.float64)
        for j, std in enumerate(FLUX):
            sfl[:, j] = a(std)
            a(std)[...] = 0.0
        gy["sflux"] = sfl
        tke = f[VD][ntke - 1]
        g_tkeh = take(TKEI, tke.shape[0])
        w_pbl = self._pbl_column_weight(f)
        if w_pbl is not None:
            w2 = w_pbl[:, None]
            for key, _ in OUTS:
                gy[key] = gy[key] * w2
            gy["rtg"] = gy["rtg"] * w_pbl[:, None, None]
            gy["hpbl"] = gy["hpbl"] * w_pbl
            gy["sflux"] = gy["sflux"] * w2
        g = P.satmedmf_adjoint_f32(inp, gy, dt=float(B.scalar(f, "timestep_for_physics")))
        for key, std in COLS:
            a(std)[...] += g[key].T
        a(VD)[...] += cp.ascontiguousarray(g["q"].T)
        for j, (_, std) in enumerate(_sfc_order()):
            a(std)[...] += g["sfc"][:, j].reshape(a(std).shape)
        a(VD)[ntke - 1] += P.interface_tke_adjoint(tke, g_tkeh)


def __getattr__(name):
    # The twin subclasses woof hex's satmedmfvdifq twin, so it is built only when asked for. That keeps
    # woof.ad.gfs_v17.analytical importable without woof hex (the engine's import sweep needs that).
    # The methods import the hex helpers they use themselves, so nothing is injected into this module.
    if name != "SatmedmfAnalyticalF32Twin":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from woof.hex.ad import gfs_v17_twins as H
    g = globals()
    cls = type("SatmedmfAnalyticalF32Twin", (_SatmedmfAnalyticalF32Methods, H.Satmedmfvdifq), {
        "__doc__": "Generator-emitted pure-FP32 zero-Wengert S2S twin for ``satmedmfvdifq``.",
        "__module__": __name__, "__qualname__": "SatmedmfAnalyticalF32Twin"})
    g["SatmedmfAnalyticalF32Twin"] = cls
    return cls
