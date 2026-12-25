# SPDX-License-Identifier: Apache-2.0
"""Radiation layers above the gfs_v17 model top (``WOOF_GFS_V17_RAD_LID_LAYERS``; on by default where they matter).

GFS v17's RRTMGP group (woof.core.gfs_radiation, a port of ccpp-physics' GFS_rrtmgp_pre / rrtmgp_lw_main /
rrtmgp_sw_main) has no layer above the model top, because operational GFS runs to 0.01 hPa. On MPAS's 55-level grid
the top is at about 11 hPa, so the radiation column ended there: the ozone above it (tens of Dobson units) neither
absorbed the sunlight that reaches the top layer nor emitted down into it, and the top layer warmed about 2 K in the
first 6 h (60 km, GFS 2024-05-21 00Z).

With ``N`` layers the radiation is built for ``nlev + N`` layers and the column handed to it is closed above the
model top with ``N`` clear layers, evenly spaced in log pressure from the model-top interface to RRTMGP's lowest
table pressure: temperature from WRF's upper-atmosphere climatology (the table woof.core.rrtmgp uses for its own
above-model layers) shifted to meet the model's top-layer temperature, ozone from the RRTMGP trace-gas climatology
scaled to meet the model's top-layer ozone, water vapour held at the top layer's value, no condensate and no aerosol.
The heating rates of the model's own layers, the surface fluxes and the top-of-atmosphere fluxes (now at the closed
top) are what the run gets; the added layers' heating rates are dropped.

Unset, a run whose model top is above ``DEFAULT_TOP_PA`` (1 hPa) in pressure gets ``DEFAULT_LAYERS``; a model that
reaches higher, such as GFS's own 127 levels, keeps GFS's column, and so does strict numerics, the byte for byte
reference to GFS's Fortran. ``0`` turns the layers off; ``1`` to ``32`` sets their number. Every non-strict radiation
takes them: the binary64 state, the binary32 state's standard radiation, and the binary32 RRTMGP v2 route, which
closes the column inside its own kernels (gfs_rrtmgp_fast.cu). The radiation derivative differentiates GFS's own
column and refuses a set switch by name.
"""
from __future__ import annotations

import os

import numpy as np

ENV = "WOOF_GFS_V17_RAD_LID_LAYERS"
MAX_LAYERS = 32
#: Added when the switch is unset and the model top is above this pressure (Pa): 1 hPa has under 1 Dobson unit over it.
DEFAULT_LAYERS = 4
DEFAULT_TOP_PA = 100.0

#: The keys of a radiation call's column dict that carry one value per layer (woof.core.gfs_radiation.run).
_LAYER_KEYS = ("prsl", "tgrs", "q", "o3", "qc", "qi", "qr", "qs", "effc", "effi", "effs", "cnvw")
_CONDENSATE = ("qc", "qi", "qr", "qs", "cnvw")


def lid_layers(numerics: str | None = None, top_pa: float | None = None) -> int:
    """The number of layers to add above a model top at ``top_pa`` (Pa); unset, the default for that top."""
    raw = os.environ.get(ENV, "").strip()
    if raw == "":
        deep = numerics != "strict" and top_pa is not None and float(top_pa) > DEFAULT_TOP_PA
        return DEFAULT_LAYERS if deep else 0
    if raw == "0":
        return 0
    if not raw.isdigit() or not 1 <= int(raw) <= MAX_LAYERS:
        raise ValueError(f"{ENV} must be a whole number from 0 to {MAX_LAYERS}, got {raw!r}")
    if numerics == "strict":
        raise ValueError(f"{ENV}={raw} is refused under strict numerics: strict numerics reproduces GFS's Fortran, "
                         "whose radiation has no layers above the model top; unset it or run fast numerics")
    return int(raw)


def refuse_in_derivative(where: str) -> None:
    """The GFS v17 radiation derivative differentiates GFS's own column; it refuses the added layers by name."""
    if os.environ.get(ENV, "").strip() not in ("", "0"):
        raise ValueError(f"{where}: {ENV} is set; the gfs_v17 radiation derivative differentiates GFS's radiation "
                         "without layers above the model lid. Unset it for derivative runs.")


def build(cls, nlev: int, *, numerics: str | None = None, top_pa: float | None = None, **kw):
    """The standard radiation of a run, with the cloud form when ``WOOF_GFS_RRTMGP_W30=1`` asks for it
    (gfs_radiation_w30): ``cls(nlev, **kw)`` when no layer is added, else the wrapper that closes the column.

    THE BREAKAGE THIS PREVENTS (gpuwm 3.0.16 to 3.0.19): only the binary32 route composed the cloud form, so a run on
    the standard radiation radiated NOAA's cloud with the switch set and its receipt naming it."""
    from woof.core import gfs_radiation_w30, ice_size
    n = lid_layers(numerics, top_pa)
    rad = cls(nlev + n, **kw)
    if numerics != "strict" and gfs_radiation_w30.enabled():
        gfs_radiation_w30.attach(rad)
    if ice_size.gfs_v17(numerics):
        ice_size.attach_gfs_v17(rad)
    return LidClosedRadiation(rad, nlev, n) if n else rad


def build_v2(cls, nlev: int, *, numerics: str | None = None, top_pa: float | None = None, **kw):
    """The binary32 RRTMGP v2 radiation, which closes the column inside its own kernels: compiled for
    ``nlev + n_lid`` layers, with ``nlay`` the model's."""
    n = lid_layers(numerics, top_pa)
    rad = cls(nlev + n, **kw)
    rad.nlay, rad.n_lid = int(nlev), n
    return rad


def climatology() -> tuple:
    """``(ln p, temperature, ln p, ozone volume mixing ratio)`` above the model top, pressure ascending (Pa, K)."""
    from woof.core import rrtmgp as R
    order = np.argsort(R._WRF_LW_PPROF_HPA)
    trace = R.load_trace_climatology()
    o_order = np.argsort(trace.pressure_layer_pa)
    return (np.log(R._WRF_LW_PPROF_HPA[order] * 100.0), np.asarray(R._WRF_LW_TPROF_K[order]),
            np.log(np.asarray(trace.pressure_layer_pa)[o_order]), np.asarray(trace.ozone_vmr)[o_order])


class LidClosedRadiation:
    """A GFS radiation object for ``nlev`` model layers that runs its column closed by ``n_extra`` clear layers.

    Every attribute is the inner radiation's (built for ``nlev + n_extra`` layers) except ``nlay``, which is the
    model's, so the host's preparation pass (gfs_v17_host._rad_prep_only) and dcyc2t3 work on the model's layers;
    ``run`` extends the column, runs the inner radiation and returns the model layers' share of its outputs.
    """

    _OWN = ("_inner", "nlay", "n_extra", "_climo")

    def __init__(self, inner, nlev: int, n_extra: int):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "nlay", int(nlev))
        object.__setattr__(self, "n_extra", int(n_extra))
        object.__setattr__(self, "_climo", None)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_inner"), name)

    def __setattr__(self, name, value):
        if name in self._OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(self._inner, name, value)

    def dcyc2t3(self, *args, **kw):
        return type(self._inner).dcyc2t3(self, *args, **kw)

    # -- the closed column --------------------------------------------------------------------------------
    def _climatology(self):
        if self._climo is None:
            cp = self._inner.cp
            tlogp, tprof, ologp, oprof = (cp.asarray(a) for a in climatology())
            tclim, oclim = (tlogp, tprof), (ologp, oprof)
            object.__setattr__(self, "_climo", (tclim, oclim))
        return self._climo

    def extend_columns(self, cols: dict) -> dict:
        """The column dict closed above the lid (layers bottom first, ``[k][col]``)."""
        inner = self._inner
        cp = inner.cp
        dt = inner.dt
        L, n = self.nlay, self.n_extra
        prsi = cp.asarray(cols["prsi"], cp.float64)
        prsl = cp.asarray(cols["prsl"], cp.float64)
        if prsi.shape[0] != L + 1 or prsl.shape[0] != L:
            raise ValueError(f"{ENV}: radiation columns have {prsl.shape[0]} layers, the model {L}")
        p_floor = float(inner.lw["press_ref_min"])
        ptop = prsi[L]
        if bool(cp.any(ptop <= p_floor * 1.5)):
            raise ValueError(f"{ENV}: the model top is already at RRTMGP's lowest table pressure "
                             f"({p_floor:g} Pa); no layer fits above it")
        frac = cp.arange(1, n + 1, dtype=cp.float64)[:, None] / float(n)
        logtop = cp.log(ptop)[None, :]
        p_int = cp.exp(logtop + frac * (np.log(p_floor) - logtop))                 # (n, nc), top interface = floor
        below = cp.concatenate([ptop[None, :], p_int[:-1]], axis=0)
        p_lay = cp.sqrt(below * p_int)
        (tlogp, tprof), (ologp, oprof) = self._climatology()
        top_p = prsl[L - 1]

        def interp(x, xp_, fp_):
            return cp.interp(x.ravel(), xp_, fp_).reshape(x.shape)

        t_top = cp.asarray(cols["tgrs"], cp.float64)[L - 1]
        t_add = t_top[None, :] + (interp(cp.log(p_lay), tlogp, tprof) - interp(cp.log(top_p), tlogp, tprof)[None, :])
        o_top = cp.asarray(cols["o3"], cp.float64)[L - 1]
        o_ratio = interp(cp.log(p_lay), ologp, oprof) / cp.maximum(interp(cp.log(top_p), ologp, oprof), 1.0e-30)[None, :]
        o_add = o_top[None, :] * o_ratio
        out = dict(cols)
        out["prsi"] = cp.concatenate([prsi, p_int], axis=0).astype(dt)
        out["prsl"] = cp.concatenate([prsl, p_lay], axis=0).astype(dt)
        out["tgrs"] = cp.concatenate([cp.asarray(cols["tgrs"], cp.float64), t_add], axis=0).astype(dt)
        out["o3"] = cp.concatenate([cp.asarray(cols["o3"], cp.float64), o_add], axis=0).astype(dt)
        for key in _LAYER_KEYS:
            if key in ("prsl", "tgrs", "o3") or key not in cols:
                continue
            a = cp.asarray(cols[key], dt)
            if key in _CONDENSATE:
                add = cp.zeros((n, a.shape[1]), dt)
            else:                                                     # q and the radii: the top layer's value
                add = cp.broadcast_to(a[L - 1:L], (n, a.shape[1]))
            out[key] = cp.ascontiguousarray(cp.concatenate([a, add], axis=0))
        return out

    def _extend_aerosol(self, aer):
        if not aer:
            return aer
        cp = self._inner.cp
        n = self.n_extra
        return {k: cp.ascontiguousarray(cp.concatenate(
                    [cp.asarray(v), cp.zeros((v.shape[0], n, v.shape[2]), dtype=cp.asarray(v).dtype)], axis=1))
                for k, v in aer.items()}

    def run(self, cols, ts, cells, nmesh, aer=None, **kw):
        L, n = self.nlay, self.n_extra
        res = type(self._inner).run(self._inner, self.extend_columns(cols), ts, cells, nmesh,
                                    aer=self._extend_aerosol(aer), **kw)
        out = {}
        for k, v in res.items():
            shape = getattr(v, "shape", ())
            if len(shape) == 2 and shape[0] == L + n:
                out[k] = v[:L]
            elif len(shape) == 2 and shape[0] == L + n + 1:
                out[k] = v[:L + 1]
            else:
                out[k] = v
        return out


# --- Names of 3.0.19, kept for programs that import them ---


def refuse_on_fast_float(numerics: str | None = None) -> None:
    """Refuses nothing: the added layers run on every radiation route since 3.1."""
