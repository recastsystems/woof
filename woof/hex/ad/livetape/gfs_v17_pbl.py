# SPDX-License-Identifier: Apache-2.0
"""Tangent-linear and adjoint of the gfs_v17 PBL slots (experimental, opt-in; not called by any forecast).

The three slots woof.core.gfs_v17_bind binds for the boundary layer, as GFS v17 TEMPO runs them:

* ``GFS_PBL_generic_pre``: the diffused tracers are the tracers (nvdiff == ntrac); a copy.
* ``satmedmfvdifq``: SA-TKE-EDMF of the engine unit ``satmedmf_gfsv17_tempo`` (SM_GFS_V17's options, ntrac 10,
  ntke 9) through the live tape's generated kernels (:mod:`woof.hex.ad.livetape.kernels`, options
  ``"gfs_v17_tempo"``), and the interface TKE it hands SAMF (``gfs_interface_tke``: max(tke, 1e-9) averaged to
  interfaces), whose tangent and adjoint are generated from that kernel's text (:mod:`woof.hex.ad.window_rules`).
* ``GFS_PBL_generic_post`` (tend_opt_pbl 2): the process-split sums take the tendencies; the diagnostics accumulate.

Every map here is the derivative of the code along the branches the trajectory took.  The forward these
derivatives belong to is pinned: the slot methods' source text and the interface-TKE kernel text by sha256
(:func:`forward_mismatch`); the column kernels by MANIFEST.json.  A changed forward refuses by name.

Arrays are the binding's own: (n, k) column-major fields ``u, v, t, swh, hlw, prsl, prslk, phil``, (n, k+1)
``prsi, phii``, (n, k, nt) ``q`` and the (n, 16) ``sfc`` block of woof.core.satmedmf.run_device; outputs ``du,
dv, tdt, rtg, hpbl, dkt, dku, sflux``.
"""
from __future__ import annotations

import hashlib
import inspect
import re

import numpy as np

from . import kernels as K

OPTIONS = "gfs_v17_tempo"
INPUTS = ("u", "v", "t", "q", "swh", "hlw", "prsi", "prsl", "prslk", "phii", "phil", "sfc")
OUTPUTS = ("du", "dv", "tdt", "rtg", "hpbl", "dkt", "dku", "sflux")
TKMIN = 1.0e-9

#: sha256 of the forward texts these derivatives were written against. The boundary-layer binding
#: is pinned at its reworded text in gpuwm 3.0.8: only its docstring differs from the text the
#: derivatives were generated from (the syntax tree with the docstring set aside is the same).
FORWARD_PINS = {
    "gfs_v17_bind.GfsV17Bindings.pbl_generic_pre":
        "973da74b4678bcd60de3a796de48522d7ca2ce5cefb9111341c6e8469fb137d8",
    "gfs_v17_bind.GfsV17Bindings.satmedmfvdifq":
        "fb77b8b48bf825670fedd31bd49acae16479f1c363c5b2803c3beb59f7e43ed6",
    "gfs_v17_bind.GfsV17Bindings.pbl_generic_post":
        "9af330f8167388417f8bf6980f61374d6babc5a3f211db8d9166653dccfdb888",
    "gfs_mp_post.cu:gfs_interface_tke":
        "d5135a09a0c7c9a8a1875587aaf3f853186aa9cff6932f94e6d0f3d696af34b8",
}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _engine_spelling(text: str) -> str:
    """Recast WOOF: a renamed engine method read back as the engine wrote it (woof -> gpuwm, WOOF_ -> GPUWM_).

    FORWARD_PINS are the engine's digests of its slot methods; WOOF's rename moves only these names in them
    (satmedmfvdifq's ``from woof.core import satmedmf``), so read back this way the text is the engine's byte for
    byte and any other edit still refuses.  Without it every gfs_v17 PBL derivative refused in WOOF.
    """
    text = re.sub(r"(?<![\w-])woof\b", "gpuwm", text)
    return re.sub(r"(?<![A-Za-z0-9_])WOOF_", "GPUWM_", text)


def forward_texts() -> dict[str, str]:
    """The forward source texts the pins cover, read from the installed engine (in the engine's spelling)."""
    from woof.core import gfs_v17_bind as B
    from woof.core.kernels import _KDIR
    out = {f"gfs_v17_bind.GfsV17Bindings.{m}": _engine_spelling(inspect.getsource(getattr(B.GfsV17Bindings, m)))
           for m in ("pbl_generic_pre", "satmedmfvdifq", "pbl_generic_post")}
    cu = (_KDIR / "gfs_mp_post.cu").read_text(encoding="utf-8")
    m = re.search(r'extern "C" __global__ void gfs_interface_tke\(.*?\n\}\n', cu, re.S)
    out["gfs_mp_post.cu:gfs_interface_tke"] = m.group(0) if m else ""
    return out


def forward_mismatch() -> list[str]:
    """Pinned forward texts that differ in the installed engine (empty: the derivatives belong to it)."""
    from .. import window_rules as WR
    texts = forward_texts()
    bad = [name for name, pin in FORWARD_PINS.items() if pin is None or _sha(texts.get(name, "")) != pin]
    return (bad + K.engine_mismatch(("satmedmf_gfsv17_tempo_column_tl", "satmedmf_gfsv17_tempo_column_ad"))
            + WR.input_mismatch((WR.TKE_STEM,)))


_PINS_VERIFIED_SIG: tuple | None = None


def _pbl_stat_sig() -> tuple | None:
    """Stat-based signature of every source file and manifest verified by forward_mismatch() (~30 us)."""
    if (forward_mismatch is not _ORIG_FORWARD_MISMATCH
            or forward_texts is not _ORIG_FORWARD_TEXTS
            or K.engine_mismatch is not _ORIG_ENGINE_MISMATCH
            or inspect.getsource is not _ORIG_GETSOURCE):
        return None
    from pathlib import Path
    from woof.core import gfs_v17_bind as B
    from woof.core.kernels import _KDIR
    from .generate import engine_kernel_dir
    files = [
        Path(B.__file__),
        _KDIR / "gfs_mp_post.cu",
        K.MANIFEST,
    ]
    kdir = engine_kernel_dir()
    doc = K.manifest()
    for name in sorted(doc.get("engine_sources_sha256", {}).keys()):
        files.append(kdir / name)
    stats = []
    for fp in files:
        if fp.exists():
            st = fp.stat()
            stats.append((str(fp), st.st_mtime_ns, st.st_size))
        else:
            stats.append((str(fp), -1, -1))
    return (tuple(sorted(FORWARD_PINS.items())), tuple(stats))


def _refuse_if_moved():
    global _PINS_VERIFIED_SIG
    sig = _pbl_stat_sig()
    if sig is not None and _PINS_VERIFIED_SIG == sig:
        return
    bad = forward_mismatch()
    if bad:
        raise K.LivetapeRefusal("the gfs_v17 PBL derivatives were written against another forward: " + ", ".join(bad))
    if sig is not None:
        _PINS_VERIFIED_SIG = sig


_ORIG_FORWARD_MISMATCH = forward_mismatch
_ORIG_FORWARD_TEXTS = forward_texts
_ORIG_ENGINE_MISMATCH = K.engine_mismatch
_ORIG_GETSOURCE = inspect.getsource


# --------------------------------------------------------------------------------------------- packing
def pack(inputs):
    """(n, nin) column-major packed input of woof.core.satmedmf.run_device."""
    import cupy as cp
    n = inputs["u"].shape[0]
    return cp.asfortranarray(cp.concatenate([cp.asarray(inputs[key], dtype=cp.float64).reshape(n, -1, order="F")
                                             for key in INPUTS], axis=1))


def unpack_inputs(packed, k, nt):
    n = packed.shape[0]
    shapes = dict(u=(k,), v=(k,), t=(k,), q=(k, nt), swh=(k,), hlw=(k,), prsi=(k + 1,), prsl=(k,), prslk=(k,),
                  phii=(k + 1,), phil=(k,), sfc=(16,))
    out, at = {}, 0
    for key in INPUTS:
        size = int(np.prod(shapes[key]))
        out[key] = packed[:, at:at + size].reshape((n, *shapes[key]), order="F")
        at += size
    return out


def unpack_outputs(packed_out, k, nt):
    n = packed_out.shape[0]
    shapes = dict(du=(k,), dv=(k,), tdt=(k,), rtg=(k, nt), hpbl=(), dkt=(k,), dku=(k,), sflux=(4,))
    out, at = {}, 0
    for key in OUTPUTS:
        size = int(np.prod(shapes[key])) if shapes[key] else 1
        out[key] = packed_out[:, at:at + size].reshape((n, *shapes[key]), order="F")
        at += size
    return out


def pack_outputs(outs, k, nt):
    import cupy as cp
    n = outs["du"].shape[0]
    return cp.asfortranarray(cp.concatenate([cp.asarray(outs[key], dtype=cp.float64).reshape(n, -1, order="F")
                                             for key in OUTPUTS], axis=1))


def _table():
    from woof.core import satmedmf
    return satmedmf._table()


# ------------------------------------------------------------------------------------------ satmedmfvdifq
def satmedmf_tangent(inputs, d_inputs, *, dt, options=OPTIONS):
    """(out, d_out, kpbl): the slot's outputs and their tangent for the input tangent ``d_inputs`` (same keys)."""
    _refuse_if_moved()
    k, nt = inputs["u"].shape[1], inputs["q"].shape[2]
    out, dout, kpbl = K.column_tangent(pack(inputs), pack(d_inputs), k, nt, dt, _table(), options=options)
    return unpack_outputs(out, k, nt), unpack_outputs(dout, k, nt), kpbl


def satmedmf_adjoint(inputs, gy_out, *, dt, options=OPTIONS):
    """The input gradients (dict like ``inputs``) for output weights ``gy_out`` (keys of OUTPUTS)."""
    _refuse_if_moved()
    k, nt = inputs["u"].shape[1], inputs["q"].shape[2]
    g, _ = K.column_adjoint(pack(inputs), pack_outputs(gy_out, k, nt), k, nt, dt, _table(), options=options)
    return unpack_inputs(g, k, nt)


def pack_f32(inputs):
    import cupy as cp
    n = inputs["u"].shape[0]
    return cp.asfortranarray(cp.concatenate([cp.asarray(inputs[key], dtype=cp.float32).reshape(n, -1, order="F")
                                             for key in INPUTS], axis=1))


def pack_outputs_f32(outs, k, nt):
    import cupy as cp
    n = outs["du"].shape[0]
    return cp.asfortranarray(cp.concatenate([cp.asarray(outs[key], dtype=cp.float32).reshape(n, -1, order="F")
                                             for key in OUTPUTS], axis=1))


def satmedmf_tangent_f32(inputs, d_inputs, *, dt, options="gfs_v17_tempo_f32"):
    """(out, d_out, kpbl) from generator-emitted pure-FP32 tangent-linear kernel (returns float64 dicts)."""
    _refuse_if_moved()
    k, nt = inputs["u"].shape[1], inputs["q"].shape[2]
    out, dout, kpbl = K.column_tangent_f32(pack(inputs), pack(d_inputs), k, nt, dt, _table(), options=options)
    return (
        {key: val.astype(out.dtype.__class__(float)) if False else val.astype("float64") for key, val in unpack_outputs(out, k, nt).items()},
        {key: val.astype("float64") for key, val in unpack_outputs(dout, k, nt).items()},
        kpbl,
    )


def satmedmf_adjoint_f32(inputs, gy_out, *, dt, options="gfs_v17_tempo_f32"):
    """Input gradients from generator-emitted zero-Wengert pure-FP32 S2S adjoint kernel (returns float64 dict)."""
    _refuse_if_moved()
    k, nt = inputs["u"].shape[1], inputs["q"].shape[2]
    g, _ = K.column_adjoint_s2s_f32(pack(inputs), pack_outputs(gy_out, k, nt), k, nt, dt, _table(), options=options)
    return {key: val.astype("float64") for key, val in unpack_inputs(g, k, nt).items()}


def interface_tke_tangent(tke, dtke):
    """(km, n) TKE and its tangent -> the interface TKE's tangent, by the rule generated from the engine's
    ``gfs_interface_tke`` kernel (:mod:`woof.hex.ad.window_rules`; the floor's branch is the forward's)."""
    from .. import window_rules as WR
    return WR.interface_tke_tangent(tke, dtke)[1]


def interface_tke_adjoint(tke, g_tkeh):
    """The transpose of :func:`interface_tke_tangent`, by the rule generated from the same kernel."""
    from .. import window_rules as WR
    return WR.interface_tke_adjoint(tke, g_tkeh)


# ------------------------------------------------------------------------------------- generic pre / post
def pbl_generic_pre_tangent(d_tracers):
    """GFS_PBL_generic_pre (nvdiff == ntrac): d(vertically diffused tracers) = d(tracers)."""
    return d_tracers.copy()


def pbl_generic_pre_adjoint(g_vdiff):
    return g_vdiff.copy()


def pbl_generic_post_tangent(d_ten, d_acc, *, diag=False, dtf=None, hffac=None, d_inst=None, d_cum=None):
    """GFS_PBL_generic_post, tend_opt_pbl 2.  ``d_ten``: tangents of the PBL tendencies {t, u, v, q};
    ``d_acc``: tangents of the process-split sums {t, u, v, q}, updated in place (acc += ten) and returned.
    With ``diag``: ``d_inst`` {du, dv, dts, dqs} instantaneous surface fluxes, ``d_cum`` the four cumulative sums
    updated in place (u, v: += inst dtf; heat: += inst hffac dtf; latent: += inst dtf)."""
    for key in ("t", "u", "v", "q"):
        d_acc[key] += d_ten[key]
    if diag:
        d_cum["du"] += d_inst["du"] * dtf
        d_cum["dv"] += d_inst["dv"] * dtf
        d_cum["dts"] += d_inst["dts"] * hffac * dtf
        d_cum["dqs"] += d_inst["dqs"] * dtf
    return d_acc


def pbl_generic_post_adjoint(g_acc, *, diag=False, dtf=None, hffac=None, g_cum=None):
    """Transpose of pbl_generic_post_tangent: returns (g_ten, g_acc, g_inst); the sums' own gradient passes through."""
    g_ten = {key: g_acc[key].copy() for key in ("t", "u", "v", "q")}
    g_inst = None
    if diag:
        g_inst = {"du": g_cum["du"] * dtf, "dv": g_cum["dv"] * dtf, "dts": g_cum["dts"] * hffac * dtf,
                  "dqs": g_cum["dqs"] * dtf}
    return g_ten, g_acc, g_inst
