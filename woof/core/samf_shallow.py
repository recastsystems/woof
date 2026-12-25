"""GFS SAMF shallow convection (samfshalcnv) on the GPU, as GFS v17 runs it.

Opt-in piece of the experimental ``gfs_v17`` suite; nothing else calls it, so
every existing suite is unchanged.  Kernel: ``kernels/samf_shal.cu`` (one
thread per column, ccpp-physics 8b1a00854f samfshalcnv_run).

Precision:
  * ``"strict"``: conv_wp = binary64 with separately rounded operations and
    glibc-equivalent exp/log, the default GFS build word for word.
  * ``"fast"``: conv_wp = binary32, NOAA's single-precision SAMF build
    (ufs-weather-model SAMFCNV_32BIT=ON, which compiles the SAMF files with
    -DSAMFCNV_USE_SP and single default reals; mo_conv_kind.F90), with CUDA's
    fast float exp/log and fused operations.
  * ``"fast32-strict"``: binary32 with separately rounded operations and
    glibc-equivalent expf/logf, that single-precision build word for word
    (proof mode for the fast path).

The two word-for-word arms need the process in strict numerics
(``GPUWM_NUMERICS=strict`` before woof loads) and are refused by name in a
fast process, whose compile boundary contracts multiply-adds.  They compile
through the engine's direct NVRTC route, which keeps ``--ftz=false``
(CuPy's ``RawModule`` appends ``-ftz=true`` after its caller's options, and
binary32 subnormals would flush).  Every binary32 division by a constant is
``__fdiv_rn``, the IEEE quotient on every card.

Arrays are CuPy, layer-major: (km, ncol) for layer fields, (km+1, ncol) for
tkeh, (nn, km, ncol) for the convective tracer array (clw: 1 ice, 2 liquid,
then the transported tracers; for the GFS v17 TEMPO tracer set 3 = sgs_tke,
4 = o3mr, ntk = 3, ntr = 2, nn = 9).  Index 0 of the layer axis is the
lowest layer.  woof, Apache-2.0.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from woof.core import gfs_funcphys as fp

_KDIR = Path(__file__).resolve().parent / "kernels"


@dataclass(frozen=True)
class SamfShallowSettings:
    """GFS v17 values (GFS_typedefs.F90 defaults at ufsatm 88bf5f91; the GFS
    v17 namelist sets none of them; progsigma false as ufs-weather-model f268a330's MPAS GFS test sets it)."""
    clam: float = 0.3            # clam_shal
    c0s: float = 0.002           # c0s_shal
    c1: float = 5.e-4            # c1_shal
    pgcon: float = 0.55          # pgcon_shal
    asolfac: float = 0.958       # asolfac_shal
    evef: float = 0.09           # evef
    cscale: float = 1.0          # cscale
    cat_adj_shal: float = 1.0    # cat_adj_shal
    hwrf_samfshal: bool = False
    progsigma: bool = False
    progomega: bool = False
    ncloud: int = 2              # number_of_condensate_species (> 0 is what matters)


GFS_V17 = SamfShallowSettings()


def _check_supported(s: SamfShallowSettings) -> None:
    refused = [name for name in ("hwrf_samfshal", "progsigma", "progomega") if getattr(s, name)]
    if refused:
        raise ValueError(
            "samf_shallow: %s not ported (GFS v17 runs them off); "
            "the kernel carries the GFS v17 option set only" % ", ".join(refused))


#: The arms graded word for word against a Fortran build.
WORD_FOR_WORD = ("strict", "fast32-strict")


def _require_strict_process(precision: str) -> None:
    """Refuse a word-for-word arm the process would compile contracted.

    The engine's compile boundary (woof.numerics) drops ``--fmad=false`` from every compile of a fast
    process, so a "strict" kernel built there fuses multiply-adds and is not the Fortran's words (on 132
    real columns the binary64 arm then differs from the default GFS build in every convecting column: 59
    rain words by up to 4e-12 of their value, tendencies by up to 7e-10).  Breakage this prevents: a proof
    or a strict run reading a contracted kernel as the exact one."""
    from woof import numerics
    if precision in WORD_FOR_WORD and numerics.mode() != "strict":
        raise ValueError(
            f"samf_shallow: precision {precision!r} needs the process in strict numerics "
            "(GPUWM_NUMERICS=strict before woof loads); this process compiles fast, which contracts "
            "multiply-adds, and the result would not be word for word")


def _unit(precision: str) -> tuple[str, tuple[str, ...]]:
    """The translation unit of one arm and the arithmetic options it asks for."""
    src = (_KDIR / "samf_shal.cu").read_text(encoding="utf-8")
    if precision == "strict":
        head = ("#define SAMF_CW double\n#define SAMF_CW_IS_FLOAT 0\n"
                "#define SAMF_EXP glibc_exp\n#define SAMF_LOG glibc_log\n")
        head += (_KDIR / "glibc_flt64.cuh").read_text(encoding="utf-8")
        opts = ("-std=c++17", "--fmad=false", "--ftz=false")
    elif precision == "fast32-strict":
        head = ("#define SAMF_CW float\n#define SAMF_CW_IS_FLOAT 1\n"
                "#define SAMF_EXPF gfk_exp\n#define SAMF_LOGF gfk_log\n")
        head += (_KDIR / "glibc_flt32.cuh").read_text(encoding="utf-8")
        opts = ("-std=c++17", "--fmad=false", "--ftz=false")
    elif precision == "fast":
        head = "#define SAMF_CW float\n#define SAMF_CW_IS_FLOAT 1\n"
        opts = ("-std=c++17", "--fmad=true")
    else:
        raise ValueError(f"samf_shallow: unknown precision {precision!r}")
    return head + "\n" + src, opts


@lru_cache(maxsize=None)
def _module(precision: str, device: int | None = None):
    """The compiled kernel of one arm.  ``device`` is the card of a word-for-word arm (its image is
    loaded into that card's context); the fast arm is a RawModule and takes none."""
    import cupy as cp
    source, opts = _unit(precision)
    if precision in WORD_FOR_WORD:
        _require_strict_process(precision)
        # RawModule appends -ftz=true after these options; the direct route keeps --ftz=false (IEEE
        # division and square root are NVRTC's default without fast math) and records the image.
        from woof.core.kernels import compile_no_ftz
        mod = compile_no_ftz(source, module_key=f"gfs_v17:samf_shallow:{precision}",
                             filename="samf_shal.cu",
                             device=cp.cuda.Device().id if device is None else int(device))
        return mod.get_function("samf_shal_run")
    from woof.certify.kernel_manifest import record_module
    mod = cp.RawModule(code=source, options=opts)
    record_module('gfs_v17:samf_shallow:_module', source=source, options=opts, module=mod)
    return mod.get_function("samf_shal_run")


@lru_cache(maxsize=1)
def _table_device():
    import cupy as cp
    c1, c2, tb = fp.gpvs()
    return c1, c2, cp.asarray(tb)


def ws_words(km: int, ntr: int, nn: int) -> int:
    """Workspace arrays per column (each km long): kernels/samf_shal.cu W_*."""
    return (40 + 6 * ntr + nn) * km


class SamfShallow:
    """samfshalcnv_run over a batch of columns (inout arrays updated in place)."""

    def __init__(self, km: int, *, ntr: int = 2, nn: int = 9, ntk: int = 3,
                 precision: str = "strict", settings: SamfShallowSettings = GFS_V17,
                 chunk: int = 65536):
        _check_supported(settings)
        self.km, self.ntr, self.nn, self.ntk = int(km), int(ntr), int(nn), int(ntk)
        self.precision = precision
        self.settings = settings
        self.chunk = int(chunk)
        _require_strict_process(precision)
        if precision in WORD_FOR_WORD:
            import cupy as cp
            self._fn = _module(precision, cp.cuda.Device().id)
        else:
            self._fn = _module(precision)

    def _params(self, ncol: int, delt: float):
        """Device words for kernels/samf_shal.cu SamfShalParams (pd, pi)."""
        import cupy as cp
        s = self.settings
        c1x, c2x, _ = _table_device()
        pd = np.array([fp.CON_CLIQ, fp.CON_CP, fp.CON_CVAP, fp.CON_EPS, fp.CON_EPSM1,
                       fp.CON_FVIRT, fp.CON_G, fp.CON_HVAP, fp.CON_RD, fp.CON_RV, fp.CON_T0C,
                       float(delt), s.clam, s.c0s, s.c1, s.evef, s.pgcon, s.asolfac, s.cscale,
                       s.cat_adj_shal, c1x, c2x], dtype=np.float64)
        pi = np.array([ncol, self.km, self.nn, self.ntr, self.ntk, s.ncloud], dtype=np.int32)
        return cp.asarray(pd), cp.asarray(pi)

    def run(self, *, delt, psp, garea, hpbl, islimsk, kcnv, delp, prslp, phil, dot,
            q1, t1, u1, v1, tkeh, qtr, cnvw, cnvc, ud_mf, dt_mf, kbot, ktop):
        """Return dict(rn, ten_t, ten_u, ten_v, ten_q1, dqtr); kcnv, kbot, ktop,
        cnvw, cnvc, ud_mf, dt_mf are updated in place (CCPP inout/out)."""
        import cupy as cp
        km, nn = self.km, self.nn
        ncol = int(psp.shape[-1])
        f8 = lambda a: cp.ascontiguousarray(a, dtype=cp.float64)
        i4 = lambda a: cp.ascontiguousarray(a, dtype=cp.int32)
        out = dict(rn=cp.zeros(ncol), ten_t=cp.zeros((km, ncol)), ten_u=cp.zeros((km, ncol)),
                   ten_v=cp.zeros((km, ncol)), ten_q1=cp.zeros((km, ncol)),
                   dqtr=cp.zeros((nn, km, ncol)))
        _, _, tb = _table_device()
        cw = cp.float64 if self.precision == "strict" else cp.float32
        inout = dict(kcnv=kcnv, kbot=kbot, ktop=ktop, cnvw=cnvw, cnvc=cnvc, ud_mf=ud_mf, dt_mf=dt_mf)
        for a0 in range(0, ncol, self.chunk):
            a1 = min(ncol, a0 + self.chunk)
            n = a1 - a0
            sl = lambda a: a[..., a0:a1]
            ins = [f8(sl(psp)), f8(sl(garea)), f8(sl(hpbl)), i4(sl(islimsk))]
            io = {k: (i4(sl(v)) if k in ("kcnv", "kbot", "ktop") else f8(sl(v))) for k, v in inout.items()}
            lay = [f8(sl(x)) for x in (delp, prslp, phil, dot, q1, t1, u1, v1, tkeh, qtr)]
            o = {k: cp.zeros(v.shape[:-1] + (n,), dtype=cp.float64) for k, v in out.items()}
            ws = cp.empty(ws_words(km, self.ntr, nn) * n, dtype=cw)
            pd, pi = self._params(n, delt)
            block = 128
            self._fn(((n + block - 1) // block,), (block,), (
                pd, pi, ins[0], ins[1], ins[2], ins[3], io["kcnv"], *lay,
                io["cnvw"], io["cnvc"], io["ud_mf"], io["dt_mf"], io["kbot"], io["ktop"],
                o["rn"], o["ten_t"], o["ten_u"], o["ten_v"], o["ten_q1"], o["dqtr"], tb, ws))
            for k, v in io.items():
                inout[k][..., a0:a1] = v
            for k, v in o.items():
                out[k][..., a0:a1] = v
        return out


# ---------------------------------------------------------------------------
# shcu_physics = 6: the shallow-cumulus slot of the column physics driver.
# Opt-in (experimental): until the gfs_v17 time-split driver calls
# SamfShallow in GFS order, this slot lets any suite that already runs a
# shallow scheme (tempo_edmf: NSCV) run SAMF shallow in its place.  It hands
# the scheme what GFS's interstitials hand it: specific humidity, layer and
# interface pressure, geopotential above the surface, omega, the PBL height,
# TKE at interfaces (SA-TKE-EDMF's), the cell area and kcnv = 1 where the
# deep scheme rained this step.  T/u/v/qv/qc/qi tendencies go back through
# couple_column_tendencies; the TKE tendency is left to the PBL's own TKE
# and the scheme's rain joins the shallow rain bucket.

def _wrf_slot_scheme(driver, km: int, strict: bool) -> SamfShallow:
    key = ("strict" if strict else "fast", km)
    held = getattr(driver, "_samf_shallow", None)
    if held is None or held[0] != key:
        held = (key, SamfShallow(km, precision=key[0]))
        driver._samf_shallow = held
    return held[1]


def step_wrf_slot(driver, atmosphere, state, cfg):
    """Run SAMF shallow for one physics step and couple its tendencies."""
    import cupy as cp
    from woof.core.physics import couple_column_tendencies
    from woof.numerics import is_strict
    a = atmosphere
    f = driver.fields
    nz = a["temperature"].shape[0]
    col = lambda x: cp.ascontiguousarray(x, dtype=cp.float64).reshape(x.shape[0], -1)
    flat = lambda x: cp.ascontiguousarray(x, dtype=cp.float64).reshape(-1)
    t = col(a["temperature"])
    qv = col(a["qv"])
    # The scheme works on fractions of the layer's moist mass, m_dry*(1+qv), and holds that mass for the step, so
    # a fraction's change times (1+qv) is the change of the mixing ratio on the dry air, which physics leaves alone.
    frame = 1.0 + qv
    q = qv / frame
    pi = col(a["p_interface"])
    dz = col(a["dz"])
    zmid = cp.cumsum(dz, axis=0) - 0.5 * dz
    rho = col(a["rho"])
    w = col(state.w)
    dot = -rho * fp.CON_G * 0.5 * (w[1:] + w[:-1])
    ncol = t.shape[1]
    tke = getattr(state, "tke_edmf", None)
    tke = col(tke[:nz]) if tke is not None else cp.zeros((nz, ncol))
    tkeh = cp.zeros((nz + 1, ncol))
    tkeh[:nz - 1] = 0.5 * (tke[:-1] + tke[1:])
    tkeh[nz - 1] = tke[nz - 1]
    qtr = cp.zeros((9, nz, ncol))
    if a.get("qi") is not None:
        qtr[0] = col(a["qi"]) / frame
    qtr[1] = col(a["qc"]) / frame
    qtr[2] = tke
    msft = cp.broadcast_to(cp.asarray(state.msft, dtype=cp.float64), state.p.shape[1:])
    garea = flat((float(cfg.dx) / msft) * (float(cfg.dy) / msft))
    land = flat(f["xland"]) < 1.5
    xice = flat(f["xice"]) if "xice" in f else cp.zeros(ncol)
    islimsk = cp.where(land, 1, cp.where(xice >= 0.15, 2, 0)).astype(cp.int32)
    if cfg.cu_physics:
        kcnv = (flat(driver.cu_raincv) > 0.0).astype(cp.int32)
    else:
        kcnv = cp.zeros(ncol, dtype=cp.int32)
    zero = lambda: cp.zeros((nz, ncol))
    scheme = _wrf_slot_scheme(driver, nz, is_strict())
    out = scheme.run(delt=float(cfg.dt), psp=pi[0], garea=garea, hpbl=flat(f["pblh"]),
                     islimsk=islimsk, kcnv=kcnv, delp=pi[:-1] - pi[1:],
                     prslp=col(a["pressure"]), phil=fp.CON_G * zmid, dot=dot, q1=q, t1=t,
                     u1=col(a["u"]), v1=col(a["v"]), tkeh=tkeh, qtr=qtr, cnvw=zero(),
                     cnvc=zero(), ud_mf=zero(), dt_mf=zero(),
                     kbot=cp.zeros(ncol, dtype=cp.int32), ktop=cp.zeros(ncol, dtype=cp.int32))
    shape = a["temperature"].shape
    dt32 = a["temperature"].dtype
    back = lambda x: cp.ascontiguousarray(x.reshape(shape), dtype=dt32)
    exner = col(a["exner"])
    driver.shallow_tendencies = couple_column_tendencies(
        state, cfg, ru=back(out["ten_u"]), rv=back(out["ten_v"]),
        rtheta=back(out["ten_t"] / exner), rqv=back(out["ten_q1"] * frame),
        rqc=back(out["dqtr"][1] * frame) if getattr(state, "qc", None) is not None else None,
        rqi=back(out["dqtr"][0] * frame) if getattr(state, "qi", None) is not None else None)
    increment = cp.ascontiguousarray((out["rn"] * 1000.0).reshape(shape[1:]), dtype=dt32)
    f["rainsh"] += increment
    driver._pending_rainbl += cp.maximum(increment, dt32.type(0.0))
    if driver.ruc_params is not None or driver.noahmp_params is not None:
        f["surface_raincv"] += cp.maximum(increment, dt32.type(0.0))
    driver.samf_shallow_fired = int((kcnv == 2).sum())
