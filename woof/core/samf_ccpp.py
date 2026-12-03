"""GFS v17 convection on the GPU: ccpp-physics samfdeepcnv + samfshalcnv (scale-aware mass flux, every option),
GFS_DCNV_generic_post, GFS_SCNV_generic_post and cnvc90, in the GFS v17 physics-group order.

Experimental, opt-in (suite ``gfs_v17``).  Nothing here is reached by any existing suite.

Source: ufs-community/ccpp-physics 8b1a00854f (the pin of ufsatm 88bf5f91, which ufs-weather-model f268a330
pins), Apache-2.0, Copyright 2017 NOAA, UCAR/NCAR CU/CIRES (licenses/NOTICE-CCPP-SAMF.txt).  The two schemes are
transcribed statement for statement by ``tools/samf_translate.py`` into ``kernels/samf_{deep,shal}_ccpp*.cuh``
(regenerate, never hand-edit); the interstitials are ``kernels/samf_post.cu``.

Numerics.
  * ``strict``: binary64 as UFS builds it (gfortran -O2 -fdefault-real-8 -fdefault-double-8, x86-64, no FMA), every
    multiply and add separately rounded (--fmad=false), exp/log/pow through the glibc-faithful device routines
    (glibc_flt64.cuh).  Held word for word to the Fortran on real 60 km columns (tests/test_samf_ccpp.py).
  * ``fast`` (default): binary64 with contraction and CUDA's exp/log/pow.
  * ``fp32``: NOAA's own SAMFCNV_32BIT build (conv_wp = binary32, -fno-default-real-8) transcribed; the state
    arrays stay binary64 as in UFS.

One CUDA thread is one column (the scheme's own horizontal extent im = 1); column-dimensioned scratch lives in one
retained device workspace, tiled over columns.  No host round trip inside a call.

WOOF-ArWen contribution, Apache-2.0.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

KERNEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")

#: ccpp-physics physics/hooks/physcons.F90 (the values GFS passes the schemes).
PHYSCONS = dict(g=9.80665e+0, rd=2.8705e+2, rv=4.6150e+2, cp=1.0046e+3, cvap=1.8460e+3, cliq=4.1855e+3,
                csol=2.1060e+3, hvap=2.5000e+6, hfus=3.3358e+5, psat=6.1078e+2, t0c=2.7315e+2, ttp=2.7316e+2)
PHYSCONS["fvirt"] = PHYSCONS["rv"] / PHYSCONS["rd"] - 1.0
PHYSCONS["eps"] = PHYSCONS["rd"] / PHYSCONS["rv"]
PHYSCONS["epsm1"] = PHYSCONS["rd"] / PHYSCONS["rv"] - 1.0


@dataclass(frozen=True)
class SamfSettings:
    """Every namelist value that reaches samfdeepcnv/samfshalcnv in GFS v17.

    Defaults: ufsatm 88bf5f91 ccpp/data/GFS_typedefs.F90 lines 3975-4090 and 4167 (no v17 namelist overrides
    them), imfdeepcnv = imfshalcnv = 2, trans_trac = cnvcld = .true.  ``progsigma`` and ``do_ca``: GFS v17 in
    global-workflow be3c205 sets progsigma = .true. (config.fcst.j2:155) and do_ca = .true. (config.base.j2:520);
    ufs-weather-model f268a330's MPAS GFS test sets both .false.  progsigma needs the advected updraft-area tracer (sigmab);
    do_ca needs a cellular-automaton field (``ca_deep``) from a generator this module does not contain."""
    clam_deep: float = 0.1
    c0s_deep: float = 0.002
    c1_deep: float = 0.002
    betal_deep: float = 0.05
    betas_deep: float = 0.05
    evef: float = 0.09
    pgcon_deep: float = 0.55
    asolfac_deep: float = 0.958
    cat_adj_deep: float = 1.0
    clam_shal: float = 0.3
    c0s_shal: float = 0.002
    c1_shal: float = 5.0e-4
    pgcon_shal: float = 0.55
    asolfac_shal: float = 0.958
    cat_adj_shal: float = 1.0
    cscale: float = 1.0
    betascu: float = 8.0
    betamcu: float = 1.0
    betadcu: float = 2.0
    lbb1: float = 4.0
    lbb2: float = 0.8
    lbb3: float = 1.0
    dt_decay: float = 3600.0
    nthresh: float = 18.0
    progsigma: bool = False
    progomega: bool = False
    hwrf_samfdeep: bool = False
    hwrf_samfshal: bool = False
    do_ca: bool = False
    ca_closure: bool = False
    ca_entr: bool = False
    ca_trigger: bool = False
    do_mynnedmf: bool = False
    sigmab_coldstart: bool = False


@dataclass(frozen=True)
class TracerTable:
    """The GFS tracer table and the convective tracer array (clw) built from it by GFS_suite_interstitial_3."""
    names: tuple = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "sgs_tke", "o3mr")
    ntcw: int = 2
    ntrw: int = 3
    ntiw: int = 4
    ntsw: int = 5
    ntgl: int = 6
    ntinc: int = 7
    ntrnc: int = 8
    ntke: int = 9
    ntoz: int = 10
    imp_physics: int = 88   # TEMPO
    not_transported: tuple = field(default=(2, 3, 4, 5, 6, 7, 8))

    @property
    def ntrac(self):
        return len(self.names)

    @property
    def transported(self):
        """otsptflag order: tracer numbers n (2..ntrac) that convection transports (clw slots 3, 4, ...)."""
        return tuple(n for n in range(2, self.ntrac + 1) if n not in self.not_transported)

    @property
    def nn(self):
        # CCPP_typedefs.F90 gfs_interstitial_setup_tracers: ntiw > 0, no clamt/sigma/omega tracer
        return self.ntrac - 1

    @property
    def ntk(self):
        return 2 + self.transported.index(self.ntke) + 1


GFSV17_TEMPO = TracerTable()


def fpvs_table():
    """funcphys gpvs/fpvsx (ccpp-physics physics/tools/funcphys.f90), operation for operation through the C
    library's pow and exp (math.pow / math.exp); [c1xpvs, c2xpvs, tbpvs(1:7501)]."""
    c = PHYSCONS
    ttp, psat, rv = c["ttp"], c["psat"], c["rv"]
    tliq, tice = ttp, ttp - 20.0
    dldtl, heatl = c["cvap"] - c["cliq"], c["hvap"]
    xponal = -(dldtl / rv)
    xponbl = -(dldtl / rv) + heatl / (rv * ttp)
    dldti, heati = c["cvap"] - c["csol"], c["hvap"] + c["hfus"]
    xponai = -(dldti / rv)
    xponbi = -(dldti / rv) + heati / (rv * ttp)
    xmin, xmax, n = 180.0, 330.0, 7501
    xinc = (xmax - xmin) / float(n - 1)
    c2 = 1.0 / xinc
    c1 = 1.0 - xmin * c2
    tb = np.empty(n + 2)
    tb[0], tb[1] = c1, c2
    for jx in range(1, n + 1):
        t = xmin + float(jx - 1) * xinc
        tr = ttp / t
        if t >= tliq:
            v = psat * math.pow(tr, xponal) * math.exp(xponbl * (1.0 - tr))
        elif t < tice:
            v = psat * math.pow(tr, xponai) * math.exp(xponbi * (1.0 - tr))
        else:
            w = (t - tice) / (tliq - tice)
            pvl = psat * math.pow(tr, xponal) * math.exp(xponbl * (1.0 - tr))
            pvi = psat * math.pow(tr, xponai) * math.exp(xponbi * (1.0 - tr))
            v = w * pvl + (1.0 - w) * pvi
        tb[jx + 1] = v
    return tb


_MODULES: dict = {}


def _macros(numerics):
    if numerics == "strict":
        m = ['#include "glibc_flt64.cuh"', "#define SAMF_EXP glibc_exp", "#define SAMF_LOG glibc_log",
             "#define SAMF_POW glibc_pow", "#define SAMF_SQRT sqrt"]
    else:
        m = ["#define SAMF_EXP exp", "#define SAMF_LOG log", "#define SAMF_POW pow", "#define SAMF_SQRT sqrt"]
    m += ["#define SAMF_EXPF expf", "#define SAMF_LOGF logf", "#define SAMF_POWF powf", "#define SAMF_SQRTF sqrtf"]
    return "\n".join(m) + "\n"


def _module(name, numerics, kernel_dir=KERNEL_DIR):
    """(RawModule, sidecar) for samf_<name>.cuh (deep, shal, deep32, shal32) or post."""
    import cupy as cp
    key = (name, numerics, kernel_dir)
    if key in _MODULES:
        return _MODULES[key]
    strict = numerics == "strict"
    opts = ("-std=c++17", "--fmad=false" if strict else "--fmad=true", f"-I{kernel_dir}",
            "-diag-suppress=177,550,20012")
    if name == "post":
        src = open(os.path.join(kernel_dir, "samf_post.cu")).read()
        side = None
    else:
        src = _macros(numerics) + open(os.path.join(kernel_dir, f"samf_{name}_ccpp.cuh")).read()
        side = json.load(open(os.path.join(kernel_dir, f"samf_{name}_ccpp.json")))
    from woof.certify.kernel_manifest import record_module
    mod = cp.RawModule(code=src, options=opts)
    record_module('gfs_v17:samf_ccpp:_module', source=src, options=opts, module=mod)
    _MODULES[key] = (mod, side)
    return _MODULES[key]


def _ws_bytes(side, env, nt):
    tot = 0
    for locs in side["locals"].values():
        for loc in locs:
            cnt = 1
            for lo, hi in loc["dims"]:
                cnt *= eval(hi, {"__builtins__": {}}, env) - eval(lo, {"__builtins__": {}}, env) + 1
            b = max(cnt, 0) * nt * (8 if loc["ctype"] == "double" else 4)
            tot += (b + 255) & ~255
    return tot


class SamfGfsV17:
    """The GFS v17 convection chain for ncol columns of km levels (GFS order: k = 1 is the lowest layer).

    Arrays are CuPy, binary64 (int32 for masks and indices), in Fortran layout with the column fastest:
    a (km, ncol) C-ordered array is the Fortran (ncol, km) array; tracer arrays are (n, km, ncol)."""

    def __init__(self, km, ncol, *, numerics=None, precision="double", settings=SamfSettings(),
                 tracers=GFSV17_TEMPO, tile=65536, kernel_dir=KERNEL_DIR):
        import cupy as cp
        # The engine's NVRTC boundary (woof.numerics, armed by ``import woof``) applies the process's numerics
        # to every compile: strict only under GPUWM_NUMERICS=strict (or GPUWM_WRF_EXACT=1).  Follow it, and
        # refuse a strict request the boundary would silently compile fast.
        try:
            from woof import numerics as _engine_numerics
            process = _engine_numerics.mode()
        except Exception:  # loaded outside the engine package: no boundary rewrites the options
            process = None
        if numerics is None:
            numerics = process or "fast"
        if numerics not in ("strict", "fast"):
            raise ValueError(f"numerics {numerics!r}: strict or fast")
        if numerics == "strict" and process not in (None, "strict"):
            raise ValueError("strict SAMF numerics need the process in strict mode (GPUWM_NUMERICS=strict before "
                             "woof loads); this process compiles fast and would not be word-for-word")
        if precision not in ("double", "single"):
            raise ValueError(f"precision {precision!r}: double or single")
        if settings.progomega:
            # progomega_calc's CFL sub-steps take the minimum over every column of the call (a batch-coupled
            # loop); GFS v17 runs progomega = .false.  Refused by name until it is transcribed with that coupling.
            raise NotImplementedError("progomega (prognostic updraft velocity) is not in this port; GFS v17 runs it off")
        self.km, self.ncol = int(km), int(ncol)
        self.numerics, self.precision, self.s, self.tr = numerics, precision, settings, tracers
        suf = "32" if precision == "single" else ""
        self.mdeep, self.sdeep = _module("deep" + suf, numerics, kernel_dir)
        self.mshal, self.sshal = _module("shal" + suf, numerics, kernel_dir)
        self.mpost, _ = _module("post", numerics, kernel_dir)
        self.kdeep = self.mdeep.get_function(self.sdeep["kernel"])
        self.kshal = self.mshal.get_function(self.sshal["kernel"])
        self.kpost = self.mpost.get_function("samf_cnv_post")
        self.kpostc = self.mpost.get_function("samf_cnv_post_col")
        self.kcnvc90 = self.mpost.get_function("samf_cnvc90")
        self.nt = min(int(tile), self.ncol)
        env = dict(im=1, km=self.km, nn=tracers.nn, ntr=len(tracers.transported), ntc=0)
        self.ws = cp.zeros(max(_ws_bytes(self.sdeep, env, self.nt), _ws_bytes(self.sshal, env, self.nt)), cp.uint8)
        self.fpvs = cp.asarray(fpvs_table())
        self.trmap = cp.asarray(np.array(tracers.transported, dtype=np.int32))
        z2 = lambda: cp.zeros((self.km, self.ncol))
        nn, ntrac = tracers.nn, tracers.ntrac
        self.buf = dict(ten_t=z2(), ten_u=z2(), ten_v=z2(), ten_q=cp.zeros((ntrac, self.km, self.ncol)),
                        dqtr=cp.zeros((nn, self.km, self.ncol)), ud_mf=z2(), dd_mf=z2(), dt_mf=z2(), cnvw=z2(),
                        cnvc=z2(), omegain=z2(), omegaout=z2(), qlcn=z2(), qicn=z2(), w_upi=z2(), cf_upi=z2(),
                        cnv_mfd=z2(), cnv_dqldt=z2(), clcn=z2(), cnv_fice=z2(), cnv_ndrop=z2(), cnv_nice=z2(),
                        cldwrk=cp.zeros(self.ncol), rn=cp.zeros(self.ncol), rainevap=cp.zeros(self.ncol),
                        kbot=cp.zeros(self.ncol, cp.int32), ktop=cp.zeros(self.ncol, cp.int32),
                        maxmf=cp.zeros(self.ncol), fscav=cp.zeros(1), ca_zero=cp.zeros(self.ncol),
                        sig_zero=z2())

    # ------------------------------------------------------------------ one scheme
    def _launch(self, kern, side, arrays, scal, extents):
        args = []
        for p in side["params"]:
            n = p["name"]
            if p["array"]:
                args.append(arrays[n])
            elif "extent_of" in p:
                args.append(np.int32(extents.get(p["extent_of"], [None, self.km, None])[p["dim"] - 1]))
            else:
                args.append({"int": np.int32, "double": np.float64, "float": np.float32,
                             "bool": np.bool_}[p["ctype"]](scal[n]))
        block = 64
        for col0 in range(0, self.ncol, self.nt):
            kern(((self.nt + block - 1) // block,), (block,),
                 tuple(args) + (self.fpvs, np.int32(self.ncol), np.int32(col0), np.int32(self.ncol),
                                np.int32(self.nt), self.ws))

    def _scalars(self, deep, delt, first_time_step, restart):
        s, c, tr = self.s, PHYSCONS, self.tr
        return dict(im=1, km=self.km, nn=tr.nn, first_time_step=bool(first_time_step), restart=bool(restart),
                    itc=0, ntc=0, cliq=c["cliq"], cp=c["cp"], cvap=c["cvap"], eps=c["eps"], epsm1=c["epsm1"],
                    fv=c["fvirt"], grav=c["g"], hvap=c["hvap"], rd=c["rd"], rv=c["rv"], t0c=c["t0c"],
                    delt=float(delt), ntk=tr.ntk, ntr=len(tr.transported), hwrf_samfdeep=s.hwrf_samfdeep,
                    hwrf_samfshal=s.hwrf_samfshal, progsigma=s.progsigma, progomega=s.progomega, ncloud=2,
                    mp_phys=tr.imp_physics, mp_phys_mg=10,
                    clam=s.clam_deep if deep else s.clam_shal, c0s=s.c0s_deep if deep else s.c0s_shal,
                    c1=s.c1_deep if deep else s.c1_shal, betal=s.betal_deep, betas=s.betas_deep, evef=s.evef,
                    pgcon=s.pgcon_deep if deep else s.pgcon_shal,
                    asolfac=s.asolfac_deep if deep else s.asolfac_shal, cscale=s.cscale, do_ca=s.do_ca,
                    ca_closure=s.ca_closure, ca_entr=s.ca_entr, ca_trigger=s.ca_trigger, nthresh=s.nthresh,
                    betadcu=s.betadcu, betamcu=s.betamcu, betascu=s.betascu, lbb1=s.lbb1, lbb2=s.lbb2,
                    lbb3=s.lbb3, do_mynnedmf=s.do_mynnedmf, sigmab_coldstart=s.sigmab_coldstart,
                    cat_adj_deep=s.cat_adj_deep, cat_adj_shal=s.cat_adj_shal, dt_decay=s.dt_decay)

    def chain(self, st, *, delt, first_time_step=False, restart=False, dtf=None, frain=1.0):
        """samfdeepcnv -> GFS_DCNV_generic_post -> samfshalcnv -> GFS_SCNV_generic_post, updating st in place.

        st holds gt0, gu0, gv0 (km, ncol); gq0 (ntrac, km, ncol); clw (nn, km, ncol, built by
        GFS_suite_interstitial_3); prsl, delp, phil, dot, q, prevsq, qmicro (km, ncol); tkeh (km+1, ncol);
        tmf (ntrac, km, ncol); psp, garea, hpbl (ncol); islimsk, kcnv (int32, ncol); cnvw_phy_f3d (km, ncol);
        rainc, cldwrk (ncol); sigmain, sigmaout (km, ncol) when progsigma; ca_deep (ncol) when do_ca.
        Returns the deep and shallow diagnostics."""
        import cupy as cp
        b, tr, km, ncol = self.buf, self.tr, self.km, self.ncol
        dtf = float(delt if dtf is None else dtf)
        sig_in = st.get("sigmain", b["sig_zero"])
        sig_out = st.get("sigmaout", b["sig_zero"])
        arrays = dict(b)
        arrays.update(tmf=st["tmf"], qmicro=st["qmicro"], delp=st["delp"], prslp=st["prsl"], psp=st["psp"],
                      phil=st["phil"], tkeh=st["tkeh"], qtr=st["clw"], prevsq=st["prevsq"], q=st["q"],
                      q1=st["gq0"][0], t1=st["gt0"], u1=st["gu0"], v1=st["gv0"], kcnv=st["kcnv"],
                      islimsk=st["islimsk"], garea=st["garea"], dot=st["dot"], hpbl=st["hpbl"],
                      ca_deep=st.get("ca_deep", b["ca_zero"]), sigmain=sig_in, sigmaout=sig_out)
        ext = {"tkeh": [None, km + 1], "qtr": [None, km, tr.nn], "dqtr": [None, km, tr.nn],
               "tmf": [None, km, tr.ntrac], "ten_q": [None, km, tr.ntrac]}
        self._launch(self.kdeep, self.sdeep, arrays, self._scalars(True, delt, first_time_step, restart), ext)
        deep = dict(rn=b["rn"].copy(), kbot=b["kbot"].copy(), ktop=b["ktop"].copy(), cldwrk=b["cldwrk"].copy(),
                    ud_mf=b["ud_mf"].copy(), dd_mf=b["dd_mf"].copy(), dt_mf=b["dt_mf"].copy())
        self._post(st, delt, deep=True, dtf=dtf, frain=frain)
        self._launch(self.kshal, self.sshal, arrays, self._scalars(False, delt, first_time_step, restart), ext)
        shal = dict(rn=b["rn"].copy(), kbot=b["kbot"].copy(), ktop=b["ktop"].copy(), ud_mf=b["ud_mf"].copy(),
                    dt_mf=b["dt_mf"].copy())
        self._post(st, delt, deep=False, dtf=dtf, frain=frain)
        return dict(deep=deep, shallow=shal)

    def _post(self, st, delt, *, deep, dtf, frain):
        b, tr, km, ncol = self.buf, self.tr, self.km, self.ncol
        plane = km * ncol
        block = 128
        self.kpost(((plane + block - 1) // block,), (block,),
                   (np.int32(ncol), np.int32(km), np.int32(tr.ntrac), np.int32(tr.nn),
                    np.int32(len(tr.transported)), self.trmap, np.int32(tr.ntcw), np.int32(tr.ntiw),
                    np.int32(1 if tr.imp_physics == 8 else 0), np.float64(delt), st["gt0"], st["gu0"], st["gv0"],
                    st["gq0"], b["ten_t"], b["ten_u"], b["ten_v"], b["ten_q"], b["dqtr"], st["clw"], b["cnvw"],
                    st["cnvw_phy_f3d"], np.int32(1 if deep else 0)))
        self.kpostc(((ncol + block - 1) // block,), (block,),
                    (np.int32(ncol), np.int32(1 if deep else 0), np.float64(frain), np.float64(dtf), b["rn"],
                     b["cldwrk"], st["rainc"], st["cldwrk"]))

    def cnvc90(self, st, *, clstp):
        """cnvc90_run on the deep scheme's last rain and cloud bounds; st holds prsi (km+1, ncol) and
        acv, acvb, acvt, cv, cvb, cvt (ncol)."""
        b = self.buf
        block = 128
        self.kcnvc90(((self.ncol + block - 1) // block,), (block,),
                     (np.int32(self.ncol), np.int32(self.km), np.float64(clstp), st["rn_deep"], st["kbot_deep"],
                      st["ktop_deep"], st["prsi"], st["acv"], st["acvb"], st["acvt"], st["cv"], st["cvb"],
                      st["cvt"]))


#: The chain's inputs and in-place outputs by their CCPP standard names (ccpp-physics 8b1a00854f .meta files of
#: samfdeepcnv, samfshalcnv, GFS_DCNV_generic_post, GFS_SCNV_generic_post), for a host that keeps one GFS state
#: keyed by standard name (woof.core.gfs_state on the gfs_v17 route).
STANDARD_NAMES = {
    "gt0": "air_temperature", "gu0": "x_wind", "gv0": "y_wind", "gq0": "tracer_concentration",
    "clw": "convective_transportable_tracers", "prsl": "air_pressure",
    "delp": "air_pressure_difference_between_midlayers", "phil": "geopotential",
    "dot": "lagrangian_tendency_of_air_pressure", "q": "physics_timestep_initial_specific_humidity",
    "prevsq": "specific_humidity_on_previous_timestep",
    "qmicro": "instantaneous_tendency_of_specific_humidity_due_to_microphysics",
    "tkeh": "vertical_turbulent_kinetic_energy_at_interface",
    "tmf": "tendency_of_vertically_diffused_tracer_concentration", "psp": "surface_air_pressure",
    "garea": "cell_area", "hpbl": "atmosphere_boundary_layer_thickness", "islimsk": "sea_land_ice_mask",
    "kcnv": "flag_deep_convection", "cnvw_phy_f3d": "convective_cloud_condensate_mixing_ratio",
    "rainc": "lwe_thickness_of_convective_precipitation_amount_on_dynamics_timestep",
    "cldwrk": "cumulative_cloud_work_function", "sigmain": "physics_timestep_initial_updraft_area_fraction",
    "sigmaout": "updraft_area_fraction", "ca_deep": "cellular_automata_area_fraction_for_deep_convection_from_coupled_process",
}
_INT_KEYS = ("islimsk", "kcnv")
_OUT_KEYS = ("gt0", "gu0", "gv0", "gq0", "clw", "tkeh", "kcnv", "cnvw_phy_f3d", "rainc", "cldwrk", "sigmaout")


def chain_standard(engine, fields, *, delt, first_time_step=False, restart=False):
    """``engine.chain`` on a host state keyed by CCPP standard name.  Arrays of another precision (the gfs_v17
    fast route keeps binary32) are widened to binary64 on the card for the call and written back narrowed, as a
    binary64 CCPP scheme called from a binary32 host would see them."""
    import cupy as cp
    st, back = {}, {}
    for key, name in STANDARD_NAMES.items():
        if name not in fields:
            continue
        a = fields[name]
        want = cp.int32 if key in _INT_KEYS else cp.float64
        if a.dtype == want:
            st[key] = a
        else:
            st[key] = a.astype(want)
            back[key] = a
    out = engine.chain(st, delt=delt, first_time_step=first_time_step, restart=restart)
    for key in _OUT_KEYS:
        if key in back:
            cp.copyto(back[key], st[key].astype(back[key].dtype))
    return out
