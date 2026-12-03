"""Opt-in pure-FP32 high-throughput backend for GfsRadiation (GPUWM_RRTMGP_FAST_FLOAT=1).

Active ONLY when ``precision == "single"`` AND ``GPUWM_RRTMGP_FAST_FLOAT=1``.
Leaves ``gfs_rrtmgp.cu`` untouched and keeps OFF-mode / strict-mode 100% byte-identical.
"""
from __future__ import annotations

import ctypes
import os
import numpy as np

_FAST_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "gfs_rrtmgp_fast.cu")


def fast_float_enabled(numerics_mode: str | None = None) -> bool:
    """Return True iff opt-in fast binary32 GFS RRTMGP is enabled (refused under strict numerics)."""
    if numerics_mode is None:
        from woof import numerics
        mode = numerics.mode()
    else:
        mode = str(numerics_mode).strip().lower()
    fwd = os.environ.get("WOOF_FWD_SPEED", "").strip().lower()
    if fwd in ("1", "true", "yes", "on") and mode == "strict":
        raise ValueError("WOOF_FWD_SPEED=1 is refused under strict numerics (--numerics strict)")
    raw = os.environ.get("GPUWM_RRTMGP_FAST_FLOAT", "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        if mode == "strict":
            raise ValueError("GPUWM_RRTMGP_FAST_FLOAT=1 is refused under strict numerics (--numerics strict)")
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return fwd in ("1", "true", "yes", "on")


def _mt_pow_table() -> np.ndarray:
    """Precompute 69069^k mod 2^32 for k = 0..623 for parallel warp MT19937 seeding."""
    out = np.empty(624, dtype=np.uint32)
    p = np.uint32(1)
    base = np.uint32(69069)
    for k in range(624):
        out[k] = p
        p = np.uint32((int(p) * int(base)) & 0xFFFFFFFF)
    return out


def init_fast_backend(rad) -> None:
    """Compile gfs_rrtmgp_fast.cu and build coalesced g-point-fastest GPU tables on ``rad``."""
    cp = rad.cp
    opts = [
        "-std=c++14",
        f"-DMAXLAY={rad.nlay}",
        f"-DNGPT_LW={rad.lw['ngpt']}",
        f"-DNGPT_SW={rad.sw['ngpt']}",
    ]
    maxr = os.environ.get("WOOF_RRTMGP_MAXRREG", "").strip()
    if maxr.isdigit() and int(maxr) > 0:
        opts.append(f"--maxrregcount={int(maxr)}")
    with open(_FAST_SRC) as f:
        src = f.read()
    from woof.certify.kernel_manifest import record_module
    rad.mod = cp.RawModule(code=src, options=tuple(opts), name_expressions=None)
    record_module("gfs_v17:gfs_radiation_fast:init_fast_backend", source=src, options=tuple(opts), module=rad.mod)
    rad._dev = []
    rad._keep = []
    rad._Rc = ctypes.c_float
    rad._seed_cache = None

    Rc = ctypes.c_float
    P = ctypes.c_void_p
    I = ctypes.c_int

    class GasTabFast(ctypes.Structure):
        _fields_ = [
            ("ngpt", I), ("nbnd", I), ("ntemp", I), ("neta", I), ("npres", I), ("nflav", I),
            ("ngas", I), ("idx_h2o", I), ("nplanck", I),
            ("band_lims", P), ("gpt_band", P), ("gpoint_flavor", P), ("flavor", P),
            ("kmaj_pfrac_T", P), ("kmajor_T", P), ("vmr_ref", P), ("press_ref_log", P), ("temp_ref", P),
            ("inv_press_ref_log_delta", Rc), ("temp_ref_min", Rc), ("temp_ref_delta", Rc),
            ("inv_temp_ref_delta", Rc), ("press_ref_trop", Rc),
            ("kminor_T", P * 2), ("ncontrib", I * 2), ("minor_gstart", P * 2), ("minor_packed", P * 2),
            ("totplnk", P), ("inv_totplnk_delta", Rc), ("opt_angle_fit", P),
            ("krayl_T", P), ("toa", P), ("band_wn", P),
        ]

    class CldTabFast(ctypes.Structure):
        _fields_ = [
            ("nbnd", I), ("nliq", I), ("nice", I),
            ("liq_off", Rc), ("inv_liq_step", Rc), ("ice_off", Rc), ("inv_ice_step", Rc),
            ("extliq", P), ("ssaliq", P), ("asyliq", P),
            ("extice", P), ("ssaice", P), ("asyice", P),
        ]

    ptr = lambda d: d.data.ptr

    def upload_persist(st):
        raw = np.frombuffer(bytes(st), dtype=np.uint8).copy()
        d = cp.asarray(raw)
        rad._dev.append(d)
        return d

    def build_gas(T):
        s = GasTabFast()
        s.ngpt, s.nbnd, s.ntemp, s.neta, s.npres, s.nflav = (
            T["ngpt"], T["nbnd"], T["ntemp"], T["neta"], T["npres"], T["nflav"],
        )
        s.ngas, s.idx_h2o = T["ngas"], T["idx_h2o"]
        gpf = T["gpoint_flavor"]
        for a in range(2):
            m = T["minors"][a]
            # Transpose kminor [ncontrib, neta, ntemp] -> [neta, ntemp, ncontrib] for unit-stride warp reads
            if m["k"].size:
                km_t = np.ascontiguousarray(np.transpose(m["k"], (1, 2, 0)), dtype=np.float32)
            else:
                km_t = np.zeros(1, dtype=np.float32)
            s.kminor_T[a] = ptr(rad._arr(km_t, np.float32))
            s.ncontrib[a] = m["k"].shape[0]
            # Pack all 8 minor metadata fields into ONE uint32 per (g, minor) entry!
            packed_list = []
            start = np.zeros(T["ngpt"] + 1, np.int32)
            for gg in range(T["ngpt"]):
                g1 = gg + 1
                cnt = 0
                for im in range(m["idx"].size):
                    s_lim = int(m["lims"][im, 0])
                    e_lim = int(m["lims"][im, 1])
                    if s_lim <= g1 <= e_lim:
                        kidx0 = int(m["kstart"][im]) + (g1 - s_lim) - 1
                        iflv0 = int(gpf[s_lim - 1, a]) - 1
                        midx = int(m["idx"][im])
                        mscal = max(0, int(m["scal"][im]))
                        mdens = 1 if int(m["dens"][im]) != 0 else 0
                        mcompl = 1 if int(m["compl"][im]) != 0 else 0
                        assert 0 <= kidx0 < 4096 and 0 <= iflv0 < 16 and 0 <= midx < 16 and 0 <= mscal < 16
                        pk = (
                            (kidx0 & 0xFFF)
                            | ((iflv0 & 0xF) << 12)
                            | ((midx & 0xF) << 16)
                            | ((mscal & 0xF) << 20)
                            | (mdens << 24)
                            | (mcompl << 25)
                        )
                        packed_list.append(pk)
                        cnt += 1
                start[gg + 1] = start[gg] + cnt
            flat_pk = np.asarray(packed_list or [0], dtype=np.uint32)
            s.minor_gstart[a] = ptr(rad._arr(start, np.int32))
            s.minor_packed[a] = ptr(rad._arr(flat_pk, np.uint32))

        s.band_lims = ptr(rad._arr(T["band_lims"], np.int32))
        s.gpt_band = ptr(rad._arr(T["gpt_band"], np.int32))
        s.gpoint_flavor = ptr(rad._arr(T["gpoint_flavor"], np.int32))
        s.flavor = ptr(rad._arr(T["flavor"], np.int32))
        s.vmr_ref = ptr(rad._arr(T["vmr_ref"], np.float32))
        s.press_ref_log = ptr(rad._arr(T["press_ref_log"], np.float32))
        s.temp_ref = ptr(rad._arr(T["temp_ref"], np.float32))
        s.inv_press_ref_log_delta = float(1.0 / T["press_ref_log_delta"])
        s.temp_ref_min = float(T["temp_ref_min"])
        s.temp_ref_delta = float(T["temp_ref_delta"])
        s.inv_temp_ref_delta = float(1.0 / T["temp_ref_delta"])
        s.press_ref_trop = float(T["press_ref_trop"])
        s.band_wn = ptr(rad._arr(T["band_wn"], np.float32))

        if T["kind"] == "lw":
            s.nplanck = T["nplanck"]
            # Interleave kmajor & pfrac as float2 [npres+1, neta, ntemp, ngpt]
            km_t = np.transpose(T["kmajor"], (1, 2, 3, 0)).astype(np.float32, copy=False)
            pf_t = np.transpose(T["pfrac"], (1, 2, 3, 0)).astype(np.float32, copy=False)
            kp = np.ascontiguousarray(np.stack([km_t, pf_t], axis=-1), dtype=np.float32)
            s.kmaj_pfrac_T = ptr(rad._arr(kp, np.float32))
            s.kmajor_T = 0
            s.totplnk = ptr(rad._arr(T["totplnk"], np.float32))
            s.inv_totplnk_delta = float(1.0 / T["totplnk_delta"])
            s.opt_angle_fit = ptr(rad._arr(T["opt_angle_fit"], np.float32))
            s.krayl_T = 0
            s.toa = 0
        else:
            s.nplanck = 0
            s.kmaj_pfrac_T = 0
            km_t = np.ascontiguousarray(np.transpose(T["kmajor"], (1, 2, 3, 0)), dtype=np.float32)
            s.kmajor_T = ptr(rad._arr(km_t, np.float32))
            # Transpose krayl [2, ngpt, neta, ntemp] -> [2, neta, ntemp, ngpt]
            kr_t = np.ascontiguousarray(np.transpose(T["krayl"], (0, 2, 3, 1)), dtype=np.float32)
            s.krayl_T = ptr(rad._arr(kr_t, np.float32))
            rad._toa_dev = rad._arr(np.zeros(T["ngpt"], dtype=np.float32), np.float32)
            s.toa = ptr(rad._toa_dev)
            s.totplnk = 0
            s.inv_totplnk_delta = 0.0
            s.opt_angle_fit = 0
        return upload_persist(s)

    def build_cld(C):
        s = CldTabFast()
        s.nbnd, s.nliq, s.nice = C["nbnd"], C["nliq"], C["nice"]
        s.liq_off, s.inv_liq_step = float(C["radliq_lwr"]), float(1.0 / C["liq_step"])
        s.ice_off, s.inv_ice_step = float(C["radice_lwr"]), float(1.0 / C["ice_step"])
        for n in ("extliq", "ssaliq", "asyliq", "extice", "ssaice", "asyice"):
            setattr(s, n, ptr(rad._arr(C[n], np.float32)))
        return upload_persist(s)

    rad._fast_gas_lw = build_gas(rad.lw)
    rad._fast_gas_sw = build_gas(rad.sw)
    rad._fast_cld_lw = build_cld(rad.cl)
    rad._fast_cld_sw = build_cld(rad.cs)
    rad.gas_src_lw = rad._arr(rad.lw["gas_src"], np.int32)
    rad.gas_src_sw = rad._arr(rad.sw["gas_src"], np.int32)
    rad.tbpvs_dev = rad._arr(rad.tbpvs, np.float32)
    rad._fast_mt_pow = rad._arr(_mt_pow_table(), np.uint32)
    rad._fast_band_wn_sw = rad._arr(rad.sw["band_wn"], np.float32)

    b = lambda v: rad._arr(np.asarray(v, dtype=np.float32), np.float32)
    rad.sw_precip = dict(
        b0r=b([0.496, 0.466, 0.437, 0.416, 0.391, 0.374, 0.352, 0.183, 0.048, 0.012, 0.000, 0.000, 0.000, 0.000]),
        b0s=b([0.460, 0.460, 0.460, 0.460, 0.460, 0.460, 0.460, 0.460, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000]),
        b1s=b([0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 1.62e-5, 1.62e-5, 0.000, 0.000, 0.000, 0.000]),
        c0r=b([0.980, 0.975, 0.965, 0.960, 0.955, 0.952, 0.950, 0.944, 0.894, 0.884, 0.883, 0.883, 0.883, 0.883]),
        c0s=b([0.970, 0.970, 0.970, 0.970, 0.970, 0.970, 0.970, 0.970, 0.970, 0.970, 0.700, 0.700, 0.700, 0.700]),
    )

    from woof.core import gfs_radiation as gr
    rad._fast_V = rad._struct(
        [("ch4", "R"), ("n2o", "R"), ("o2", "R")],
        dict(ch4=gr.CH4VMR_DEF, n2o=gr.N2OVMR_DEF, o2=gr.O2VMR_DEF),
    )
    rad._dev.append(rad._fast_V)
    rad._fast_P = rad._struct(
        [("a0r", "R"), ("a0s", "R"), ("a1s", "R")] + [(n, "P") for n in ("b0r", "b0s", "b1s", "c0r", "c0s")],
        dict(a0r=3.07e-3, a0s=0.0, a1s=1.5, **rad.sw_precip),
    )
    rad._dev.append(rad._fast_P)
    rad._keep = []

    # Cache kernel function handles
    rad._k_prep = rad.mod.get_function("gfs_rad_prep")
    rad._k_seeds = rad.mod.get_function("gfs_rad_seeds_coop_fast")
    rad._k_mask = rad.mod.get_function("gfs_rad_mask_fast")
    rad._k_lw = rad.mod.get_function("gfs_rad_lw_fast")
    rad._k_sw = rad.mod.get_function("gfs_rad_sw_fast")
    rad._k_post = rad.mod.get_function("gfs_rad_post_fast")
    rad._k_dcyc = rad.mod.get_function("gfs_dcyc2t3_fast")


def run_fast(rad, cols, ts, cells, nmesh, aer=None, sync=True, timers=None, clear_sky=True):
    from woof.core import gfs_radiation as gr
    cp = rad.cp
    rad._keep = []
    dt = np.float32
    L = rad.nlay
    nc = int(cols["tsfc"].size)
    A = lambda a: cp.ascontiguousarray(cp.asarray(a, dtype=dt))
    c = {k: A(v) for k, v in cols.items()}
    w = {n: cp.empty((L, nc), dt) for n in rad.COLWORK_LAY}
    w["p_lev"] = cp.empty((L + 1, nc), dt)
    w["t_lev"] = cp.empty((L + 1, nc), dt)
    for n in ("coszen", "coszdg", "tsfg", "tsfa", "cldfra2d", "de_lgth"):
        w[n] = cp.empty(nc, dt)
    w["cloudy_lw"] = cp.empty(nc, cp.int32)
    colin = rad._struct(rad.COLIN, dict(nc=nc, nlay=L, **c))
    colwork = rad._struct(rad.COLWORK, w)
    co2map = cp.asarray(np.ascontiguousarray(ts["co2map"], dtype=dt))
    rad._keep.append(co2map)
    cfg = dict(
        lw_tmin=rad.lw["temp_ref_min"], lw_tmax=rad.lw["temp_ref_max"],
        lw_pmin=rad.lw["press_ref_min"], lw_pmax=rad.lw["press_ref_max"],
        radliq_lwr=rad.cl["radliq_lwr"], radliq_upr=rad.cl["radliq_upr"],
        radice_lwr=rad.cl["radice_lwr"], radice_upr=rad.cl["radice_upr"],
        con_g=gr.CON_G, con_rd=gr.CON_RD, con_eps=gr.CON_EPS, con_epsm1=gr.CON_EPSM1,
        con_fvirt=gr.CON_FVIRT, con_epsqs=gr.CON_EPSQS, con_ttp=gr.CON_TTP, con_pi=gr.CON_PI,
        alpha0=200.0, smear=1, tbpvs=rad.tbpvs_dev, nxpvs=rad.nxpvs,
        c1xpvs=rad.c1xpvs, c2xpvs=rad.c2xpvs, co2map=co2map, co2_glb_cyc=ts["co2glb"],
        prsco2=788.0, resco2_tmp=(180.0 / gr.CON_PI) / 15.0, hfpi=0.5 * gr.CON_PI,
        ch4=gr.CH4VMR_DEF, n2o=gr.N2OVMR_DEF, o2=gr.O2VMR_DEF,
        sdec=ts["sdec"], cdec=ts["cdec"], slag=ts["slag"],
        solhr=ts["solhr"], anginc=ts["anginc"], pid12=ts["pid12"], nstp=ts["nstp"],
    )
    prepcfg = rad._struct(rad.PREPCFG, cfg)
    if timers is not None:
        _ev = cp.cuda.Event(); _ev.record(); timers.append(("start", _ev))
    rad._k_prep(((nc + 127) // 128,), (128,), (colin, colwork, prepcfg))
    if timers is not None:
        _ev = cp.cuda.Event(); _ev.record(); timers.append(("prep", _ev))

    # Cached mesh seeds (saves 2/3 to 4/5 of seed time across outer chunks)
    seed_key = (int(nmesh), int(ts["ipseed"]))
    if rad._seed_cache is not None and rad._seed_cache[0] == seed_key:
        sdsw, sdlw = rad._seed_cache[1], rad._seed_cache[2]
    else:
        sdsw = cp.empty(nmesh, cp.int32)
        sdlw = cp.empty(nmesh, cp.int32)
        rad._k_seeds((1,), (624,), (np.int32(nmesh), np.int32(ts["ipseed"]), np.int32(100000000), sdsw, sdlw))
        rad._seed_cache = (seed_key, sdsw, sdlw)
    cells_d = cp.asarray(np.asarray(cells, dtype=np.int64))
    seeds_lw, seeds_sw = sdlw[cells_d], sdsw[cells_d]
    if timers is not None:
        _ev = cp.cuda.Event(); _ev.record(); timers.append(("seeds", _ev))

    day = (w["coszen"] >= np.float32(0.0001)).astype(cp.int32)
    act_sw = w["cloudy_lw"] * day
    ngl, ngs = rad.lw["ngpt"], rad.sw["ngpt"]
    mlw = cp.empty(nc * L * ((ngl + 31) // 32), cp.uint32)
    msw = cp.empty(nc * L * ((ngs + 31) // 32), cp.uint32)
    grid_mask = ((nc + 3) // 4,)
    rad._k_mask(grid_mask, (128,), (
        np.int32(nc), np.int32(L), np.int32(ngl), rad._fast_mt_pow, seeds_lw,
        w["cf"], w["alpha"], w["cloudy_lw"], mlw,
    ))
    rad._k_mask(grid_mask, (128,), (
        np.int32(nc), np.int32(L), np.int32(ngs), rad._fast_mt_pow, seeds_sw,
        w["cf"], w["alpha"], act_sw, msw,
    ))
    if timers is not None:
        _ev = cp.cuda.Event(); _ev.record(); timers.append(("masks", _ev))

    nbl, nbs = rad.lw["nbnd"], rad.sw["nbnd"]
    if aer is None:
        aer = {}
    z = lambda nb: cp.zeros((nb, L, nc), dt)
    alw = A(aer["lw_tau"]) if "lw_tau" in aer else z(nbl)
    ast = A(aer["sw_tau"]) if "sw_tau" in aer else z(nbs)
    ass = A(aer["sw_ssa"]) if "sw_ssa" in aer else z(nbs)
    asg = A(aer["sw_g"]) if "sw_g" in aer else z(nbs)
    alb4 = cp.stack([c["alb_nir_dir"], c["alb_nir_dif"], c["alb_vis_dir"], c["alb_vis_dif"]])
    rad._toa_dev[...] = cp.asarray(gr.toa_flux(rad.sw["solar_source"], ts["solcon"]).astype(dt))

    out = {n: cp.empty((L + 1, nc), dt) for n in ("flwu", "flwd", "flwuc", "flwdc", "fswu", "fswd", "fswuc", "fswdc")}
    sw_bdn = cp.empty((nbs, nc), dt)
    sw_bdir = cp.empty((nbs, nc), dt)
    sw_bdnc = cp.empty((nbs, nc), dt)

    lwo = rad._struct([(n, "P") for n in ("flwu", "flwd", "flwuc", "flwdc")], out)
    rad._k_lw((nc,), (128,), (
        rad._fast_gas_lw, rad._fast_cld_lw, colwork, np.int32(nc), np.int32(L),
        rad.gas_src_lw, rad._fast_V, c["semis"], mlw, alw, lwo, np.int32(1 if clear_sky else 0),
    ))
    if timers is not None:
        _ev = cp.cuda.Event(); _ev.record(); timers.append(("lw", _ev))

    swo = rad._struct(
        [(n, "P") for n in ("fswu", "fswd", "fswuc", "fswdc", "sw_bdn", "sw_bdir", "sw_bdnc")],
        dict(fswu=out["fswu"], fswd=out["fswd"], fswuc=out["fswuc"], fswdc=out["fswdc"],
             sw_bdn=sw_bdn, sw_bdir=sw_bdir, sw_bdnc=sw_bdnc),
    )
    rad._k_sw((nc,), (128,), (
        rad._fast_gas_sw, rad._fast_cld_sw, colwork, np.int32(nc), np.int32(L),
        rad.gas_src_sw, rad._fast_V, msw, ast, ass, asg, alb4, rad._fast_P, swo,
        np.int32(1 if clear_sky else 0),
    ))
    if timers is not None:
        _ev = cp.cuda.Event(); _ev.record(); timers.append(("sw", _ev))

    post = {n: cp.empty((L, nc), dt) for n in ("htrlw", "htrsw")}
    for n in (
        "nirbm", "nirdf", "visbm", "visdf", "uvbfc", "uvbf0",
        "sfcdlw", "sfculw", "sfcdsw", "sfcnsw", "sfcdswc",
        "topflw_up", "topfsw_up", "topfsw_dn",
    ):
        post[n] = cp.empty(nc, dt)
    pin = rad._struct(
        [(n, "P") for n in ("flwu", "flwd", "fswu", "fswd", "fswuc", "fswdc", "sw_bdn", "sw_bdir", "sw_bdnc", "band_wn")] + [("nbs", "I")],
        dict(sw_bdn=sw_bdn, sw_bdir=sw_bdir, sw_bdnc=sw_bdnc, band_wn=rad._fast_band_wn_sw, nbs=nbs,
             **{k: out[k] for k in ("flwu", "flwd", "fswu", "fswd", "fswuc", "fswdc")}),
    )
    pout = rad._struct(
        [(n, "P") for n in ("htrlw", "htrsw", "nirbm", "nirdf", "visbm", "visdf", "uvbfc", "uvbf0",
                            "sfcdlw", "sfculw", "sfcdsw", "sfcnsw", "sfcdswc", "topflw_up",
                            "topfsw_up", "topfsw_dn")],
        post,
    )
    rad._k_post(((nc + 127) // 128,), (128,), (colwork, np.int32(nc), np.int32(L), pin, pout))
    if timers is not None:
        _ev = cp.cuda.Event(); _ev.record(); timers.append(("post", _ev))

    res = dict(w)
    res.update(out)
    res.update(post)
    res["icsdsw"], res["icsdlw"] = seeds_sw, seeds_lw
    res["mask_lw"], res["mask_sw"] = mlw, msw
    if sync:
        cp.cuda.get_current_stream().synchronize()
    return res


def dcyc2t3_fast(rad, inp, solhr, slag, sdec, cdec, deltim, fhswr=3600.0):
    from woof.core import gfs_radiation as gr
    cp = rad.cp
    rad._keep = []
    nc = int(inp["coszen"].size)
    L = rad.nlay
    dt = np.float32
    d = {
        k: (cp.ascontiguousarray(cp.asarray(v, dtype=cp.int32)) if k == "surf" else
            cp.ascontiguousarray(cp.asarray(v, dtype=dt)))
        for k, v in inp.items()
    }
    o = {n: cp.zeros(nc, dt) for n, _ in rad.DCYCOUT}
    o["ten_t"] = cp.zeros((L, nc), dt)
    si = rad._struct(rad.DCYCIN, d)
    so = rad._struct(rad.DCYCOUT, o)
    cfg = rad._struct(
        [(n, "R") for n in ("solhr", "slag", "sdec", "cdec", "deltim", "fhswr", "con_pi", "con_sbc")] + [("nlay", "I")],
        dict(solhr=solhr, slag=slag, sdec=sdec, cdec=cdec, deltim=deltim,
             fhswr=fhswr, con_pi=gr.CON_PI, con_sbc=gr.CON_SBC, nlay=L),
    )
    rad._k_dcyc(((nc + 127) // 128,), (128,), (np.int32(nc), si, so, cfg))
    cp.cuda.get_current_stream().synchronize()
    return o


from dataclasses import dataclass as _dataclass
from woof.core import gfs_radiation as _gr


@_dataclass
class GfsRadiationFast(_gr.GfsRadiation):
    """Pin-clean opt-in FP32 subclass of GfsRadiation (leaves pinned gfs_radiation.py byte-for-byte untouched)."""

    def __post_init__(self):
        import cupy as cp
        self.cp = cp
        d = self.data_dir or _gr._data_dir()
        self.dir = d
        self.lw = _gr.load_gas_table(_gr._pinned(d, "rrtmgp-data-lw-g128-210809.nc"), "lw")
        self.sw = _gr.load_gas_table(_gr._pinned(d, "rrtmgp-data-sw-g112-210809.nc"), "sw")
        self.cl = _gr.load_cloud_table(_gr._pinned(d, "rrtmgp-cloud-optics-coeffs-lw.nc"))
        self.cs = _gr.load_cloud_table(_gr._pinned(d, "rrtmgp-cloud-optics-coeffs-sw.nc"))
        self.tbpvs, self.c1xpvs, self.c2xpvs, self.nxpvs = _gr.fpvs_table()
        self.dt = np.float32
        self._fast_float = True
        init_fast_backend(self)

    def run(self, cols, ts, cells, nmesh, aer=None, sync=True, timers=None, clear_sky=False):
        return run_fast(self, cols, ts, cells, nmesh, aer=aer, sync=sync, timers=timers, clear_sky=clear_sky)

    def dcyc2t3(self, inp, solhr, slag, sdec, cdec, deltim, fhswr=3600.0):
        return dcyc2t3_fast(self, inp, solhr, slag, sdec, cdec, deltim, fhswr=fhswr)

_MERRA2_FAST_SRC = r"""#define LEVSAER 72
#define NTRCAER 15

// ---- Opt-in fused MERRA-2 horizontal+vertical interpolation (GPUWM_RRTMGP_FAST_FLOAT=1).
// aerin_t: float32 [nlat*nlon][72][15] time-blended on the coarse MERRA-2 grid.
// aerpres_t: float32 [nlat*nlon][72] time-blended on the coarse MERRA-2 grid.
// Eliminates 708 MB aerpm + 47 MB aerpres global roundtrip; 0 .f64 ops.
extern "C" __global__ void merra2_hvinterp_fast(
    const float* __restrict__ aerin_t, const float* __restrict__ aerpres_t,
    const float* __restrict__ prsl, int nlon, int npts, int lev,
    const int* __restrict__ jindx1, const int* __restrict__ jindx2,
    const float* __restrict__ ddy, const int* __restrict__ iindx1,
    const int* __restrict__ iindx2, const float* __restrict__ ddx,
    float* __restrict__ aerout)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= npts) return;
    const float DDY = ddy[j], DDX = ddx[j];
    const float temj = 1.0f - DDY, temi = 1.0f - DDX;
    const float w11 = temi * temj, w22 = DDX * DDY, w12 = temi * DDY, w21 = temj * DDX;
    const int j1 = jindx1[j] - 1, j2 = jindx2[j] - 1;
    const int i1 = iindx1[j] - 1, i2 = iindx2[j] - 1;
    const int o11 = j1 * nlon + i1;
    const int o22 = j2 * nlon + i2;
    const int o12 = j2 * nlon + i1;
    const int o21 = j1 * nlon + i2;

    const float* p11 = aerpres_t + (size_t)o11 * LEVSAER;
    const float* p22 = aerpres_t + (size_t)o22 * LEVSAER;
    const float* p12 = aerpres_t + (size_t)o12 * LEVSAER;
    const float* p21 = aerpres_t + (size_t)o21 * LEVSAER;
    float pres[LEVSAER];
    for (int k = 0; k < LEVSAER; ++k) {
        pres[k] = w11 * __ldg(p11 + k) + w22 * __ldg(p22 + k)
                + w12 * __ldg(p12 + k) + w21 * __ldg(p21 + k);
    }

    const float* a11_base = aerin_t + (size_t)o11 * (LEVSAER * NTRCAER);
    const float* a22_base = aerin_t + (size_t)o22 * (LEVSAER * NTRCAER);
    const float* a12_base = aerin_t + (size_t)o12 * (LEVSAER * NTRCAER);
    const float* a21_base = aerin_t + (size_t)o21 * (LEVSAER * NTRCAER);

    int kcur = 0;
    const float* prsl_j = prsl + (size_t)j * lev;
    float* out_j = aerout + (size_t)j * lev * NTRCAER;
    for (int L = 0; L < lev; ++L) {
        const float p = prsl_j[L];
        float* out = out_j + L * NTRCAER;
        if (p >= pres[0]) {
            #pragma unroll
            for (int ii = 0; ii < NTRCAER; ++ii) {
                out[ii] = w11 * __ldg(a11_base + ii) + w22 * __ldg(a22_base + ii)
                        + w12 * __ldg(a12_base + ii) + w21 * __ldg(a21_base + ii);
            }
        } else if (p <= pres[LEVSAER - 1]) {
            const int off = (LEVSAER - 1) * NTRCAER;
            #pragma unroll
            for (int ii = 0; ii < NTRCAER; ++ii) {
                out[ii] = w11 * __ldg(a11_base + off + ii) + w22 * __ldg(a22_base + off + ii)
                        + w12 * __ldg(a12_base + off + ii) + w21 * __ldg(a21_base + off + ii);
            }
        } else {
            if (!(p <= pres[kcur] && p > pres[kcur + 1])) {
                int k = kcur;
                if (p > pres[k]) k = 0;
                int found = 0;
                for (; k < LEVSAER - 1; ++k) {
                    if (p <= pres[k] && p > pres[k + 1]) { kcur = k; found = 1; break; }
                }
                if (!found) {
                    kcur = 0;
                    for (int kk = 0; kk < LEVSAER - 1; ++kk) {
                        if (p <= pres[kk] && p > pres[kk + 1]) { kcur = kk; break; }
                    }
                }
            }
            const float tem = 1.0f / (pres[kcur] - pres[kcur + 1]);
            const float tem1 = (p - pres[kcur + 1]) * tem;
            const float tem2 = (pres[kcur] - p) * tem;
            const int off1 = kcur * NTRCAER;
            const int off2 = (kcur + 1) * NTRCAER;
            #pragma unroll
            for (int ii = 0; ii < NTRCAER; ++ii) {
                const float v1 = w11 * __ldg(a11_base + off1 + ii) + w22 * __ldg(a22_base + off1 + ii)
                               + w12 * __ldg(a12_base + off1 + ii) + w21 * __ldg(a21_base + off1 + ii);
                const float v2 = w11 * __ldg(a11_base + off2 + ii) + w22 * __ldg(a22_base + off2 + ii)
                               + w12 * __ldg(a12_base + off2 + ii) + w21 * __ldg(a21_base + off2 + ii);
                out[ii] = v1 * tem1 + v2 * tem2;
            }
        }
    }
}

"""
_MERRA2_FAST_MODS: dict[int, object] = {}


def _merra2_fast_kernel():
    import cupy as cp
    dev = int(cp.cuda.Device().id)
    mod = _MERRA2_FAST_MODS.get(dev)
    if mod is None:
        from woof.certify.kernel_manifest import record_module
        opts = ("-std=c++17", "--fmad=true")
        mod = cp.RawModule(code=_MERRA2_FAST_SRC, options=opts, backend="nvrtc")
        record_module(
            "gfs_v17:gfs_radiation_fast:_merra2_fast_kernel",
            source=_MERRA2_FAST_SRC,
            options=opts,
            module=mod,
        )
        _MERRA2_FAST_MODS[dev] = mod
    return mod.get_function("merra2_hvinterp_fast")


def attach_fast_merra2(rad_inputs) -> None:
    """Bind fused binary32 MERRA-2 interpolation onto a GfsRadiationInputs instance."""
    import types
    import cupy as cp
    from woof.core.gfs_radiation_inputs import merra2_month_pair

    k_fast = _merra2_fast_kernel()
    rad_inputs._fast_idx_f32 = None
    rad_inputs._fast_merra2_blend_cache = None

    def _merra2_interpolate_fast(self, prsl, year, month, day, hour, col_slice=None):
        n1, n2, tx1, tx2 = merra2_month_pair(year, month, day, hour)
        self._load_months(n1, n2)
        n, nlev = prsl.shape
        if self._fast_idx_f32 is None:
            self._fast_idx_f32 = [
                self._idx[0], self._idx[1], self._idx[2].astype(cp.float32),
                self._idx[3], self._idx[4], self._idx[5].astype(cp.float32),
            ]
        bkey = (n1, n2, float(tx1), float(tx2))
        if self._fast_merra2_blend_cache is None or self._fast_merra2_blend_cache[0] != bkey:
            t1, t2 = np.float32(tx1), np.float32(tx2)
            ap_t = cp.ascontiguousarray(
                (t1 * self.aer_pres[0] + t2 * self.aer_pres[1]).transpose(1, 2, 0),
                dtype=cp.float32,
            )
            ai_t = cp.ascontiguousarray(
                (t1 * self.aerin[0] + t2 * self.aerin[1]).transpose(2, 3, 1, 0),
                dtype=cp.float32,
            )
            self._fast_merra2_blend_cache = (bkey, ai_t, ap_t)
        _, ai_t, ap_t = self._fast_merra2_blend_cache
        idx = (
            self._fast_idx_f32
            if col_slice is None
            else [cp.ascontiguousarray(a[col_slice]) for a in self._fast_idx_f32]
        )
        out = cp.empty((n, nlev, 15), cp.float32)
        threads = 256
        blocks = (int(n) + threads - 1) // threads
        k_fast(
            (blocks,), (threads,),
            (
                ai_t, ap_t, cp.ascontiguousarray(prsl, dtype=cp.float32),
                np.int32(self.nlon), np.int32(n), np.int32(nlev), *idx, out,
            ),
        )
        return out

    rad_inputs.merra2_interpolate = types.MethodType(_merra2_interpolate_fast, rad_inputs)

