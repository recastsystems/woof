"""Opt-in pure-FP32 high-throughput backend for GfsRadiation (GPUWM_RRTMGP_FAST_FLOAT=1).

Active ONLY when ``precision == "single"`` AND ``GPUWM_RRTMGP_FAST_FLOAT=1``.
Leaves ``gfs_rrtmgp.cu`` untouched and keeps OFF-mode / strict-mode 100% byte-identical.
"""
from __future__ import annotations

import ctypes
import math
import os
import threading
import numpy as np

_FAST_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "gfs_rrtmgp_fast.cu")


def fast_float_enabled(numerics_mode: str | None = None) -> bool:
    """Return True iff opt-in fast binary32 GFS RRTMGP is enabled (refused under strict numerics)."""
    if numerics_mode is None:
        from woof import numerics
        mode = numerics.mode()
    else:
        mode = str(numerics_mode).strip().lower()
    fwd = os.environ.get("GPUWM_FWD_SPEED", "").strip().lower()
    if fwd in ("1", "true", "yes", "on") and mode == "strict":
        raise ValueError("GPUWM_FWD_SPEED=1 is refused under strict numerics (--numerics strict)")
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
    # WOOF_GFS_RRTMGP_W30=1 (experimental, opt-in): another cloud form, applied in memory.
    from woof.core.gfs_radiation_w30 import unit_source
    src = unit_source("gfs_rrtmgp_fast.cu", src)
    # WOOF_ICE_SIZE (on by default): the cloud tables are looked up in the sizes they are laid out in.
    from woof.core import ice_size
    if ice_size.gfs_v17():
        src = ice_size.gfs_v17_source(src)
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
            ("krayl_T", P), ("toa", P), ("band_wn", P), ("vmr_ratio", P),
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
        vr_f32 = np.asarray(T["vmr_ref"], dtype=np.float32)
        flv_i32 = np.asarray(T["flavor"], dtype=np.int32)
        vratio = np.empty((T["ntemp"], T["nflav"], 2), dtype=np.float32)
        for fl in range(T["nflav"]):
            ig1, ig2 = int(flv_i32[fl, 0]), int(flv_i32[fl, 1])
            vratio[:, fl, :] = vr_f32[:, ig1, :] / vr_f32[:, ig2, :]
        s.vmr_ratio = ptr(rad._arr(vratio, np.float32))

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

    # binary32 RRTMGP v2 kernel handles, immutable PrepConstV2, and persistent caches
    rad._k_prep_v2 = rad.mod.get_function("gfs_rad_prep_v2")
    rad._k_merra_brk_v2 = rad.mod.get_function("gfs_merra2_bracket_v2")
    rad._k_merra_gocart_v2 = rad.mod.get_function("gfs_merra2_gocart_fused_v2")
    rad._k_mask_v2 = rad.mod.get_function("gfs_rad_mask_v2")
    rad._k_lw_v2 = rad.mod.get_function("gfs_rad_lw_v2")
    rad._k_sw_v2 = rad.mod.get_function("gfs_rad_sw_v2")
    rad._k_post_v2 = rad.mod.get_function("gfs_rad_post_v2")
    rad._k_dcyc_pool_v2 = rad.mod.get_function("gfs_dcyc2t3_pool_v2")
    rad._k_coszmn_v2 = rad.mod.get_function("gfs_coszmn_v2")

    bwn = np.asarray(rad.sw["band_wn"], dtype=np.float32)
    ibd_vis = -1
    ibd_uv = -1
    for b_idx in range(rad.sw["nbnd"]):
        if float(bwn[b_idx, 0]) == 12850.0:
            ibd_vis = b_idx
        if float(bwn[b_idx, 0]) == 29000.0:
            ibd_uv = b_idx
    if ibd_vis < 0 or ibd_uv < 0:
        raise ValueError(
            f"SW gas table missing required band edges 12850/29000 cm-1 (ibd_vis={ibd_vis}, ibd_uv={ibd_uv})"
        )
    rad._v2_ibd_vis = ibd_vis
    rad._v2_ibd_uv = ibd_uv

    pc = _PrepConstV2()
    pc.tbpvs = ptr(rad.tbpvs_dev)
    pc.lw_tmin = float(rad.lw["temp_ref_min"])
    pc.lw_tmax = float(rad.lw["temp_ref_max"])
    pc.lw_pmin = float(rad.lw["press_ref_min"])
    pc.lw_pmax = float(rad.lw["press_ref_max"])
    pc.radliq_lwr = float(rad.cl["radliq_lwr"])
    pc.radliq_upr = float(rad.cl["radliq_upr"])
    pc.radice_lwr = float(rad.cl["radice_lwr"])
    pc.radice_upr = float(rad.cl["radice_upr"])
    pc.con_g = float(gr.CON_G)
    pc.con_rd = float(gr.CON_RD)
    pc.con_eps = float(gr.CON_EPS)
    pc.con_epsm1 = float(gr.CON_EPSM1)
    pc.con_fvirt = float(gr.CON_FVIRT)
    pc.con_epsqs = float(gr.CON_EPSQS)
    pc.con_ttp = float(gr.CON_TTP)
    pc.con_pi = float(gr.CON_PI)
    pc.alpha0 = 200.0
    pc.c1xpvs = float(rad.c1xpvs)
    pc.c2xpvs = float(rad.c2xpvs)
    pc.prsco2 = 788.0
    pc.resco2_tmp = float((180.0 / gr.CON_PI) / 15.0)
    pc.hfpi = float(0.5 * gr.CON_PI)
    pc.ch4 = float(gr.CH4VMR_DEF)
    pc.n2o = float(gr.N2OVMR_DEF)
    pc.o2 = float(gr.O2VMR_DEF)
    pc.smear = 1
    pc.nxpvs = int(rad.nxpvs)
    rad._v2_prep_const = upload_persist(pc)

    rad._v2_device_id = int(cp.cuda.Device().id)
    rad._v2_lock = threading.RLock()
    rad._v2_arena = None
    rad._v2_graph_cache = {}
    rad._v2_desc_dev = None
    rad._v2_desc_pinned = None
    rad._v2_done_ev = cp.cuda.Event(disable_timing=True)
    rad._v2_done_ev_pending = False
    rad._v2_co2_dev = None
    rad._v2_co2_pinned = None
    rad._v2_co2_key = None
    rad._v2_co2_host_cache = {}
    rad._v2_solc_host_cache = {}
    rad._v2_toa_solcon = None
    rad._v2_toa_snap = None
    rad._v2_toa_pinned = None
    rad._v2_dcyc_cache = None
    rad._v2_dcyc_ev = cp.cuda.Event(disable_timing=True)
    rad._v2_dcyc_ev_pending = False
    rad._v2_last_keep = None
    rad._v2_lid_dev = None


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
    _update_toa_dev(rad, float(ts["solcon"]), cp.cuda.get_current_stream())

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
        from woof import numerics
        if str(numerics.mode()).strip().lower() == "strict":
            raise ValueError("GfsRadiationFast is refused under strict numerics (--numerics strict)")
        if self.precision != "single":
            raise ValueError(
                f"GfsRadiationFast requires precision='single' (got {self.precision!r}); "
                "use GfsRadiation for double/strict precision."
            )
        import cupy as cp
        self.cp = cp
        d = _gr._data_dir(self.data_dir)
        self.dir = d
        self.lw = _gr.load_gas_table(_gr._pinned(d, "rrtmgp-data-lw-g128-210809.nc"), "lw")
        self.sw = _gr.load_gas_table(_gr._pinned(d, "rrtmgp-data-sw-g112-210809.nc"), "sw")
        self.cl = _gr.load_cloud_table(_gr._pinned(d, "rrtmgp-cloud-optics-coeffs-lw.nc"))
        self.cs = _gr.load_cloud_table(_gr._pinned(d, "rrtmgp-cloud-optics-coeffs-sw.nc"))
        self.tbpvs, self.c1xpvs, self.c2xpvs, self.nxpvs = _gr.fpvs_table()
        self.dt = np.float32
        self._fast_float = True
        self.n_lid = 0             # clear layers above the model top (gfs_v17_lid.build_v2)
        init_fast_backend(self)

    def run(self, cols, ts, cells, nmesh, aer=None, sync=True, timers=None, clear_sky=True):
        with self._v2_lock:
            stream = self.cp.cuda.get_current_stream()
            _wait_all_v2_events(self, stream)
            try:
                return run_fast(self, cols, ts, cells, nmesh, aer=aer, sync=sync, timers=timers, clear_sky=clear_sky)
            finally:
                self._v2_done_ev.record(stream)
                self._v2_done_ev_pending = True

    def dcyc2t3(self, inp, solhr, slag, sdec, cdec, deltim, fhswr=3600.0):
        with self._v2_lock:
            stream = self.cp.cuda.get_current_stream()
            _wait_all_v2_events(self, stream)
            try:
                return dcyc2t3_fast(self, inp, solhr, slag, sdec, cdec, deltim, fhswr=fhswr)
            finally:
                self._v2_dcyc_ev.record(stream)
                self._v2_dcyc_ev_pending = True

    def release_v2_workspace(self) -> None:
        """Synchronize pending v2 work, release bounded chunk arena, cached graphs, and temporary refs."""
        lock = getattr(self, "_v2_lock", None)
        if lock is not None:
            lock.acquire()
        try:
            if getattr(self, "_v2_done_ev_pending", False):
                self._v2_done_ev.synchronize()
                self._v2_done_ev_pending = False
            if getattr(self, "_v2_dcyc_ev_pending", False):
                self._v2_dcyc_ev.synchronize()
                self._v2_dcyc_ev_pending = False
            if getattr(self, "_v2_arena", None) is not None:
                self._v2_arena.release()
                self._v2_arena = None
            if hasattr(self, "_v2_graph_cache"):
                self._v2_graph_cache.clear()
            self._v2_last_keep = None
        finally:
            if lock is not None:
                lock.release()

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


def attach_fast_merra2(rad_inputs, rad=None) -> None:
    """Bind fused binary32 MERRA-2 interpolation onto a fast-mode GfsRadiationInputs instance."""
    from woof import numerics
    if str(numerics.mode()).strip().lower() == "strict":
        raise ValueError("attach_fast_merra2 is refused under strict numerics (--numerics strict)")
    if not getattr(rad_inputs, "fast", False):
        raise ValueError(
            "attach_fast_merra2 requires a fast-mode GfsRadiationInputs(fast=True); "
            "refused on strict float64 inputs"
        )
    import types
    import cupy as cp
    from woof.core.gfs_radiation_inputs import merra2_month_pair

    rad_inputs._fast_idx_f32 = None
    rad_inputs._fast_merra2_blend_cache = None

    def _merra2_interpolate_fast(self, prsl, year, month, day, hour, col_slice=None):
        k_fast = _merra2_fast_kernel()
        n1, n2, tx1, tx2 = merra2_month_pair(year, month, day, hour)
        self._load_months(n1, n2)
        n, nlev = prsl.shape
        idx_f32 = [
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
            idx_f32
            if col_slice is None
            else [cp.ascontiguousarray(a[col_slice]) for a in idx_f32]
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

    rad_inputs.aerosol_mixing_ratios = types.MethodType(_merra2_interpolate_fast, rad_inputs)
    rad_inputs.merra2_interpolate = rad_inputs.aerosol_mixing_ratios

    # Pure-FP32 gfs_coszmn_v2 (0 .f64 ops) when rad is attached; always reads live coordinates
    if rad is not None and hasattr(rad, "_k_coszmn_v2"):
        from woof.core import gfs_radiation_inputs as _gri
        k_coszmn = rad._k_coszmn_v2

        def _sun_fast(self, y, m, d, h, mi=0, s=0, solhr=None, deltsw=3600.0, deltim=360.0):
            st = _gri.solar_state(self.fix_dir, y, m, d, h, mi, s, deltsw, deltim)
            if solhr is None:
                solhr = h + mi / 60.0 + s / 3600.0
            dt = self.dt
            n = self.ncol
            coszen = cp.empty(n, dt)
            coszdg = cp.empty(n, dt)
            solang = (_gri.CON_PI / 12.0) * (solhr - 12.0)
            g, b = _gri._grid(n)
            k_coszmn(
                g, b,
                (np.int32(n), self.lon.astype(cp.float32), self.sinlat.astype(cp.float32),
                 self.coslat.astype(cp.float32), dt(solang), dt(st.anginc), dt(st.slag),
                 dt(st.sdec), dt(st.cdec), np.int32(st.nstp), dt(0.0001), coszen, coszdg),
            )
            return st, coszen, coszdg

        rad_inputs.sun = types.MethodType(_sun_fast, rad_inputs)



# ==========================================================================================
# binary32 RRTMGP v2: Bounded persistent chunk arena, single-descriptor CUDA Graph capture,
# zero-copy strided prep-once + fused MERRA-2/GOCART + direct-write pool radiation & dcyc2t3
# ==========================================================================================

_P = ctypes.c_void_p
_F = ctypes.c_float
_I = ctypes.c_int


class _PrepConstV2(ctypes.Structure):
    _fields_ = [
        ("tbpvs", _P),
        ("lw_tmin", _F), ("lw_tmax", _F), ("lw_pmin", _F), ("lw_pmax", _F),
        ("radliq_lwr", _F), ("radliq_upr", _F), ("radice_lwr", _F), ("radice_upr", _F),
        ("con_g", _F), ("con_rd", _F), ("con_eps", _F), ("con_epsm1", _F),
        ("con_fvirt", _F), ("con_epsqs", _F), ("con_ttp", _F), ("con_pi", _F),
        ("alpha0", _F), ("c1xpvs", _F), ("c2xpvs", _F), ("prsco2", _F), ("resco2_tmp", _F), ("hfpi", _F),
        ("ch4", _F), ("n2o", _F), ("o2", _F),
        ("smear", _I), ("nxpvs", _I),
    ]


class _PoolRadScratchV2(ctypes.Structure):
    _fields_ = [
        ("p_lay", _P), ("t_lay", _P), ("p_lev", _P), ("t_lev", _P),
        ("vmr_h2o", _P), ("vmr_o3", _P), ("vmr_co2", _P), ("col_dry", _P),
        ("cf", _P), ("lwp", _P), ("iwp", _P), ("rwp", _P), ("swp", _P),
        ("reliq", _P), ("reice", _P), ("resnow", _P), ("alpha", _P),
        ("qs_lay", _P), ("relhum", _P), ("dzc", _P),
        ("coszen", _P), ("coszdg", _P), ("tsfg", _P), ("tsfa", _P), ("cldfra2d", _P), ("de_lgth", _P),
        ("cloudy_lw", _P),
        ("merra_k1", _P), ("merra_w12", _P),
        ("alw_tau", _P), ("asw_tau", _P), ("asw_ssa", _P), ("asw_g", _P),
        ("mlw", _P), ("msw", _P),
        ("flwu", _P), ("flwd", _P), ("fswu", _P), ("fswd", _P),
        ("sfcdswc", _P),
        ("sw_bdn", _P), ("sw_bdir", _P), ("sw_bdnc", _P),
    ]


class _PoolRadDescV2(ctypes.Structure):
    _fields_ = [
        # Inputs
        ("prsl", _P), ("tgrs", _P), ("prsi", _P),
        ("q", _P), ("o3", _P), ("qc", _P), ("qi", _P), ("qr", _P), ("qs", _P),
        ("effc", _P), ("effi", _P), ("effs", _P), ("cnvw", _P),
        ("tsfc", _P), ("semis", _P), ("lat", _P), ("lon", _P), ("sfcalb", _P),
        # MERRA-2
        ("aerin", _P), ("aer_pres", _P),
        ("jindx1", _P), ("jindx2", _P), ("iindx1", _P), ("iindx2", _P),
        ("ddy", _P), ("ddx", _P),
        # GOCART tables
        ("extrhi", _P), ("scarhi", _P), ("ssarhi", _P), ("asyrhi", _P),
        ("extrhd", _P), ("scarhd", _P), ("ssarhd", _P), ("asyrhd", _P),
        ("rhlev", _P),
        # Seeds & cell IDs
        ("sdlw", _P), ("sdsw", _P), ("cells_i32", _P),
        # Monthly CO2
        ("co2map", _P),
        # The column closed above the model top (gfs_v17_lid)
        ("lid_tlnp", _P), ("lid_t", _P), ("lid_olnp", _P), ("lid_o3", _P),
        # Direct outputs
        ("out_htrsw", _P), ("out_htrlw", _P),
        ("out_sfcdlw", _P), ("out_sfculw", _P), ("out_sfcdsw", _P), ("out_sfcnsw", _P), ("out_sfcdswc", _P),
        ("out_coszen", _P), ("out_tsfa", _P),
        ("out_nirbm_dn", _P), ("out_nirdf_dn", _P), ("out_visbm_dn", _P), ("out_visdf_dn", _P),
        ("out_nirbm_up", _P), ("out_nirdf_up", _P), ("out_visbm_up", _P), ("out_visdf_up", _P),
        ("out_olr", _P),
        # Float scalars
        ("tx1", _F), ("tx2", _F),
        ("co2_glb_cyc", _F), ("sdec", _F), ("cdec", _F), ("slag", _F),
        ("solhr", _F), ("anginc", _F), ("pid12", _F),
        ("con_rd", _F), ("rovg", _F), ("con_fvirt", _F),
        # Int scalars
        ("nrank", _I), ("nlay", _I), ("nlat", _I), ("nlon", _I), ("nstp", _I),
        ("ibd_vis", _I), ("ibd_uv", _I),
        ("nmodel", _I), ("lid_nt", _I), ("lid_no", _I),
    ]


class _DcycPoolDescV2(ctypes.Structure):
    _fields_ = [
        ("coszen", _P), ("lon", _P), ("lat", _P), ("tf", _P), ("tsflw", _P), ("sfcdlw", _P),
        ("tsfc_lnd", _P), ("tsfc_ice", _P), ("tsfc_wat", _P),
        ("emis_lnd", _P), ("emis_ice", _P), ("emis_wat", _P),
        ("flg_lnd", _P), ("flg_ice", _P), ("flg_wat", _P),
        ("sfcnsw", _P), ("sfcdsw", _P), ("sfcdswc", _P),
        ("nirbmu", _P), ("nirdfu", _P), ("visbmu", _P), ("visdfu", _P),
        ("nirbmd", _P), ("nirdfd", _P), ("visbmd", _P), ("visdfd", _P),
        ("swh", _P), ("hlw", _P),
        ("xcosz", _P), ("xmu", _P), ("adjsfcdlw", _P),
        ("adjulw_lnd", _P), ("adjulw_ice", _P), ("adjulw_wat", _P),
        ("adjsfcnsw", _P), ("adjsfcdsw", _P), ("adjsfcdswc", _P),
        ("adjnirbmu", _P), ("adjnirdfu", _P), ("adjvisbmu", _P), ("adjvisdfu", _P),
        ("adjnirbmd", _P), ("adjnirdfd", _P), ("adjvisbmd", _P), ("adjvisdfd", _P),
        ("ten_t", _P), ("dtdt", _P),
    ]


def _v2_chunk_width(nrank: int, nlay: int) -> int:
    """Choose bounded chunk width W for binary32 RRTMGP v2 (81920 on >=48 GiB free VRAM L<=64, else 16384; 8192 for L>64)."""
    raw = os.environ.get("WOOF_RRTMGP_V2_CHUNK", "").strip()
    if raw.isdigit() and int(raw) > 0:
        w = int(raw)
    elif int(nlay) > 64:
        w = 8192
    else:
        w = 16384
        try:
            import cupy as cp
            free_b, _total_b = cp.cuda.runtime.memGetInfo()
            if int(free_b) >= 48 * 1024 * 1024 * 1024:
                w = 81920
        except Exception:
            pass
    return max(1, min(w, int(nrank)))


def _v2_graph_enabled() -> bool:
    raw = os.environ.get("WOOF_RRTMGP_V2_GRAPH", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


class _PoolRadArenaV2:
    """Bounded persistent chunk scratch arena for binary32 RRTMGP v2 (~321.5 MiB at W=16384, L=55)."""

    def __init__(self, cp, W: int, L: int, ngl: int, ngs: int, nbl: int = 16, nbs: int = 14):
        self.cp = cp
        self.W = int(W)
        self.L = int(L)
        self.ngl = int(ngl)
        self.ngs = int(ngs)
        dt = cp.float32
        bufs: dict[str, object] = {}
        lay_names = (
            "p_lay", "t_lay", "vmr_h2o", "vmr_o3", "vmr_co2", "col_dry",
            "cf", "lwp", "iwp", "rwp", "swp", "reliq", "reice", "resnow",
            "alpha", "qs_lay", "relhum", "dzc",
        )
        for nm in lay_names:
            bufs[nm] = cp.empty((L, W), dt)
        bufs["p_lev"] = cp.empty((L + 1, W), dt)
        bufs["t_lev"] = cp.empty((L + 1, W), dt)
        for nm in ("coszen", "coszdg", "tsfg", "tsfa", "cldfra2d", "de_lgth", "sfcdswc"):
            bufs[nm] = cp.empty(W, dt)
        bufs["cloudy_lw"] = cp.empty(W, cp.int32)
        bufs["merra_k1"] = cp.empty((L, W), cp.int16)
        bufs["merra_w12"] = cp.empty((L, W, 2), dt)
        bufs["alw_tau"] = cp.empty((nbl, L, W), dt)
        bufs["asw_tau"] = cp.empty((nbs, L, W), dt)
        bufs["asw_ssa"] = cp.empty((nbs, L, W), dt)
        bufs["asw_g"] = cp.empty((nbs, L, W), dt)
        bufs["mlw"] = cp.empty(W * L * ((ngl + 31) // 32), cp.uint32)
        bufs["msw"] = cp.empty(W * L * ((ngs + 31) // 32), cp.uint32)
        for nm in ("flwu", "flwd", "fswu", "fswd"):
            bufs[nm] = cp.empty((L + 1, W), dt)
        for nm in ("sw_bdn", "sw_bdir", "sw_bdnc"):
            bufs[nm] = cp.empty((nbs, W), dt)
        self.bufs = bufs

        st = _PoolRadScratchV2()
        for fname, _ in _PoolRadScratchV2._fields_:
            setattr(st, fname, bufs[fname].data.ptr)
        raw = np.frombuffer(bytes(st), dtype=np.uint8).copy()
        self.scratch_dev = cp.asarray(raw)
        self.nbytes = sum(int(a.nbytes) for a in bufs.values()) + int(self.scratch_dev.nbytes)

    def release(self) -> None:
        self.bufs.clear()
        self.scratch_dev = None


def _bounded_cache_put(cache: dict, key, value, max_entries: int = 16) -> None:
    if len(cache) >= max_entries and key not in cache:
        cache.pop(next(iter(cache)))
    cache[key] = value


def _wait_all_v2_events(rad, stream) -> None:
    """Cross-stream ordering fence across ALL radiation & diurnal entrypoints sharing rad state."""
    if getattr(rad, "_v2_done_ev_pending", False):
        stream.wait_event(rad._v2_done_ev)
        rad._v2_done_ev.synchronize()
        rad._v2_done_ev_pending = False
    if getattr(rad, "_v2_dcyc_ev_pending", False):
        stream.wait_event(rad._v2_dcyc_ev)
        rad._v2_dcyc_ev.synchronize()
        rad._v2_dcyc_ev_pending = False


def _update_toa_dev(rad, solcon_f: float, stream) -> None:
    """Single shared TOA updater for both run_fast() and run_pool_radiation_v2().

    Compares the full 112-element TOA vector against an owned immutable snapshot so both
    solcon changes and rad.sw['solar_source'] mutations are detected cleanly.
    """
    from woof.core import gfs_radiation as gr
    cp = rad.cp
    toa_np = np.ascontiguousarray(gr.toa_flux(rad.sw["solar_source"], solcon_f), dtype=np.float32)
    if toa_np.size != int(rad._toa_dev.size):
        raise ValueError(
            f"solar_source TOA length {toa_np.size} != device allocation size {int(rad._toa_dev.size)}"
        )
    snap = getattr(rad, "_v2_toa_snap", None)
    if snap is not None and snap.shape == toa_np.shape and np.array_equal(snap, toa_np):
        return
    _wait_all_v2_events(rad, stream)
    if rad._v2_toa_pinned is None or int(rad._v2_toa_pinned.size()) < toa_np.nbytes:
        rad._v2_toa_pinned = cp.cuda.alloc_pinned_memory(toa_np.nbytes)
    toa_pin_arr = np.frombuffer(rad._v2_toa_pinned, dtype=np.float32, count=toa_np.size)
    toa_pin_arr[...] = toa_np
    rad._toa_dev.data.copy_from_host_async(toa_pin_arr.ctypes.data, toa_np.nbytes, stream)
    rad._v2_toa_solcon = solcon_f
    toa_snap = toa_np.copy()
    toa_snap.setflags(write=False)
    rad._v2_toa_snap = toa_snap


def _time_scalars_cached_v2(rad, idate4, jdate8, sec, deltim, fhswr=3600.0):
    """Bounded-cache equivalent of GfsRadiation.time_scalars (avoids disk reads per firing)."""
    from woof.core import gfs_radiation as gr
    year = int(jdate8[0])
    month = int(jdate8[1])
    solc0 = rad._v2_solc_host_cache.get(year)
    if solc0 is None:
        solc0 = gr.solar_constant_noaa(gr._pinned(rad.dir, "solarconstant_noaa_an.txt"), year)
        _bounded_cache_put(rad._v2_solc_host_cache, year, solc0, 16)
    r1, sdec, cdec, slag = gr.solar_position(jdate8)
    solcon = solc0 / (r1 * r1)
    solhr = math.fmod(sec / 3600.0 + float(idate4[0]), 24.0)
    nswr = max(1, int(math.floor(fhswr / deltim + 0.5)))
    nstp = max(6, nswr)
    pid12 = gr.CON_PI / 12.0
    anginc = pid12 * (fhswr / 3600.0) / float(nstp)
    ckey = (year, month)
    co2_entry = rad._v2_co2_host_cache.get(ckey)
    if co2_entry is None:
        co2_entry = gr.co2_month(rad.dir, year, month)
        _bounded_cache_put(rad._v2_co2_host_cache, ckey, co2_entry, 16)
    co2map, co2glb = co2_entry
    ipseed, ipsd0 = gr.mcica_ipseed(sec, idate4)
    return dict(
        solcon=solcon, sdec=sdec, cdec=cdec, slag=slag, solhr=solhr,
        nstp=nstp, anginc=anginc, pid12=pid12, co2map=co2map, co2glb=co2glb,
        ipseed=ipseed, ipsd0=ipsd0, r1=r1, solc0=solc0,
    )


def _check_shape_and_dev(cp, arr, expected_shape: tuple[int, ...], dev_id: int, name: str) -> None:
    if not hasattr(arr, "shape") or tuple(arr.shape) != expected_shape:
        raise ValueError(f"{name}: expected shape {expected_shape}, got {getattr(arr, 'shape', None)}")
    if isinstance(arr, cp.ndarray):
        if int(arr.device.id) != dev_id:
            raise ValueError(f"{name}: array on CUDA device {arr.device.id}, expected device {dev_id}")
        if arr.dtype.itemsize >= 4 and (int(arr.data.ptr) % 4) != 0:
            raise ValueError(f"{name}: unaligned device pointer {hex(int(arr.data.ptr))}")


def _ensure_f32_c(cp, a, keep: list, expected_shape: tuple[int, ...] | None = None,
                  dev_id: int | None = None, name: str = "array"):
    """Return contiguous float32 CuPy array after validating shape and device."""
    if expected_shape is not None and dev_id is not None:
        _check_shape_and_dev(cp, a, expected_shape, dev_id, name)
    if isinstance(a, cp.ndarray) and a.dtype == cp.float32 and a.flags.c_contiguous:
        return a
    out = cp.ascontiguousarray(cp.asarray(a, dtype=cp.float32))
    if expected_shape is not None and tuple(out.shape) != expected_shape:
        raise ValueError(f"{name}: expected shape {expected_shape}, got {out.shape}")
    keep.append(out)
    return out


def _launch_chunk_sequence_v2(rad, desc_dev, scratch_dev, n: int, L: int, W: int, ngl: int, ngs: int) -> None:
    """Issue the full rank's chunked v2 kernel sequence (capturable into a single CUDA Graph)."""
    n_merra_brk_thr = 64
    n_gocart_thr = 128
    for c0 in range(0, n, W):
        valid = min(W, n - c0)
        c0_i = np.int32(c0)
        v_i = np.int32(valid)
        W_i = np.int32(W)
        # 1. Prep ONCE (strided direct load from full-rank state)
        rad._k_prep_v2(
            ((valid + 127) // 128,), (128,),
            (desc_dev, scratch_dev, rad._v2_prep_const, c0_i, v_i, W_i),
        )
        # 2a. MERRA-2 vertical pressure bracketing
        rad._k_merra_brk_v2(
            ((valid + n_merra_brk_thr - 1) // n_merra_brk_thr,), (n_merra_brk_thr,),
            (desc_dev, scratch_dev, c0_i, v_i, W_i),
        )
        # 2b. Fused MERRA-2 species + GOCART optics (2D grid: col x lay -> coalesced [b][L][W])
        rad._k_merra_gocart_v2(
            ((valid + n_gocart_thr - 1) // n_gocart_thr, L), (n_gocart_thr, 1),
            (desc_dev, scratch_dev, c0_i, v_i, W_i),
        )
        # 3. Warp-cooperative McICA masks (in-kernel seed gather + activity check)
        grid_mask = ((valid + 3) // 4,)
        rad._k_mask_v2(
            grid_mask, (128,),
            (desc_dev, scratch_dev, rad._fast_mt_pow, c0_i, v_i, W_i, np.int32(ngl), np.int32(0)),
        )
        rad._k_mask_v2(
            grid_mask, (128,),
            (desc_dev, scratch_dev, rad._fast_mt_pow, c0_i, v_i, W_i, np.int32(ngs), np.int32(1)),
        )
        # 4. All-sky LW solver
        rad._k_lw_v2(
            (valid,), (128,),
            (rad._fast_gas_lw, rad._fast_cld_lw, desc_dev, scratch_dev,
             rad.gas_src_lw, rad._fast_V, c0_i, v_i, W_i),
        )
        # 5. All-sky SW + zero-array top-down clear-sky surface SW solver
        rad._k_sw_v2(
            (valid,), (128,),
            (rad._fast_gas_sw, rad._fast_cld_sw, desc_dev, scratch_dev,
             rad.gas_src_sw, rad._fast_V, rad._fast_P, c0_i, v_i, W_i),
        )
        # 6. Direct-to-pool-state post + fused upwelling NIR/VIS + OLR
        rad._k_post_v2(
            ((valid + 127) // 128,), (128,),
            (desc_dev, scratch_dev, c0_i, v_i, W_i),
        )


def run_pool_radiation_v2(host, seam_state, valid) -> None:
    """binary32 RRTMGP v2 full-rank GFS v17 radiation firing for GfsV17HostF32 (GPUWM_FWD_SPEED=1).

    Eliminates duplicate prep, dead MERRA-2 monkey-patch, 262 MiB wasted GOCART diagnostics,
    9 per-chunk 2D/3D transposes, 21-array input copies, 10+ per-chunk _struct H2D uploads,
    eager f.get() zero-fills, and the cloudy-day sfcdswc=0 bug; captures the entire chunk
    sequence into a single replayable CUDA Graph over a bounded persistent scratch arena.
    """
    from woof.core import gfs_radiation as gr
    from woof.core import gfs_radiation_inputs as gri
    cp = host.cp
    f = host.f
    rad, inp = host._rad, host._rad_inputs
    if not isinstance(rad, GfsRadiationFast):
        raise RuntimeError("run_pool_radiation_v2 requires GfsRadiationFast")
    n = int(host.ncol)
    L = int(host.nlev)
    LT = L + int(rad.n_lid)            # the radiation's layers: the model's and those that close the column above it
    nmesh = int(host.nmesh)
    if n <= 0 or L <= 0 or nmesh <= 0:
        raise ValueError(f"Invalid radiation geometry (ncol={n}, nlev={L}, nmesh={nmesh})")
    if L != int(rad.nlay):
        raise ValueError(f"host.nlev ({L}) != rad.nlay ({rad.nlay})")

    with rad._v2_lock:
        dev_id = int(cp.cuda.Device().id)
        if dev_id != rad._v2_device_id:
            raise RuntimeError(
                f"GfsRadiationFast created on CUDA device {rad._v2_device_id}, "
                f"cannot execute on device {dev_id}"
            )
        stream = cp.cuda.get_current_stream()

        # Cross-stream completion fence across ALL radiation & diurnal entrypoints
        _wait_all_v2_events(rad, stream)

        # ---- Pre-submission validation (ZERO GPU work launched if ANY input/surface/cell/output is invalid!) ----
        tr = f["tracer_concentration"]
        if not hasattr(tr, "shape") or tr.ndim != 3 or tr.shape[0] < 10 or tuple(tr.shape[1:]) != (L, n):
            raise ValueError(f"tracer_concentration: expected shape (>=10, {L}, {n}), got {getattr(tr, 'shape', None)}")
        _check_shape_and_dev(cp, tr, tuple(tr.shape), dev_id, "tracer_concentration")
        for req_name, req_shp in (
            ("air_pressure", (L, n)),
            ("air_temperature", (L, n)),
            ("air_pressure_at_interface", (L + 1, n)),
            ("surface_skin_temperature", (n,)),
            ("latitude", (n,)),
            ("longitude", (n,)),
        ):
            _check_shape_and_dev(cp, f[req_name], req_shp, dev_id, req_name)
        if "convective_cloud_condensate_mixing_ratio" in f:
            _check_shape_and_dev(cp, f["convective_cloud_condensate_mixing_ratio"], (L, n), dev_id,
                                 "convective_cloud_condensate_mixing_ratio")

        # Validate ALL 15 surface fields BEFORE calling inp.sun() or inp.surface()!
        orog = f["statistical_measures_of_subgrid_orography_collection_array"]
        if not hasattr(orog, "shape") or orog.ndim < 2 or orog.shape[0] < 1 or tuple(orog.shape[1:]) != (n,):
            raise ValueError(f"statistical_measures_of_subgrid_orography_collection_array: expected shape (>=1, {n}), got {getattr(orog, 'shape', None)}")
        hprime_arr = orog[0]
        for sfc_key in (
            "land_area_fraction",
            "lake_area_fraction",
            "sea_ice_area_fraction_of_sea_area_fraction",
            "surface_snow_thickness_water_equivalent_over_ice",
            "surface_roughness_length",
            "surface_skin_temperature",
            "surface_skin_temperature_over_ice",
            "surface_longwave_emissivity_over_land",
            "surface_longwave_emissivity_over_ice",
        ):
            _check_shape_and_dev(cp, f[sfc_key], (n,), dev_id, sfc_key)
        _check_shape_and_dev(cp, hprime_arr, (n,), dev_id, "hprime")
        for opt_sfc_key in (
            "surface_snow_area_fraction_over_ice",
            "surface_albedo_direct_visible_over_land",
            "surface_albedo_direct_NIR_over_land",
            "surface_albedo_diffuse_visible_over_land",
            "surface_albedo_diffuse_NIR_over_land",
            "surface_longwave_emissivity_over_water",
            "surface_longwave_emissivity",
        ):
            if opt_sfc_key in f:
                _check_shape_and_dev(cp, f[opt_sfc_key], (n,), dev_id, opt_sfc_key)

        # Validate ALL present radiation output buffers BEFORE any GPU launch!
        for out_key, out_shp in (
            ("tendency_of_air_temperature_due_to_shortwave_heating_on_radiation_timestep", (L, n)),
            ("tendency_of_air_temperature_due_to_longwave_heating_on_radiation_timestep", (L, n)),
            ("surface_downwelling_longwave_flux_on_radiation_timestep", (n,)),
            ("surface_upwelling_longwave_flux_on_radiation_timestep", (n,)),
            ("surface_downwelling_shortwave_flux_on_radiation_timestep", (n,)),
            ("surface_net_downwelling_shortwave_flux_on_radiation_timestep", (n,)),
            ("surface_downwelling_shortwave_flux_on_radiation_timestep_assuming_clear_sky", (n,)),
            ("cosine_of_solar_zenith_angle_for_daytime_points_on_radiation_timestep", (n,)),
            ("air_temperature_at_surface_adjacent_layer_on_radiation_timestep", (n,)),
            ("surface_downwelling_direct_nir_shortwave_flux_on_radiation_timestep", (n,)),
            ("surface_downwelling_diffuse_nir_shortwave_flux_on_radiation_timestep", (n,)),
            ("surface_downwelling_direct_uv_and_vis_shortwave_flux_on_radiation_timestep", (n,)),
            ("surface_downwelling_diffuse_uv_and_vis_shortwave_flux_on_radiation_timestep", (n,)),
            ("surface_upwelling_direct_nir_shortwave_flux_on_radiation_timestep", (n,)),
            ("surface_upwelling_diffuse_nir_shortwave_flux_on_radiation_timestep", (n,)),
            ("surface_upwelling_direct_uv_and_vis_shortwave_flux_on_radiation_timestep", (n,)),
            ("surface_upwelling_diffuse_uv_and_vis_shortwave_flux_on_radiation_timestep", (n,)),
        ):
            if out_key in f:
                _check_shape_and_dev(cp, f[out_key], out_shp, dev_id, out_key)

        # Validate inp solar coordinates and host.cells BEFORE any GPU launch!
        _check_shape_and_dev(cp, inp.lon, (n,), dev_id, "inp.lon")
        _check_shape_and_dev(cp, inp.sinlat, (n,), dev_id, "inp.sinlat")
        _check_shape_and_dev(cp, inp.coslat, (n,), dev_id, "inp.coslat")

        cells_raw = np.asarray(host.cells)
        if not np.issubdtype(cells_raw.dtype, np.integer):
            raise ValueError(f"host.cells must be integer dtype, got {cells_raw.dtype}")
        if cells_raw.shape != (n,):
            raise ValueError(f"host.cells shape {cells_raw.shape} != ({n},)")
        if nmesh > 0x7FFFFFFF:
            raise ValueError(f"nmesh={nmesh} exceeds int32 range")

        # Validate seam_state radii sizes BEFORE any GPU launch!
        effc_raw = cp.asarray(seam_state.effc, cp.float32)
        effi_raw = cp.asarray(seam_state.effi, cp.float32)
        effs_raw = cp.asarray(seam_state.effs, cp.float32)
        if effc_raw.size != L * n or effi_raw.size != L * n or effs_raw.size != L * n:
            raise ValueError(f"seam_state effective radii size mismatch for ({L}, {n})")

        # Validate time/calendar, GOCART tables, TOA spectrum length, and host.cells bounds BEFORE _load_months!
        y, m, d, h, mi = valid.year, valid.month, valid.day, valid.hour, valid.minute
        s = host.start_time
        sec = (valid - s).total_seconds()
        ts = _time_scalars_cached_v2(rad, (s.hour, s.month, s.day, s.year), (y, m, d, 0, h, mi, 0, 0), sec, host.dt)
        co2_np_check = np.asarray(ts["co2map"])
        if co2_np_check.shape != (12, 24):
            raise ValueError(f"co2map shape {co2_np_check.shape} != (12, 24)")
        ss_arr = np.asarray(rad.sw["solar_source"])
        if ss_arr.size != int(rad._toa_dev.size):
            raise ValueError(
                f"rad.sw['solar_source'] size {ss_arr.size} != device TOA size {int(rad._toa_dev.size)}"
            )
        T = inp.tables
        for tname, tshp in (
            ("extrhi", (5, 30)), ("scarhi", (5, 30)), ("ssarhi", (5, 30)), ("asyrhi", (5, 30)),
            ("extrhd", (30, 10, 36)), ("scarhd", (30, 10, 36)), ("ssarhd", (30, 10, 36)), ("asyrhd", (30, 10, 36)),
            ("rhlev", (36,)),
        ):
            if tname not in T:
                raise ValueError(f"inp.tables missing required GOCART table {tname!r}")
            _check_shape_and_dev(cp, T[tname], tshp, dev_id, tname)

        # Host preflight for host.cells (validate bounds on CPU BEFORE any GPU upload or publication!)
        snap = getattr(host, "_v2_cells_snap", None)
        snap_nmesh = getattr(host, "_v2_cells_nmesh", None)
        cells_unchanged = (
            snap is not None
            and snap_nmesh == nmesh
            and getattr(host, "_v2_cells_i32", None) is not None
            and np.array_equal(cells_raw, snap)
        )
        cells_i32_np = None
        cells_snap_new = None
        if not cells_unchanged:
            c_min = int(cells_raw.min())
            c_max = int(cells_raw.max())
            if c_min < 0 or c_max >= nmesh:
                raise ValueError(f"host.cells values [{c_min}, {c_max}] out of range [0, {nmesh})")
            cells_i32_np = np.ascontiguousarray(cells_raw, dtype=np.int32)
            cells_snap_new = cells_i32_np.copy()
            cells_snap_new.setflags(write=False)

        # If _idx is already populated before _load_months, validate its arity/shapes/dtypes pre-launch
        pre_idx = getattr(inp, "_idx", None)
        if pre_idx is not None:
            if len(pre_idx) != 6:
                raise ValueError(f"inp._idx must have 6 arrays, got {len(pre_idx)}")
            for nm_i, idx_arr in zip(("jindx1", "jindx2", "ddy", "iindx1", "iindx2", "ddx"), pre_idx):
                _check_shape_and_dev(cp, idx_arr, (n,), dev_id, nm_i)
            for nm_i, idx_arr in zip(("jindx1", "jindx2", "iindx1", "iindx2"),
                                     (pre_idx[0], pre_idx[1], pre_idx[3], pre_idx[4])):
                if not np.issubdtype(idx_arr.dtype, np.integer):
                    raise ValueError(f"{nm_i}: expected integer dtype, got {idx_arr.dtype}")

        st = gri.solar_state(inp.fix_dir, y, m, d, h, mi)
        n1, n2, tx1, tx2 = gri.merra2_month_pair(y, m, d, h)

        keep: list = []
        srf = None
        gpu_submitted = False
        try:
            # Cold _load_months may run merra2_setindx on GPU, so fence ALL GPU work inside gpu_submitted/finally!
            gpu_submitted = True
            inp._load_months(n1, n2)
            nlat, nlon = int(inp.nlat), int(inp.nlon)
            if nlat <= 0 or nlon <= 0:
                raise ValueError(f"Invalid MERRA-2 grid shape ({nlat}, {nlon})")
            _check_shape_and_dev(cp, inp.aerin, (2, 15, 72, nlat, nlon), dev_id, "inp.aerin")
            _check_shape_and_dev(cp, inp.aer_pres, (2, 72, nlat, nlon), dev_id, "inp.aer_pres")
            if inp._idx is None or len(inp._idx) != 6:
                raise ValueError(f"inp._idx must have 6 arrays, got {None if inp._idx is None else len(inp._idx)}")
            for nm_i, idx_arr in zip(("jindx1", "jindx2", "ddy", "iindx1", "iindx2", "ddx"), inp._idx):
                _check_shape_and_dev(cp, idx_arr, (n,), dev_id, nm_i)
            raw_j1, raw_j2, raw_ddy, raw_i1, raw_i2, raw_ddx = inp._idx
            for nm_i, idx_arr in (("jindx1", raw_j1), ("jindx2", raw_j2),
                                  ("iindx1", raw_i1), ("iindx2", raw_i2)):
                if not np.issubdtype(idx_arr.dtype, np.integer):
                    raise ValueError(f"{nm_i}: expected integer dtype, got {idx_arr.dtype}")
            # Verify 1-based MERRA-2 index bounds in original integer width BEFORE narrowing to int32!
            cj1, cj2 = cp.asarray(raw_j1), cp.asarray(raw_j2)
            ci1, ci2 = cp.asarray(raw_i1), cp.asarray(raw_i2)
            bad_idx = bool(cp.any(
                (cj1 < 1) | (cj1 > nlat) | (cj2 < 1) | (cj2 > nlat)
                | (ci1 < 1) | (ci1 > nlon) | (ci2 < 1) | (ci2 > nlon)
            ))
            if bad_idx:
                raise ValueError(f"MERRA-2 1-based indices out of bounds for grid ({nlat}, {nlon})")
            j1_d = cp.ascontiguousarray(cj1, dtype=cp.int32)
            j2_d = cp.ascontiguousarray(cj2, dtype=cp.int32)
            ddy_d = cp.ascontiguousarray(raw_ddy, dtype=cp.float32)
            i1_d = cp.ascontiguousarray(ci1, dtype=cp.int32)
            i2_d = cp.ascontiguousarray(ci2, dtype=cp.int32)
            ddx_d = cp.ascontiguousarray(raw_ddx, dtype=cp.float32)
            keep.extend((j1_d, j2_d, ddy_d, i1_d, i2_d, ddx_d))

            # Upload & publish host._v2_cells_i32 only AFTER all preflight & index checks pass (fenced by finally!)
            if not cells_unchanged:
                host._v2_cells_i32 = cp.asarray(cells_i32_np)
                host._v2_cells_snap = cells_snap_new
                host._v2_cells_nmesh = nmesh
            cells_i32_d = host._v2_cells_i32

            effc = _ensure_f32_c(cp, effc_raw.reshape(L, n), keep, (L, n), dev_id, "effc")
            effi = _ensure_f32_c(cp, effi_raw.reshape(L, n), keep, (L, n), dev_id, "effi")
            effs = _ensure_f32_c(cp, effs_raw.reshape(L, n), keep, (L, n), dev_id, "effs")

            # Lazy surface defaults (avoid eager cp.zeros/cp.full allocations when keys exist in f)
            def _lazy_1d(key: str, val: float):
                if key in f:
                    return f[key]
                cache = getattr(host, "_v2_sfc_defaults", None)
                if cache is None:
                    cache = {}
                    host._v2_sfc_defaults = cache
                ck = (dev_id, n, val)
                arr = cache.get(ck)
                if arr is None:
                    arr = cp.zeros(n, cp.float32) if val == 0.0 else cp.full(n, val, cp.float32)
                    cache[ck] = arr
                return arr

            sfc = {
                "landfrac": f["land_area_fraction"],
                "lakefrac": f["lake_area_fraction"],
                "fice": f["sea_ice_area_fraction_of_sea_area_fraction"],
                "snodi": f["surface_snow_thickness_water_equivalent_over_ice"],
                "zorl": f["surface_roughness_length"],
                "hprime": hprime_arr,
                "tsfg": f["surface_skin_temperature"],
                "tisfc": f["surface_skin_temperature_over_ice"],
                "sncovr_ice": _lazy_1d("surface_snow_area_fraction_over_ice", 0.0),
                "albdvis_lnd": _lazy_1d("surface_albedo_direct_visible_over_land", 0.2),
                "albdnir_lnd": _lazy_1d("surface_albedo_direct_NIR_over_land", 0.3),
                "albivis_lnd": _lazy_1d("surface_albedo_diffuse_visible_over_land", 0.2),
                "albinir_lnd": _lazy_1d("surface_albedo_diffuse_NIR_over_land", 0.3),
                "semis_lnd": f["surface_longwave_emissivity_over_land"],
                "semis_ice": f["surface_longwave_emissivity_over_ice"],
            }

            # Pure-FP32 gfs_coszmn_v2 (0 .f64 ops) reading live coordinates from inp
            solhr_sfc = h + mi / 60.0
            solang_sfc = (gri.CON_PI / 12.0) * (solhr_sfc - 12.0)
            coszen_sfc = cp.empty(n, cp.float32)
            coszdg_sfc = cp.empty(n, cp.float32)
            lon_f32 = _ensure_f32_c(cp, inp.lon, keep, (n,), dev_id, "inp.lon")
            sinlat_f32 = _ensure_f32_c(cp, inp.sinlat, keep, (n,), dev_id, "inp.sinlat")
            coslat_f32 = _ensure_f32_c(cp, inp.coslat, keep, (n,), dev_id, "inp.coslat")
            keep.extend((coszen_sfc, coszdg_sfc))
            rad._k_coszmn_v2(
                ((n + 127) // 128,), (128,),
                (np.int32(n), lon_f32, sinlat_f32, coslat_f32,
                 np.float32(solang_sfc), np.float32(st.anginc),
                 np.float32(st.slag), np.float32(st.sdec), np.float32(st.cdec),
                 np.int32(st.nstp), np.float32(0.0001), coszen_sfc, coszdg_sfc),
            )
            srf = inp.surface(sfc, coszen_sfc)

            # Fresh OLR destination per firing (preserves immutability of previously published host.olr!)
            olr = cp.empty(n, cp.float32)

            # Mesh seeds (cached across firings with identical (nmesh, ipseed))
            seed_key = (nmesh, int(ts["ipseed"]))
            if rad._seed_cache is not None and rad._seed_cache[0] == seed_key:
                sdsw, sdlw = rad._seed_cache[1], rad._seed_cache[2]
            else:
                sdsw = cp.empty(nmesh, cp.int32)
                sdlw = cp.empty(nmesh, cp.int32)
                rad._k_seeds((1,), (624,), (np.int32(nmesh), np.int32(ts["ipseed"]), np.int32(100000000), sdsw, sdlw))
                rad._seed_cache = (seed_key, sdsw, sdlw)

            # Shared TOA update (synchronized with public run_fast; detects solar_source & solcon changes)
            _update_toa_dev(rad, float(ts["solcon"]), stream)

            # Async pinned monthly CO2 map on device (zero rad._dev leak, zero pageable sync!)
            co2_key = (y, m)
            if rad._v2_co2_dev is None or rad._v2_co2_key != co2_key:
                co2_np = np.ascontiguousarray(ts["co2map"], dtype=np.float32)
                if rad._v2_co2_dev is None:
                    rad._v2_co2_dev = cp.empty(co2_np.shape, dtype=cp.float32)
                if rad._v2_co2_pinned is None or int(rad._v2_co2_pinned.size()) < co2_np.nbytes:
                    rad._v2_co2_pinned = cp.cuda.alloc_pinned_memory(co2_np.nbytes)
                co2_pin = np.frombuffer(rad._v2_co2_pinned, dtype=np.float32, count=co2_np.size).reshape(co2_np.shape)
                co2_pin[...] = co2_np
                rad._v2_co2_dev.data.copy_from_host_async(co2_pin.ctypes.data, co2_np.nbytes, stream)
                rad._v2_co2_key = co2_key

            # Bounded persistent chunk arena
            W = _v2_chunk_width(n, LT)
            ngl, ngs = int(rad.lw["ngpt"]), int(rad.sw["ngpt"])
            arena = rad._v2_arena
            if arena is None or arena.W != W or arena.L != LT:
                if arena is not None:
                    arena.release()
                    rad._v2_graph_cache.clear()
                arena = _PoolRadArenaV2(cp, W, LT, ngl, ngs, int(rad.lw["nbnd"]), int(rad.sw["nbnd"]))
                rad._v2_arena = arena

            # Persistent single device descriptor + pinned staging slot
            desc_nbytes = ctypes.sizeof(_PoolRadDescV2)
            if rad._v2_desc_dev is None:
                rad._v2_desc_dev = cp.empty(desc_nbytes, dtype=cp.uint8)
                rad._v2_desc_pinned = cp.cuda.alloc_pinned_memory(desc_nbytes)

            desc_st = _PoolRadDescV2.from_buffer(rad._v2_desc_pinned)
            ptr_c = lambda arr, shp, nm: _ensure_f32_c(cp, arr, keep, shp, dev_id, nm).data.ptr

            fallback_out_copies: list[tuple[str, object]] = []
            def _out_ptr(std: str, is_2d: bool = False) -> int:
                if std not in f:
                    return 0
                arr = f[std]
                exp = (L, n) if is_2d else (n,)
                if isinstance(arr, cp.ndarray) and arr.dtype == cp.float32 and arr.flags.c_contiguous:
                    return arr.data.ptr
                tmp = cp.empty(exp, dtype=cp.float32)
                keep.append(tmp)
                fallback_out_copies.append((std, tmp))
                return tmp.data.ptr

            desc_st.prsl = ptr_c(f["air_pressure"], (L, n), "air_pressure")
            desc_st.tgrs = ptr_c(f["air_temperature"], (L, n), "air_temperature")
            desc_st.prsi = ptr_c(f["air_pressure_at_interface"], (L + 1, n), "air_pressure_at_interface")
            desc_st.q = ptr_c(tr[0], (L, n), "tr[0]")
            desc_st.o3 = ptr_c(tr[9], (L, n), "tr[9]")
            desc_st.qc = ptr_c(tr[1], (L, n), "tr[1]")
            desc_st.qi = ptr_c(tr[3], (L, n), "tr[3]")
            desc_st.qr = ptr_c(tr[2], (L, n), "tr[2]")
            desc_st.qs = ptr_c(tr[4], (L, n), "tr[4]")
            desc_st.effc = effc.data.ptr
            desc_st.effi = effi.data.ptr
            desc_st.effs = effs.data.ptr
            desc_st.cnvw = (
                ptr_c(f["convective_cloud_condensate_mixing_ratio"], (L, n), "convective_cloud_condensate_mixing_ratio")
                if "convective_cloud_condensate_mixing_ratio" in f
                else 0
            )
            desc_st.tsfc = ptr_c(f["surface_skin_temperature"], (n,), "surface_skin_temperature")
            desc_st.semis = ptr_c(srf["semis"], (n,), "srf.semis")
            desc_st.lat = ptr_c(f["latitude"], (n,), "latitude")
            desc_st.lon = ptr_c(f["longitude"], (n,), "longitude")
            desc_st.sfcalb = ptr_c(srf["sfcalb"], (n, 4), "srf.sfcalb")

            desc_st.aerin = _ensure_f32_c(cp, inp.aerin, keep, (2, 15, 72, nlat, nlon), dev_id, "inp.aerin").data.ptr
            desc_st.aer_pres = _ensure_f32_c(cp, inp.aer_pres, keep, (2, 72, nlat, nlon), dev_id, "inp.aer_pres").data.ptr
            desc_st.jindx1 = j1_d.data.ptr
            desc_st.jindx2 = j2_d.data.ptr
            desc_st.iindx1 = i1_d.data.ptr
            desc_st.iindx2 = i2_d.data.ptr
            desc_st.ddy = ddy_d.data.ptr
            desc_st.ddx = ddx_d.data.ptr

            T = inp.tables
            desc_st.extrhi = ptr_c(T["extrhi"], (5, 30), "extrhi")
            desc_st.scarhi = ptr_c(T["scarhi"], (5, 30), "scarhi")
            desc_st.ssarhi = ptr_c(T["ssarhi"], (5, 30), "ssarhi")
            desc_st.asyrhi = ptr_c(T["asyrhi"], (5, 30), "asyrhi")
            desc_st.extrhd = ptr_c(T["extrhd"], (30, 10, 36), "extrhd")
            desc_st.scarhd = ptr_c(T["scarhd"], (30, 10, 36), "scarhd")
            desc_st.ssarhd = ptr_c(T["ssarhd"], (30, 10, 36), "ssarhd")
            desc_st.asyrhd = ptr_c(T["asyrhd"], (30, 10, 36), "asyrhd")
            desc_st.rhlev = ptr_c(T["rhlev"], (36,), "rhlev")

            desc_st.sdlw = sdlw.data.ptr
            desc_st.sdsw = sdsw.data.ptr
            desc_st.cells_i32 = cells_i32_d.data.ptr
            desc_st.co2map = rad._v2_co2_dev.data.ptr
            if rad._v2_lid_dev is None:
                from woof.core import gfs_v17_lid
                rad._v2_lid_dev = [cp.asarray(a, cp.float32) for a in gfs_v17_lid.climatology()]
            for nm, a in zip(("lid_tlnp", "lid_t", "lid_olnp", "lid_o3"), rad._v2_lid_dev):
                setattr(desc_st, nm, a.data.ptr)
            desc_st.lid_nt, desc_st.lid_no = int(rad._v2_lid_dev[0].size), int(rad._v2_lid_dev[2].size)

            desc_st.out_htrsw = _out_ptr("tendency_of_air_temperature_due_to_shortwave_heating_on_radiation_timestep", True)
            desc_st.out_htrlw = _out_ptr("tendency_of_air_temperature_due_to_longwave_heating_on_radiation_timestep", True)
            desc_st.out_sfcdlw = _out_ptr("surface_downwelling_longwave_flux_on_radiation_timestep")
            desc_st.out_sfculw = _out_ptr("surface_upwelling_longwave_flux_on_radiation_timestep")
            desc_st.out_sfcdsw = _out_ptr("surface_downwelling_shortwave_flux_on_radiation_timestep")
            desc_st.out_sfcnsw = _out_ptr("surface_net_downwelling_shortwave_flux_on_radiation_timestep")
            desc_st.out_sfcdswc = _out_ptr("surface_downwelling_shortwave_flux_on_radiation_timestep_assuming_clear_sky")
            desc_st.out_coszen = _out_ptr("cosine_of_solar_zenith_angle_for_daytime_points_on_radiation_timestep")
            desc_st.out_tsfa = _out_ptr("air_temperature_at_surface_adjacent_layer_on_radiation_timestep")
            desc_st.out_nirbm_dn = _out_ptr("surface_downwelling_direct_nir_shortwave_flux_on_radiation_timestep")
            desc_st.out_nirdf_dn = _out_ptr("surface_downwelling_diffuse_nir_shortwave_flux_on_radiation_timestep")
            desc_st.out_visbm_dn = _out_ptr("surface_downwelling_direct_uv_and_vis_shortwave_flux_on_radiation_timestep")
            desc_st.out_visdf_dn = _out_ptr("surface_downwelling_diffuse_uv_and_vis_shortwave_flux_on_radiation_timestep")
            desc_st.out_nirbm_up = _out_ptr("surface_upwelling_direct_nir_shortwave_flux_on_radiation_timestep")
            desc_st.out_nirdf_up = _out_ptr("surface_upwelling_diffuse_nir_shortwave_flux_on_radiation_timestep")
            desc_st.out_visbm_up = _out_ptr("surface_upwelling_direct_uv_and_vis_shortwave_flux_on_radiation_timestep")
            desc_st.out_visdf_up = _out_ptr("surface_upwelling_diffuse_uv_and_vis_shortwave_flux_on_radiation_timestep")
            desc_st.out_olr = olr.data.ptr

            desc_st.tx1 = float(tx1)
            desc_st.tx2 = float(tx2)
            desc_st.co2_glb_cyc = float(ts["co2glb"])
            desc_st.sdec = float(ts["sdec"])
            desc_st.cdec = float(ts["cdec"])
            desc_st.slag = float(ts["slag"])
            desc_st.solhr = float(ts["solhr"])
            desc_st.anginc = float(ts["anginc"])
            desc_st.pid12 = float(ts["pid12"])
            desc_st.con_rd = float(gri.CON_RD)
            desc_st.rovg = float(0.001 * gri.CON_RD / gri.CON_G)
            desc_st.con_fvirt = float(gr.CON_FVIRT)

            desc_st.nrank = n
            desc_st.nlay = LT
            desc_st.nmodel = L
            desc_st.nlat = nlat
            desc_st.nlon = nlon
            desc_st.nstp = int(ts["nstp"])
            desc_st.ibd_vis = int(rad._v2_ibd_vis)
            desc_st.ibd_uv = int(rad._v2_ibd_uv)

            # Single async H2D upload of the entire per-firing descriptor
            rad._v2_desc_dev.data.copy_from_host_async(ctypes.addressof(desc_st), desc_nbytes, stream)

            # Launch captured CUDA Graph (or eager sequence when WOOF_RRTMGP_V2_GRAPH=0)
            if _v2_graph_enabled():
                gkey = (dev_id, n, LT, W, id(arena), rad._v2_desc_dev.data.ptr)
                graph = rad._v2_graph_cache.get(gkey)
                if graph is None:
                    cap_stream = cp.cuda.Stream(non_blocking=True)
                    with cap_stream:
                        cap_stream.begin_capture(mode=cp.cuda.runtime.streamCaptureModeThreadLocal)
                        try:
                            _launch_chunk_sequence_v2(rad, rad._v2_desc_dev, arena.scratch_dev, n, LT, W, ngl, ngs)
                        except Exception:
                            try:
                                cap_stream.end_capture()
                            except Exception:
                                pass
                            raise
                        graph = cap_stream.end_capture()
                    _bounded_cache_put(rad._v2_graph_cache, gkey, graph, 4)
                graph.launch(stream=stream)
            else:
                _launch_chunk_sequence_v2(rad, rad._v2_desc_dev, arena.scratch_dev, n, LT, W, ngl, ngs)

            for std, tmp in fallback_out_copies:
                f[std][...] = tmp

            for std, key in (
                ("surface_longwave_emissivity_over_water", "semis_wat"),
                ("surface_longwave_emissivity_over_ice", "semis_ice"),
                ("surface_longwave_emissivity", "semis"),
            ):
                if std in f:
                    f[std][...] = cp.asarray(srf[key], cp.float32)

            host.olr = olr
            f["equation_of_time"] = float(ts["slag"])
            f["sine_of_solar_declination_angle"] = float(ts["sdec"])
            f["cosine_of_solar_declination_angle"] = float(ts["cdec"])
        finally:
            if gpu_submitted:
                rad._v2_done_ev.record(stream)
                rad._v2_done_ev_pending = True
                rad._v2_last_keep = (srf, keep)


def run_pool_dcyc2t3_v2(binder, state, rad) -> bool:
    """Direct-write, sync-free, fused every-step dcyc2t3 for GfsV17BindingsF32.

    Returns True if handled via v2 direct kernel, or False to fall back to standard dcyc2t3.
    """
    if not isinstance(rad, GfsRadiationFast):
        return False
    import cupy as cp
    from woof.core import gfs_radiation as gr
    from woof.core import gfs_v17_bind as _bind

    nc = int(binder.ncol)
    L = int(binder.nlev)
    if L != int(rad.nlay):
        raise ValueError(f"binder.nlev ({L}) != rad.nlay ({rad.nlay})")

    with rad._v2_lock:
        dev_id = int(cp.cuda.Device().id)
        if dev_id != rad._v2_device_id:
            raise RuntimeError(
                f"GfsRadiationFast created on CUDA device {rad._v2_device_id}, "
                f"cannot execute dcyc2t3 on device {dev_id}"
            )
        f = state.fields
        s = "dcyc2t3"
        # Validate timing scalars BEFORE any early fallback return!
        solhr_v = float(_bind.scalar(f, "forecast_utc_hour"))
        slag_v = float(_bind.scalar(f, "equation_of_time"))
        sdec_v = float(_bind.scalar(f, "sine_of_solar_declination_angle"))
        cdec_v = float(_bind.scalar(f, "cosine_of_solar_declination_angle"))
        deltim_v = float(_bind.scalar(f, "timestep_for_dynamics"))
        fhswr_v = float(_bind.scalar(f, "period_of_shortwave_radiation_calls"))
        if not (math.isfinite(deltim_v) and deltim_v > 0.0 and math.isfinite(fhswr_v) and fhswr_v > 0.0):
            raise ValueError(f"dcyc2t3 requires finite positive deltim/fhswr (got {deltim_v}, {fhswr_v})")

        lat = _bind.get(f, "latitude")
        if lat is None:
            lat = cp.arcsin(_bind.need(f, "sine_of_latitude", s))

        in_specs = (
            ("coszen", "cosine_of_solar_zenith_angle_for_daytime_points_on_radiation_timestep", cp.float32, (nc,)),
            ("lon", "longitude", cp.float32, (nc,)),
            ("lat", None, cp.float32, (nc,)),
            ("tf", "physics_timestep_initial_air_temperature_at_surface_adjacent_layer", cp.float32, (nc,)),
            ("tsflw", "air_temperature_at_surface_adjacent_layer_on_radiation_timestep", cp.float32, (nc,)),
            ("sfcdlw", "surface_downwelling_longwave_flux_on_radiation_timestep", cp.float32, (nc,)),
            ("tsfc_lnd", "surface_skin_temperature_over_land", cp.float32, (nc,)),
            ("tsfc_ice", "surface_skin_temperature_over_ice", cp.float32, (nc,)),
            ("tsfc_wat", "surface_skin_temperature_over_water", cp.float32, (nc,)),
            ("emis_lnd", "surface_longwave_emissivity_over_land", cp.float32, (nc,)),
            ("emis_ice", "surface_longwave_emissivity_over_ice", cp.float32, (nc,)),
            ("emis_wat", "surface_longwave_emissivity_over_water", cp.float32, (nc,)),
            ("flg_lnd", "flag_nonzero_land_surface_fraction", cp.int32, (nc,)),
            ("flg_ice", "flag_nonzero_sea_ice_surface_fraction", cp.int32, (nc,)),
            ("flg_wat", "flag_nonzero_wet_surface_fraction", cp.int32, (nc,)),
            ("sfcnsw", "surface_net_downwelling_shortwave_flux_on_radiation_timestep", cp.float32, (nc,)),
            ("sfcdsw", "surface_downwelling_shortwave_flux_on_radiation_timestep", cp.float32, (nc,)),
            ("sfcdswc", "surface_downwelling_shortwave_flux_on_radiation_timestep_assuming_clear_sky", cp.float32, (nc,)),
            ("nirbmu", "surface_upwelling_direct_nir_shortwave_flux_on_radiation_timestep", cp.float32, (nc,)),
            ("nirdfu", "surface_upwelling_diffuse_nir_shortwave_flux_on_radiation_timestep", cp.float32, (nc,)),
            ("visbmu", "surface_upwelling_direct_uv_and_vis_shortwave_flux_on_radiation_timestep", cp.float32, (nc,)),
            ("visdfu", "surface_upwelling_diffuse_uv_and_vis_shortwave_flux_on_radiation_timestep", cp.float32, (nc,)),
            ("nirbmd", "surface_downwelling_direct_nir_shortwave_flux_on_radiation_timestep", cp.float32, (nc,)),
            ("nirdfd", "surface_downwelling_diffuse_nir_shortwave_flux_on_radiation_timestep", cp.float32, (nc,)),
            ("visbmd", "surface_downwelling_direct_uv_and_vis_shortwave_flux_on_radiation_timestep", cp.float32, (nc,)),
            ("visdfd", "surface_downwelling_diffuse_uv_and_vis_shortwave_flux_on_radiation_timestep", cp.float32, (nc,)),
            ("swh", "tendency_of_air_temperature_due_to_shortwave_heating_on_radiation_timestep", cp.float32, (L, nc)),
            ("hlw", "tendency_of_air_temperature_due_to_longwave_heating_on_radiation_timestep", cp.float32, (L, nc)),
        )
        out_specs = (
            ("xcosz", "instantaneous_cosine_of_zenith_angle", (nc,)),
            ("xmu", "zenith_angle_temporal_adjustment_factor_for_shortwave_fluxes", (nc,)),
            ("adjsfcdlw", "surface_downwelling_longwave_flux", (nc,)),
            ("adjulw_lnd", "surface_upwelling_longwave_flux_over_land", (nc,)),
            ("adjulw_ice", "surface_upwelling_longwave_flux_over_ice", (nc,)),
            ("adjulw_wat", "surface_upwelling_longwave_flux_over_water", (nc,)),
            ("adjsfcnsw", "surface_net_downwelling_shortwave_flux", (nc,)),
            ("adjsfcdsw", "surface_downwelling_shortwave_flux", (nc,)),
            ("adjsfcdswc", "surface_downwelling_shortwave_flux_assuming_clear_sky", (nc,)),
            ("adjnirbmu", "surface_upwelling_direct_near_infrared_shortwave_flux", (nc,)),
            ("adjnirdfu", "surface_upwelling_diffuse_near_infrared_shortwave_flux", (nc,)),
            ("adjvisbmu", "surface_upwelling_direct_ultraviolet_and_visible_shortwave_flux", (nc,)),
            ("adjvisdfu", "surface_upwelling_diffuse_ultraviolet_and_visible_shortwave_flux", (nc,)),
            ("adjnirbmd", "surface_downwelling_direct_near_infrared_shortwave_flux", (nc,)),
            ("adjnirdfd", "surface_downwelling_diffuse_near_infrared_shortwave_flux", (nc,)),
            ("adjvisbmd", "surface_downwelling_direct_ultraviolet_and_visible_shortwave_flux", (nc,)),
            ("adjvisdfd", "surface_downwelling_diffuse_ultraviolet_and_visible_shortwave_flux", (nc,)),
            ("ten_t", "tendency_of_air_temperature", (L, nc)),
            ("dtdt", "process_split_cumulative_tendency_of_air_temperature", (L, nc)),
        )

        ptrs: list[int] = []
        for fname, std, req_dt, exp_shp in in_specs:
            arr = lat if std is None else _bind.need(f, std, s)
            _check_shape_and_dev(cp, arr, exp_shp, dev_id, std or fname)
            if not (isinstance(arr, cp.ndarray) and arr.dtype == req_dt and arr.flags.c_contiguous):
                return False
            ptrs.append(arr.data.ptr)
        for fname, std, exp_shp in out_specs:
            arr = f.get(std)
            if arr is None:
                return False
            _check_shape_and_dev(cp, arr, exp_shp, dev_id, std)
            if not (isinstance(arr, cp.ndarray) and arr.dtype == cp.float32 and arr.flags.c_contiguous):
                return False
            ptrs.append(arr.data.ptr)

        # Reject partial byte-range overlap between ten_t and dtdt (exact alias p_ten == p_dtdt is safe)
        p_ten = ptrs[-2]
        p_dtdt = ptrs[-1]
        ten_nbytes = L * nc * 4
        if p_ten != p_dtdt and max(p_ten, p_dtdt) < min(p_ten + ten_nbytes, p_dtdt + ten_nbytes):
            return False

        # Always order against prior radiation AND prior diurnal work on ANY stream (hit OR miss!)
        stream = cp.cuda.get_current_stream()
        _wait_all_v2_events(rad, stream)
        pkey = tuple(ptrs)
        cache = rad._v2_dcyc_cache
        if cache is None or cache[0] != pkey:
            st = _DcycPoolDescV2()
            for (fname, _), pval in zip(_DcycPoolDescV2._fields_, ptrs):
                setattr(st, fname, pval)
            raw = np.frombuffer(bytes(st), dtype=np.uint8).copy()
            desc_d = cp.asarray(raw)
            rad._v2_dcyc_cache = (pkey, desc_d)
        else:
            desc_d = cache[1]

        rad._k_dcyc_pool_v2(
            ((nc + 127) // 128,), (128,),
            (np.int32(nc), np.int32(L), desc_d,
             np.float32(solhr_v), np.float32(slag_v), np.float32(sdec_v), np.float32(cdec_v),
             np.float32(deltim_v), np.float32(fhswr_v),
             np.float32(gr.CON_PI), np.float32(gr.CON_SBC)),
        )
        rad._v2_dcyc_ev.record(stream)
        rad._v2_dcyc_ev_pending = True
        return True
