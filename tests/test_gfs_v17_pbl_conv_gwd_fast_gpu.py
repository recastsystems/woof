"""GPU parity, edge-count, and CUDA-Graph tests for the fast PBL, convection and drag path (SATMEDMF, SAMF, UGWP PSL)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from woof.core import gfs_v17_pbl_conv_gwd_fast as t16


@pytest.fixture(autouse=True)
def _fast_numerics_mode(monkeypatch):
    from woof import numerics
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    yield


def _u32_diffs(a, b) -> int:
    import cupy as cp
    return int(cp.count_nonzero(cp.asarray(a).view(cp.uint32) != cp.asarray(b).view(cp.uint32)))


@pytest.mark.gpu
@pytest.mark.parametrize("n_act_mode", ["zero", "one", "31", "32", "33", "all"])
def test_gpu_ugwp_psl_compact_bitwise_exact_edge_cases(n_act_mode):
    import cupy as cp
    from woof.core import gfs_v17_fast_kernels as fk, ugwpv1_gsldrag as U

    nc, L = 129, 55
    rng = np.random.default_rng(2026 + hash(n_act_mode) % 997)
    var = np.zeros(nc, dtype=np.float32)
    varss = np.zeros(nc, dtype=np.float32)
    if n_act_mode == "zero":
        active_cols = []
    elif n_act_mode == "one":
        active_cols = [73]
    elif n_act_mode == "31":
        active_cols = list(range(0, 62, 2))[:31]
    elif n_act_mode == "32":
        active_cols = list(range(32))
    elif n_act_mode == "33":
        active_cols = list(range(33))
    else:
        active_cols = list(range(nc))
    for c in active_cols:
        var[c] = float(rng.uniform(5.0, 250.0))
        varss[c] = float(rng.uniform(0.5, 40.0))

    dx = np.where((np.arange(nc) % 3) == 0, 2500.0, np.where((np.arange(nc) % 3) == 1, 8000.0, 60000.0)).astype(np.float32)
    prsi_h = np.linspace(101325.0, 500.0, L + 1, dtype=np.float32)[:, None] * np.ones((1, nc), dtype=np.float32)
    prsl_h = 0.5 * (prsi_h[:-1] + prsi_h[1:])
    prslk_h = (prsl_h / 100000.0) ** (287.05 / 1004.6)
    phil_h = np.linspace(100.0, 320000.0, L, dtype=np.float32)[:, None] * np.ones((1, nc), dtype=np.float32)
    u_h = rng.uniform(-25.0, 25.0, (L, nc)).astype(np.float32)
    v_h = rng.uniform(-25.0, 25.0, (L, nc)).astype(np.float32)
    t_h = (288.0 - 0.006 * (phil_h / 9.81)).clip(195.0, 310.0).astype(np.float32)
    q_h = (0.012 * np.exp(-phil_h / 25000.0)).astype(np.float32)

    d = lambda a: cp.asarray(a)
    sc_map = {
        "var": d(var), "oc1": d(rng.uniform(0.1, 3.0, nc).astype(np.float32)),
        "oa4": d(rng.uniform(-0.5, 0.5, (4, nc)).astype(np.float32)),
        "ol4": d(rng.uniform(0.0, 0.8, (4, nc)).astype(np.float32)),
        "varss": d(varss), "oc1ss": d(rng.uniform(0.1, 3.0, nc).astype(np.float32)),
        "oa4ss": d(rng.uniform(-0.5, 0.5, (4, nc)).astype(np.float32)),
        "ol4ss": d(rng.uniform(0.0, 0.8, (4, nc)).astype(np.float32)),
        "elvmax": d(np.where(var > 0, rng.uniform(50.0, 3000.0, nc), 0.0).astype(np.float32)),
    }
    st = U.GfsV17DragSettings()
    pc = U.GFS_PHYSCONS
    nthr = ((nc + 31) // 32) * 32
    arena = fk.SharedScratchArena()
    ws_bytes = 7 * (L + 2) * nthr * 4
    host = SimpleNamespace(
        ncol=nc, nlev=L, nthr=nthr, settings=st, statics=sc_map,
        geometry={"dx": d(dx)}, _arena=arena, _ws_bytes=ws_bytes,
        _du_oro=cp.full((L, nc), 999.0, dtype=cp.float32),
        _dv_oro=cp.full((L, nc), -999.0, dtype=cp.float32),
        _dt_oro=cp.full((L, nc), 777.0, dtype=cp.float32),
    )
    t16.init_ugwp_psl_t16(host)

    mod_main, _ = fk._ugwp_fast_modules()
    kpsl_ref = mod_main.get_function("gfs_drag_suite_psl")
    kpbl_d = d(rng.integers(3, 18, nc, dtype=np.int32))
    br1_d = d(rng.uniform(-1.0, 2.0, nc).astype(np.float32))
    hpbl_d = d(rng.uniform(200.0, 2000.0, nc).astype(np.float32))
    vtype_d = d(rng.integers(1, 18, nc, dtype=np.int32))
    u_d, v_d, t_d, q_d = d(u_h), d(v_h), d(t_h), d(q_h)
    prsl_d, prslk_d, phil_d, prsi_d = d(prsl_h), d(prslk_h), d(phil_h), d(prsi_h)

    for step_slmsk in (0.0, 2.0):
        slmsk_d = cp.where(sc_map["var"] > 0, cp.float32(1.0), cp.float32(step_slmsk))
        dusfc_ref = cp.full(nc, 123.45, dtype=cp.float32)
        dvsfc_ref = cp.full(nc, -67.89, dtype=cp.float32)
        rdxzb_ref = cp.full(nc, 42.0, dtype=cp.float32)
        du_ref = cp.full((L, nc), 999.0, dtype=cp.float32)
        dv_ref = cp.full((L, nc), -999.0, dtype=cp.float32)
        dt_ref = cp.full((L, nc), 777.0, dtype=cp.float32)

        scratch = arena.ensure(ws_bytes)
        kpsl_ref(((nthr + 127) // 128,), (128,), (
            np.int32(nc), np.int32(L), np.int32(nthr),
            u_d, v_d, t_d, q_d, prsl_d, prslk_d, phil_d, prsi_d,
            kpbl_d, sc_map["var"], sc_map["oc1"], sc_map["oa4"], sc_map["ol4"],
            sc_map["varss"], sc_map["oc1ss"], sc_map["oa4ss"], sc_map["ol4ss"],
            sc_map["elvmax"], slmsk_d, br1_d, hpbl_d, vtype_d, host.geometry["dx"],
            np.float32(360.0), np.float32(pc["g"]), np.float32(pc["cp"]), np.float32(pc["rd"]),
            np.float32(pc["fvirt"]), np.float32(pc["pi"]),
            np.float32(st.alpha_fd), np.float32(st.psl_gwd_dx_factor),
            np.int32(st.do_gsl_drag_ls_bl), np.int32(st.do_gsl_drag_ss), np.int32(st.do_gsl_drag_tofd),
            du_ref, dv_ref, dt_ref, dusfc_ref, dvsfc_ref, rdxzb_ref,
            np.uint64(0), np.uint64(0), scratch,
        ))

        dusfc_c = cp.full(nc, 123.45, dtype=cp.float32)
        dvsfc_c = cp.full(nc, -67.89, dtype=cp.float32)
        rdxzb_c = cp.full(nc, 42.0, dtype=cp.float32)
        t16.launch_ugwp_psl_t16(
            host, u=u_d, v=v_d, t=t_d, q=q_d, prsl=prsl_d, prslk=prslk_d, phil=phil_d, prsi=prsi_d,
            kpbl=kpbl_d, slmsk_f=slmsk_d, br1=br1_d, hpbl=hpbl_d, vtype=vtype_d,
            dtp=360.0, dusfc=dusfc_c, dvsfc=dvsfc_c, rdxzb=rdxzb_c, scratch=scratch,
        )
        assert _u32_diffs(host._du_oro, du_ref) == 0
        assert _u32_diffs(host._dv_oro, dv_ref) == 0
        assert _u32_diffs(host._dt_oro, dt_ref) == 0
        assert _u32_diffs(dusfc_c, dusfc_ref) == 0
        assert _u32_diffs(dvsfc_c, dvsfc_ref) == 0
        assert _u32_diffs(rdxzb_c, rdxzb_ref) == 0

    # Verify automatic refresh when drag settings flip (do_gsl_drag_ls_bl -> False)
    if n_act_mode == "33":
        host.settings = U.GfsV17DragSettings(do_gsl_drag_ls_bl=False)
        dusfc_c2 = cp.full(nc, 9.0, dtype=cp.float32)
        dvsfc_c2 = cp.full(nc, 9.0, dtype=cp.float32)
        rdxzb_c2 = cp.full(nc, 9.0, dtype=cp.float32)
        t16.launch_ugwp_psl_t16(
            host, u=u_d, v=v_d, t=t_d, q=q_d, prsl=prsl_d, prslk=prslk_d, phil=phil_d, prsi=prsi_d,
            kpbl=kpbl_d, slmsk_f=slmsk_d, br1=br1_d, hpbl=hpbl_d, vtype=vtype_d,
            dtp=360.0, dusfc=dusfc_c2, dvsfc=dvsfc_c2, rdxzb=rdxzb_c2, scratch=scratch,
        )
        # All skipped columns must now hold +0.0f (0x00000000), NOT -0.0f (0x80000000)
        skipped = (var == 0.0) & (varss == 0.0)
        if np.any(skipped):
            assert int(cp.count_nonzero(dusfc_c2[cp.asarray(skipped)].view(cp.uint32) != 0)) == 0


@pytest.mark.gpu
def test_gpu_ugwp_psl_singular_flat_fallback_and_kbmax_clamp():
    """Verify runtime singular-flat fallback (phil(1)=0 TOFD & DEL(k)=0 LS), recovery, and kbmax<=L clamp."""
    import cupy as cp
    from woof.core import gfs_v17_fast_kernels as fk, ugwpv1_gsldrag as U

    nc, L = 64, 55
    rng = np.random.default_rng(909)
    var = np.zeros(nc, dtype=np.float32)
    varss = np.zeros(nc, dtype=np.float32)
    elvmax = np.zeros(nc, dtype=np.float32)
    # Column 3: active mountain whose elvmax+zlowtop reaches top level L (exercises kbmax=L+1 -> L clamp!)
    var[3] = 200.0
    varss[3] = 20.0
    phil_h = np.linspace(150.0, 20000.0, L, dtype=np.float32)[:, None] * np.ones((1, nc), dtype=np.float32)
    elvmax[3] = float((phil_h[L - 1, 3] / 9.80665) - 2.0 * 200.0 - 1.0)
    dx = np.full(nc, 60000.0, dtype=np.float32)
    prsi_reg = np.linspace(101325.0, 500.0, L + 1, dtype=np.float32)[:, None] * np.ones((1, nc), dtype=np.float32)
    prsl_h = 0.5 * (prsi_reg[:-1] + prsi_reg[1:])
    prslk_h = (prsl_h / 100000.0) ** (287.05 / 1004.6)
    # Positive uniform wind so VELCO > 0 (ldrag=false) -> actually executes blocking integral ZL(kbmax) on col 3!
    u_h = np.full((L, nc), 12.0, dtype=np.float32)
    v_h = np.full((L, nc), 2.0, dtype=np.float32)
    t_h = np.full((L, nc), 260.0, dtype=np.float32)
    q_h = np.full((L, nc), 0.005, dtype=np.float32)

    d = lambda a: cp.asarray(a)
    sc_map = {
        "var": d(var), "oc1": d(np.ones(nc, dtype=np.float32)),
        "oa4": d(np.zeros((4, nc), dtype=np.float32)), "ol4": d(np.full((4, nc), 0.3, dtype=np.float32)),
        "varss": d(varss), "oc1ss": d(np.ones(nc, dtype=np.float32)),
        "oa4ss": d(np.zeros((4, nc), dtype=np.float32)), "ol4ss": d(np.full((4, nc), 0.3, dtype=np.float32)),
        "elvmax": d(elvmax),
    }
    st = U.GfsV17DragSettings()
    pc = U.GFS_PHYSCONS
    nthr = 64
    arena = fk.SharedScratchArena()
    ws_bytes = 7 * (L + 2) * nthr * 4
    host = SimpleNamespace(
        ncol=nc, nlev=L, nthr=nthr, settings=st, statics=sc_map,
        geometry={"dx": d(dx)}, _arena=arena, _ws_bytes=ws_bytes,
        _du_oro=cp.zeros((L, nc), dtype=cp.float32),
        _dv_oro=cp.zeros((L, nc), dtype=cp.float32),
        _dt_oro=cp.zeros((L, nc), dtype=cp.float32),
    )
    t16.init_ugwp_psl_t16(host)

    # Step 1: Inject ALL 3 singular flat cases: col 10 (phil(1)=0), col 15 (phil(2)=0), col 20 (DEL(5)=0)
    phil_sing = phil_h.copy()
    phil_sing[0, 10] = 0.0
    phil_sing[1, 15] = 0.0
    prsi_sing = prsi_reg.copy()
    prsi_sing[6, 20] = prsi_sing[5, 20]
    slmsk_d = cp.where(
        (cp.arange(nc) == 10) | (cp.arange(nc) == 15),
        cp.float32(2.0),
        cp.where(sc_map["var"] > 0, cp.float32(1.0), cp.float32(0.0)),
    )
    kpbl_d = d(np.full(nc, 10, dtype=np.int32))
    br1_d = d(np.full(nc, 0.2, dtype=np.float32))
    hpbl_d = d(np.full(nc, 800.0, dtype=np.float32))
    vtype_d = d(np.full(nc, 5, dtype=np.int32))
    u_d, v_d, t_d, q_d = d(u_h), d(v_h), d(t_h), d(q_h)
    prsl_d, prslk_d = d(prsl_h), d(prslk_h)

    mod_main, _ = fk._ugwp_fast_modules()
    kpsl_ref = mod_main.get_function("gfs_drag_suite_psl")
    scratch = arena.ensure(ws_bytes)

    dusfc_c, dvsfc_c, rdxzb_c = cp.zeros(nc, cp.float32), cp.zeros(nc, cp.float32), cp.zeros(nc, cp.float32)
    t16.launch_ugwp_psl_t16(
        host, u=u_d, v=v_d, t=t_d, q=q_d, prsl=prsl_d, prslk=prslk_d,
        phil=d(phil_sing), prsi=d(prsi_sing), kpbl=kpbl_d, slmsk_f=slmsk_d,
        br1=br1_d, hpbl=hpbl_d, vtype=vtype_d, dtp=360.0,
        dusfc=dusfc_c, dvsfc=dvsfc_c, rdxzb=rdxzb_c, scratch=scratch,
    )
    assert int(host._t16_n_fallback.get()[0]) == 3
    # Mountain col 3 (kbmax clamped to L, ldrag=false blocking integral executed) must be finite
    assert bool(cp.all(cp.isfinite(host._du_oro[:, 3])))

    # Compare singular flat columns 10 & 20 against dense gfs_drag_suite_psl (exact NaN/bit match!)
    du_ref, dv_ref, dt_ref = cp.zeros((L, nc), cp.float32), cp.zeros((L, nc), cp.float32), cp.zeros((L, nc), cp.float32)
    dusfc_ref, dvsfc_ref, rdxzb_ref = cp.zeros(nc, cp.float32), cp.zeros(nc, cp.float32), cp.zeros(nc, cp.float32)
    # Run ref on all cols except col 3 (which would OOB in unpatched frozen kernel)
    var_no3 = var.copy(); var_no3[3] = 0.0
    kpsl_ref((1,), (128,), (
        np.int32(nc), np.int32(L), np.int32(nthr),
        u_d, v_d, t_d, q_d, prsl_d, prslk_d, d(phil_sing), d(prsi_sing),
        kpbl_d, d(var_no3), sc_map["oc1"], sc_map["oa4"], sc_map["ol4"],
        sc_map["varss"], sc_map["oc1ss"], sc_map["oa4ss"], sc_map["ol4ss"],
        sc_map["elvmax"], slmsk_d, br1_d, hpbl_d, vtype_d, host.geometry["dx"],
        np.float32(360.0), np.float32(pc["g"]), np.float32(pc["cp"]), np.float32(pc["rd"]),
        np.float32(pc["fvirt"]), np.float32(pc["pi"]),
        np.float32(st.alpha_fd), np.float32(st.psl_gwd_dx_factor),
        np.int32(st.do_gsl_drag_ls_bl), np.int32(st.do_gsl_drag_ss), np.int32(st.do_gsl_drag_tofd),
        du_ref, dv_ref, dt_ref, dusfc_ref, dvsfc_ref, rdxzb_ref,
        np.uint64(0), np.uint64(0), scratch,
    ))
    for col_s in (10, 15, 20):
        assert _u32_diffs(host._du_oro[:, col_s], du_ref[:, col_s]) == 0
        assert _u32_diffs(dusfc_c[col_s], dusfc_ref[col_s]) == 0
        assert _u32_diffs(dvsfc_c[col_s], dvsfc_ref[col_s]) == 0

    # Step 2: Restore regular finite phil & prsi -> dirty_oro_mask must cleanly re-zero cols 10, 15 & 20!
    t16.launch_ugwp_psl_t16(
        host, u=u_d, v=v_d, t=t_d, q=q_d, prsl=prsl_d, prslk=prslk_d,
        phil=d(phil_h), prsi=d(prsi_reg), kpbl=kpbl_d, slmsk_f=slmsk_d,
        br1=br1_d, hpbl=hpbl_d, vtype=vtype_d, dtp=360.0,
        dusfc=dusfc_c, dvsfc=dvsfc_c, rdxzb=rdxzb_c, scratch=scratch,
    )
    assert int(host._t16_n_fallback.get()[0]) == 0
    for col_s in (10, 15, 20):
        assert int(cp.count_nonzero(host._du_oro[:, col_s].view(cp.uint32) != 0)) == 0
        assert int(cp.count_nonzero(host._dv_oro[:, col_s].view(cp.uint32) != 0)) == 0
        assert int(cp.count_nonzero(host._dt_oro[:, col_s].view(cp.uint32) != 0)) == 0


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["zero", "one", "31", "32", "33", "mixed", "all", "truncated_top", "truncated_top_70"])
def test_gpu_samf_compact_bitwise_exact_and_kcnv_preservation(mode, monkeypatch):
    import cupy as cp
    from woof.core import gfs_v17_fast_kernels as fk

    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    nc, km = 129, 55
    rng = np.random.default_rng(777 + hash(mode) % 991)

    if mode == "truncated_top":
        # Top pressure > 0.60 * ps so shallow kmax == km + 1 (exercises P0-1 prescreen clamp!)
        prsi_1 = np.linspace(101325.0, 65000.0, km + 1, dtype=np.float32)
    elif mode == "truncated_top_70":
        # Top pressure > 0.70 * ps so shallow kbm would be km + 1 without kbm clamp!
        prsi_1 = np.linspace(101325.0, 75000.0, km + 1, dtype=np.float32)
    else:
        prsi_1 = np.linspace(101325.0, 1000.0, km + 1, dtype=np.float32)
    prsl_1 = 0.5 * (prsi_1[:-1] + prsi_1[1:])
    delp_1 = prsi_1[:-1] - prsi_1[1:]
    phil_1 = np.linspace(150.0, 260000.0, km, dtype=np.float32)
    z_km = phil_1 / 9810.0

    t_wet = (303.0 - 7.8 * z_km).clip(195.0, 310.0).astype(np.float32)
    q_wet = (0.021 * np.exp(-z_km / 2.8)).clip(1e-6, 0.025).astype(np.float32)
    t_dry = (265.0 - 3.0 * z_km).clip(200.0, 290.0).astype(np.float32)
    q_dry = (0.0005 * np.exp(-z_km / 2.0)).clip(1e-7, 0.002).astype(np.float32)

    if mode == "zero":
        wet_cols = set()
    elif mode == "one":
        wet_cols = {64}
    elif mode == "31":
        wet_cols = set(range(31))
    elif mode == "32":
        wet_cols = set(range(32))
    elif mode == "33":
        wet_cols = set(range(33))
    elif mode in ("mixed", "truncated_top", "truncated_top_70"):
        wet_cols = set(range(0, nc, 3))
    else:
        wet_cols = set(range(nc))

    t1_h = np.empty((km, nc), dtype=np.float32)
    q1_h = np.empty((km, nc), dtype=np.float32)
    dot_h = np.full((km, nc), 0.0, dtype=np.float32)
    for c in range(nc):
        if c in wet_cols:
            t1_h[:, c] = t_wet + rng.uniform(-0.2, 0.2, km).astype(np.float32)
            q1_h[:, c] = q_wet * rng.uniform(0.95, 1.02, km).astype(np.float32)
            dot_h[:, c] = -0.5
        else:
            t1_h[:, c] = t_dry
            q1_h[:, c] = q_dry
            dot_h[:, c] = 0.2

    # Generate ONE identical wind state so dense and compact receive bit-identical inputs!
    u1_h = rng.uniform(-10.0, 10.0, (km, nc)).astype(np.float32)
    v1_h = rng.uniform(-10.0, 10.0, (km, nc)).astype(np.float32)

    samf = fk.SamfGfsF32(km=km, ncol=nc, tile=64)
    assert samf._t16_active is True

    def _clone_arrays(kcnv_init):
        tr = samf.tr
        return dict(
            prslp=cp.asarray(np.broadcast_to(prsl_1[:, None], (km, nc)).copy()),
            delp=cp.asarray(np.broadcast_to(delp_1[:, None], (km, nc)).copy()),
            psp=cp.full(nc, 101325.0, dtype=cp.float32),
            phil=cp.asarray(np.broadcast_to(phil_1[:, None], (km, nc)).copy()),
            t1=cp.asarray(t1_h.copy()),
            q1=cp.asarray(q1_h.copy()),
            q=cp.asarray(q1_h.copy()),
            u1=cp.asarray(u1_h.copy()),
            v1=cp.asarray(v1_h.copy()),
            dot=cp.asarray(dot_h.copy()),
            hpbl=cp.full(nc, 900.0, dtype=cp.float32),
            garea=cp.full(nc, 3.6e9, dtype=cp.float32),
            islimsk=cp.asarray((np.arange(nc) % 2).astype(np.int32)),
            kcnv=cp.asarray(kcnv_init, dtype=cp.int32),
            clw=cp.zeros((tr.nn, km, nc), dtype=cp.float32),
            qtr=cp.zeros((tr.nn, km, nc), dtype=cp.float32),
            fscav=cp.zeros(1, dtype=cp.float32),
            ten_t=cp.full((km, nc), 11.0, dtype=cp.float32),
            ten_u=cp.full((km, nc), 12.0, dtype=cp.float32),
            ten_v=cp.full((km, nc), 13.0, dtype=cp.float32),
            ten_q=cp.full((tr.ntrac, km, nc), 14.0, dtype=cp.float32),
            dqtr=cp.full((tr.nn, km, nc), 15.0, dtype=cp.float32),
            cnvw=cp.full((km, nc), 16.0, dtype=cp.float32),
            cnvc=cp.full((km, nc), 17.0, dtype=cp.float32),
            ud_mf=cp.full((km, nc), 18.0, dtype=cp.float32),
            dd_mf=cp.full((km, nc), 19.0, dtype=cp.float32),
            dt_mf=cp.full((km, nc), 20.0, dtype=cp.float32),
            rn=cp.full(nc, 21.0, dtype=cp.float32),
            kbot=cp.full(nc, 33, dtype=cp.int32),
            ktop=cp.full(nc, 44, dtype=cp.int32),
            cldwrk=cp.full(nc, 22.0, dtype=cp.float32),
            rainevap=cp.full(nc, 23.0, dtype=cp.float32),
            tkeh=cp.full((km + 1, nc), 0.1, dtype=cp.float32),
            tmf=cp.zeros((tr.ntrac, km, nc), dtype=cp.float32),
            prevsq=cp.zeros((km, nc), dtype=cp.float32),
            qmicro=cp.zeros((km, nc), dtype=cp.float32),
            omegain=cp.zeros((km, nc), dtype=cp.float32),
            omegaout=cp.zeros((km, nc), dtype=cp.float32),
            sigmain=cp.zeros((km, nc), dtype=cp.float32),
            sigmaout=cp.zeros((km, nc), dtype=cp.float32),
            qlcn=cp.zeros((km, nc), dtype=cp.float32),
            qicn=cp.zeros((km, nc), dtype=cp.float32),
            w_upi=cp.zeros((km, nc), dtype=cp.float32),
            cf_upi=cp.zeros((km, nc), dtype=cp.float32),
            cnv_mfd=cp.zeros((km, nc), dtype=cp.float32),
            cnv_dqldt=cp.zeros((km, nc), dtype=cp.float32),
            clcn=cp.zeros((km, nc), dtype=cp.float32),
            cnv_fice=cp.zeros((km, nc), dtype=cp.float32),
            cnv_ndrop=cp.zeros((km, nc), dtype=cp.float32),
            cnv_nice=cp.zeros((km, nc), dtype=cp.float32),
            maxmf=cp.zeros(nc, dtype=cp.float32),
            ca_deep=cp.zeros(nc, dtype=cp.float32),
            ca_shal=cp.zeros(nc, dtype=cp.float32),
            ca_closure=cp.zeros(nc, dtype=cp.float32),
        )

    ext = dict(
        ten_t=(1, km, 1), ten_u=(1, km, 1), ten_v=(1, km, 1),
        ten_q=(1, km, samf.tr.ntrac), dqtr=(1, km, samf.tr.nn),
        tmf=(1, km, samf.tr.ntrac), qtr=(1, km, samf.tr.nn),
    )

    for deep in (True, False):
        kcnv_init = np.zeros(nc, dtype=np.int32) if deep else ((np.arange(nc) % 5) == 0).astype(np.int32)
        a_dense = _clone_arrays(kcnv_init)
        a_comp = _clone_arrays(kcnv_init)
        scal = samf._scalars(deep, 360.0, False, False)

        monkeypatch.setattr(t16, "_samf_can_compact_from_scal", lambda sc_d, d, **kw: False)
        t16.launch_samf_t16(samf, deep=deep, arrays=a_dense, scal=scal, extents=ext)

        monkeypatch.undo()
        monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
        t16.launch_samf_t16(samf, deep=deep, arrays=a_comp, scal=scal, extents=ext)

        n_act = int(samf._t16_nactive.get()[0])
        assert 0 <= n_act <= nc
        if mode == "zero":
            assert n_act == 0
        elif mode in ("one", "31", "32", "33", "all"):
            if deep:
                assert n_act == len(wet_cols)
            else:
                expected_shal = sum(1 for c in wet_cols if kcnv_init[c] != 1)
                assert n_act == expected_shal

        check_keys = [
            "ten_t", "ten_u", "ten_v", "ten_q", "dqtr",
            "cnvw", "cnvc", "ud_mf", "dt_mf", "rn", "kbot", "ktop", "kcnv",
        ]
        if deep:
            check_keys += ["dd_mf", "cldwrk", "rainevap"]
        for k in check_keys:
            assert _u32_diffs(a_comp[k], a_dense[k]) == 0, f"SAMF deep={deep} mode={mode} mismatch in {k}"

        if not deep:
            mask_deep = cp.asarray(kcnv_init == 1)
            if int(cp.count_nonzero(mask_deep)) > 0:
                assert bool(cp.all(a_comp["kbot"][mask_deep] == 33))
                assert bool(cp.all(a_comp["ktop"][mask_deep] == 44))
                assert bool(cp.all(a_comp["cnvw"][:, mask_deep] == 16.0))
                assert bool(cp.all(a_comp["ten_t"][:, mask_deep] == 0.0))
                assert bool(cp.all(a_comp["rn"][mask_deep] == 0.0))


@pytest.mark.gpu
def test_gpu_satmedmf_t16_highwater_parity_and_graph_replay(monkeypatch):
    import cupy as cp
    from woof.core import gfs_v17_fast_kernels as fk

    nc, km, ntrac, ntke = 129, 55, 10, 9
    rng = np.random.default_rng(1234)
    prsi_1 = np.linspace(101325.0, 500.0, km + 1, dtype=np.float32)
    prsl_1 = 0.5 * (prsi_1[:-1] + prsi_1[1:])
    prslk_1 = (prsl_1 / 100000.0) ** (287.05 / 1004.6)
    phii_1 = np.linspace(0.0, 320000.0, km + 1, dtype=np.float32)
    phil_1 = 0.5 * (phii_1[:-1] + phii_1[1:])

    u_h = rng.uniform(-15.0, 15.0, (km, nc)).astype(np.float32)
    v_h = rng.uniform(-15.0, 15.0, (km, nc)).astype(np.float32)
    rb_h = rng.uniform(-0.5, 0.5, nc).astype(np.float32)
    q1_h = np.zeros((ntrac, km, nc), dtype=np.float32)
    q1_h[0] = (0.015 * np.exp(-phil_1[:, None] / 25000.0)).astype(np.float32)
    q1_h[1] = 1e-5
    q1_h[ntke - 1] = 0.25

    def _clone_pool():
        # Production pool shapes: dkt/dku are (km, nc) (fixes P0-3!)
        return {
            "x_wind": cp.asarray(u_h.copy()),
            "y_wind": cp.asarray(v_h.copy()),
            "air_temperature": cp.asarray(np.broadcast_to((295.0 - 0.006 * phil_1 / 9.81).clip(195, 310)[:, None], (km, nc)).copy()),
            "vertically_diffused_tracer_concentration": cp.asarray(q1_h.copy()),
            "tendency_of_air_temperature_due_to_shortwave_heating_on_radiation_timestep": cp.full((km, nc), 1e-5, dtype=cp.float32),
            "tendency_of_air_temperature_due_to_longwave_heating_on_radiation_timestep": cp.full((km, nc), -2e-5, dtype=cp.float32),
            "air_pressure_at_interface": cp.asarray(np.broadcast_to(prsi_1[:, None], (km + 1, nc)).copy()),
            "air_pressure": cp.asarray(np.broadcast_to(prsl_1[:, None], (km, nc)).copy()),
            "dimensionless_exner_function": cp.asarray(np.broadcast_to(prslk_1[:, None], (km, nc)).copy()),
            "geopotential_at_interface": cp.asarray(np.broadcast_to(phii_1[:, None], (km + 1, nc)).copy()),
            "geopotential": cp.asarray(np.broadcast_to(phil_1[:, None], (km, nc)).copy()),
            "surface_dimensionless_exner_function": cp.full(nc, 1.0, dtype=cp.float32),
            "bulk_richardson_number_at_lowest_model_level": cp.asarray(rb_h.copy()),
            "surface_roughness_length": cp.full(nc, 0.05, dtype=cp.float32),
            "surface_skin_temperature": cp.full(nc, 298.0, dtype=cp.float32),
            "kinematic_surface_upward_sensible_heat_flux_reduced_by_surface_roughness_and_vegetation": cp.full(nc, 0.08, dtype=cp.float32),
            "surface_upward_specific_humidity_flux": cp.full(nc, 5e-5, dtype=cp.float32),
            "surface_wind_stress": cp.full(nc, 0.12, dtype=cp.float32),
            "wind_speed_at_lowest_model_layer": cp.full(nc, 6.0, dtype=cp.float32),
            "x_wind_at_10m": cp.full(nc, 4.0, dtype=cp.float32),
            "y_wind_at_10m": cp.full(nc, 3.0, dtype=cp.float32),
            "Monin_Obukhov_similarity_function_for_momentum": cp.full(nc, 0.002, dtype=cp.float32),
            "Monin_Obukhov_similarity_function_for_heat": cp.full(nc, 0.002, dtype=cp.float32),
            "zenith_angle_temporal_adjustment_factor_for_shortwave_fluxes": cp.full(nc, 0.5, dtype=cp.float32),
            "cell_area": cp.full(nc, 3.6e9, dtype=cp.float32),
            "function_of_surface_roughness_length_and_green_vegetation_fraction": cp.full(nc, 0.1, dtype=cp.float32),
            "bounded_vegetation_area_fraction": cp.full(nc, 0.5, dtype=cp.float32),
            "tendency_of_x_wind": cp.zeros((km, nc), dtype=cp.float32),
            "tendency_of_y_wind": cp.zeros((km, nc), dtype=cp.float32),
            "tendency_of_air_temperature": cp.zeros((km, nc), dtype=cp.float32),
            "tendency_of_vertically_diffused_tracer_concentration": cp.zeros((ntrac, km, nc), dtype=cp.float32),
            "atmosphere_boundary_layer_thickness": cp.zeros(nc, dtype=cp.float32),
            "vertical_index_at_top_of_atmosphere_boundary_layer": cp.zeros(nc, dtype=cp.int32),
            "atmosphere_heat_diffusivity": cp.zeros((km, nc), dtype=cp.float32),
            "atmosphere_momentum_diffusivity": cp.zeros((km, nc), dtype=cp.float32),
            "instantaneous_surface_x_momentum_flux": cp.zeros(nc, dtype=cp.float32),
            "instantaneous_surface_y_momentum_flux": cp.zeros(nc, dtype=cp.float32),
            "instantaneous_surface_upward_sensible_heat_flux": cp.zeros(nc, dtype=cp.float32),
            "instantaneous_surface_upward_latent_heat_flux": cp.zeros(nc, dtype=cp.float32),
            "vertical_turbulent_kinetic_energy_at_interface": cp.zeros((km + 1, nc), dtype=cp.float32),
        }

    # 1. Incumbent df32 reference (GPUWM_FWD_SPEED OFF)
    monkeypatch.setenv("GPUWM_FWD_SPEED", "0")
    pbl_ref = fk.SatmedmfGfsF32(ncol=nc, km=km, ntrac=ntrac, nthr=128)
    assert pbl_ref._t16_active is False
    f_ref = _clone_pool()
    f_ref["tendency_of_vertically_diffused_tracer_concentration"][ntke - 1] = 1e-4
    pbl_ref.run_pool(f_ref, dt_phys=360.0, ntke=ntke)

    # 2. fast pure-FP32 zero-copy eager run + highwater verification
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    pbl = fk.SatmedmfGfsF32(ncol=nc, km=km, ntrac=ntrac, nthr=128)
    assert pbl._t16_active is True
    f_eager = _clone_pool()
    f_eager["tendency_of_vertically_diffused_tracer_concentration"][ntke - 1] = 1e-4
    t16.launch_satmedmf_t16(pbl, f_eager, dt_phys=360.0, ntke=ntke, record_highwater=True)
    hw = int(pbl._t16_hw_dev.get()[0])
    assert 0 < hw <= pbl.capacity, f"SMWorkspace highwater {hw} exceeded capacity {pbl.capacity}"

    out_keys = (
        "tendency_of_x_wind", "tendency_of_y_wind", "tendency_of_air_temperature",
        "tendency_of_vertically_diffused_tracer_concentration",
        "atmosphere_boundary_layer_thickness", "vertical_index_at_top_of_atmosphere_boundary_layer",
        "atmosphere_heat_diffusivity", "atmosphere_momentum_diffusivity",
        "instantaneous_surface_x_momentum_flux", "instantaneous_surface_y_momentum_flux",
        "instantaneous_surface_upward_sensible_heat_flux", "instantaneous_surface_upward_latent_heat_flux",
        "vertical_turbulent_kinetic_energy_at_interface",
    )
    for k in out_keys:
        assert bool(cp.all(cp.isfinite(f_eager[k]))), f"Non-finite in {k}"
    # Passive all-zero tracers (indices 2..7 and 9) must stay identically 0
    for tr_idx in (2, 3, 4, 5, 6, 7, 9):
        assert float(cp.max(cp.abs(f_eager["tendency_of_vertically_diffused_tracer_concentration"][tr_idx]))) == 0.0

    # Tight numerical agreement vs incumbent df32 across ALL 13 outputs on identical inputs
    tol_map = {
        "tendency_of_x_wind": 5e-4,
        "tendency_of_y_wind": 5e-4,
        "tendency_of_air_temperature": 5e-5,
        "tendency_of_vertically_diffused_tracer_concentration": 5e-5,
        "atmosphere_boundary_layer_thickness": 1.0,
        "vertical_index_at_top_of_atmosphere_boundary_layer": 1,
        "atmosphere_heat_diffusivity": 0.5,
        "atmosphere_momentum_diffusivity": 0.5,
        "instantaneous_surface_x_momentum_flux": 5e-4,
        "instantaneous_surface_y_momentum_flux": 5e-4,
        "instantaneous_surface_upward_sensible_heat_flux": 5e-2,
        "instantaneous_surface_upward_latent_heat_flux": 5e-2,
        "vertical_turbulent_kinetic_energy_at_interface": 5e-4,
    }
    for k, tol in tol_map.items():
        diff_max = float(cp.max(cp.abs(f_eager[k].astype(cp.float64) - f_ref[k].astype(cp.float64))))
        assert diff_max <= tol, f"SATMEDMF vs incumbent df32 mismatch in {k}: max_abs={diff_max} > {tol}"

    # 2b. Bitwise invariance of passive-tracer skip (nz_tr_mask ON vs forced-all-active 0xFFFFFFFFu)
    src_orig = t16.build_satmedmf_gfs_pool_f32_fast_source()
    assert "unsigned int nz_tr_mask = 0x7u;" in src_orig
    src_no_skip = src_orig.replace(
        "unsigned int nz_tr_mask = 0x7u;",
        "unsigned int nz_tr_mask = 0xFFFFFFFFu;",
        1,
    )
    assert src_no_skip != src_orig
    mod_ns = cp.RawModule(code=src_no_skip, options=("-std=c++17", "--fmad=true", "-diag-suppress=177,550", "--maxrregcount=128"), backend="nvrtc")
    fn_ns = mod_ns.get_function("satmedmf_gfs_pool_f32_t16")
    f_ns = _clone_pool()
    f_ns["tendency_of_vertically_diffused_tracer_concentration"][ntke - 1] = 1e-4
    orig_fn = pbl._fn
    pbl._fn = fn_ns
    try:
        t16.launch_satmedmf_t16(pbl, f_ns, dt_phys=360.0, ntke=ntke)
    finally:
        pbl._fn = orig_fn
    for k in out_keys:
        assert _u32_diffs(f_eager[k], f_ns[k]) == 0, f"SATMEDMF passive-tracer-skip mismatch in {k}"

    # 3. CUDA Graph capture & replay on IDENTICAL inputs with proper stream-ordering event!
    f_graph = _clone_pool()
    f_graph["tendency_of_vertically_diffused_tracer_concentration"][ntke - 1] = 1e-4
    s = cp.cuda.Stream(non_blocking=True)
    ev_init = cp.cuda.Event()
    ev_init.record(cp.cuda.Stream.null)
    s.wait_event(ev_init)
    with s:
        s.begin_capture()
        t16.launch_satmedmf_t16(pbl, f_graph, dt_phys=360.0, ntke=ntke)
        graph = s.end_capture()
    # Reset outputs on default stream, then order non-blocking stream via event before replay
    for k in out_keys:
        f_graph[k].fill(0)
    f_graph["tendency_of_vertically_diffused_tracer_concentration"][ntke - 1] = 1e-4
    ev_reset = cp.cuda.Event()
    ev_reset.record(cp.cuda.Stream.null)
    s.wait_event(ev_reset)
    with s:
        graph.launch(s)
    s.synchronize()
    for k in out_keys:
        assert _u32_diffs(f_graph[k], f_eager[k]) == 0, f"SATMEDMF Graph vs eager mismatch in {k}"


@pytest.mark.gpu
def test_gpu_samf_prescreen_survivor_ids_match_dense_cut(monkeypatch):
    """Instrument dense deep:1047 and shallow:960 cut cnvflg and assert exact survivor ID equality."""
    import cupy as cp
    from pathlib import Path
    from woof.core import gfs_v17_fast_kernels as fk

    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    nc, km = 256, 55
    rng = np.random.default_rng(20261203)
    prsi_1 = np.linspace(101325.0, 1000.0, km + 1, dtype=np.float32)
    prsl_1 = 0.5 * (prsi_1[:-1] + prsi_1[1:])
    delp_1 = prsi_1[:-1] - prsi_1[1:]
    phil_1 = np.linspace(150.0, 260000.0, km, dtype=np.float32)
    z_km = phil_1 / 9810.0

    # Mix of dry, borderline RH/CIN, and strongly unstable columns
    t1_h = np.empty((km, nc), dtype=np.float32)
    q1_h = np.empty((km, nc), dtype=np.float32)
    dot_h = rng.uniform(-0.6, 0.4, (km, nc)).astype(np.float32)
    for c in range(nc):
        alpha = float(rng.uniform(0.0, 1.0))
        t1_h[:, c] = ((270.0 + 35.0 * alpha) - (3.5 + 4.5 * alpha) * z_km).clip(195.0, 312.0).astype(np.float32)
        q1_h[:, c] = ((0.001 + 0.021 * alpha) * np.exp(-z_km / 2.8)).clip(1e-7, 0.025).astype(np.float32)

    samf = fk.SamfGfsF32(km=km, ncol=nc, tile=128)
    kdir = Path(t16.__file__).resolve().parent / "kernels"

    for deep in (True, False):
        cuh = kdir / ("samf_deep_ccpp.cuh" if deep else "samf_shal_ccpp.cuh")
        js = kdir / ("samf_deep_ccpp.json" if deep else "samf_shal_ccpp.json")
        src, side, _ = t16.build_samf_compact_f32_source(cuh, js, km, samf.tr.nn, len(samf.tr.transported), deep=deep)
        # Instrument dense body right after rhbar < rhcrt cut: store cnvflg into rn[c] and return!
        cut_anchor = "            if ((rhbar[0] < rhcrt)) {\n                cnvflg[ct] = false;\n            }"
        idx_first = src.index(cut_anchor)
        src_inst = (
            src[: idx_first + len(cut_anchor)]
            + "\n            rn[c] = cnvflg[ct] ? 1.0f : 0.0f; return;"
            + src[idx_first + len(cut_anchor) :]
        )
        mod_inst = cp.RawModule(code=src_inst, options=("-std=c++17", "--fmad=true", "-diag-suppress=177,550,20012"), backend="nvrtc")
        k_inst = mod_inst.get_function(side["kernel"])

        kcnv_init = np.zeros(nc, dtype=np.int32) if deep else ((np.arange(nc) % 4) == 0).astype(np.int32)
        tr = samf.tr
        arr = dict(
            prslp=cp.asarray(np.broadcast_to(prsl_1[:, None], (km, nc)).copy()),
            delp=cp.asarray(np.broadcast_to(delp_1[:, None], (km, nc)).copy()),
            psp=cp.full(nc, 101325.0, dtype=cp.float32),
            phil=cp.asarray(np.broadcast_to(phil_1[:, None], (km, nc)).copy()),
            t1=cp.asarray(t1_h), q1=cp.asarray(q1_h), q=cp.asarray(q1_h),
            u1=cp.zeros((km, nc), cp.float32), v1=cp.zeros((km, nc), cp.float32),
            dot=cp.asarray(dot_h), hpbl=cp.full(nc, 900.0, dtype=cp.float32),
            garea=cp.full(nc, 3.6e9, dtype=cp.float32),
            islimsk=cp.asarray((np.arange(nc) % 2).astype(np.int32)),
            kcnv=cp.asarray(kcnv_init, dtype=cp.int32),
            clw=cp.zeros((tr.nn, km, nc), cp.float32), qtr=cp.zeros((tr.nn, km, nc), cp.float32),
            fscav=cp.zeros(1, cp.float32),
            ten_t=cp.zeros((km, nc), cp.float32), ten_u=cp.zeros((km, nc), cp.float32),
            ten_v=cp.zeros((km, nc), cp.float32), ten_q=cp.zeros((tr.ntrac, km, nc), cp.float32),
            dqtr=cp.zeros((tr.nn, km, nc), cp.float32), cnvw=cp.zeros((km, nc), cp.float32),
            cnvc=cp.zeros((km, nc), cp.float32), ud_mf=cp.zeros((km, nc), cp.float32),
            dd_mf=cp.zeros((km, nc), cp.float32), dt_mf=cp.zeros((km, nc), cp.float32),
            rn=cp.full(nc, -1.0, cp.float32), kbot=cp.zeros(nc, cp.int32), ktop=cp.zeros(nc, cp.int32),
            cldwrk=cp.zeros(nc, cp.float32), rainevap=cp.zeros(nc, cp.float32),
            tkeh=cp.full((km + 1, nc), 0.1, cp.float32), tmf=cp.zeros((tr.ntrac, km, nc), cp.float32),
            prevsq=cp.zeros((km, nc), cp.float32), qmicro=cp.zeros((km, nc), cp.float32),
            omegain=cp.zeros((km, nc), cp.float32), omegaout=cp.zeros((km, nc), cp.float32),
            sigmain=cp.zeros((km, nc), cp.float32), sigmaout=cp.zeros((km, nc), cp.float32),
            qlcn=cp.zeros((km, nc), cp.float32), qicn=cp.zeros((km, nc), cp.float32),
            w_upi=cp.zeros((km, nc), cp.float32), cf_upi=cp.zeros((km, nc), cp.float32),
            cnv_mfd=cp.zeros((km, nc), cp.float32), cnv_dqldt=cp.zeros((km, nc), cp.float32),
            clcn=cp.zeros((km, nc), cp.float32), cnv_fice=cp.zeros((km, nc), cp.float32),
            cnv_ndrop=cp.zeros((km, nc), cp.float32), cnv_nice=cp.zeros((km, nc), cp.float32),
            maxmf=cp.zeros(nc, cp.float32), ca_deep=cp.zeros(nc, cp.float32),
            ca_shal=cp.zeros(nc, cp.float32), ca_closure=cp.zeros(nc, cp.float32),
        )
        ext = dict(
            ten_t=(1, km, 1), ten_u=(1, km, 1), ten_v=(1, km, 1),
            ten_q=(1, km, tr.ntrac), dqtr=(1, km, tr.nn),
            tmf=(1, km, tr.ntrac), qtr=(1, km, tr.nn),
        )
        scal = samf._scalars(deep, 360.0, False, False)
        ws = samf._arena.ensure(samf._ws_bytes)

        # Run instrumented dense cut
        args_d = []
        for p in side["params"]:
            n = p["name"]
            if p["array"]:
                args_d.append(arr[n])
            elif "extent_of" in p:
                args_d.append(np.int32(ext.get(p["extent_of"], [None, km, None])[p["dim"] - 1]))
            elif p["ctype"] == "double":
                args_d.append(np.float32(scal[n]))
            else:
                args_d.append({"int": np.int32, "float": np.float32, "bool": np.bool_}[p["ctype"]](scal[n]))
        for col0 in range(0, nc, samf.nt):
            nt_this = min(samf.nt, ((nc - col0 + 31) // 32) * 32)
            k_inst(((nt_this + 127) // 128,), (128,),
                   tuple(args_d) + (samf.fpvs, np.int32(nc), np.int32(col0), np.int32(nc), np.int32(nt_this), ws))
        dense_ids = set(np.flatnonzero(arr["rn"].get() == 1.0).tolist())

        # Run fast prescreen
        samf._t16_kreset((1,), (1,), (samf._t16_nactive,))
        ps_nthr = samf._t16_ps_nthr
        if deep:
            samf._t16_kscreen_deep(((ps_nthr + 127) // 128,), (128,), (
                np.int32(nc), np.int32(km), np.int32(ps_nthr),
                np.float32(scal["cliq"]), np.float32(scal["cp"]), np.float32(scal["cvap"]),
                np.float32(scal["eps"]), np.float32(scal["epsm1"]), np.float32(scal["grav"]),
                np.float32(scal["hvap"]), np.float32(scal["rv"]), np.float32(scal["t0c"]),
                arr["prslp"], arr["psp"], arr["phil"], arr["t1"], arr["q1"],
                arr["dot"], arr["hpbl"], arr["islimsk"], samf.fpvs,
                ws, samf._t16_active_idx, samf._t16_nactive,
            ))
        else:
            samf._t16_kscreen_shal(((ps_nthr + 127) // 128,), (128,), (
                np.int32(nc), np.int32(km), np.int32(ps_nthr),
                np.float32(scal["cliq"]), np.float32(scal["cp"]), np.float32(scal["cvap"]),
                np.float32(scal["eps"]), np.float32(scal["epsm1"]), np.float32(scal["grav"]),
                np.float32(scal["hvap"]), np.float32(scal["rv"]), np.float32(scal["t0c"]),
                arr["prslp"], arr["psp"], arr["phil"], arr["t1"], arr["q1"],
                arr["dot"], arr["hpbl"], arr["islimsk"], arr["kcnv"], samf.fpvs,
                ws, samf._t16_active_idx, samf._t16_nactive,
            ))
        n_act = int(samf._t16_nactive.get()[0])
        ps_ids = set(samf._t16_active_idx[:n_act].get().tolist())
        assert len(dense_ids) > 10, f"expected nontrivial active set, got {len(dense_ids)}"
        assert ps_ids == dense_ids, (
            f"SAMF deep={deep} prescreen survivor ID mismatch: "
            f"fn={sorted(dense_ids - ps_ids)[:10]}, fp={sorted(ps_ids - dense_ids)[:10]}"
        )
