"""CPU unit tests for GFS v17 fast physics v2 (zero-sync dcyc, fused kernels, CUDA Graph)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.core import gfs_surface_f32 as sf
from woof.core import gfs_v17_fast_graph as fg
from woof.core import gfs_v17_fast_kernels as fk
from woof.core import gfs_v17_pool_f32 as pool

_ALL_ENVS = (
    "GPUWM_FWD_SPEED",
    "WOOF_GFS_V17_FP32_POOL",
    "WOOF_GFS_V17_FAST_FORWARD",
    "WOOF_GFS_V17_CUDA_GRAPH",
    "WOOF_FAST_ARENA_CAP_MIB",
    "WOOF_FAST_ARENA_RELEASE_EVERY_STEP",
    "WOOF_SATMEDMF_MAXRREG",
)


def _clear(monkeypatch):
    for k in _ALL_ENVS:
        monkeypatch.delenv(k, raising=False)


# ---------------------------------------------------------------------------
# 1. Switch & guard contracts (OFF bypass, strict refusal, arena policy)
# ---------------------------------------------------------------------------
def test_cuda_graph_switch_respects_fast_fwd_strict_and_optout(monkeypatch):
    _clear(monkeypatch)
    assert fg.cuda_graph_enabled(False, "fast") is False
    assert fg.cuda_graph_enabled(True, "strict") is False
    assert fg.cuda_graph_enabled(True, "fast") is False  # opt-in default=0 (the measured ring-slot copy cost)
    for off in ("0", "false", "no", "off", "FALSE"):
        monkeypatch.setenv("WOOF_GFS_V17_CUDA_GRAPH", off)
        assert fg.cuda_graph_enabled(True, "fast") is False
    monkeypatch.setenv("WOOF_GFS_V17_CUDA_GRAPH", "1")
    assert fg.cuda_graph_enabled(True, "fast") is True
    assert fg.cuda_graph_enabled(False, "fast") is False
    assert fg.cuda_graph_enabled(True, "strict") is False


def test_persistent_arena_cap_and_release_policy(monkeypatch):
    _clear(monkeypatch)
    # OFF mode: no cap, no release
    assert pool._persistent_fast_arena_cap_bytes(False, 655361, 55) is None
    assert pool._should_release_fast_arena_after_step(False, 655361, 55) is False

    # 60 km & 30 km L55: no cap needed, no per-step release
    assert pool._persistent_fast_arena_cap_bytes(True, 163842, 55) is None
    assert pool._persistent_fast_arena_cap_bytes(True, 327681, 55) is None
    assert pool._should_release_fast_arena_after_step(True, 163842, 55) is False
    assert pool._should_release_fast_arena_after_step(True, 327681, 55) is False

    # 15 km 4-rank L55 (>20M cell-levels): a capped persistent arena, NO per-step thrashing.  The cap is a
    # quarter of the card's free memory, 64 MiB aligned, between 2,048 and 6,144 MiB; with no card to ask,
    # 2,048 MiB.  The card's answer is stood in for, so the test reads the rule on any host (on a 5090 with
    # 30 GB free it asserted 2,048 MiB against the rule's 6,144).
    import sys, types
    gib = 1024 ** 3

    def card(free_bytes):
        runtime = types.SimpleNamespace(memGetInfo=lambda: (free_bytes, 32 * gib))
        monkeypatch.setitem(sys.modules, "cupy", types.SimpleNamespace(cuda=types.SimpleNamespace(runtime=runtime)))

    card(4 * gib)
    assert pool._persistent_fast_arena_cap_bytes(True, 655361, 55) == 2048 * 1024 * 1024
    card(12 * gib)
    assert pool._persistent_fast_arena_cap_bytes(True, 655361, 55) == 3072 * 1024 * 1024
    card(30 * gib)
    assert pool._persistent_fast_arena_cap_bytes(True, 655361, 55) == 6144 * 1024 * 1024
    monkeypatch.delitem(sys.modules, "cupy")
    monkeypatch.setitem(sys.modules, "cupy", None)          # no CuPy: the import fails, the floor holds
    assert pool._persistent_fast_arena_cap_bytes(True, 655361, 55) == 2048 * 1024 * 1024
    assert pool._should_release_fast_arena_after_step(True, 655361, 55) is False

    # L127 still releases after step
    assert pool._should_release_fast_arena_after_step(True, 163842, 127) is True

    # Explicit overrides work cleanly
    monkeypatch.setenv("WOOF_FAST_ARENA_CAP_MIB", "4096")
    assert pool._persistent_fast_arena_cap_bytes(True, 655361, 55) == 4096 * 1024 * 1024
    monkeypatch.setenv("WOOF_FAST_ARENA_RELEASE_EVERY_STEP", "1")
    assert pool._should_release_fast_arena_after_step(True, 655361, 55) is True
    assert pool._should_release_fast_arena_after_step(True, 163842, 55) is False


def test_l127_arena_is_kept_across_steps_only_with_headroom(monkeypatch):
    """At more than 64 levels the fast arena is kept after a step when the card, with it held, still has free
    at least the arena's own size and an eighth of the card (1 GiB at least); otherwise it is released every
    step as since 3.0.9. Measured on one 96 GB card at 60 km L127, 3 h: kept 9.995 s a forecast hour against
    10.64 released, all 8 output files the same bytes (ENGINE-HEX-0708 next-release/l127-pool/RESULT.md)."""
    _clear(monkeypatch)
    gib = 1024 ** 3
    # The headroom rule alone: the arena's size, an eighth of the card, 1 GiB, whichever is largest.
    assert pool._l127_arena_fits(8 * gib, 12 * gib, 96 * gib) is True        # 12 GiB = 96 / 8
    assert pool._l127_arena_fits(8 * gib, 12 * gib - 1, 96 * gib) is False
    assert pool._l127_arena_fits(16 * gib, 15 * gib, 96 * gib) is False      # the arena itself is bigger
    assert pool._l127_arena_fits(16 * gib, 16 * gib, 96 * gib) is True
    assert pool._l127_arena_fits(0, 4 * gib, 32 * gib) is True               # 4 GiB = 32 / 8
    assert pool._l127_arena_fits(0, gib - 1, 4 * gib) is False               # the 1 GiB floor
    assert pool._l127_arena_fits(0, gib, 4 * gib) is True

    room = {"free": 40 * gib, "total": 96 * gib}
    asked = []

    def headroom():
        asked.append(1)
        if room["free"] is None:
            raise RuntimeError("no card")
        return room["free"], room["total"]

    monkeypatch.setattr(pool, "_device_headroom_bytes", headroom)
    # 55 levels: never released after a step, and the card is not asked.
    assert pool._should_release_fast_arena_after_step(True, 163842, 55, arena_bytes=8 * gib) is False
    assert pool._should_release_fast_arena_after_step(True, 655361, 55, arena_bytes=8 * gib) is False
    assert asked == []
    # 127 levels with room: kept. Without room: released. No card to ask: released, as in 3.0.9.
    assert pool._should_release_fast_arena_after_step(True, 163842, 127, arena_bytes=8 * gib) is False
    room["free"] = 11 * gib
    assert pool._should_release_fast_arena_after_step(True, 163842, 127, arena_bytes=8 * gib) is True
    room["free"] = None
    assert pool._should_release_fast_arena_after_step(True, 163842, 127, arena_bytes=8 * gib) is True
    # Not the fast route: nothing to release.
    room["free"] = 40 * gib
    assert pool._should_release_fast_arena_after_step(False, 163842, 127, arena_bytes=8 * gib) is False
    # WOOF_FAST_ARENA_RELEASE_EVERY_STEP=1 releases on 127 levels whatever the room.
    monkeypatch.setenv("WOOF_FAST_ARENA_RELEASE_EVERY_STEP", "1")
    assert pool._should_release_fast_arena_after_step(True, 163842, 127, arena_bytes=8 * gib) is True


def test_device_headroom_counts_the_pool_free_blocks(monkeypatch):
    """The headroom is the driver's free memory plus the CuPy pool's cached free blocks (both usable by the
    next allocation), out of the card's total."""
    import types
    gib = 1024 ** 3
    runtime = types.SimpleNamespace(memGetInfo=lambda: (10 * gib, 32 * gib))
    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(runtime=runtime),
                                 get_default_memory_pool=lambda: types.SimpleNamespace(free_bytes=lambda: 3 * gib))
    monkeypatch.setitem(sys.modules, "cupy", fake)
    assert pool._device_headroom_bytes() == (13 * gib, 32 * gib)


# ---------------------------------------------------------------------------
# 2. P0 ABI fix & generated CUDA source invariants (CPU, zero GPU required)
# ---------------------------------------------------------------------------
def test_surface_f32_generic_post_abi_fixed_and_box_entry_present():
    src_leg = sf._build_surface_f32_source(fast_fwd=False)
    assert "double dtf" not in src_leg, "gfs_generic_post_f32 ABI defect regressed: double dtf present!"
    assert "float dtf, float h0facu, float h0facs" in src_leg
    assert "gfs_composites_pre_box_f32" not in src_leg
    assert "GfsStepParamsF32" not in src_leg

    src_fast = sf._build_surface_f32_source(fast_fwd=True)
    assert "double dtf" not in src_fast
    assert "float dtf, float h0facu, float h0facs" in src_fast
    assert "gfs_composites_pre_box_f32" in src_fast
    assert "params->kdt" in src_fast


def test_nsst_f32_direct_and_box_entries_present():
    src_leg = sf._build_nsst_f32_source(fast_fwd=False)
    assert "gfs_nsst_pass_ptr_f32" in src_leg
    assert "gfs_nsst_pass_box_f32" not in src_leg
    assert "GfsStepParamsF32" not in src_leg

    src_fast = sf._build_nsst_f32_source(fast_fwd=True)
    assert "nsst_point_fl" in src_fast
    assert "gfs_nsst_pass_direct_f32" in src_fast
    assert "gfs_nsst_pass_box_f32" in src_fast
    # CCPP metadata maps NSST timestep to timestep_for_dynamics (dt_dyn), NOT dt_phys!
    assert "params->dt_dyn" in src_fast and "params->dt_phys" not in src_fast
    assert "params->solhr" in src_fast and "params->kdt" in src_fast


def test_dcyc_pool_f32_zero_sync_and_exact_zero_clear():
    src = fk._build_dcyc_pool_f32_source()
    assert "gfs_dcyc2t3_pool_f32" in src
    assert "gfs_dcyc2t3_pool_box_f32" in src
    assert "p.adjulw_lnd[i] = 0.0f;" in src
    assert "p.adjulw_ice[i] = 0.0f;" in src
    assert "p.adjulw_wat[i] = 0.0f;" in src
    assert "p.dtdt_acc[idx] += tt;" in src
    assert len(fk._DCYC_POOL_FIELD_ORDER) == 47
    # Ensure Dcyc2t3PoolF32 has zero AST calls to synchronize/asnumpy
    import ast
    fk_tree = ast.parse(Path(fk.__file__).read_text(encoding="utf-8"))
    dcyc_cls = next(n for n in fk_tree.body if isinstance(n, ast.ClassDef) and n.name == "Dcyc2t3PoolF32")
    called_attrs = {
        node.func.attr
        for node in ast.walk(dcyc_cls)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "synchronize" not in called_attrs
    assert "asnumpy" not in called_attrs


def test_ugwp_fast25_and_pbl_gwd_bypass_sources():
    src = fk._ugwp_fast_source()
    assert "gfs_ugwpv1_ngw_fast25(" in src
    assert "float _flux[4][25];" in src
    # P1.7: separately rounded __fmul_rn height conversions for 0-ULP FP32 parity with gfs_ugwp_zmet_f32
    assert "__fmul_rn(C(phil_in, ksrc), k_.rgrav)" in src
    assert "__fmul_rn(C(phii_in, jk + 1), k_.rgrav) - __fmul_rn(C(phii_in, jk), k_.rgrav)" in src
    assert "gfs_ugwp_combine_and_post_v2_f32" in fk._UGWP_FUSED_POST_SRC
    assert "ten_q_pbl" in fk._UGWP_FUSED_POST_SRC
    assert "gfs_pbl_post_fused_v2_f32" in fk._FUSED_INTER_SRC
    assert "gfs_interstitial_1_fused_f32" in fk._FUSED_INTER_SRC
    assert "gfs_reset_extra_ptrs_f32" in fk._FUSED_INTER_SRC
    assert "gfs_sfc_batch_gather_f32" in fk._FUSED_INTER_SRC
    assert "gfs_sfc_batch_scatter_f32" in fk._FUSED_INTER_SRC
    assert "gfs_surface_generic_post_land_fused_f32" in fk._FUSED_INTER_SRC


def test_photochem_samf_noahmp_mppost_v2_sources():
    p_src = fk._build_photochem_fused_f32_source()
    assert "gfs_photochem_precompute_lat_f32" in p_src
    assert "gfs_photochem_apply_f32" in p_src
    assert "gfs_photochem_apply_box_f32" in p_src

    sp_src = fk._samf_to_pure_f32((fk._KDIR / "samf_post.cu").read_text(encoding="utf-8"))
    assert "samf_cnv_post_fused_f32" in sp_src
    assert "samf_cnvc90_box_f32" in sp_src

    nmp_src = fk._build_noahmp_compact_f32_source()
    assert "nmp_prep_step_f32" in nmp_src
    assert "nmp_prep_step_box_f32" in nmp_src
    assert "off_delt" in nmp_src and "params->dt_dyn" in nmp_src

    # P0.2 / P0.3 / P0.4: stock MP post & hourly formulas in pure FP32
    mp_src = fk._MP_POST_F32_SRC
    assert "gfs_mp_post_and_hourly_f32" in mp_src
    assert "PQ0 = 379.90516f" in mp_src
    assert "-0.068283f / gt0_0_i" in mp_src
    assert "(3.6e6f / dtp) * rain_i" in mp_src
    assert "float rnp = frain * rain1;" in mp_src
    assert "1.0f / (dtp * 0.001f)" in mp_src
    assert "ht > 0 && ht <= levs" in mp_src
    assert "for (int k = levs; k >= 1; --k)" in mp_src
    assert "fmaxf(-20.0f, 10.0f * log10f(ze_mp + ze_conv))" in mp_src
    assert "0.1395f * powf(frampr, -0.541f)" in mp_src

    # P1.10: legacy FP32-pool-only host kernels stay separate from graph boxed entries
    h_leg = pool._build_host_kernels_src(fast_fwd=False)
    assert "gfs_atm_pack_f32" in h_leg
    assert "gfs_atm_pack_box_f32" not in h_leg
    assert "GfsStepParamsF32" not in h_leg
    h_fast = pool._build_host_kernels_src(fast_fwd=True)
    assert "gfs_atm_pack_box_f32" in h_fast
    assert "gfs_tend_unpack_box_f32" in h_fast


def test_samf_backed_full_array_detection():
    # Prefix view of a contiguous (9, 55, 16) array is detected as zero-copy backing.
    full = np.zeros((9, 55, 16), dtype=np.float32)

    class _FakeDevArr:
        def __init__(self, arr, base_obj=None, ptr=0x1000):
            self.shape = arr.shape
            self.dtype = arr.dtype
            self.flags = arr.flags
            self.base = base_obj
            self.data = SimpleNamespace(ptr=ptr)

    dev_full = _FakeDevArr(full, base_obj=None, ptr=0x2000)
    dev_view = _FakeDevArr(full[:4], base_obj=dev_full, ptr=0x2000)
    assert fk.SamfGfsF32._backed_full_array(dev_view, 9, 55, 16) is dev_full
    # Different pointer or wrong row count returns None (safe fallback)
    dev_bad_ptr = _FakeDevArr(full[:4], base_obj=dev_full, ptr=0x2100)
    assert fk.SamfGfsF32._backed_full_array(dev_bad_ptr, 9, 55, 16) is None
    assert fk.SamfGfsF32._backed_full_array(dev_view, 10, 55, 16) is None


# ---------------------------------------------------------------------------
# 3. GfsStepParamsF32 layout & CUDA Graph runner contract
# ---------------------------------------------------------------------------
def test_step_params_dtype_layout_and_pack():
    assert fg.STEP_PARAMS_DTYPE.itemsize == 280
    assert fg.STEP_PARAMS_OFFSETS["atm_ptrs"] == 0
    assert fg.STEP_PARAMS_OFFSETS["dt_phys"] == 152
    assert fg.STEP_PARAMS_OFFSETS["kdt"] == 208
    assert fg.STEP_PARAMS_OFFSETS["date_us"] == 248

    rec = np.zeros(1, dtype=fg.STEP_PARAMS_DTYPE)
    ptrs = [0x10000 + i * 0x100 for i in range(19)]
    date_us = (2024, 5, 21, 0, 18, 30, 0, 0)
    fg.pack_step_params(
        rec,
        atm_ptrs=ptrs,
        dt_phys=180.0,
        dt_dyn=180.0,
        solhr=18.5,
        julian=141.77,
        slag=0.015,
        sdec=0.34,
        cdec=0.94,
        fhswr=3600.0,
        clstp=1100.0,
        oz_n1=5, oz_n2=6, oz_tx1=0.3, oz_tx2=0.7,
        h_n1=5, h_n2=6, h_tx1=0.3, h_tx2=0.7,
        kdt=7, itime=18, first_ts=False, restart=False, do_diag=True,
        date_us=date_us,
    )
    assert list(rec[0]["atm_ptrs"]) == ptrs
    assert np.isclose(rec[0]["rdt"], np.float32(1.0 / 180.0))
    assert int(rec[0]["kdt"]) == 7
    assert int(rec[0]["do_diag"]) == 1
    assert tuple(int(x) for x in rec[0]["date_us"]) == date_us

    with pytest.raises(ValueError, match="19 atm_ptrs"):
        fg.pack_step_params(
            rec, atm_ptrs=[0] * 18, dt_phys=180.0, dt_dyn=180.0, solhr=0.0, julian=0.0,
            slag=0.0, sdec=0.0, cdec=1.0, fhswr=3600.0, clstp=0.0,
            oz_n1=1, oz_n2=2, oz_tx1=0.5, oz_tx2=0.5, h_n1=1, h_n2=2, h_tx1=0.5, h_tx2=0.5,
            kdt=1, itime=0, first_ts=False, restart=False, do_diag=True, date_us=date_us,
        )


def test_graph_key_sensitivity_and_invalidation():
    base = dict(
        device_id=0, ncol=163842, nlev=55, ntrac=10, dt_phys=180.0, dt_dyn=180.0,
        host_dt=180.0, first_ts=False, restart=False, do_diag=True, plan_generation=0, arena_generation=1,
        arena_ptr=0x5000, sfc_ptr=0x6000, pool_ptrs=(1, 2, 3), out_ptrs=(10, 11),
        n_land=46562, n_ice=7664, mask_generation=0, do_ugwp_v1=True, oz_on=True, h2o_on=True, has_sp_mask=0x3FF,
    )
    k0 = fg.build_phase_one_graph_key(**base)
    assert k0 == fg.build_phase_one_graph_key(**base)
    # Every structural parameter alters the key (including host_dt & mask_generation!)
    mutations = {
        "device_id": 1, "ncol": 327681, "nlev": 127, "ntrac": 11, "dt_phys": 90.0, "dt_dyn": 90.0,
        "host_dt": 90.0, "first_ts": True, "restart": True, "do_diag": False, "plan_generation": 1,
        "arena_generation": 2, "arena_ptr": 0x5100, "sfc_ptr": 0x6100, "pool_ptrs": (1, 2, 99),
        "out_ptrs": (10, 99), "n_land": 46563, "n_ice": 7665, "mask_generation": 1,
        "do_ugwp_v1": False, "oz_on": False, "h2o_on": False, "has_sp_mask": 0x1FF,
    }
    for field, val in mutations.items():
        mut = dict(base)
        mut[field] = val
        assert fg.build_phase_one_graph_key(**mut) != k0, f"Graph key failed to change on {field}"

    runner = fg.GfsPhaseOneGraphRunner()
    assert runner.plan_generation == 0
    assert runner.is_captured is False
    assert runner.available is True
    runner._graph = object()
    runner._graph_key = k0
    runner.invalidate("restore_state")
    assert runner.plan_generation == 1
    assert runner.is_captured is False
    assert runner._graph_key is None
    # P2.2: invalidation history is bounded while total counter grows monotonically
    for idx in range(50):
        runner.invalidate(f"r{idx}")
    assert runner.invalidation_count == 51
    assert len(runner._invalidations) == 32


def test_p0_and_p1_contracts_cpu():
    """Discriminating CPU unit tests for P0.6, P1.1, P1.6, P1.8, and P1.9."""
    from datetime import datetime
    # P0.6: non-midnight UTC start times decode indices [0,1,2,4,5,6] (NOT iso[:5]!)
    for hh, mm in ((0, 0), (6, 15), (12, 0), (18, 30)):
        iso = np.array([2024, 5, 21, 0, hh, mm, 0, 0], dtype=np.int32)
        assert pool._start_time_from_iso(iso) == datetime(2024, 5, 21, hh, mm, 0)

    # P1.1: unequal dt_phys / dt_dyn / host_dt packed independently into GfsStepParamsF32
    rec = np.zeros(1, dtype=fg.STEP_PARAMS_DTYPE)
    fg.pack_step_params(
        rec, atm_ptrs=[0] * 19, dt_phys=100.0, dt_dyn=50.0, host_dt=200.0,
        solhr=12.0, julian=100.0, slag=0.0, sdec=0.0, cdec=1.0, fhswr=3600.0, clstp=0.0,
        oz_n1=1, oz_n2=2, oz_tx1=0.5, oz_tx2=0.5, h_n1=1, h_n2=2, h_tx1=0.5, h_tx2=0.5,
        kdt=3, itime=9, first_ts=False, restart=False, do_diag=True,
        date_us=(2024, 5, 21, 0, 12, 0, 0, 0),
    )
    assert np.isclose(rec[0]["dt_phys"], 100.0)
    assert np.isclose(rec[0]["dt_dyn"], 50.0)
    assert np.isclose(rec[0]["rdt"], np.float32(1.0 / 200.0))

    # P1.6: SAMF fused post guard rejects overlapping or out-of-range tracer indices
    tr_ok = SimpleNamespace(ntrac=10, nn=9, ntcw=2, ntiw=4, transported=(9, 10))
    assert fk.SamfGfsF32._can_use_fused_post(tr_ok) is True
    assert fk.SamfGfsF32._can_use_fused_post(SimpleNamespace(ntrac=10, nn=9, ntcw=2, ntiw=4, transported=(4, 10))) is False
    assert fk.SamfGfsF32._can_use_fused_post(SimpleNamespace(ntrac=10, nn=9, ntcw=2, ntiw=4, transported=(1, 10))) is False
    assert fk.SamfGfsF32._can_use_fused_post(SimpleNamespace(ntrac=10, nn=9, ntcw=2, ntiw=4, transported=(9, 9))) is False
    assert fk.SamfGfsF32._can_use_fused_post(SimpleNamespace(ntrac=10, nn=9, ntcw=2, ntiw=4, transported=(11,))) is False

    # P1.8: SharedScratchArena.ensure strictly enforces cap_bytes
    arena = fk.SharedScratchArena(cap_bytes=1024)
    assert arena.cap_bytes == 1024
    with pytest.raises(MemoryError, match="exceeds configured cap"):
        arena.ensure(2048)

    # P0.5 + R2 coupled-ocean check: after_step returning False keeps graph/masks intact; True invalidates!
    calls = []
    fake_host_f = SimpleNamespace(
        _fast_fwd=True,
        cp=SimpleNamespace(cuda=SimpleNamespace(get_current_stream=lambda: None)),
        _mp_done_ev=SimpleNamespace(record=lambda stream: None),
        f={}, ncol=4, nlev=5, dt=180.0, kdt=2,
        _fast_mp_post=SimpleNamespace(run=lambda *a, **kw: calls.append("mp_post")),
        ocean=SimpleNamespace(after_step=lambda f, dt, kdt: (calls.append(("ocean_accum", dt, kdt)), False)[1]),
        invalidate_masks=lambda reason: calls.append(("inv_masks", reason)),
    )
    pool.GfsV17HostF32.after_microphysics(fake_host_f, rain_m=None, frozen_fraction=None)
    assert calls == ["mp_post", ("ocean_accum", 180.0, 2)]

    calls.clear()
    fake_host_t = SimpleNamespace(
        _fast_fwd=True,
        cp=SimpleNamespace(cuda=SimpleNamespace(get_current_stream=lambda: None)),
        _mp_done_ev=SimpleNamespace(record=lambda stream: None),
        f={}, ncol=4, nlev=5, dt=180.0, kdt=3,
        _fast_mp_post=SimpleNamespace(run=lambda *a, **kw: calls.append("mp_post")),
        ocean=SimpleNamespace(after_step=lambda f, dt, kdt: (calls.append(("ocean_update", dt, kdt)), True)[1]),
        invalidate_masks=lambda reason: calls.append(("inv_masks", reason)),
    )
    pool.GfsV17HostF32.after_microphysics(fake_host_t, rain_m=None, frozen_fraction=None)
    assert calls == ["mp_post", ("ocean_update", 180.0, 3), ("inv_masks", "ocean_after_step")]

    # P0.3/P0.4 exact IEEE-754 float32 freezing threshold: float32(273.15) < 273.15
    t_ge = fk._f32_ge_threshold(273.15)
    assert float(np.float32(273.15)) < float(t_ge)
    assert not (np.float32(273.15) >= t_ge)
    assert np.nextafter(np.float32(273.15), np.float32(np.inf)) >= t_ge

    # P1.6 out-of-range tracer indices raise ValueError unconditionally
    with pytest.raises(ValueError, match="out of range"):
        fk.SamfGfsF32._validate_tracer_ranges(SimpleNamespace(ntrac=10, nn=9, ntcw=2, ntiw=4, transported=(11,)))

    # P1.4 pre-mutation validation in restore_state rejects mismatched array shape/dtype BEFORE mutating live state!
    live_t = np.zeros((55, 2), dtype=np.float32)
    live_sfc = np.zeros((4, 2), dtype=np.float32)
    fake_restore_host = SimpleNamespace(
        cp=np, ncol=2, nlev=55, dt=180.0, kdt=10, radiation_ran=True, olr=None,
        _sfc_f32=SimpleNamespace(S=live_sfc),
        f={"air_temperature": live_t},
        _graph_runner=None, _fast_fwd=False, _extra_resets=[], _mask_generation=0,
    )
    bad_payload = {
        "schema": pool.STATE_SCHEMA, "ncol": 2, "nlev": 55, "dt": 180.0, "kdt": 99,
        "surface": np.ones((4, 2), dtype=np.float32), "scalars": {},
        "arrays": {"air_temperature": np.ones((1,), dtype=np.float64)},
    }
    with pytest.raises(ValueError, match="air_temperature"):
        pool.GfsV17HostF32.restore_state(fake_restore_host, bad_payload)
    assert fake_restore_host.kdt == 10  # Live state NOT mutated!
    assert float(live_sfc[0, 0]) == 0.0


def test_graph_runner_retains_inputs_and_disables_on_capture_error(monkeypatch):
    """Verify P0.1 retained_refs lifecycle and P1.9 permanent disable + exception preservation."""
    import sys
    synced_events = []

    class _FakeEvent:
        def __init__(self, disable_timing=True):
            self.id = len(synced_events)
        def record(self, stream):
            pass
        def synchronize(self):
            synced_events.append(self)

    class _FakeGraph:
        def launch(self, stream=None):
            pass

    fail_capture = [False]

    class _FakeStream:
        def __init__(self, name="phys", non_blocking=True):
            self.ptr = 0x100
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def wait_event(self, ev): pass
        def begin_capture(self):
            if fail_capture[0]:
                raise RuntimeError("simulated capture failure")
        def end_capture(self): return _FakeGraph()

    class _FakeArr:
        def __init__(self, n):
            self.data = SimpleNamespace(ptr=0xBEEF)
            self.nbytes = n

    fake_cp = SimpleNamespace(
        uint8=np.uint8,
        zeros=lambda n, dtype=None: _FakeArr(n),
        cuda=SimpleNamespace(
            alloc_pinned_memory=lambda n: bytearray(n),
            Event=_FakeEvent,
            Stream=lambda non_blocking=True: _FakeStream("phys", non_blocking),
            get_current_stream=lambda: _FakeStream("caller"),
            runtime=SimpleNamespace(memcpyHostToDevice=1, memcpyAsync=lambda *a: None),
        ),
    )
    monkeypatch.setitem(sys.modules, "cupy", fake_cp)

    runner = fg.GfsPhaseOneGraphRunner(ring_size=2)
    sentinel_0 = object()
    sentinel_1 = object()
    rec0, s0 = runner.acquire_host_slot()
    assert runner.run_or_capture(("k",), rec0, s0, lambda d: None, retained_refs=[sentinel_0]) is True
    assert runner._slot_retained_refs[s0] == [sentinel_0]

    rec1, s1 = runner.acquire_host_slot()
    assert runner.run_or_capture(("k",), rec1, s1, lambda d: None, retained_refs=[sentinel_1]) is True
    assert runner._slot_retained_refs[s0] == [sentinel_0]
    assert runner._slot_retained_refs[s1] == [sentinel_1]

    # Acquiring slot 0 again synchronizes slot 0's graph-done event and releases sentinel_0!
    rec0b, s0b = runner.acquire_host_slot()
    assert s0b == s0
    assert runner._slot_retained_refs[s0] is None

    # P1.9: capture failure disables runner cleanly and preserves original exception
    runner2 = fg.GfsPhaseOneGraphRunner(ring_size=2)
    fail_capture[0] = True
    rec, sl = runner2.acquire_host_slot()
    assert runner2.run_or_capture(("k",), rec, sl, lambda d: None) is False
    assert runner2.available is False
    assert "capture_failed" in (runner2.disabled_reason or "")
    assert isinstance(runner2.last_capture_exception, RuntimeError)


def test_graph_runner_capture_replay_invalidation_mocked(monkeypatch):
    """End-to-end CPU lifecycle test of GfsPhaseOneGraphRunner with mocked CuPy stream/graph."""
    events_log = []

    class _FakeEvent:
        def __init__(self, disable_timing=True):
            self.recorded = 0
            self.synced = 0

        def record(self, stream):
            self.recorded += 1
            events_log.append(("record", stream.name))

        def synchronize(self):
            self.synced += 1
            events_log.append(("sync",))

    class _FakeGraph:
        def __init__(self, gid):
            self.gid = gid
            self.launches = 0

        def launch(self, stream=None):
            self.launches += 1
            events_log.append(("launch", self.gid, stream.name))

    graph_counter = [0]

    class _FakeStream:
        def __init__(self, name="phys", non_blocking=True):
            self.name = name
            self.ptr = 0x999 if name == "phys" else 0x111
            self._capturing = False

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def wait_event(self, ev):
            events_log.append(("wait_event", self.name))

        def begin_capture(self):
            self._capturing = True
            events_log.append(("begin_capture",))

        def end_capture(self):
            assert self._capturing
            self._capturing = False
            graph_counter[0] += 1
            events_log.append(("end_capture", graph_counter[0]))
            return _FakeGraph(graph_counter[0])

    caller_stream = _FakeStream("caller")
    copies = []

    class _FakeArr:
        def __init__(self, nbytes):
            self.data = SimpleNamespace(ptr=0xABCD0000)
            self.nbytes = nbytes

    fake_cp = SimpleNamespace(
        uint8=np.uint8,
        zeros=lambda n, dtype=None: _FakeArr(n),
        cuda=SimpleNamespace(
            alloc_pinned_memory=lambda n: bytearray(n),
            Event=_FakeEvent,
            Stream=lambda non_blocking=True: _FakeStream("phys", non_blocking),
            get_current_stream=lambda: caller_stream,
            runtime=SimpleNamespace(
                memcpyHostToDevice=1,
                memcpyAsync=lambda dst, src, sz, kind, st: copies.append((dst, sz, st)),
            ),
        ),
    )
    import sys
    monkeypatch.setitem(sys.modules, "cupy", fake_cp)

    runner = fg.GfsPhaseOneGraphRunner(ring_size=2)
    emits = []
    emit_fn = lambda d_params: emits.append(d_params.data.ptr)

    # Step 1: captures graph 1 + launches once
    rec1, s1 = runner.acquire_host_slot()
    assert runner.run_or_capture(("k", 1), rec1, s1, emit_fn) is True
    assert runner.capture_count == 1
    assert runner.replay_count == 1
    assert len(emits) == 1
    assert len(copies) == 1

    # Step 2: same key -> replays WITHOUT emitting/recapturing!
    rec2, s2 = runner.acquire_host_slot()
    assert s2 != s1
    assert runner.run_or_capture(("k", 1), rec2, s2, emit_fn) is True
    assert runner.capture_count == 1
    assert runner.replay_count == 2
    assert len(emits) == 1
    assert len(copies) == 2

    # Step 3: key changes -> recaptures graph 2!
    rec3, s3 = runner.acquire_host_slot()
    assert runner.run_or_capture(("k", 2), rec3, s3, emit_fn) is True
    assert runner.capture_count == 2
    assert runner.replay_count == 3
    assert len(emits) == 2

    # Invalidate -> forces recapture on next step even with same key!
    runner.invalidate("arena_release")
    rec4, s4 = runner.acquire_host_slot()
    assert runner.run_or_capture(("k", 2), rec4, s4, emit_fn) is True
    assert runner.capture_count == 3
    assert runner.replay_count == 4


def test_ad_pinned_forward_files_untouched():
    """Verify every file: item in woof/ad/gfs_v17/PINS.json matches its pinned SHA-256."""
    pkg = Path(pool.__file__).resolve().parents[1]
    pins_path = pkg / "ad" / "gfs_v17" / "PINS.json"
    pins = json.loads(pins_path.read_text(encoding="utf-8"))
    checked = 0
    for slot, items in pins.items():
        for item, want in items.items():
            if item.startswith("file:"):
                got = hashlib.sha256((pkg / item[5:]).read_bytes()).hexdigest()
                assert got == want, f"AD-pinned file modified! slot={slot} item={item}"
                checked += 1
    assert checked > 20
