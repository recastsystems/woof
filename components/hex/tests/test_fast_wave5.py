"""WOOF_HEX_FAST_WAVE5=1: the experimental Wave-5 fast kernels (switch, refusals, sources, dispatch).

THE BREAKAGE THESE PREVENT: the Wave-5 kernels ran at size only as edit scripts applied to installed packages on rented
machines (the 2 Dec 2026 speed sprint's Wave-5 edit script), with the FFMA arithmetic, the 6-slot
hoist and the 1/12 multiply compiled for every fast run.  As commits they must (1) leave every 0.7.1 fast kernel
source, module key and launch unchanged while the switch is unset, (2) keep FFMA contraction to fast numerics,
(3) stay off regional runs they were never proven on, and (4) never leave a float2 edge access in the split FCT.
"""
from __future__ import annotations

import hashlib
import json

import pytest

from woof.hex import numerics, turbo_controls

_ENV = ("GPUWM_FWD_SPEED", "WOOF_HEX_FAST_DYCORE", "WOOF_HEX_FAST_WAVE5")

# sha256 of the kernel sources the switch-off route compiles, read from 0.7.8 before the Wave-5 kernels were merged
# (e44ddfcf3); the merge leaves each unchanged.
_SOURCES_071 = {
    ("transport", "_TARGET_DENSITY_SOURCE"): "4162756f5e20656584a79adc751b920a45af91ac0f86f033e051f9b2db91c38c",
    ("transport", "_FAST_TRANSPORT_RK12_SOURCE"): "5885a336dc3e97023617deb40b0b3a6b0e5d23e1950f4dedbeea1fae703c45f4",
    ("transport", "_FAST_TRANSPORT_FCT_SOURCE"): "a01da24288a022e7718c397344d61d3ec04122791e0205613450c81e743bdc1e",
    ("transport", "_FAST_TRANSPORT_FCT_SPLIT_SOURCE"): "5b0411562834cdaf1bb0ae96e4c8e4d2c2ec4b27cc5010ff5ea3d5dcf1fd2d72",
    ("dycore", "_FAST_DYCORE_SOURCE"): "81fd52e0688b2a2dd3982841f253c25703814cd5d60315acaefe4ee52f49de29",
}


def _clear(monkeypatch):
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(numerics, "is_strict", lambda: False)


def test_switch_is_off_unless_set_inside_the_fast_path(monkeypatch):
    _clear(monkeypatch)
    assert turbo_controls.fast_wave5_enabled() is False
    monkeypatch.setenv("WOOF_HEX_FAST_WAVE5", "1")
    assert turbo_controls.fast_wave5_enabled() is False  # no fast dycore: nothing to act on
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    assert turbo_controls.fast_wave5_enabled() is True
    monkeypatch.setenv("WOOF_HEX_FAST_WAVE5", "0")
    assert turbo_controls.fast_wave5_enabled() is False
    monkeypatch.setenv("WOOF_HEX_FAST_WAVE5", "1")
    monkeypatch.setenv("WOOF_HEX_FAST_DYCORE", "0")
    assert turbo_controls.fast_wave5_enabled() is False


def test_switch_is_refused_in_strict_numerics(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("WOOF_HEX_FAST_DYCORE", "1")
    monkeypatch.setenv("WOOF_HEX_FAST_WAVE5", "1")
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    with pytest.raises(ValueError, match="strict numerics"):
        turbo_controls.fast_wave5_enabled()


def test_switch_is_named_among_the_fast_switches_a_strict_proof_drops(monkeypatch):
    env = {"WOOF_HEX_FAST_WAVE5": "1", "PATH": "/bin"}
    assert turbo_controls.strict_proof_environment(env) == {"PATH": "/bin"}


def test_regional_run_with_the_switch_is_refused_by_name(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    monkeypatch.setenv("WOOF_HEX_FAST_WAVE5", "1")
    with pytest.raises(ValueError, match="WOOF_HEX_FAST_WAVE5=1 is refused for a regional run"):
        turbo_controls.require_proven_fwd_speed_shape(
            suite="hrrrv5", n_cells=59419, n_levels=59, world_size=1, is_regional=True)
    # The proven global shapes still pass with it set.
    for cells, ranks in ((163842, 1), (655362, 2), (2621442, 4)):
        turbo_controls.require_proven_fwd_speed_shape(
            suite="gfs_v17", n_cells=cells, n_levels=55, world_size=ranks, is_regional=False)
    monkeypatch.delenv("WOOF_HEX_FAST_WAVE5")
    turbo_controls.require_proven_fwd_speed_shape(
        suite="hrrrv5", n_cells=59419, n_levels=59, world_size=1, is_regional=True)


@pytest.mark.parametrize("suite", ["hrrrv5", "convection_permitting", "tempo_edmf"])
def test_another_suite_with_the_switch_is_refused_by_name(monkeypatch, suite):
    _clear(monkeypatch)
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    monkeypatch.setenv("WOOF_HEX_FAST_WAVE5", "1")
    with pytest.raises(ValueError, match=f"refused for the physics suite {suite}"):
        turbo_controls.require_proven_fwd_speed_shape(
            suite=suite, n_cells=163842, n_levels=55, world_size=1, is_regional=False)


def test_the_switch_never_goes_unheard(monkeypatch):
    """Strict numerics, a plain region and a run with fast mode off never reach a Wave-5 kernel: each says so at the
    door instead of running as if the switch were unset."""
    _clear(monkeypatch)
    monkeypatch.setenv("WOOF_HEX_FAST_WAVE5", "1")
    with pytest.raises(ValueError, match="refused for a regional run"):  # no fast mode set: a plain region
        turbo_controls.require_proven_fwd_speed_shape(
            suite="hrrrv5", n_cells=59419, n_levels=59, world_size=1, is_regional=True)
    monkeypatch.setenv("GPUWM_FWD_SPEED", "0")
    with pytest.raises(ValueError, match="acts only in fast mode"):
        turbo_controls.require_proven_fwd_speed_shape(
            suite="gfs_v17", n_cells=163842, n_levels=55, world_size=1, is_regional=False)
    monkeypatch.delenv("GPUWM_FWD_SPEED")
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    with pytest.raises(ValueError, match="strict numerics"):  # the check every door runs first
        turbo_controls.refuse_fast_parts_if_strict()


def test_a_plain_gfs_v17_run_takes_the_switch(monkeypatch):
    """Fast mode is the gfs_v17 default, so the switch alone is enough on a global gfs_v17 run."""
    _clear(monkeypatch)
    import os
    for name in ("WOOF_HEX_NUMERICS", "GPUWM_NUMERICS"):  # the test session proves under strict numerics
        monkeypatch.delenv(name, raising=False)
    for name, _ in turbo_controls.GFS_V17_FAST_DEFAULT:
        monkeypatch.setenv(name, "")  # restored by monkeypatch after the default is applied below
    monkeypatch.setenv(turbo_controls.GFS_V17_FAST_DEFAULT_MARK, "")
    monkeypatch.setenv("WOOF_HEX_FAST_WAVE5", "1")
    assert turbo_controls.apply_gfs_v17_fast_default("gfs_v17") is True
    turbo_controls.require_proven_fwd_speed_shape(
        suite="gfs_v17", n_cells=40962, n_levels=55, world_size=1, is_regional=False)
    assert turbo_controls.fast_wave5_enabled() is True and os.environ["GPUWM_FWD_SPEED"] == "1"
    assert turbo_controls.speed_switches_in_force()["WOOF_HEX_FAST_WAVE5"] == "1"  # named in the run's receipt


def test_switch_off_sources_are_the_release_sources():
    from woof.hex import cuda_dycore_fast_v841 as D, cuda_transport_fast_v841 as T
    modules = {"transport": T, "dycore": D}
    for (mod, name), want in _SOURCES_071.items():
        # LT1 (woof.hex.limited_rings): the last ring the limited step writes is the kernel's argument, 2 in 0.7.8's text
        got = hashlib.sha256(getattr(modules[mod], name).replace("if (bmc > regional) {", "if (bmc > 2) {").encode()).hexdigest()
        assert got == want, f"{mod}.{name} moved: the switch-off route must compile the release's own source"


def test_wave5_transport_sources():
    from woof.hex import cuda_transport_fast_v841 as T
    for src in (T._TARGET_DENSITY_SOURCE_W5, T._FAST_TRANSPORT_RK12_SOURCE_W5, T._FAST_TRANSPORT_FCT_SOURCE_W5,
                T._FAST_TRANSPORT_FCT_SPLIT_SOURCE_W5):
        assert "#define HEX_HOIST_CELL 6" in src and "#define HEX_HOIST_CELL 10" not in src
        # Plain operators (FFMA-contractible) only under fast numerics; the __f*_rn forms otherwise.
        fast = src.index("#if defined(HEX_NUMERICS_FAST) && HEX_NUMERICS_FAST")
        other = src.index("#else", fast)
        end = src.index("#endif", other)
        assert "return a + b;" in src[fast:other] and "__fadd_rn" not in src[fast:other]
        assert "__fadd_rn" in src[other:end] and "__fmul_rn" in src[other:end]
    header = T._TRANSPORT_COMMON_HEADER_W5
    assert "mpas_third_order_denominator" not in header and header.count("mpas_inv_12);") == 2
    body = T._FAST_TRANSPORT_FCT_SPLITUH_W5_BODY
    assert "uh_skc" not in body and "float2 * __restrict__ uh" not in body
    for name in T._W5_SPLITUH_KERNEL_NAMES:
        assert f'extern "C" __global__ void {name}(' in T._FAST_TRANSPORT_FCT_SPLIT_SOURCE_W5
        assert name not in T._FAST_TRANSPORT_FCT_SPLIT_SOURCE


def test_wave5_dycore_source():
    from woof.hex import cuda_dycore_fast_v841 as D
    src = D._FAST_DYCORE_SOURCE_W5
    assert "#define HEX_HOIST_CELL 6" in src
    assert "mpas_third_order_denominator" not in src and src.count("mpas_inv_12)") == 8
    assert 'void pv_edge_upv_rho_w5_v841(' in src and 'void vector_momentum_upv_w5_v841(' in src
    assert "u_pv_edge[ei] = make_float2(normal_velocity[ei], val);" in src
    for name in D._W5_ONLY_KERNELS:
        assert name not in D._FAST_DYCORE_SOURCE


class _FakeCache:
    def __init__(self):
        self.calls = []

    def raw_kernel(self, name, source, *, module_key, options=()):
        self.calls.append((name, module_key, hashlib.sha256(source.encode()).hexdigest()))
        return (name, module_key)


def test_transport_dispatch_uses_wave5_modules_only_when_asked():
    from woof.hex import cuda_transport_fast_v841 as T
    cache = _FakeCache()
    assert T._get_kernel("fct_finish_hvlimit_split_hybrid_v841", 10, cache)[1] == \
        "hexcore.cuda_transport_fast_v841.hyb8.fct_split.nt10"
    assert T._get_kernel("fct_finish_hvlimit_split_hybrid_v841", 10, cache, w5=True)[1] == \
        "hexcore.cuda_transport_fast_v841.hyb9_w5.fct_split.nt10"
    assert T._get_kernel("transport_edge_values_hybrid_v841", 12, cache, w5=True)[1] == \
        "hexcore.cuda_transport_fast_v841.hyb9_w5.rk12.nt12"
    assert T._get_target_kernel(cache)[1] == "hexcore.cuda_transport_fast_v841.target.v1"
    assert T._get_target_kernel(cache, w5=True)[1] == T.TARGET_W5_MODULE_KEY
    with pytest.raises(ValueError, match="Wave-5 kernel"):
        T._get_kernel("fct_finish_hvlimit_splituh_w5_v841", 10, cache)
    assert T._get_kernel("fct_finish_hvlimit_splituh_w5_v841", 10, cache, w5=True)[1].endswith("fct_split.nt10")


def test_dycore_dispatch_follows_the_switch(monkeypatch):
    from woof.hex import cuda_dycore_fast_v841 as D
    _clear(monkeypatch)
    cache = _FakeCache()
    assert D._get_kernel("vector_momentum_fast_v841", cache)[1] == "hexcore.cuda_dycore_fast_v841.v6"
    with pytest.raises(ValueError, match="Wave-5 kernel"):
        D._get_kernel("vector_momentum_upv_w5_v841", cache)
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    monkeypatch.setenv("WOOF_HEX_FAST_WAVE5", "1")
    assert D._get_kernel("vector_momentum_fast_v841", cache)[1] == D.DYCORE_W5_MODULE_KEY
    assert D._get_kernel("vector_momentum_upv_w5_v841", cache)[1] == D.DYCORE_W5_MODULE_KEY
    monkeypatch.delenv("WOOF_HEX_FAST_WAVE5")
    assert D._get_kernel("vector_momentum_fast_v841", cache)[1] == "hexcore.cuda_dycore_fast_v841.v6"


def test_wind_install_only_with_the_switch(monkeypatch):
    from woof.hex import cuda_physics_prep_v841 as prep, cuda_winds_fast_w5 as winds
    _clear(monkeypatch)
    original = prep._launch
    try:
        winds.install()
        assert prep._launch is original
        monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
        monkeypatch.setenv("WOOF_HEX_FAST_WAVE5", "1")
        seen = []
        monkeypatch.setattr(prep, "_launch", lambda cache, name, count, args: seen.append(name))
        winds.install()
        wrapper = prep._launch
        assert wrapper.__wrapped__ is not None
        wrapper(None, "prep_mass_v841_f32", 1, ())
        assert seen == ["prep_mass_v841_f32"]
        monkeypatch.setattr(winds, "reconstruct_winds_w5", lambda cache, args: True)
        wrapper(None, "reconstruct_winds_v841_f32", 1, ())
        assert seen == ["prep_mass_v841_f32"]
        monkeypatch.delenv("WOOF_HEX_FAST_WAVE5")
        wrapper(None, "reconstruct_winds_v841_f32", 1, ())
        assert seen == ["prep_mass_v841_f32", "reconstruct_winds_v841_f32"]
    finally:
        winds.uninstall()
        monkeypatch.setattr(prep, "_launch", original)


def test_preparation_module_bytes_are_not_edited():
    """The engine's dynamics adjoint pins cuda_physics_prep_v841.py byte for byte (hexfile: pin)."""
    from pathlib import Path
    from woof.hex import cuda_physics_prep_v841 as prep
    digest = hashlib.sha256(Path(prep.__file__).read_bytes()).hexdigest()
    assert digest == "e5d03958105ea00631086d7cd1b8aab076498a5708005a7e550ac466ddcfc9c5"


def _record_launches():
    """(kernel, module key, source sha256, blocks, argument count) of every launch of one fast dynamics diagnostics
    call, one momentum call and one scalar transport step (one card, and a rank with a halo exchange), with CuPy faked."""
    from types import SimpleNamespace as NS
    from unittest import mock
    from woof.hex import cuda_dycore_fast_v841 as D, cuda_transport_fast_v841 as T
    log = []

    class Cache:
        def raw_kernel(self, name, source, *, module_key, options=()):
            sha = hashlib.sha256(source.encode()).hexdigest()[:16]
            return lambda blocks, block, args: log.append((name, module_key, sha, blocks[0], len(args)))

    nlev, ncells, nedges, nvert, ntr = 55, 40962, 122880, 81920, 10
    cp = mock.MagicMock()

    class Arr:
        def __init__(self, shape): self.shape, self.size = tuple(shape), 1; self.data = NS(ptr=id(self)); self.dtype = None
        def get(self): return [0]
        def __getitem__(self, _): return Arr(self.shape)
        def __setitem__(self, *_): pass
    for name in ("empty", "zeros"):
        getattr(cp, name).side_effect = lambda shape, dtype=None: Arr(shape if isinstance(shape, tuple) else (shape,))
    cp.empty_like.side_effect = lambda a, **k: Arr(a.shape)
    cp.array.side_effect = lambda a, copy=True: Arr(a.shape)
    cp.cuda.get_current_stream.return_value = NS(ptr=0, is_capturing=lambda: False)
    layout = lambda arrays, n: tuple(Arr((10, n)) for _ in arrays)
    cache = Cache()
    levels, edges = (nlev, ncells), (nlev, nedges)
    stages = [NS(large_timestep=t) for t in (120.0, 180.0, 360.0)]
    out = {}
    with mock.patch.object(D, "fast_stencil_layout", layout), \
            mock.patch.object(D, "get_kite_cell_sm", lambda *a: (Arr((10, ncells)), Arr((10, ncells)))), \
            mock.patch.object(D, "get_adv_pair_sm", lambda *a: Arr((10, nedges, 2))), \
            mock.patch.object(D, "get_ref_coriolis", lambda *a: None), \
            mock.patch.object(D, "_get_dummy_f32", lambda cp: Arr((1,))), \
            mock.patch.object(T, "_get_dummy_f32", lambda cp: Arr((1,))), \
            mock.patch.object(T, "_get_dummy_i32", lambda cp: Arr((1,))), \
            mock.patch.object(T, "_validate_transport_carriers", lambda *a: None), \
            mock.patch.object(T._base, "_cupy", lambda: cp):
        horiz = mock.MagicMock(cp=cp, nlev=nlev, ncells=ncells, nedges=nedges, nvertices=nvert, vertex_degree=3,
                               kernel_cache=cache, _fast_mdiv_scope_active=False)
        horiz._edge_field.side_effect = lambda _n, a: a
        horiz._cell_field.side_effect = lambda _n, a: a
        u = Arr(edges)
        for rk in (3, 1):
            diag = D.launch_solve_diagnostics_fast(horiz, Arr(levels), Arr(edges), dt=360.0, apvm_upwinding=0.5,
                                                   normal_velocity=u, cached_tangential_velocity=Arr(edges), rk_step=rk)
        out["diagnostics"], log[:] = list(log), []
        driver = mock.MagicMock(cp=cp, nlev=nlev, ncells=ncells, nedges=nedges, cache=cache, horizontal=horiz,
                                halo_exchanger_v841=None)
        D.launch_vertical_u_and_momentum_fast(driver, u, Arr(levels), diag.h_edge, diag.pv_edge, Arr(levels), Arr(levels))
        out["momentum"], log[:] = list(log), []
        for ranks in ("one card", "a rank"):
            halo = None if ranks == "one card" else mock.MagicMock()
            with mock.patch.object(T._base, "limiter_species_per_pass", lambda n, h: 5):
                T.advance_scalars_rk3_fast_v841(
                    mock.MagicMock(), mock.MagicMock(), Arr((ntr, *levels)), Arr(levels), Arr(levels), Arr(edges), Arr(levels),
                    stages, coefficients=mock.MagicMock(), fzm=Arr((nlev,)), fzp=Arr((nlev,)), rdzw=Arr((nlev,)),
                    config_time_integration_order=3, config_coef_3rd_order=0.25, scalar_tendency=Arr((ntr, *levels)),
                    check_finite=False, halo_exchange=halo, kernel_cache=cache)
            out["transport, " + ranks], log[:] = list(log), []
    return out


#: sha256 of those launch lists (name, module key, source, blocks, argument count) read from 0.7.8 before the Wave-5
#: kernels were merged (e44ddfcf3), by this same recorder; the two of the transport again with LT1's last ring in the text.
_LAUNCHES_WITHOUT_WAVE5 = {
    "diagnostics": "52d57197e138f9c41f0779e032359d2dfdec239b3f315a83f916d94c70a4f963",
    "momentum": "c91569cc438eeb84aa1045bb944c2389ce2a121047569e6f5501e91ad8037704",
    "transport, one card": "05a68515a22c2e45b6ba7cc156ff86bf1d617cae9bac0d713466e528f7a1a33e",
    "transport, a rank": "e4624f1440ff2e178e8abbf6891fefacd84e632b1142b6de19ccffbfa56bac3e",
}


def test_switch_off_launches_are_the_release_launches(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    off = _record_launches()
    assert {k: hashlib.sha256(json.dumps(v).encode()).hexdigest() for k, v in off.items()} == _LAUNCHES_WITHOUT_WAVE5
    monkeypatch.setenv("WOOF_HEX_FAST_WAVE5", "1")
    on = _record_launches()
    assert set(on) == set(off)
    for part, launches in on.items():  # and the switch is heard in every part
        assert launches != off[part], part
        assert all("w5" in row[1] for row in launches), part
    assert len(on["diagnostics"]) == len(off["diagnostics"]) - 2  # rho_edge is formed in the PV edge kernel
